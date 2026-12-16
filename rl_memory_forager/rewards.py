"""Trajectory reward shaping for multi-turn episodic memory foraging.

Implements:
    R = R_Ans - lambda_1 * I[n_s == 0] - lambda_2 * sum_{t=1}^{n_s} I[Delta_t == empty]

where:
- Delta_t = E_t \\ E_{t-1} is the marginal set of newly surfaced unique results
  on search step t.
- R_Ans equals exact token-F1 (R_F1) when R_F1 > 0, and falls back to the
  consolidation bonus lambda_3 when R_F1 == 0 and ground-truth answer tokens
  appear inside consolidated <memory> outputs (R_Mem == 1).
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from typing import Collection, Sequence

ARTICLES: frozenset[str] = frozenset({"a", "an", "the"})
ABSTAIN_PLACEHOLDERS: frozenset[str] = frozenset({"", "unknown", "none", "n/a", "unanswered"})


def normalize_tokens(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens excluding English articles."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in raw if tok not in ARTICLES]


def exact_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute exact token-level F1 score R_F1 between prediction and ground truth."""
    pred_clean = prediction.strip().lower()
    gold_clean = ground_truth.strip().lower()
    if pred_clean in ABSTAIN_PLACEHOLDERS and gold_clean not in ABSTAIN_PLACEHOLDERS:
        return 0.0

    pred_tokens = normalize_tokens(prediction)
    gold_tokens = normalize_tokens(ground_truth)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def consolidation_indicator(
    consolidated_memories: Sequence[str],
    ground_truth: str,
) -> int:
    """Return R_Mem in {0, 1}: 1 iff all normalized ground-truth tokens appear in <memory> notes."""
    gold_tokens = normalize_tokens(ground_truth)
    if not gold_tokens or not consolidated_memories:
        return 0

    gold_counts = Counter(gold_tokens)
    pooled_memory_counts: Counter[str] = Counter()
    for note in consolidated_memories:
        pooled_memory_counts.update(normalize_tokens(note))

    has_all = all(
        pooled_memory_counts[tok] >= required
        for tok, required in gold_counts.items()
    )
    return 1 if has_all else 0


@dataclasses.dataclass(frozen=True)
class RewardConfig:
    """Hyperparameters governing abstention, redundancy, and consolidation shaping."""

    lambda_1: float = 0.40  # Abstention penalty when n_s == 0
    lambda_2: float = 0.20  # Per-step redundancy penalty when Delta_t == empty
    lambda_3: float = 0.30  # Consolidation fallback bonus when R_F1 == 0 and R_Mem == 1


@dataclasses.dataclass(frozen=True)
class RewardBreakdown:
    """Detailed decomposition of shaped trajectory reward R."""

    total_reward: float
    r_ans: float
    r_f1: float
    r_mem: int
    consolidation_bonus: float
    abstention_penalty: float
    redundancy_penalty: float
    num_searches: int
    num_redundant_searches: int


def compute_trajectory_reward(
    predicted_answer: str,
    ground_truth_answer: str,
    consolidated_memories: Sequence[str],
    search_deltas: Sequence[Collection[str]],
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Evaluate trajectory reward R from terminal answer, <memory> notes, and Delta_t sets."""
    cfg = config if config is not None else RewardConfig()
    num_searches = len(search_deltas)

    r_f1 = exact_token_f1(predicted_answer, ground_truth_answer)
    r_mem = consolidation_indicator(consolidated_memories, ground_truth_answer)

    if r_f1 > 0.0:
        r_ans = r_f1
        consolidation_bonus = 0.0
    else:
        consolidation_bonus = cfg.lambda_3 if r_mem == 1 else 0.0
        r_ans = consolidation_bonus

    abstention_penalty = cfg.lambda_1 if num_searches == 0 else 0.0
    num_redundant = sum(1 for delta in search_deltas if len(delta) == 0)
    redundancy_penalty = cfg.lambda_2 * num_redundant

    total = r_ans - abstention_penalty - redundancy_penalty
    return RewardBreakdown(
        total_reward=round(total, 8),
        r_ans=round(r_ans, 8),
        r_f1=round(r_f1, 8),
        r_mem=r_mem,
        consolidation_bonus=round(consolidation_bonus, 8),
        abstention_penalty=round(abstention_penalty, 8),
        redundancy_penalty=round(redundancy_penalty, 8),
        num_searches=num_searches,
        num_redundant_searches=num_redundant,
    )
