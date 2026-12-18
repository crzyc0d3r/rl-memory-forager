"""Use Case 2: Compliance Escalation Audit & Trajectory Reward Shaping.

Demonstrates ``rl_memory_forager``'s trajectory reward shaping mechanism:

    R = R_Ans - lambda_1 * I[n_s == 0] - lambda_2 * sum_{t=1}^{n_s} I[Delta_t == empty]

over multi-week enterprise customer dispute transcripts stored in
``HierarchicalMemoryStore``. Executes five controlled counterfactual auditor
trajectory profiles through ``ForagingEnvironment`` using structured XML tags
(``<search>``, ``<memory>``, ``<answer>``):

1. ``efficient_forager``: Minimal unique multi-hop searches, consolidated notes, exact answer.
2. ``redundant_loop_forager``: Replays ``efficient_forager`` with repeated stale
   ``<search>`` tags (``Delta_t == empty`` -> incurs ``-lambda_2`` per repeat).
3. ``consolidated_draft_forager``: Replays ``efficient_forager`` with verified
   answer tokens consolidated in ``<memory>`` (``R_Mem == 1``), but emits a
   non-matching terminal draft answer (``R_F1 == 0`` -> earns ``lambda_3``).
4. ``unverified_memory_forager``: Single-turn search plus a non-empty ``<memory>``
   intake note lacking ground-truth filing tokens (negative control verifying
   that ``consolidation_indicator`` checks ground-truth tokens: ``R_Mem == 0``)
   and a non-matching draft answer (``R_F1 == 0`` -> reward ``0.0``).
5. ``abstaining_auditor``: Skips retrieval completely (``n_s == 0`` -> incurs ``-lambda_1``).

Compares shaped trajectory reward scoring against an unshaped terminal-only
token-F1 baseline using pairwise concordance against an independent compliance
quality rubric.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_memory_forager import (
    ACTION_ANSWER,
    ACTION_MEMORY,
    ACTION_SEARCH,
    ActionPolicy,
    ForagingAction,
    ForagingEnvironment,
    HierarchicalMemoryStore,
    LLMAdapter,
    RewardConfig,
    TrajectoryResult,
    Utterance,
    compute_trajectory_reward,
    exact_token_f1,
)
from rl_memory_forager.rewards import ABSTAIN_PLACEHOLDERS, normalize_tokens

from ._common import (
    build_deterministic_foraging_policy,
    clamp01,
    normalize_and_copy_turns,
    require_finite_float,
    require_int,
    require_nonempty_str,
    require_sequence_not_str_mapping,
    validate_action_policy,
    validate_reward_config,
)

USE_CASE_SLUG = "compliance_audit_reward_shaping"
USE_CASE_TITLE = "Compliance Escalation Audit & Trajectory Reward Shaping"
USE_CASE_SUMMARY = (
    "Scores five controlled compliance auditor trajectory profiles (including a "
    "non-empty unverified-memory negative control) over multi-week dispute "
    "transcripts, contrasting shaped abstention, redundancy, and consolidation "
    "rewards against terminal-only F1."
)

RUBRIC_ORDER: tuple[str, ...] = (
    "efficient_forager",
    "redundant_loop_forager",
    "consolidated_draft_forager",
    "unverified_memory_forager",
    "abstaining_auditor",
)


@dataclasses.dataclass(frozen=True)
class ComplianceAuditCase:
    """Independent ground-truth compliance audit target spanning multi-week logs."""

    case_id: str
    account_id: str
    policy_id: str
    expected_filing_code: str
    question: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", require_nonempty_str(self.case_id, "case_id"))
        object.__setattr__(self, "account_id", require_nonempty_str(self.account_id, "account_id"))
        object.__setattr__(self, "policy_id", require_nonempty_str(self.policy_id, "policy_id"))
        object.__setattr__(
            self,
            "expected_filing_code",
            require_nonempty_str(self.expected_filing_code, "expected_filing_code"),
        )
        object.__setattr__(self, "question", require_nonempty_str(self.question, "question"))


def build_compliance_audit_transcript() -> tuple[list[tuple[str, str]], list[ComplianceAuditCase]]:
    """Construct a multi-week customer escalation transcript and 3 compliance audit cases."""
    turns: list[tuple[str, str]] = [
        ("Alice", "Good morning, opening the quarterly compliance escalation review."),
        ("Bob", "Audit transcripts span intake, policy review, and regulatory filing."),
        ("Alice", "Note that all customer dispute filings require provenance verification."),
        ("Bob", "We logged Case-301 for customer account Acct-Helix."),
        ("Alice", "Its dispute involves unauthorized wire transfers."),
        ("Bob", "We logged Case-402 for customer account Acct-Vortex."),
        ("Alice", "Its dispute involves delayed cross-border settlement."),
        ("Bob", "We logged Case-503 for customer account Acct-Summit."),
        ("Alice", "Its dispute involves suspicious velocity spikes."),
        ("Carol", "Next, let us bind each customer account to its governing compliance policy."),
        ("Carol", "The account Acct-Vortex is governed by compliance policy Policy-PSD2."),
        ("Dan", "The account Acct-Summit is governed by compliance policy Policy-AML4."),
        ("Carol", "The account Acct-Helix is governed by compliance policy Policy-RegE."),
        ("Dan", "Finally, let us record the regulatory filing code for each compliance policy."),
        ("Dan", "The policy Policy-AML4 requires filing code aml6640."),
        ("Alice", "The policy Policy-RegE requires filing code reg8810."),
        ("Dan", "The policy Policy-PSD2 requires filing code psd7725."),
    ]
    cases = [
        ComplianceAuditCase(
            case_id="Case-301",
            account_id="Acct-Helix",
            policy_id="Policy-RegE",
            expected_filing_code="reg8810",
            question="What filing code is required by the compliance policy of the account in Case-301?",
        ),
        ComplianceAuditCase(
            case_id="Case-402",
            account_id="Acct-Vortex",
            policy_id="Policy-PSD2",
            expected_filing_code="psd7725",
            question="What filing code is required by the compliance policy of the account in Case-402?",
        ),
        ComplianceAuditCase(
            case_id="Case-503",
            account_id="Acct-Summit",
            policy_id="Policy-AML4",
            expected_filing_code="aml6640",
            question="What filing code is required by the compliance policy of the account in Case-503?",
        ),
    ]
    return turns, cases


def _pick_non_overlapping_answer(gold: str, *, prefer_abstain: bool = False) -> str:
    """Return a deterministic terminal answer token guaranteed to score ``exact_token_f1 == 0.0``."""
    gold_clean = gold.strip().lower()
    gold_tokens = set(normalize_tokens(gold))
    if prefer_abstain and gold_clean not in ABSTAIN_PLACEHOLDERS and "unknown" not in gold_tokens:
        return "unknown"
    candidates = (
        "unfiled_draft_placeholder",
        "unmatched_audit_placeholder_000",
        "unresolved_filing_stub_999",
    )
    for cand in candidates:
        if exact_token_f1(cand, gold) == 0.0:
            return cand
    suffix = 0
    while True:
        cand = f"nomatchcode{suffix}"
        if exact_token_f1(cand, gold) == 0.0:
            return cand
        suffix += 1


def _build_unverified_memory_note(case_id: str, gold: str) -> str:
    """Return a non-empty ``<memory>`` note guaranteed to omit all normalized ground-truth tokens."""
    gold_tokens = set(normalize_tokens(gold))
    base_words = [
        "Compliance",
        "intake",
        "memorandum",
        "for",
        case_id,
        "initial",
        "lookup",
        "incomplete",
        "awaiting",
        "escalation",
        "verification",
    ]
    safe_words = [w for w in base_words if not (set(normalize_tokens(w)) & gold_tokens)]
    if safe_words:
        note = " ".join(safe_words) + "."
        if normalize_tokens(note) and not (set(normalize_tokens(note)) & gold_tokens):
            return note
    suffix = 0
    while True:
        fallback = f"unverifiedmemo{suffix}"
        if not (set(normalize_tokens(fallback)) & gold_tokens):
            return fallback
        suffix += 1


def _validate_cases(cases: Sequence[ComplianceAuditCase]) -> list[ComplianceAuditCase]:
    seq = require_sequence_not_str_mapping(cases, "cases")
    seen_ids: set[str] = set()
    copied: list[ComplianceAuditCase] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, ComplianceAuditCase):
            raise TypeError(f"cases[{idx}] must be ComplianceAuditCase, got {type(item).__name__}")
        norm_id = item.case_id.strip().lower()
        if norm_id in seen_ids:
            raise ValueError(f"Duplicate case_id detected: {item.case_id.strip()!r}")
        seen_ids.add(norm_id)
        copied.append(
            ComplianceAuditCase(
                case_id=item.case_id,
                account_id=item.account_id,
                policy_id=item.policy_id,
                expected_filing_code=item.expected_filing_code,
                question=item.question,
            )
        )
    return copied


def _pairwise_rubric_concordance(
    scores_by_profile: Mapping[str, float],
    rubric_order: Sequence[str] = RUBRIC_ORDER,
    eps: float = 1e-9,
) -> tuple[int, int, int, int]:
    """Return ``(strictly_concordant, ties, inversions, total_pairs)`` against independent rubric."""
    concordant = 0
    ties = 0
    inversions = 0
    total = 0
    n = len(rubric_order)
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            higher = scores_by_profile[rubric_order[i]]
            lower = scores_by_profile[rubric_order[j]]
            diff = higher - lower
            if diff > eps:
                concordant += 1
            elif abs(diff) <= eps:
                ties += 1
            else:
                inversions += 1
    return concordant, ties, inversions, total


def _replay_action(env: ForagingEnvironment, action: ForagingAction) -> None:
    """Replay an action via XML tag serialization unless content contains a closing tag sequence."""
    closing_tag = f"</{action.kind}>"
    if closing_tag.lower() in action.content.lower():
        env.step(action)
    else:
        env.step(action.to_tag())


def execute_compliance_audit_trajectories(
    turns: Sequence[Utterance | tuple[str, str] | Mapping[str, Any]] | None = None,
    cases: Sequence[ComplianceAuditCase] | None = None,
    *,
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.28,
    redundant_repeats: int = 2,
    max_turns: int = 12,
    policy: ActionPolicy | None = None,
) -> tuple[
    HierarchicalMemoryStore,
    list[ComplianceAuditCase],
    list[tuple[ComplianceAuditCase, dict[str, TrajectoryResult]]],
]:
    """Build the compliance store and execute all five unscored auditor trajectories per case."""
    require_int(chunk_budget, "chunk_budget", min_value=1)
    require_finite_float(
        episode_similarity_threshold,
        "episode_similarity_threshold",
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    require_int(redundant_repeats, "redundant_repeats", min_value=1, max_value=10)
    require_int(max_turns, "max_turns", min_value=4)
    active_policy = (
        validate_action_policy(policy, "policy")
        if policy is not None
        else build_deterministic_foraging_policy()
    )

    default_turns, default_cases = build_compliance_audit_transcript()
    safe_turns = normalize_and_copy_turns(default_turns if turns is None else turns)
    safe_cases = _validate_cases(default_cases if cases is None else cases)

    adapter = LLMAdapter(use_live=False)
    store = HierarchicalMemoryStore.from_dialogue(
        turns=safe_turns,
        chunk_budget=chunk_budget,
        budget_mode="utterances",
        duplicate_boundary=True,
        episode_similarity_threshold=episode_similarity_threshold,
        llm_adapter=adapter,
    )

    executed: list[tuple[ComplianceAuditCase, dict[str, TrajectoryResult]]] = []
    for audit_case in safe_cases:
        gold = audit_case.expected_filing_code
        q = audit_case.question
        draft_placeholder = _pick_non_overlapping_answer(gold, prefer_abstain=False)
        abstain_placeholder = _pick_non_overlapping_answer(gold, prefer_abstain=True)
        unverified_note = _build_unverified_memory_note(audit_case.case_id, gold)

        # Profile 1: Efficient grounded multi-hop forager (minimal unique searches, zero redundancy)
        env_eff = ForagingEnvironment(memory_store=store, max_turns=max_turns, llm_adapter=adapter)
        eff_res = active_policy.rollout(
            env=env_eff,
            question=q,
            ground_truth=None,
            reward_config=None,
            greedy=True,
        )

        # Profile 2: Redundant-loop forager (replays efficient steps + repeated stale <search> tags)
        redundant_budget = max(max_turns, len(eff_res.steps) + redundant_repeats + 2)
        env_red = ForagingEnvironment(
            memory_store=store,
            max_turns=redundant_budget,
            llm_adapter=adapter,
        )
        env_red.reset(q)
        first_search_step = next(
            (st for st in eff_res.steps if st.action.kind == ACTION_SEARCH),
            None,
        )
        duplicate_action = (
            first_search_step.action
            if first_search_step is not None
            else ForagingAction(kind=ACTION_SEARCH, content=q, tier="trace", top_k=3)
        )
        injected_redundant = False
        for st in eff_res.steps:
            if st.action.kind == ACTION_ANSWER:
                for _ in range(redundant_repeats):
                    _replay_action(env_red, duplicate_action)
                injected_redundant = True
            _replay_action(env_red, st.action)
        if not injected_redundant:
            for _ in range(redundant_repeats):
                _replay_action(env_red, duplicate_action)
        red_res = env_red.build_result(ground_truth=None, reward_config=None)

        # Profile 3: Consolidated-draft auditor (exact evidence consolidated in <memory>, non-matching terminal draft)
        env_mem = ForagingEnvironment(
            memory_store=store,
            max_turns=max(max_turns, len(eff_res.steps) + 2),
            llm_adapter=adapter,
        )
        env_mem.reset(q)
        emitted_draft = False
        for st in eff_res.steps:
            if st.action.kind == ACTION_ANSWER:
                _replay_action(
                    env_mem, ForagingAction(kind=ACTION_ANSWER, content=draft_placeholder)
                )
                emitted_draft = True
            else:
                _replay_action(env_mem, st.action)
        if not emitted_draft:
            _replay_action(
                env_mem, ForagingAction(kind=ACTION_ANSWER, content=draft_placeholder)
            )
        mem_res = env_mem.build_result(ground_truth=None, reward_config=None)

        # Profile 4: Unverified-memory negative control (single-turn <search> + non-empty <memory>
        # lacking ground-truth filing tokens + non-matching terminal draft -> R_F1=0, R_Mem=0, R=0.0)
        env_unv = ForagingEnvironment(memory_store=store, max_turns=4, llm_adapter=adapter)
        env_unv.reset(q)
        _replay_action(
            env_unv,
            ForagingAction(kind=ACTION_SEARCH, content=q, tier="trace", top_k=2, query_mode=0),
        )
        _replay_action(env_unv, ForagingAction(kind=ACTION_MEMORY, content=unverified_note))
        _replay_action(env_unv, ForagingAction(kind=ACTION_ANSWER, content=draft_placeholder))
        unv_res = env_unv.build_result(ground_truth=None, reward_config=None)

        # Profile 5: Abstaining auditor (n_s == 0, skips retrieval entirely -> -lambda_1)
        env_abs = ForagingEnvironment(memory_store=store, max_turns=4, llm_adapter=adapter)
        env_abs.reset(q)
        _replay_action(env_abs, ForagingAction(kind=ACTION_ANSWER, content=abstain_placeholder))
        abs_res = env_abs.build_result(ground_truth=None, reward_config=None)

        executed.append(
            (
                audit_case,
                {
                    "efficient_forager": eff_res,
                    "redundant_loop_forager": red_res,
                    "consolidated_draft_forager": mem_res,
                    "unverified_memory_forager": unv_res,
                    "abstaining_auditor": abs_res,
                },
            )
        )

    return store, safe_cases, executed


def run_compliance_audit_reward_shaping(
    turns: Sequence[Utterance | tuple[str, str] | Mapping[str, Any]] | None = None,
    cases: Sequence[ComplianceAuditCase] | None = None,
    *,
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.28,
    redundant_repeats: int = 2,
    max_turns: int = 12,
    reward_config: RewardConfig | None = None,
    policy: ActionPolicy | None = None,
) -> dict[str, Any]:
    """Execute five compliance auditor trajectory profiles and score with shaped vs unshaped rewards."""
    cfg = validate_reward_config(reward_config)
    store, safe_cases, executed = execute_compliance_audit_trajectories(
        turns=turns,
        cases=cases,
        chunk_budget=chunk_budget,
        episode_similarity_threshold=episode_similarity_threshold,
        redundant_repeats=redundant_repeats,
        max_turns=max_turns,
        policy=policy,
    )

    profile_shaped_totals: dict[str, list[float]] = {name: [] for name in RUBRIC_ORDER}
    profile_f1_totals: dict[str, list[float]] = {name: [] for name in RUBRIC_ORDER}
    case_reports: list[dict[str, Any]] = []

    shaped_concordant_sum = 0
    shaped_ties_sum = 0
    shaped_inversions_sum = 0
    f1_concordant_sum = 0
    f1_ties_sum = 0
    f1_inversions_sum = 0
    total_pairs_sum = 0

    redundancy_margins: list[float] = []
    consolidation_margins: list[float] = []
    abstention_margins: list[float] = []

    for audit_case, profile_results in executed:
        gold = audit_case.expected_filing_code
        shaped_scores: dict[str, float] = {}
        terminal_f1_scores: dict[str, float] = {}
        serialized_profiles: dict[str, dict[str, Any]] = {}

        for name in RUBRIC_ORDER:
            traj = profile_results[name]
            rw = compute_trajectory_reward(
                predicted_answer=traj.predicted_answer,
                ground_truth_answer=gold,
                consolidated_memories=traj.consolidated_memories,
                search_deltas=traj.search_deltas,
                config=cfg,
            )
            f1_unshaped = clamp01(exact_token_f1(traj.predicted_answer, gold))
            shaped_scores[name] = rw.total_reward
            terminal_f1_scores[name] = f1_unshaped
            profile_shaped_totals[name].append(rw.total_reward)
            profile_f1_totals[name].append(f1_unshaped)
            serialized_profiles[name] = {
                "predicted_answer": traj.predicted_answer,
                "consolidated_memories": list(traj.consolidated_memories),
                "search_deltas": [sorted(delta) for delta in traj.search_deltas],
                "num_searches": traj.num_searches,
                "num_redundant_searches": rw.num_redundant_searches,
                "r_f1": round(rw.r_f1, 4),
                "r_mem": rw.r_mem,
                "consolidation_bonus": round(rw.consolidation_bonus, 4),
                "abstention_penalty": round(rw.abstention_penalty, 4),
                "redundancy_penalty": round(rw.redundancy_penalty, 4),
                "shaped_reward": round(rw.total_reward, 4),
                "terminal_f1_only": round(f1_unshaped, 4),
                "grounded_chunk_ids": list(traj.grounded_chunk_ids),
            }

        s_conc, s_ties, s_inv, n_pairs = _pairwise_rubric_concordance(shaped_scores)
        f_conc, f_ties, f_inv, _ = _pairwise_rubric_concordance(terminal_f1_scores)
        shaped_concordant_sum += s_conc
        shaped_ties_sum += s_ties
        shaped_inversions_sum += s_inv
        f1_concordant_sum += f_conc
        f1_ties_sum += f_ties
        f1_inversions_sum += f_inv
        total_pairs_sum += n_pairs

        redundancy_margins.append(
            shaped_scores["efficient_forager"] - shaped_scores["redundant_loop_forager"]
        )
        consolidation_margins.append(
            shaped_scores["consolidated_draft_forager"]
            - shaped_scores["unverified_memory_forager"]
        )
        abstention_margins.append(
            shaped_scores["unverified_memory_forager"] - shaped_scores["abstaining_auditor"]
        )

        case_reports.append(
            {
                "case_id": audit_case.case_id,
                "account_id": audit_case.account_id,
                "policy_id": audit_case.policy_id,
                "expected_filing_code": gold,
                "shaped_concordant_pairs": s_conc,
                "terminal_f1_concordant_pairs": f_conc,
                "total_pairs": n_pairs,
                "profiles": serialized_profiles,
            }
        )

    n_cases = len(safe_cases)
    shaped_concordance = clamp01(shaped_concordant_sum / total_pairs_sum)
    terminal_f1_concordance = clamp01(f1_concordant_sum / total_pairs_sum)

    mean_profile_shaped = {
        name: round(math.fsum(profile_shaped_totals[name]) / n_cases, 4)
        for name in RUBRIC_ORDER
    }
    mean_profile_f1 = {
        name: round(clamp01(math.fsum(profile_f1_totals[name]) / n_cases), 4)
        for name in RUBRIC_ORDER
    }

    metrics = {
        "shaped_rubric_concordance": round(shaped_concordance, 4),
        "terminal_f1_rubric_concordance": round(terminal_f1_concordance, 4),
        "concordance_gain_over_terminal_f1": round(
            shaped_concordance - terminal_f1_concordance, 4
        ),
        "shaped_ties": shaped_ties_sum,
        "terminal_f1_ties": f1_ties_sum,
        "shaped_inversions": shaped_inversions_sum,
        "terminal_f1_inversions": f1_inversions_sum,
        "mean_redundancy_separation": round(math.fsum(redundancy_margins) / n_cases, 4),
        "mean_consolidation_separation": round(math.fsum(consolidation_margins) / n_cases, 4),
        "mean_abstention_separation": round(math.fsum(abstention_margins) / n_cases, 4),
        "efficient_mean_reward": mean_profile_shaped["efficient_forager"],
        "redundant_mean_reward": mean_profile_shaped["redundant_loop_forager"],
        "consolidated_draft_mean_reward": mean_profile_shaped["consolidated_draft_forager"],
        "unverified_memory_mean_reward": mean_profile_shaped["unverified_memory_forager"],
        "abstaining_mean_reward": mean_profile_shaped["abstaining_auditor"],
        "num_cases": n_cases,
        "num_chunks": len(store.chunks),
        "num_traces": len(store.traces),
        "num_episodes": len(store.episodes),
    }

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "config": {
                "chunk_budget": chunk_budget,
                "episode_similarity_threshold": episode_similarity_threshold,
                "redundant_repeats": redundant_repeats,
                "max_turns": max_turns,
                "lambda_1": cfg.lambda_1,
                "lambda_2": cfg.lambda_2,
                "lambda_3": cfg.lambda_3,
            },
            "rubric_order": list(RUBRIC_ORDER),
            "mean_shaped_reward_by_profile": mean_profile_shaped,
            "mean_terminal_f1_by_profile": mean_profile_f1,
            "cases": case_reports,
        },
    }
