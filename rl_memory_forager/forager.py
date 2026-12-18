"""Multi-turn foraging environment and parameterized policy over {<search>, <memory>, <answer>}.

Tracks cumulative retrieved evidence E_t, marginal information gain
Delta_t = E_t \\ E_{t-1}, chain-verified <memory> consolidation, grounded source
chunks in M_chunk, and differentiable softmax action + query-reformulation heads.
"""

from __future__ import annotations

import dataclasses
import math
import random
import re
from typing import Sequence

from .llm_adapter import (
    LLMAdapter,
    STOPWORDS,
    extract_entities,
    extract_target_attribute_stems,
    stem_word,
)
from .memory import HierarchicalMemoryStore, SearchHit
from .rewards import RewardBreakdown, RewardConfig, compute_trajectory_reward

ACTION_SEARCH = "search"
ACTION_MEMORY = "memory"
ACTION_ANSWER = "answer"
ACTION_ORDER: tuple[str, str, str] = (ACTION_SEARCH, ACTION_MEMORY, ACTION_ANSWER)
VALID_SEARCH_TIERS: frozenset[str] = frozenset({"trace", "episode", "both"})

TAG_PATTERN = re.compile(
    r"<(?P<kind>search|memory|answer)(?P<attrs>[^>]*)>(?P<content>.*?)</(?P=kind)>",
    re.IGNORECASE | re.DOTALL,
)
TIER_ATTR_PATTERN = re.compile(r'tier\s*=\s*["\']?(trace|episode|both)["\']?', re.IGNORECASE)
TOPK_ATTR_PATTERN = re.compile(r'top_k\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)
_ANY_TIER_ATTR_KEY = re.compile(r"\btier\s*=", re.IGNORECASE)
_ANY_TOPK_ATTR_KEY = re.compile(r"\btop_k\s*=", re.IGNORECASE)
_RAW_TIER_ATTR_PATTERN = re.compile(
    r'\btier\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))',
    re.IGNORECASE,
)
_RAW_TOPK_ATTR_PATTERN = re.compile(
    r'\btop_k\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))',
    re.IGNORECASE,
)


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        raise ValueError("logits must not be empty")
    inv_t = 1.0 / max(1e-6, temperature)
    scaled: list[float] = []
    for z in logits:
        if math.isnan(z):
            raise ValueError("logits must not contain NaN")
        val = z * inv_t
        if math.isinf(val):
            val = 1e6 if val > 0.0 else -1e6
        scaled.append(val)
    m = max(scaled)
    exps = [math.exp(max(-700.0, min(0.0, z - m))) for z in scaled]
    total = math.fsum(exps)
    return [e / total for e in exps]


@dataclasses.dataclass(frozen=True)
class ForagingAction:
    """Structured foraging transition over {<search>, <memory>, <answer>}."""

    kind: str
    content: str = ""
    tier: str = "both"
    top_k: int = 3
    query_mode: int = 1

    def __post_init__(self) -> None:
        if self.kind not in ACTION_ORDER:
            raise ValueError(f"Unsupported action kind: {self.kind!r}")
        if not isinstance(self.content, str):
            raise TypeError(f"content must be a str, got {type(self.content).__name__}")
        if isinstance(self.query_mode, bool) or not isinstance(self.query_mode, int):
            raise TypeError(f"query_mode must be an int, got {type(self.query_mode).__name__}")
        if self.query_mode not in (0, 1, 2):
            raise ValueError(f"query_mode must be 0, 1, or 2, got {self.query_mode}")
        if not isinstance(self.tier, str) or self.tier not in VALID_SEARCH_TIERS:
            raise ValueError(
                f"Unsupported search tier: {self.tier!r}; "
                f"expected one of 'trace', 'episode', 'both'"
            )
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError(f"top_k must be an int, got {type(self.top_k).__name__}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

    def to_tag(self) -> str:
        if self.kind == ACTION_SEARCH:
            if self.top_k != 3:
                return f'<search tier="{self.tier}" top_k="{self.top_k}">{self.content}</search>'
            return f'<search tier="{self.tier}">{self.content}</search>'
        if self.kind == ACTION_MEMORY:
            return f"<memory>{self.content}</memory>"
        return f"<answer>{self.content}</answer>"

    @classmethod
    def from_tag(cls, raw_tag: str) -> "ForagingAction":
        if not isinstance(raw_tag, str):
            raise TypeError(f"raw_tag must be a str, got {type(raw_tag).__name__}")
        match = TAG_PATTERN.search(raw_tag.strip())
        if not match:
            raise ValueError(f"Could not parse structured foraging tag from: {raw_tag!r}")
        kind = match.group("kind").lower()
        attrs = match.group("attrs") or ""
        content = match.group("content").strip()

        tier = "both"
        top_k = 3
        if _ANY_TIER_ATTR_KEY.search(attrs):
            tier_match = _RAW_TIER_ATTR_PATTERN.search(attrs)
            if not tier_match:
                raise ValueError(f"Malformed tier attribute in foraging tag: {raw_tag!r}")
            raw_tier = next(g for g in tier_match.groups() if g is not None)
            tier = raw_tier.strip().lower()
        if _ANY_TOPK_ATTR_KEY.search(attrs):
            topk_match = _RAW_TOPK_ATTR_PATTERN.search(attrs)
            if not topk_match:
                raise ValueError(f"Malformed top_k attribute in foraging tag: {raw_tag!r}")
            raw_topk = next(g for g in topk_match.groups() if g is not None).strip()
            try:
                top_k = int(raw_topk)
            except ValueError as exc:
                raise ValueError(f"Invalid top_k attribute value: {raw_topk!r}") from exc

        return cls(kind=kind, content=content, tier=tier, top_k=top_k)


@dataclasses.dataclass
class TrajectoryStep:
    """Single executed transition inside a multi-turn foraging episode."""

    step_index: int
    action: ForagingAction
    action_tag: str
    observation: str
    new_evidence_ids: set[str]
    cumulative_evidence_count: int
    state_features: list[float]
    query_features: list[float] | None
    action_idx: int
    query_mode_idx: int | None
    log_prob: float


@dataclasses.dataclass
class TrajectoryResult:
    """Completed multi-turn foraging episode with evidence provenance and reward."""

    question: str
    steps: list[TrajectoryStep]
    predicted_answer: str
    consolidated_memories: list[str]
    search_deltas: list[set[str]]
    cumulative_evidence: set[str]
    grounded_chunk_ids: list[str]
    reward: RewardBreakdown | None = None

    @property
    def num_searches(self) -> int:
        return len(self.search_deltas)


class ForagingEnvironment:
    """Stateful multi-turn environment executing {<search>, <memory>, <answer>} over M."""

    STATE_DIM = 12
    QUERY_DIM = 6

    def __init__(
        self,
        memory_store: HierarchicalMemoryStore,
        max_turns: int = 9,
        llm_adapter: LLMAdapter | None = None,
    ) -> None:
        if max_turns < 2:
            raise ValueError("max_turns must be >= 2")
        self.memory_store = memory_store
        self.max_turns = max_turns
        self.llm_adapter = (
            llm_adapter if llm_adapter is not None else memory_store.llm_adapter
        )

        self.question: str = ""
        self.seed_entities: list[str] = []
        self.seed_entities_lower: set[str] = set()
        self.target_stems: set[str] = set()
        self.head_target_stem: str = ""
        self.question_relation_tokens: list[str] = []
        self.question_relation_stems: set[str] = set()

        self.turn_index: int = 0
        self.done: bool = False
        self.final_answer: str = ""

        self.cumulative_evidence: set[str] = set()
        self.search_deltas: list[set[str]] = []
        self.all_hits: list[SearchHit] = []
        self.unconsolidated_hits: list[SearchHit] = []
        self.consolidated_memories: list[str] = []
        self.grounded_chunk_ids: list[str] = []

        self.known_chain_entities_lower: set[str] = set()
        self.queried_entities_lower: set[str] = set()
        self.covered_relation_stems: set[str] = set()
        self.consolidated_bridges: list[str] = []
        self.raw_bridges: list[str] = []
        self.steps: list[TrajectoryStep] = []

    @property
    def search_count(self) -> int:
        return len(self.search_deltas)

    def reset(self, question: str) -> list[float]:
        """Reset episode state for a new user question and return phi(s_0)."""
        self.question = question.strip()
        self.seed_entities = extract_entities(self.question)
        self.seed_entities_lower = {e.lower() for e in self.seed_entities}

        self.target_stems = extract_target_attribute_stems(self.question)
        # Extract ordered target attribute tokens to identify the syntactic head noun
        ordered_target = self._ordered_target_stems(self.question)
        self.head_target_stem = ordered_target[-1] if ordered_target else ""

        raw_q_words = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", self.question)
        self.question_relation_tokens = [
            w
            for w in raw_q_words
            if w.lower() not in STOPWORDS and w.lower() not in self.seed_entities_lower
        ]
        self.question_relation_stems = {stem_word(w) for w in self.question_relation_tokens}

        self.turn_index = 0
        self.done = False
        self.final_answer = ""

        self.cumulative_evidence = set()
        self.search_deltas = []
        self.all_hits = []
        self.unconsolidated_hits = []
        self.consolidated_memories = []
        self.grounded_chunk_ids = []

        self.known_chain_entities_lower = set(self.seed_entities_lower)
        self.queried_entities_lower = set(self.seed_entities_lower)
        self.covered_relation_stems = set()
        self.consolidated_bridges = []
        self.raw_bridges = []
        self.steps = []
        return self.extract_state_features()

    @staticmethod
    def _ordered_target_stems(question: str) -> list[str]:
        target_set = extract_target_attribute_stems(question)
        if not target_set:
            return []
        ordered: list[str] = []
        for tok in re.findall(r"[A-Za-z0-9#-]+", question):
            st = stem_word(tok)
            if st in target_set and st not in ordered:
                ordered.append(st)
        return ordered

    def _clauses_satisfy_target(self, texts: Sequence[str], require_chain_anchor: bool = True) -> bool:
        """Check whether candidate texts satisfy the question's target attribute along the entity chain."""
        if not texts:
            return False
        for entry in texts:
            cleaned = re.sub(r"^Episode\s*\[[^\]]*\]\s*:\s*", "", entry.strip())
            for clause in re.split(r"\s*\|\s*|\n+|;\s+", cleaned):
                c_str = clause.strip()
                if not c_str:
                    continue
                if require_chain_anchor and self.known_chain_entities_lower:
                    low_c = c_str.lower()
                    if not any(ent in low_c for ent in self.known_chain_entities_lower):
                        continue
                tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", c_str)
                stems = {stem_word(t) for t in tokens if t.lower() not in STOPWORDS}
                if self.head_target_stem:
                    if self.head_target_stem not in stems:
                        continue
                elif self.target_stems and not (self.target_stems & stems):
                    continue

                # Verify presence of at least one non-target, non-seed value token
                has_value = any(
                    t.lower() not in STOPWORDS
                    and stem_word(t) not in self.target_stems
                    and t.lower() not in self.seed_entities_lower
                    for t in tokens
                )
                if has_value:
                    return True
        return False

    def is_target_satisfied_in_memory(self) -> bool:
        return self._clauses_satisfy_target(self.consolidated_memories, require_chain_anchor=True)

    def is_target_satisfied_in_raw_evidence(self) -> bool:
        return self._clauses_satisfy_target([h.text for h in self.all_hits], require_chain_anchor=True)

    def extract_state_features(self) -> list[float]:
        """Compute 12-dimensional normalized foraging state representation phi(s_t)."""
        n_s = self.search_count
        has_unconsolidated = len(self.unconsolidated_hits) > 0
        target_in_mem = self.is_target_satisfied_in_memory()
        target_in_raw = self.is_target_satisfied_in_raw_evidence()
        has_bridge = bool(self.consolidated_bridges or self.raw_bridges)
        last_delta_empty = (n_s > 0 and len(self.search_deltas[-1]) == 0)
        remaining = max(0, self.max_turns - self.turn_index)

        ready_to_answer = (not has_unconsolidated) and target_in_mem
        needs_next_hop = (
            n_s > 0
            and (not has_unconsolidated)
            and (not target_in_mem)
            and has_bridge
        )

        return [
            1.0,                                                      # f0: bias
            1.0 if n_s == 0 else 0.0,                                 # f1: no_searches_yet
            1.0 if has_unconsolidated else 0.0,                       # f2: has_unconsolidated_evidence
            1.0 if ready_to_answer else 0.0,                          # f3: ready_to_answer
            1.0 if needs_next_hop else 0.0,                           # f4: needs_next_hop_search
            1.0 if last_delta_empty else 0.0,                         # f5: last_search_redundant
            min(1.0, n_s / 4.0),                                      # f6: normalized_search_depth
            1.0 if self.consolidated_memories else 0.0,               # f7: has_consolidated_memory
            1.0 if target_in_raw else 0.0,                            # f8: target_in_raw_evidence
            1.0 if remaining <= 1 else 0.0,                           # f9: final_turn_urgency
            1.0 if (remaining == 2 and has_unconsolidated) else 0.0,  # f10: penultimate_consolidate
            min(1.0, len(self.consolidated_bridges) / 2.0),           # f11: consolidated_bridge_density
        ]

    def extract_query_features(self) -> list[float]:
        """Compute 6-dimensional query-reformulation context features xi(s_t)."""
        n_s = self.search_count
        last_delta_empty = (n_s > 0 and len(self.search_deltas[-1]) == 0)
        return [
            1.0,                                           # q0: bias
            1.0 if n_s == 0 else 0.0,                      # q1: initial_search
            1.0 if n_s >= 1 else 0.0,                      # q2: subsequent_search
            1.0 if self.consolidated_bridges else 0.0,     # q3: has_consolidated_bridge
            1.0 if self.raw_bridges else 0.0,              # q4: has_raw_bridge
            1.0 if last_delta_empty else 0.0,              # q5: last_delta_empty
        ]

    def formulate_query(self, query_mode: int) -> tuple[str, str, int]:
        """Construct (query_text, tier, top_k) for the chosen query reformulation mode.

        Modes:
            0 ('repeat_raw'): Verbatim original question over trace tier (redundant on n_s >= 1).
            1 ('bridge_forage'): Seed-focused trace query on hop 1; bridge-entity + uncovered
               relation reformulation across both trace & episode tiers on hops >= 2.
            2 ('episode_forage'): Cross-chunk episode summary expansion query.
        """
        if query_mode == 0:
            return (self.question, "trace", 2)

        uncovered_words = [
            w
            for w in self.question_relation_tokens
            if stem_word(w) not in self.covered_relation_stems
        ]
        if not uncovered_words:
            uncovered_words = list(self.question_relation_tokens)

        if query_mode == 1:
            if self.search_count == 0:
                anchor = " ".join(self.seed_entities) if self.seed_entities else ""
                rel_tail = " ".join(uncovered_words[-4:])
                q = f"{anchor} {rel_tail}".strip() or self.question
                return (q, "trace", 3)

            bridge = ""
            if self.consolidated_bridges:
                bridge = self.consolidated_bridges[0]
            elif self.raw_bridges:
                bridge = self.raw_bridges[0]

            if bridge:
                q = f"{bridge} {' '.join(uncovered_words)}".strip()
                return (q, "both", 3)

            return (f"{' '.join(uncovered_words)} {self.question}".strip(), "episode", 2)

        # query_mode == 2: episode-tier expansion
        bridge_or_seed = (
            self.consolidated_bridges[0]
            if self.consolidated_bridges
            else (" ".join(self.seed_entities) if self.seed_entities else "")
        )
        q = f"{bridge_or_seed} {' '.join(uncovered_words)}".strip() or self.question
        tier = "episode" if self.memory_store.episodes else "both"
        return (q, tier, 2)

    def build_consolidation_note(self) -> str:
        """Filter unconsolidated search hits along the verified entity chain and rank by uncovered relations."""
        source_hits = self.unconsolidated_hits if self.unconsolidated_hits else self.all_hits[-2:]
        if not source_hits:
            return ""

        uncovered_stems = self.question_relation_stems - self.covered_relation_stems
        if not uncovered_stems:
            uncovered_stems = set(self.question_relation_stems)

        scored_clauses: list[tuple[float, str]] = []
        seen_clauses: set[str] = {m.lower() for m in self.consolidated_memories}

        # Iteratively allow clauses anchored to known_chain_entities
        working_entities = set(self.known_chain_entities_lower)
        raw_clauses: list[str] = []
        for hit in source_hits:
            cleaned = re.sub(r"^Episode\s*\[[^\]]*\]\s*:\s*", "", hit.text.strip())
            for part in re.split(r"\s*\|\s*|\n+", cleaned):
                p_str = part.strip()
                if p_str and p_str.lower() not in seen_clauses:
                    raw_clauses.append(p_str)

        for clause in raw_clauses:
            low_c = clause.lower()
            if working_entities and not any(ent in low_c for ent in working_entities):
                continue
            c_tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", clause)
            c_stems = {stem_word(t) for t in c_tokens if t.lower() not in STOPWORDS}
            uncovered_matches = len(c_stems & uncovered_stems)
            total_matches = len(c_stems & self.question_relation_stems)
            target_bonus = 2.0 if (self.head_target_stem and self.head_target_stem in c_stems) else 0.0
            score = 3.0 * uncovered_matches + 0.5 * total_matches + target_bonus
            scored_clauses.append((score, clause))

        if not scored_clauses and raw_clauses:
            scored_clauses.append((0.1, raw_clauses[0]))

        scored_clauses.sort(key=lambda pair: -pair[0])
        selected: list[str] = []
        used_lower: set[str] = set()
        for sc, cl in scored_clauses:
            if cl.lower() in used_lower:
                continue
            if selected and sc <= 0.0:
                break
            selected.append(cl)
            used_lower.add(cl.lower())
            if len(selected) >= 2:
                break

        return " | ".join(selected)

    def synthesize_current_answer(self) -> str:
        """Synthesize concise terminal answer primarily from consolidated <memory> notes."""
        if self.consolidated_memories:
            return self.llm_adapter.synthesize_answer(
                self.question,
                consolidated_memories=self.consolidated_memories,
                grounded_evidence=(),
            )
        # Without <memory> consolidation, raw multi-turn chunk context is unpruned and noisy
        if self.all_hits:
            noisy_chunks = [
                ch.text
                for h in self.all_hits[:2]
                for ch in h.grounded_chunks[:1]
            ]
            if noisy_chunks:
                return noisy_chunks[0].splitlines()[-1]
        return "unknown"

    def step(
        self,
        action_or_tag: ForagingAction | str,
        state_features: list[float] | None = None,
        query_features: list[float] | None = None,
        action_idx: int | None = None,
        query_mode_idx: int | None = None,
        log_prob: float = 0.0,
    ) -> TrajectoryStep:
        """Execute one structured foraging action (<search>, <memory>, or <answer>)."""
        if self.done:
            raise RuntimeError("Episode has already terminated; call reset() first.")

        action = (
            ForagingAction.from_tag(action_or_tag)
            if isinstance(action_or_tag, str)
            else action_or_tag
        )
        phi = state_features if state_features is not None else self.extract_state_features()
        a_idx = action_idx if action_idx is not None else ACTION_ORDER.index(action.kind)
        new_ids: set[str] = set()
        observation = ""

        if action.kind == ACTION_SEARCH:
            q_feats = query_features if query_features is not None else self.extract_query_features()
            q_mode = query_mode_idx if query_mode_idx is not None else action.query_mode

            # Mark any entities present in the executed query as queried
            for q_ent in extract_entities(action.content):
                q_low = q_ent.lower()
                self.queried_entities_lower.add(q_low)
                self.known_chain_entities_lower.add(q_low)
            self.consolidated_bridges = [
                b for b in self.consolidated_bridges if b.lower() not in self.queried_entities_lower
            ]
            self.raw_bridges = [
                b for b in self.raw_bridges if b.lower() not in self.queried_entities_lower
            ]

            hits = self.memory_store.search(
                action.content,
                tier=action.tier,
                top_k=action.top_k,
            )
            hit_ids = {h.evidence_id for h in hits}
            new_ids = hit_ids - self.cumulative_evidence
            self.cumulative_evidence |= hit_ids
            self.search_deltas.append(set(new_ids))

            for h in hits:
                for cid in h.chunk_ids:
                    if cid not in self.grounded_chunk_ids:
                        self.grounded_chunk_ids.append(cid)
                if h.evidence_id in new_ids:
                    self.all_hits.append(h)
                    self.unconsolidated_hits.append(h)
                    for ent in h.entities:
                        e_low = ent.lower()
                        if (
                            e_low not in self.queried_entities_lower
                            and all(e_low != rb.lower() for rb in self.raw_bridges)
                        ):
                            self.raw_bridges.append(ent)

            if hits:
                observation = "\n".join(
                    f"[{h.evidence_id} -> {','.join(h.chunk_ids)}] {h.text}" for h in hits
                )
            else:
                observation = "[no matching traces or episodes]"

        elif action.kind == ACTION_MEMORY:
            q_feats = None
            q_mode = None
            note = action.content.strip() if action.content.strip() else self.build_consolidation_note()
            if note:
                self.consolidated_memories.append(note)
                # Promote entities from the highest-priority consolidated clause first
                clauses = [c.strip() for c in note.split("|") if c.strip()]
                for cl in clauses:
                    c_tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", cl)
                    for tok in c_tokens:
                        st = stem_word(tok)
                        if st in self.question_relation_stems:
                            self.covered_relation_stems.add(st)
                    for ent in extract_entities(cl):
                        e_low = ent.lower()
                        self.known_chain_entities_lower.add(e_low)
                        if (
                            e_low not in self.queried_entities_lower
                            and all(e_low != cb.lower() for cb in self.consolidated_bridges)
                        ):
                            self.consolidated_bridges.append(ent)
            self.unconsolidated_hits.clear()
            self.raw_bridges.clear()
            observation = f"Consolidated memory count: {len(self.consolidated_memories)}"

        else:  # ACTION_ANSWER
            q_feats = None
            q_mode = None
            self.final_answer = (
                action.content.strip()
                if action.content.strip()
                else self.synthesize_current_answer()
            )
            self.done = True
            observation = f"Terminal answer emitted: {self.final_answer}"

        step_record = TrajectoryStep(
            step_index=self.turn_index,
            action=action,
            action_tag=action.to_tag(),
            observation=observation,
            new_evidence_ids=new_ids,
            cumulative_evidence_count=len(self.cumulative_evidence),
            state_features=list(phi),
            query_features=list(q_feats) if q_feats is not None else None,
            action_idx=a_idx,
            query_mode_idx=q_mode,
            log_prob=log_prob,
        )
        self.steps.append(step_record)
        self.turn_index += 1

        if self.turn_index >= self.max_turns and not self.done:
            self.done = True

        return step_record

    def build_result(
        self,
        ground_truth: str | None = None,
        reward_config: RewardConfig | None = None,
    ) -> TrajectoryResult:
        """Package the completed or truncated episode into a TrajectoryResult."""
        reward_breakdown = None
        if ground_truth is not None:
            reward_breakdown = compute_trajectory_reward(
                predicted_answer=self.final_answer,
                ground_truth_answer=ground_truth,
                consolidated_memories=self.consolidated_memories,
                search_deltas=self.search_deltas,
                config=reward_config,
            )
        return TrajectoryResult(
            question=self.question,
            steps=list(self.steps),
            predicted_answer=self.final_answer,
            consolidated_memories=list(self.consolidated_memories),
            search_deltas=[set(d) for d in self.search_deltas],
            cumulative_evidence=set(self.cumulative_evidence),
            grounded_chunk_ids=list(self.grounded_chunk_ids),
            reward=reward_breakdown,
        )


class ActionPolicy:
    """Parameterized two-head softmax foraging policy pi_theta(a_t, q_t | s_t)."""

    NUM_ACTIONS = 3
    NUM_QUERY_MODES = 3

    def __init__(
        self,
        action_weights: list[list[float]] | None = None,
        query_weights: list[list[float]] | None = None,
    ) -> None:
        s_dim = ForagingEnvironment.STATE_DIM
        q_dim = ForagingEnvironment.QUERY_DIM

        if action_weights is None:
            self.action_weights = [[0.0] * s_dim for _ in range(self.NUM_ACTIONS)]
        else:
            self.action_weights = [list(row) for row in action_weights]

        if query_weights is None:
            self.query_weights = [[0.0] * q_dim for _ in range(self.NUM_QUERY_MODES)]
        else:
            self.query_weights = [list(row) for row in query_weights]

    def clone(self) -> "ActionPolicy":
        return ActionPolicy(
            action_weights=[list(r) for r in self.action_weights],
            query_weights=[list(r) for r in self.query_weights],
        )

    def action_probs(
        self,
        state_features: Sequence[float],
        temperature: float = 1.0,
    ) -> list[float]:
        logits = [
            sum(w * x for w, x in zip(row, state_features))
            for row in self.action_weights
        ]
        return _softmax(logits, temperature=temperature)

    def query_probs(
        self,
        query_features: Sequence[float],
        temperature: float = 1.0,
    ) -> list[float]:
        logits = [
            sum(w * x for w, x in zip(row, query_features))
            for row in self.query_weights
        ]
        return _softmax(logits, temperature=temperature)

    @staticmethod
    def _sample_categorical(probs: Sequence[float], rng: random.Random, greedy: bool) -> int:
        if greedy:
            best_idx = 0
            best_val = probs[0]
            for i in range(1, len(probs)):
                if probs[i] > best_val:
                    best_val = probs[i]
                    best_idx = i
            return best_idx

        u = rng.random()
        cdf = 0.0
        for idx, p in enumerate(probs):
            cdf += p
            if u <= cdf:
                return idx
        return len(probs) - 1

    def select_action(
        self,
        env: ForagingEnvironment,
        rng: random.Random,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> tuple[ForagingAction, list[float], list[float] | None, int, int | None, float]:
        """Sample or greedily select a structured ForagingAction at the current env state."""
        phi = env.extract_state_features()
        a_probs = self.action_probs(phi, temperature=temperature)
        a_idx = self._sample_categorical(a_probs, rng=rng, greedy=greedy)
        log_p = math.log(max(1e-12, a_probs[a_idx]))

        kind = ACTION_ORDER[a_idx]
        if kind == ACTION_SEARCH:
            xi = env.extract_query_features()
            q_probs = self.query_probs(xi, temperature=temperature)
            q_idx = self._sample_categorical(q_probs, rng=rng, greedy=greedy)
            log_p += math.log(max(1e-12, q_probs[q_idx]))
            query_text, tier, top_k = env.formulate_query(q_idx)
            action = ForagingAction(
                kind=ACTION_SEARCH,
                content=query_text,
                tier=tier,
                top_k=top_k,
                query_mode=q_idx,
            )
            return action, phi, xi, a_idx, q_idx, log_p

        if kind == ACTION_MEMORY:
            note = env.build_consolidation_note()
            action = ForagingAction(kind=ACTION_MEMORY, content=note)
            return action, phi, None, a_idx, None, log_p

        ans = env.synthesize_current_answer()
        action = ForagingAction(kind=ACTION_ANSWER, content=ans)
        return action, phi, None, a_idx, None, log_p

    def step_gradients(
        self,
        step: TrajectoryStep,
        ref_policy: "ActionPolicy",
    ) -> tuple[float, float, list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
        """Compute exact log pi_theta(a_t|s_t), KL(pi_theta || pi_ref), and analytical parameter gradients."""
        phi = step.state_features
        probs = self.action_probs(phi)
        ref_probs = ref_policy.action_probs(phi)

        log_p = math.log(max(1e-12, probs[step.action_idx]))
        kl_action = sum(
            p * (math.log(max(1e-12, p)) - math.log(max(1e-12, q)))
            for p, q in zip(probs, ref_probs)
        )

        grad_logp_a = [
            [((1.0 if k == step.action_idx else 0.0) - probs[k]) * x for x in phi]
            for k in range(self.NUM_ACTIONS)
        ]
        grad_kl_a = [
            [
                probs[k]
                * ((math.log(max(1e-12, probs[k])) - math.log(max(1e-12, ref_probs[k]))) - kl_action)
                * x
                for x in phi
            ]
            for k in range(self.NUM_ACTIONS)
        ]

        q_dim = ForagingEnvironment.QUERY_DIM
        grad_logp_q = [[0.0] * q_dim for _ in range(self.NUM_QUERY_MODES)]
        grad_kl_q = [[0.0] * q_dim for _ in range(self.NUM_QUERY_MODES)]
        kl_total = kl_action

        if step.query_features is not None and step.query_mode_idx is not None:
            xi = step.query_features
            q_probs = self.query_probs(xi)
            ref_q_probs = ref_policy.query_probs(xi)

            log_p += math.log(max(1e-12, q_probs[step.query_mode_idx]))
            kl_query = sum(
                p * (math.log(max(1e-12, p)) - math.log(max(1e-12, q)))
                for p, q in zip(q_probs, ref_q_probs)
            )
            kl_total += kl_query

            for m in range(self.NUM_QUERY_MODES):
                ind = 1.0 if m == step.query_mode_idx else 0.0
                kl_coeff = q_probs[m] * (
                    (math.log(max(1e-12, q_probs[m])) - math.log(max(1e-12, ref_q_probs[m]))) - kl_query
                )
                grad_logp_q[m] = [(ind - q_probs[m]) * x for x in xi]
                grad_kl_q[m] = [kl_coeff * x for x in xi]

        return log_p, kl_total, grad_logp_a, grad_kl_a, grad_logp_q, grad_kl_q

    def rollout(
        self,
        env: ForagingEnvironment,
        question: str,
        ground_truth: str | None = None,
        reward_config: RewardConfig | None = None,
        rng: random.Random | None = None,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> TrajectoryResult:
        """Execute a complete multi-turn foraging episode until <answer> or max_turns."""
        local_rng = rng if rng is not None else random.Random(0)
        env.reset(question)
        while not env.done:
            action, phi, xi, a_idx, q_idx, log_p = self.select_action(
                env,
                rng=local_rng,
                greedy=greedy,
                temperature=temperature,
            )
            env.step(
                action,
                state_features=phi,
                query_features=xi,
                action_idx=a_idx,
                query_mode_idx=q_idx,
                log_prob=log_p,
            )
        return env.build_result(ground_truth=ground_truth, reward_config=reward_config)


def run_single_turn_baseline(
    memory_store: HierarchicalMemoryStore,
    question: str,
    ground_truth: str | None = None,
    reward_config: RewardConfig | None = None,
    top_k: int = 2,
) -> TrajectoryResult:
    """Execute a fixed-depth single-turn retrieval baseline (1 <search>, 0 multi-hop reformulations)."""
    env = ForagingEnvironment(memory_store=memory_store, max_turns=3)
    env.reset(question)

    search_action = ForagingAction(
        kind=ACTION_SEARCH,
        content=question,
        tier="trace",
        top_k=top_k,
        query_mode=0,
    )
    env.step(search_action)

    # Synthesize directly from the single-turn trace hits
    hit_texts = [h.text for h in env.all_hits]
    answer_text = env.llm_adapter.synthesize_answer(
        question,
        consolidated_memories=hit_texts,
        grounded_evidence=hit_texts,
    )
    env.step(ForagingAction(kind=ACTION_ANSWER, content=answer_text))
    return env.build_result(ground_truth=ground_truth, reward_config=reward_config)
