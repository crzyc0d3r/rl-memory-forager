"""Use Case 1: Multi-Shift Incident Postmortem & Runbook Investigation.

Demonstrates how ``rl_memory_forager`` reconstructs cross-shift production
incident root-cause chains (Incident -> Affected Microservice -> Mitigation
Playbook -> Remediation Commit) from multi-handoff on-call dialogue logs:

1. Three-tier hierarchical memory construction (``M_chunk`` with boundary
   utterance duplication, provenance-linked ``M_trace`` where
   ``link(d_{i,j}) = c_i``, and cross-chunk similarity-clustered ``M_episode``).
2. Apples-to-apples boundary-duplication ablation comparing
   ``duplicate_boundary=True`` against naive non-overlapping chunking
   (``duplicate_boundary=False``) while holding the retrieval policy fixed
   (evaluated under both fixed single-turn RAG and multi-turn foraging).
3. Multi-turn structured foraging (``<search>``, ``<memory>``, ``<answer>``)
   using a hand-configured deterministic ``ActionPolicy`` (isolating memory and
   foraging mechanics) tracking cumulative evidence ``E_t``, marginal
   information gain ``Delta_t``, and grounded chunk provenance.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_memory_forager import (
    ActionPolicy,
    ForagingEnvironment,
    HierarchicalMemoryStore,
    LLMAdapter,
    RewardConfig,
    Utterance,
    run_single_turn_baseline,
)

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

USE_CASE_SLUG = "incident_postmortem_foraging"
USE_CASE_TITLE = "Multi-Shift Incident Postmortem & Runbook Investigation"
USE_CASE_SUMMARY = (
    "Reconstructs 1/2/3-hop cross-shift incident root-cause chains using "
    "boundary-preserving hierarchical memory, provenance-linked chunks, and "
    "a hand-configured deterministic multi-turn foraging policy."
)


@dataclasses.dataclass(frozen=True)
class IncidentPostmortemQuery:
    """Ground-truth postmortem investigation query across on-call shift logs."""

    query_id: str
    incident_id: str
    hops: int
    question: str
    expected_answer: str
    expected_chain: tuple[str, ...]
    crosses_boundary: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_id", require_nonempty_str(self.query_id, "query_id"))
        object.__setattr__(
            self, "incident_id", require_nonempty_str(self.incident_id, "incident_id")
        )
        require_int(self.hops, "hops", min_value=1, max_value=5)
        object.__setattr__(self, "question", require_nonempty_str(self.question, "question"))
        object.__setattr__(
            self,
            "expected_answer",
            require_nonempty_str(self.expected_answer, "expected_answer"),
        )
        chain_seq = require_sequence_not_str_mapping(self.expected_chain, "expected_chain")
        normalized_chain = tuple(
            require_nonempty_str(item, f"expected_chain[{idx}]")
            for idx, item in enumerate(chain_seq)
        )
        object.__setattr__(self, "expected_chain", normalized_chain)
        if not isinstance(self.crosses_boundary, bool):
            raise TypeError("crosses_boundary must be a bool")


_INCIDENT_RECORDS: tuple[tuple[str, str, str, str, str], ...] = (
    # (incident_id, alert_id, component, playbook, commit_hash)
    ("Incident-402", "Alert-7712", "Checkout-API", "Runbook-Ledger", "c9a4f2c"),
    ("Incident-518", "Alert-8824", "Billing-Worker", "Runbook-Invoice", "c3d7e1b"),
    ("Incident-634", "Alert-9931", "Auth-Gateway", "Runbook-Token", "c6c2b8f"),
    ("Incident-749", "Alert-6645", "Search-Indexer", "Runbook-Shard", "c1f8a5d"),
)


def build_incident_postmortem_log() -> tuple[list[tuple[str, str]], list[IncidentPostmortemQuery]]:
    """Build a deterministic 29-turn multi-shift incident dialogue and 12 investigation queries.

    Each incident declaration sits immediately before a 4-turn flat chunk boundary
    while its anaphoric component binding (``Its primary affected component is ...``)
    opens the next chunk, isolating the impact of boundary utterance duplication at
    ``chunk_budget=4``. Operational filler lines use distinct vocabulary so only real
    cross-shift incident chains cluster into ``M_episode`` episodes.
    """
    turns: list[tuple[str, str]] = [
        ("Alice", "Good morning, starting the production incident postmortem log."),
        ("Bob", "Note that paging alerts are archived across all shifts."),
        ("Alice", "Production status page opened for overnight triage."),
        # Turn 3 -> Turn 4 boundary handoff (Incident-402)
        ("Bob", "We opened Incident-402 from paging alert Alert-7712."),
        ("Alice", "Its primary affected component is Checkout-API."),
        ("Bob", "Team verified Checkout-API saw elevated tail latency."),
        ("Alice", "East cluster dashboard showed backlog climbing during checkout traffic."),
        # Turn 7 -> Turn 8 boundary handoff (Incident-518)
        ("Bob", "We opened Incident-518 from paging alert Alert-8824."),
        ("Alice", "Its primary affected component is Billing-Worker."),
        ("Bob", "Team verified Billing-Worker stalled on invoice retries."),
        ("Alice", "Midnight shift handoff confirmed memory headroom remained nominal."),
        # Turn 11 -> Turn 12 boundary handoff (Incident-634)
        ("Bob", "We opened Incident-634 from paging alert Alert-9931."),
        ("Alice", "Its primary affected component is Auth-Gateway."),
        ("Bob", "Team verified Auth-Gateway dropped expired session tokens."),
        ("Alice", "Observability console flagged elevated replica drift before dawn."),
        # Turn 15 -> Turn 16 boundary handoff (Incident-749)
        ("Bob", "We opened Incident-749 from paging alert Alert-6645."),
        ("Alice", "Its primary affected component is Search-Indexer."),
        ("Bob", "Team verified Search-Indexer paused replica indexing."),
        # Shift B: Affected microservice -> Mitigation playbook
        ("Carol", "Next, let us map affected components to mitigation playbooks for handoff."),
        ("Carol", "The microservice Auth-Gateway follows mitigation playbook Runbook-Token."),
        ("Dan", "The microservice Search-Indexer follows mitigation playbook Runbook-Shard."),
        ("Carol", "The microservice Checkout-API follows mitigation playbook Runbook-Ledger."),
        ("Dan", "The microservice Billing-Worker follows mitigation playbook Runbook-Invoice."),
        # Shift C: Mitigation playbook -> Remediation commit (offset so all 4 span >= 2 chunks)
        ("Carol", "Finally, let us log the verified rollback patch for each playbook."),
        ("Alice", "The playbook Runbook-Ledger deployed remediation commit c9a4f2c."),
        ("Dan", "The playbook Runbook-Shard deployed remediation commit c1f8a5d."),
        ("Alice", "The playbook Runbook-Token deployed remediation commit c6c2b8f."),
        ("Dan", "The playbook Runbook-Invoice deployed remediation commit c3d7e1b."),
        ("Bob", "Thanks, all postmortem actions are verified."),
    ]

    queries: list[IncidentPostmortemQuery] = []
    for inc_id, _alert_id, component, playbook, commit_hash in _INCIDENT_RECORDS:
        slug_num = inc_id.split("-")[1]
        queries.append(
            IncidentPostmortemQuery(
                query_id=f"postmortem_{slug_num}_1hop",
                incident_id=inc_id,
                hops=1,
                question=f"What affected component is linked to {inc_id}?",
                expected_answer=component,
                expected_chain=(inc_id, component),
                crosses_boundary=True,
            )
        )
        queries.append(
            IncidentPostmortemQuery(
                query_id=f"postmortem_{slug_num}_2hop",
                incident_id=inc_id,
                hops=2,
                question=f"What mitigation playbook is followed by the affected component of {inc_id}?",
                expected_answer=playbook,
                expected_chain=(inc_id, component, playbook),
                crosses_boundary=True,
            )
        )
        queries.append(
            IncidentPostmortemQuery(
                query_id=f"postmortem_{slug_num}_3hop",
                incident_id=inc_id,
                hops=3,
                question=(
                    "What remediation commit was deployed by the mitigation playbook "
                    f"of the affected component of {inc_id}?"
                ),
                expected_answer=commit_hash,
                expected_chain=(inc_id, component, playbook, commit_hash),
                crosses_boundary=True,
            )
        )

    return turns, queries


def build_postmortem_foraging_policy() -> ActionPolicy:
    """Return the hand-configured deterministic two-head ``ActionPolicy`` for postmortem foraging."""
    return build_deterministic_foraging_policy()


def _validate_queries(queries: Sequence[IncidentPostmortemQuery]) -> list[IncidentPostmortemQuery]:
    seq = require_sequence_not_str_mapping(queries, "queries")
    seen_ids: set[str] = set()
    copied: list[IncidentPostmortemQuery] = []
    for idx, q in enumerate(seq):
        if not isinstance(q, IncidentPostmortemQuery):
            raise TypeError(
                f"queries[{idx}] must be IncidentPostmortemQuery, got {type(q).__name__}"
            )
        norm_id = q.query_id.strip().lower()
        if norm_id in seen_ids:
            raise ValueError(f"Duplicate query_id detected: {q.query_id.strip()!r}")
        seen_ids.add(norm_id)
        copied.append(
            IncidentPostmortemQuery(
                query_id=q.query_id,
                incident_id=q.incident_id,
                hops=q.hops,
                question=q.question,
                expected_answer=q.expected_answer,
                expected_chain=tuple(q.expected_chain),
                crosses_boundary=q.crosses_boundary,
            )
        )
    return copied


def run_incident_postmortem_foraging(
    turns: Sequence[Utterance | tuple[str, str] | Mapping[str, Any]] | None = None,
    queries: Sequence[IncidentPostmortemQuery] | None = None,
    *,
    chunk_budget: int = 4,
    budget_mode: str = "utterances",
    episode_similarity_threshold: float = 0.35,
    max_turns: int = 9,
    baseline_top_k: int = 2,
    reward_config: RewardConfig | None = None,
    policy: ActionPolicy | None = None,
) -> dict[str, Any]:
    """Run multi-shift incident postmortem investigation with apples-to-apples boundary ablation.

    Evaluates a 2x2 ablation matrix over the same incident channel log:
    1. ``hierarchical_multiturn``: ``duplicate_boundary=True`` + multi-turn foraging policy.
    2. ``flat_multiturn``: ``duplicate_boundary=False`` + same multi-turn foraging policy.
    3. ``single_turn_boundary_rag``: ``duplicate_boundary=True`` + ``run_single_turn_baseline``.
    4. ``single_turn_flat_rag``: ``duplicate_boundary=False`` + ``run_single_turn_baseline``.
    """
    require_int(chunk_budget, "chunk_budget", min_value=1)
    if not isinstance(budget_mode, str) or budget_mode not in {"utterances", "tokens"}:
        raise ValueError("budget_mode must be 'utterances' or 'tokens'")
    require_finite_float(
        episode_similarity_threshold,
        "episode_similarity_threshold",
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    require_int(max_turns, "max_turns", min_value=2)
    require_int(baseline_top_k, "baseline_top_k", min_value=1)
    cfg = validate_reward_config(reward_config)

    active_policy = (
        validate_action_policy(policy, "policy")
        if policy is not None
        else build_postmortem_foraging_policy()
    )

    default_turns, default_queries = build_incident_postmortem_log()
    safe_turns = normalize_and_copy_turns(default_turns if turns is None else turns)
    safe_queries = _validate_queries(default_queries if queries is None else queries)

    adapter = LLMAdapter(use_live=False)
    store_boundary = HierarchicalMemoryStore.from_dialogue(
        turns=safe_turns,
        chunk_budget=chunk_budget,
        budget_mode=budget_mode,
        duplicate_boundary=True,
        episode_similarity_threshold=episode_similarity_threshold,
        llm_adapter=adapter,
    )
    store_flat = HierarchicalMemoryStore.from_dialogue(
        turns=safe_turns,
        chunk_budget=chunk_budget,
        budget_mode=budget_mode,
        duplicate_boundary=False,
        episode_similarity_threshold=episode_similarity_threshold,
        llm_adapter=adapter,
    )

    # Verify provenance link integrity link(d_{i,j}) = c_i across every atomic trace
    provenance_verified = 0
    for trace in store_boundary.traces:
        if store_boundary.link(trace).chunk_id == trace.chunk_id:
            provenance_verified += 1
    provenance_integrity_rate = clamp01(
        provenance_verified / len(store_boundary.traces) if store_boundary.traces else 1.0
    )

    # Verify cross-chunk episode clustering integrity
    cross_chunk_episodes = sum(1 for ep in store_boundary.episodes if len(ep.chunk_ids) >= 2)
    boundary_duplicates = sum(1 for ch in store_boundary.chunks if ch.boundary_turn_id is not None)

    env_boundary = ForagingEnvironment(
        memory_store=store_boundary,
        max_turns=max_turns,
        llm_adapter=adapter,
    )
    env_flat = ForagingEnvironment(
        memory_store=store_flat,
        max_turns=max_turns,
        llm_adapter=adapter,
    )

    investigations: list[dict[str, Any]] = []
    mt_f1s: list[float] = []
    mt_flat_f1s: list[float] = []
    mt_rewards: list[float] = []
    mt_searches: list[int] = []
    mt_redundant: list[int] = []
    mt_chain_recalls: list[float] = []
    rag_boundary_f1s: list[float] = []
    rag_flat_f1s: list[float] = []
    boundary_1hop_rb_f1s: list[float] = []
    boundary_1hop_rf_f1s: list[float] = []
    boundary_1hop_mt_f1s: list[float] = []
    boundary_1hop_mt_flat_f1s: list[float] = []
    multihop_mt_f1s: list[float] = []
    multihop_rag_f1s: list[float] = []
    hop_buckets: dict[int, list[tuple[float, int]]] = {}

    for q in safe_queries:
        mt_traj = active_policy.rollout(
            env=env_boundary,
            question=q.question,
            ground_truth=q.expected_answer,
            reward_config=cfg,
            greedy=True,
        )
        mt_flat_traj = active_policy.rollout(
            env=env_flat,
            question=q.question,
            ground_truth=q.expected_answer,
            reward_config=cfg,
            greedy=True,
        )
        rag_boundary_traj = run_single_turn_baseline(
            memory_store=store_boundary,
            question=q.question,
            ground_truth=q.expected_answer,
            reward_config=cfg,
            top_k=baseline_top_k,
        )
        rag_flat_traj = run_single_turn_baseline(
            memory_store=store_flat,
            question=q.question,
            ground_truth=q.expected_answer,
            reward_config=cfg,
            top_k=baseline_top_k,
        )

        assert mt_traj.reward is not None
        assert mt_flat_traj.reward is not None
        assert rag_boundary_traj.reward is not None
        assert rag_flat_traj.reward is not None

        mt_f1 = clamp01(mt_traj.reward.r_f1)
        mt_flat_f1 = clamp01(mt_flat_traj.reward.r_f1)
        rb_f1 = clamp01(rag_boundary_traj.reward.r_f1)
        rf_f1 = clamp01(rag_flat_traj.reward.r_f1)

        mt_f1s.append(mt_f1)
        mt_flat_f1s.append(mt_flat_f1)
        mt_rewards.append(mt_traj.reward.total_reward)
        mt_searches.append(mt_traj.num_searches)
        mt_redundant.append(mt_traj.reward.num_redundant_searches)
        rag_boundary_f1s.append(rb_f1)
        rag_flat_f1s.append(rf_f1)
        hop_buckets.setdefault(q.hops, []).append((mt_f1, mt_traj.num_searches))

        if q.hops == 1 and q.crosses_boundary:
            boundary_1hop_rb_f1s.append(rb_f1)
            boundary_1hop_rf_f1s.append(rf_f1)
            boundary_1hop_mt_f1s.append(mt_f1)
            boundary_1hop_mt_flat_f1s.append(mt_flat_f1)
        if q.hops >= 2:
            multihop_mt_f1s.append(mt_f1)
            multihop_rag_f1s.append(rb_f1)

        evidence_corpus = " ".join(
            [*mt_traj.consolidated_memories, mt_traj.predicted_answer]
        ).lower()
        chain_hits = sum(
            1 for entity in q.expected_chain if entity.lower() in evidence_corpus
        )
        chain_entity_recall = clamp01(chain_hits / len(q.expected_chain))
        mt_chain_recalls.append(chain_entity_recall)

        investigations.append(
            {
                "query_id": q.query_id,
                "incident_id": q.incident_id,
                "hops": q.hops,
                "expected_answer": q.expected_answer,
                "expected_chain": list(q.expected_chain),
                "chain_entity_recall": round(chain_entity_recall, 4),
                "multiturn_answer": mt_traj.predicted_answer,
                "multiturn_f1": round(mt_f1, 4),
                "multiturn_flat_answer": mt_flat_traj.predicted_answer,
                "multiturn_flat_f1": round(mt_flat_f1, 4),
                "multiturn_reward": round(mt_traj.reward.total_reward, 4),
                "multiturn_searches": mt_traj.num_searches,
                "multiturn_redundant_searches": mt_traj.reward.num_redundant_searches,
                "grounded_chunk_ids": list(mt_traj.grounded_chunk_ids),
                "consolidated_memories": list(mt_traj.consolidated_memories),
                "single_turn_boundary_answer": rag_boundary_traj.predicted_answer,
                "single_turn_boundary_f1": round(rb_f1, 4),
                "single_turn_flat_answer": rag_flat_traj.predicted_answer,
                "single_turn_flat_f1": round(rf_f1, 4),
            }
        )

    n_q = len(safe_queries)
    overall_mt_f1 = clamp01(math.fsum(mt_f1s) / n_q)
    overall_mt_flat_f1 = clamp01(math.fsum(mt_flat_f1s) / n_q)
    overall_mt_reward = math.fsum(mt_rewards) / n_q
    overall_rag_boundary_f1 = clamp01(math.fsum(rag_boundary_f1s) / n_q)
    overall_rag_flat_f1 = clamp01(math.fsum(rag_flat_f1s) / n_q)
    mean_mt_searches = math.fsum(mt_searches) / n_q
    mean_mt_redundant = math.fsum(mt_redundant) / n_q
    mean_chain_recall = clamp01(math.fsum(mt_chain_recalls) / n_q)

    # Apples-to-apples boundary duplication gain holding single-turn retrieval policy fixed
    # Return 0.0 when no (hops == 1 and crosses_boundary) queries exist (consistent with multihop_f1)
    single_turn_boundary_1hop_f1 = (
        clamp01(math.fsum(boundary_1hop_rb_f1s) / len(boundary_1hop_rb_f1s))
        if boundary_1hop_rb_f1s
        else 0.0
    )
    single_turn_flat_1hop_f1 = (
        clamp01(math.fsum(boundary_1hop_rf_f1s) / len(boundary_1hop_rf_f1s))
        if boundary_1hop_rf_f1s
        else 0.0
    )
    # Apples-to-apples boundary duplication gain holding multi-turn policy fixed
    multiturn_boundary_1hop_f1 = (
        clamp01(math.fsum(boundary_1hop_mt_f1s) / len(boundary_1hop_mt_f1s))
        if boundary_1hop_mt_f1s
        else 0.0
    )
    multiturn_flat_1hop_f1 = (
        clamp01(math.fsum(boundary_1hop_mt_flat_f1s) / len(boundary_1hop_mt_flat_f1s))
        if boundary_1hop_mt_flat_f1s
        else 0.0
    )
    # Zero-multihop consistency: return 0.0 when no hops >= 2 queries exist
    multihop_mt_mean = (
        clamp01(math.fsum(multihop_mt_f1s) / len(multihop_mt_f1s))
        if multihop_mt_f1s
        else 0.0
    )
    multihop_rag_mean = (
        clamp01(math.fsum(multihop_rag_f1s) / len(multihop_rag_f1s))
        if multihop_rag_f1s
        else 0.0
    )

    by_hop_summary: dict[str, dict[str, float | int]] = {}
    for hop in sorted(hop_buckets):
        entries = hop_buckets[hop]
        by_hop_summary[str(hop)] = {
            "count": len(entries),
            "mean_f1": round(clamp01(math.fsum(e[0] for e in entries) / len(entries)), 4),
            "mean_searches": round(math.fsum(e[1] for e in entries) / len(entries), 4),
        }

    metrics = {
        "multiturn_overall_f1": round(overall_mt_f1, 4),
        "multiturn_flat_overall_f1": round(overall_mt_flat_f1, 4),
        "multiturn_overall_reward": round(overall_mt_reward, 4),
        "single_turn_boundary_f1": round(overall_rag_boundary_f1, 4),
        "single_turn_flat_f1": round(overall_rag_flat_f1, 4),
        "f1_gain_over_single_turn_boundary": round(overall_mt_f1 - overall_rag_boundary_f1, 4),
        "f1_gain_over_single_turn_flat": round(overall_mt_f1 - overall_rag_flat_f1, 4),
        "multiturn_vs_single_turn_gain": round(overall_mt_f1 - overall_rag_boundary_f1, 4),
        "single_turn_boundary_1hop_f1": round(single_turn_boundary_1hop_f1, 4),
        "single_turn_flat_1hop_f1": round(single_turn_flat_1hop_f1, 4),
        "boundary_coref_recovery_rate": round(single_turn_boundary_1hop_f1, 4),
        "flat_boundary_recovery_rate": round(single_turn_flat_1hop_f1, 4),
        "boundary_duplication_gain": round(
            single_turn_boundary_1hop_f1 - single_turn_flat_1hop_f1, 4
        ),
        "multiturn_boundary_1hop_f1": round(multiturn_boundary_1hop_f1, 4),
        "multiturn_flat_1hop_f1": round(multiturn_flat_1hop_f1, 4),
        "multiturn_boundary_duplication_gain": round(
            multiturn_boundary_1hop_f1 - multiturn_flat_1hop_f1, 4
        ),
        "multihop_f1": round(multihop_mt_mean, 4),
        "single_turn_multihop_f1": round(multihop_rag_mean, 4),
        "mean_searches": round(mean_mt_searches, 4),
        "mean_redundant_searches": round(mean_mt_redundant, 4),
        "multiturn_chain_entity_recall": round(mean_chain_recall, 4),
        "provenance_integrity_rate": round(provenance_integrity_rate, 4),
        "num_chunks": len(store_boundary.chunks),
        "num_boundary_duplicates": boundary_duplicates,
        "num_traces": len(store_boundary.traces),
        "num_episodes": len(store_boundary.episodes),
        "num_cross_chunk_episodes": cross_chunk_episodes,
    }

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "config": {
                "chunk_budget": chunk_budget,
                "budget_mode": budget_mode,
                "episode_similarity_threshold": episode_similarity_threshold,
                "max_turns": max_turns,
                "baseline_top_k": baseline_top_k,
            },
            "by_hop": by_hop_summary,
            "episode_provenance": [
                {
                    "episode_id": ep.episode_id,
                    "chunk_ids": list(ep.chunk_ids),
                    "trace_ids": list(ep.trace_ids),
                    "entities": list(ep.entities),
                    "mean_similarity": ep.mean_similarity,
                }
                for ep in store_boundary.episodes
            ],
            "investigations": investigations,
        },
    }
