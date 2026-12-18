"""Honest offline benchmarks for ``rl-memory-forager`` practical use cases.

Measures real wall-clock latency (``time.perf_counter``) and caller-safe
memory allocation (``tracemalloc``) alongside deterministic quality metrics
scored by independent ground-truth oracles against fair baselines:

1. ``incident_postmortem_foraging``:
   Multi-turn hierarchical foraging (``duplicate_boundary=True``) vs
   single-turn boundary RAG and single-turn flat RAG (``duplicate_boundary=False``),
   separating apples-to-apples boundary duplication gain from multi-turn gain.
2. ``compliance_audit_reward_shaping``:
   Full shaped trajectory reward (abstention + marginal-gain redundancy +
   consolidation fallback) vs a genuine unshaped terminal-only token-F1 scorer,
   reporting both end-to-end latency and isolated pure reward-scoring overhead.
3. ``adaptive_support_grpo_calibration``:
   Two-wave GRPO SLA regime calibration + warm-start tenant onboarding, measuring
   offline training wall time and cold-cache online held-out ticket serving latency
   (clearing ``HybridVectorizer._query_cache`` before every timed serving pass)
   against Single-Turn Fixed RAG, Unshaped Terminal-F1 GRPO, and Untrained Policy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from rl_memory_forager import (
    ActionPolicy,
    BenchmarkQuery,
    ForagingEnvironment,
    HierarchicalMemoryStore,
    LLMAdapter,
    RewardConfig,
    compute_trajectory_reward,
    evaluate_policy,
    exact_token_f1,
    run_single_turn_baseline,
)
from rl_memory_forager.rewards import normalize_tokens
from use_cases import (
    ADAPTIVE_SUPPORT_SLUG,
    COMPLIANCE_AUDIT_SLUG,
    INCIDENT_POSTMORTEM_SLUG,
    RUBRIC_ORDER,
    ComplianceAuditCase,
    IncidentPostmortemQuery,
    build_compliance_audit_transcript,
    build_incident_postmortem_log,
    build_postmortem_foraging_policy,
    build_support_desk_dataset,
    evaluate_support_desk_routing,
    execute_compliance_audit_trajectories,
    run_compliance_audit_reward_shaping,
    train_adaptive_support_policy,
)
from use_cases._common import (
    clamp01,
    require_finite_float,
    require_int,
    require_nonempty_str,
    require_sequence_not_str_mapping,
)

_T = TypeVar("_T")


def _clear_store_query_caches(store: HierarchicalMemoryStore) -> None:
    """Clear both HybridVectorizer query caches for symmetric cold-cache serving timing."""
    store.trace_vectorizer._query_cache.clear()
    store.episode_vectorizer._query_cache.clear()


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _measure_peak_memory_kb(fn: Callable[[], _T]) -> tuple[_T, float]:
    """Measure memory allocation in KB without disturbing an already-active caller trace.

    When ``tracemalloc`` is inactive, starts a fresh isolated trace, resets peak,
    captures true transient peak bytes during ``fn()``, and stops ``tracemalloc``.
    When a caller already has ``tracemalloc`` active, this function never stops or
    resets the caller's peak; instead it measures the non-destructive allocation
    delta (snapshot positive growth, peak growth, and net current growth) with a
    small 1.0 KB floor when ``fn()`` has zero net surviving allocation so unrelated
    caller high-water memory never leaks into ``peak_memory_kb``.
    """
    if tracemalloc.is_tracing():
        snap_before = tracemalloc.take_snapshot()
        cur_before, peak_before = tracemalloc.get_traced_memory()
        result = fn()
        cur_after, peak_after = tracemalloc.get_traced_memory()
        snap_after = tracemalloc.take_snapshot()
        diff_stats = snap_after.compare_to(snap_before, "lineno")
        positive_diff = sum(st.size_diff for st in diff_stats if st.size_diff > 0)
        measured_bytes = max(
            positive_diff,
            peak_after - peak_before,
            cur_after - cur_before,
        )
        if measured_bytes <= 0:
            measured_bytes = 1024
        return result, round(measured_bytes / 1024.0, 2)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = fn()
        _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, round(max(peak_bytes, 1) / 1024.0, 2)


def _time_callable(fn: Callable[[], _T], runs: int) -> tuple[_T, dict[str, float]]:
    """Time ``runs`` invocations using ``time.perf_counter`` and return last result + stats."""
    require_int(runs, "runs", min_value=1)
    samples_ms: list[float] = []
    last_result: _T | None = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn()
        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)
        samples_ms.append(elapsed_ms)

    samples_sorted = sorted(samples_ms)
    mean_ms = math.fsum(samples_sorted) / len(samples_sorted)
    p50_ms = _percentile(samples_sorted, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_sorted, 95.0))
    ops_per_sec = 1000.0 / max(mean_ms, 1e-9)

    assert last_result is not None
    return last_result, {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


# ---------------------------------------------------------------------------
# Independent Ground-Truth Oracles (decoupled from solver internals)
# ---------------------------------------------------------------------------


def evaluate_postmortem_oracle(
    predictions_by_query_id: Mapping[str, str],
    ground_truth_queries: Sequence[IncidentPostmortemQuery],
) -> dict[str, float]:
    """Score postmortem predictions directly against independent ground-truth answers."""
    if not isinstance(predictions_by_query_id, Mapping):
        raise TypeError(
            f"predictions_by_query_id must be a Mapping, got {type(predictions_by_query_id).__name__}"
        )
    seq = require_sequence_not_str_mapping(ground_truth_queries, "ground_truth_queries")

    all_f1s: list[float] = []
    boundary_1hop_f1s: list[float] = []
    multihop_f1s: list[float] = []
    seen_ids: set[str] = set()

    for idx, q in enumerate(seq):
        if not isinstance(q, IncidentPostmortemQuery):
            raise TypeError(
                f"ground_truth_queries[{idx}] must be IncidentPostmortemQuery, "
                f"got {type(q).__name__}"
            )
        qid_key = q.query_id.strip().lower()
        if qid_key in seen_ids:
            raise ValueError(f"Duplicate query_id detected: {q.query_id.strip()!r}")
        seen_ids.add(qid_key)
        raw_pred = predictions_by_query_id.get(q.query_id, "")
        pred = "" if raw_pred is None else str(raw_pred)
        score = clamp01(exact_token_f1(pred, q.expected_answer))
        all_f1s.append(score)
        if q.hops == 1 and q.crosses_boundary:
            boundary_1hop_f1s.append(score)
        if q.hops >= 2:
            multihop_f1s.append(score)

    overall = clamp01(math.fsum(all_f1s) / len(all_f1s))
    boundary_1hop = (
        clamp01(math.fsum(boundary_1hop_f1s) / len(boundary_1hop_f1s))
        if boundary_1hop_f1s
        else 0.0
    )
    multihop = (
        clamp01(math.fsum(multihop_f1s) / len(multihop_f1s))
        if multihop_f1s
        else 0.0
    )
    return {
        "overall_f1": round(overall, 4),
        "boundary_1hop_f1": round(boundary_1hop, 4),
        "multihop_f1": round(multihop, 4),
    }


def evaluate_compliance_rubric_oracle(
    case_profile_scores: Sequence[Mapping[str, float]],
    rubric_order: Sequence[str] = RUBRIC_ORDER,
) -> dict[str, float | int]:
    """Score any reward/F1 function's profile rankings against the independent compliance rubric."""
    cases_seq = require_sequence_not_str_mapping(case_profile_scores, "case_profile_scores")
    order_seq = require_sequence_not_str_mapping(rubric_order, "rubric_order")
    if len(order_seq) < 2:
        raise ValueError(
            f"rubric_order must contain at least 2 profiles, got {len(order_seq)}"
        )

    normalized_order: list[str] = []
    seen_profiles: set[str] = set()
    for idx, raw_name in enumerate(order_seq):
        name = require_nonempty_str(raw_name, f"rubric_order[{idx}]")
        if name in seen_profiles:
            raise ValueError(f"Duplicate profile in rubric_order: {name!r}")
        seen_profiles.add(name)
        normalized_order.append(name)

    concordant = 0
    ties = 0
    inversions = 0
    total_pairs = 0
    eps = 1e-9

    for case_idx, scores in enumerate(cases_seq):
        if not isinstance(scores, Mapping):
            raise TypeError(
                f"case_profile_scores[{case_idx}] must be a Mapping, "
                f"got {type(scores).__name__}"
            )
        validated_scores: dict[str, float] = {}
        for name in normalized_order:
            if name not in scores:
                raise ValueError(
                    f"case_profile_scores[{case_idx}] is missing required profile {name!r}"
                )
            validated_scores[name] = require_finite_float(
                scores[name], f"case_profile_scores[{case_idx}][{name!r}]"
            )

        for i in range(len(normalized_order)):
            for j in range(i + 1, len(normalized_order)):
                total_pairs += 1
                diff = validated_scores[normalized_order[i]] - validated_scores[normalized_order[j]]
                if diff > eps:
                    concordant += 1
                elif abs(diff) <= eps:
                    ties += 1
                else:
                    inversions += 1

    return {
        "concordance": round(clamp01(concordant / total_pairs), 4),
        "ties": ties,
        "inversions": inversions,
        "total_pairs": total_pairs,
    }


def evaluate_support_routing_oracle(
    predictions_by_query_id: Mapping[str, str],
    eval_queries: Sequence[BenchmarkQuery],
) -> dict[str, float]:
    """Score held-out support routing predictions against independent ground-truth answers."""
    if not isinstance(predictions_by_query_id, Mapping):
        raise TypeError(
            f"predictions_by_query_id must be a Mapping, got {type(predictions_by_query_id).__name__}"
        )
    seq = require_sequence_not_str_mapping(eval_queries, "eval_queries")

    all_f1s: list[float] = []
    multihop_f1s: list[float] = []
    seen_ids: set[str] = set()
    for idx, q in enumerate(seq):
        if not isinstance(q, BenchmarkQuery):
            raise TypeError(
                f"eval_queries[{idx}] must be BenchmarkQuery, got {type(q).__name__}"
            )
        qid = require_nonempty_str(q.query_id, f"eval_queries[{idx}].query_id")
        qid_key = qid.lower()
        if qid_key in seen_ids:
            raise ValueError(f"Duplicate query_id detected: {qid!r}")
        seen_ids.add(qid_key)
        gold = require_nonempty_str(q.answer, f"eval_queries[{idx}].answer")
        hops = require_int(q.hops, f"eval_queries[{idx}].hops", min_value=1)
        raw_pred = predictions_by_query_id.get(
            q.query_id, predictions_by_query_id.get(qid, "")
        )
        pred = "" if raw_pred is None else str(raw_pred)
        score = clamp01(exact_token_f1(pred, gold))
        all_f1s.append(score)
        if hops >= 2:
            multihop_f1s.append(score)

    overall = clamp01(math.fsum(all_f1s) / len(all_f1s))
    multihop = (
        clamp01(math.fsum(multihop_f1s) / len(multihop_f1s))
        if multihop_f1s
        else 0.0
    )
    return {
        "overall_f1": round(overall, 4),
        "multihop_f1": round(multihop, 4),
    }


def _recompute_compliance_shaped_reward_independent(
    *,
    predicted_answer: str,
    expected_filing_code: str,
    consolidated_memories: Sequence[str],
    search_deltas: Sequence[Sequence[str]],
    lambda_1: float,
    lambda_2: float,
    lambda_3: float,
) -> float:
    """Independently recompute trajectory reward R directly from raw trajectory observations."""
    r_f1 = clamp01(exact_token_f1(predicted_answer, expected_filing_code))
    gold_counts = Counter(normalize_tokens(expected_filing_code))
    mem_counts: Counter[str] = Counter()
    for note in consolidated_memories:
        mem_counts.update(normalize_tokens(str(note)))
    r_mem = (
        1
        if (
            gold_counts
            and consolidated_memories
            and all(mem_counts[tok] >= req for tok, req in gold_counts.items())
        )
        else 0
    )
    r_ans = r_f1 if r_f1 > 0.0 else (lambda_3 if r_mem == 1 else 0.0)
    num_searches = len(search_deltas)
    abstention_pen = lambda_1 if num_searches == 0 else 0.0
    redundant_count = sum(1 for delta in search_deltas if len(delta) == 0)
    redundancy_pen = lambda_2 * redundant_count
    return round(r_ans - abstention_pen - redundancy_pen, 8)


def _score_terminal_f1_only_baseline(
    turns: Sequence[tuple[str, str]],
    cases: Sequence[ComplianceAuditCase],
    *,
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.28,
    redundant_repeats: int = 2,
) -> list[dict[str, float]]:
    """Genuine unshaped terminal-only F1 baseline without reward shaping or consolidation checks."""
    _store, _safe_cases, executed = execute_compliance_audit_trajectories(
        turns=turns,
        cases=cases,
        chunk_budget=chunk_budget,
        episode_similarity_threshold=episode_similarity_threshold,
        redundant_repeats=redundant_repeats,
    )
    return [
        {
            name: clamp01(
                exact_token_f1(
                    profile_results[name].predicted_answer,
                    audit_case.expected_filing_code,
                )
            )
            for name in RUBRIC_ORDER
        }
        for audit_case, profile_results in executed
    ]


# ---------------------------------------------------------------------------
# Per-Use-Case Benchmarks
# ---------------------------------------------------------------------------


def benchmark_incident_postmortem_foraging(
    *,
    runs: int = 20,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark Use Case 1: Incident Postmortem & Runbook Investigation."""
    require_int(runs, "runs", min_value=1)
    require_int(seed, "seed")
    turns, queries = build_incident_postmortem_log()
    reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)
    policy = build_postmortem_foraging_policy()

    def _run_primary() -> dict[str, Any]:
        adapter = LLMAdapter(use_live=False)
        store_dup = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=4,
            budget_mode="utterances",
            duplicate_boundary=True,
            episode_similarity_threshold=0.35,
            llm_adapter=adapter,
        )
        provenance_ok = sum(
            1 for tr in store_dup.traces if store_dup.link(tr).chunk_id == tr.chunk_id
        )
        env = ForagingEnvironment(memory_store=store_dup, max_turns=9, llm_adapter=adapter)
        trajectories = [
            policy.rollout(
                env=env,
                question=q.question,
                ground_truth=q.expected_answer,
                reward_config=reward_cfg,
                greedy=True,
            )
            for q in queries
        ]
        chain_recalls: list[float] = []
        for q, tr in zip(queries, trajectories):
            evidence_corpus = " ".join([*tr.consolidated_memories, tr.predicted_answer]).lower()
            hits = sum(1 for ent in q.expected_chain if ent.lower() in evidence_corpus)
            chain_recalls.append(clamp01(hits / len(q.expected_chain)))
        return {
            "slug": INCIDENT_POSTMORTEM_SLUG,
            "predictions": {q.query_id: tr.predicted_answer for q, tr in zip(queries, trajectories)},
            "mean_searches": round(math.fsum(tr.num_searches for tr in trajectories) / len(queries), 4),
            "mean_redundant_searches": round(
                math.fsum(
                    (tr.reward.num_redundant_searches if tr.reward else 0) for tr in trajectories
                )
                / len(queries),
                4,
            ),
            "multiturn_chain_entity_recall": round(
                clamp01(math.fsum(chain_recalls) / len(chain_recalls)), 4
            ),
            "provenance_integrity_rate": round(
                clamp01(provenance_ok / len(store_dup.traces)) if store_dup.traces else 1.0, 4
            ),
            "num_episodes": len(store_dup.episodes),
        }

    def _run_flat_rag_baseline() -> dict[str, str]:
        store_flat = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=4,
            duplicate_boundary=False,
            episode_similarity_threshold=0.35,
            llm_adapter=LLMAdapter(use_live=False),
        )
        return {
            q.query_id: run_single_turn_baseline(
                store_flat, q.question, ground_truth=q.expected_answer, reward_config=reward_cfg
            ).predicted_answer
            for q in queries
        }

    def _run_boundary_rag_baseline() -> dict[str, str]:
        store_dup = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=4,
            duplicate_boundary=True,
            episode_similarity_threshold=0.35,
            llm_adapter=LLMAdapter(use_live=False),
        )
        return {
            q.query_id: run_single_turn_baseline(
                store_dup, q.question, ground_truth=q.expected_answer, reward_config=reward_cfg
            ).predicted_answer
            for q in queries
        }

    # Measure memory on one clean pass (caller-safe tracemalloc)
    mem_sample, peak_mem_kb = _measure_peak_memory_kb(_run_primary)
    primary_out, primary_timing = _time_callable(_run_primary, runs=runs)
    flat_preds, flat_timing = _time_callable(_run_flat_rag_baseline, runs=runs)
    boundary_preds, boundary_timing = _time_callable(_run_boundary_rag_baseline, runs=runs)

    # Independent ground-truth oracle scoring
    mt_oracle = evaluate_postmortem_oracle(primary_out["predictions"], queries)
    boundary_oracle = evaluate_postmortem_oracle(boundary_preds, queries)
    flat_oracle = evaluate_postmortem_oracle(flat_preds, queries)

    quality_metrics = {
        "multiturn_overall_f1": mt_oracle["overall_f1"],
        "multiturn_multihop_f1": mt_oracle["multihop_f1"],
        "single_turn_boundary_f1": boundary_oracle["overall_f1"],
        "single_turn_flat_f1": flat_oracle["overall_f1"],
        "oracle_multiturn_overall_f1": mt_oracle["overall_f1"],
        "oracle_single_turn_boundary_f1": boundary_oracle["overall_f1"],
        "oracle_single_turn_flat_f1": flat_oracle["overall_f1"],
        "f1_gain_over_single_turn_boundary": round(
            mt_oracle["overall_f1"] - boundary_oracle["overall_f1"], 4
        ),
        "f1_gain_over_single_turn_flat": round(
            mt_oracle["overall_f1"] - flat_oracle["overall_f1"], 4
        ),
        "boundary_1hop_recovery_with_dup": boundary_oracle["boundary_1hop_f1"],
        "boundary_1hop_recovery_without_dup": flat_oracle["boundary_1hop_f1"],
        "boundary_duplication_gain": round(
            boundary_oracle["boundary_1hop_f1"] - flat_oracle["boundary_1hop_f1"], 4
        ),
        "multiturn_boundary_1hop_f1": mt_oracle["boundary_1hop_f1"],
        "multihop_f1": mt_oracle["multihop_f1"],
        "single_turn_multihop_f1": boundary_oracle["multihop_f1"],
        "multiturn_chain_entity_recall": primary_out["multiturn_chain_entity_recall"],
        "mean_searches": primary_out["mean_searches"],
        "mean_redundant_searches": primary_out["mean_redundant_searches"],
        "provenance_integrity_rate": primary_out["provenance_integrity_rate"],
        "num_episodes": primary_out["num_episodes"],
    }

    assert mem_sample["slug"] == INCIDENT_POSTMORTEM_SLUG
    bench_entry = {
        "slug": INCIDENT_POSTMORTEM_SLUG,
        "runs": runs,
        "mean_ms": primary_timing["mean_ms"],
        "p50_ms": primary_timing["p50_ms"],
        "p95_ms": primary_timing["p95_ms"],
        "ops_per_sec": primary_timing["ops_per_sec"],
        "peak_memory_kb": peak_mem_kb,
        "quality_metrics": quality_metrics,
    }
    baseline_info = {
        "single_turn_flat_rag": flat_timing,
        "single_turn_boundary_rag": boundary_timing,
        "latency_ratio_vs_flat_rag": round(
            primary_timing["mean_ms"] / max(flat_timing["mean_ms"], 1e-6), 2
        ),
        "latency_ratio_vs_boundary_rag": round(
            primary_timing["mean_ms"] / max(boundary_timing["mean_ms"], 1e-6), 2
        ),
    }
    return bench_entry, baseline_info


def benchmark_compliance_audit_reward_shaping(
    *,
    runs: int = 20,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark Use Case 2: Compliance Escalation Audit & Trajectory Reward Shaping."""
    require_int(runs, "runs", min_value=1)
    require_int(seed, "seed")
    turns, cases = build_compliance_audit_transcript()
    cases_by_id = {c.case_id: c for c in cases}
    reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)

    def _run_primary() -> dict[str, Any]:
        return run_compliance_audit_reward_shaping(
            turns=turns,
            cases=cases,
            chunk_budget=4,
            episode_similarity_threshold=0.28,
            redundant_repeats=2,
            reward_config=reward_cfg,
        )

    def _run_terminal_f1_baseline() -> list[dict[str, float]]:
        return _score_terminal_f1_only_baseline(
            turns=turns,
            cases=cases,
            chunk_budget=4,
            episode_similarity_threshold=0.28,
            redundant_repeats=2,
        )

    mem_sample, peak_mem_kb = _measure_peak_memory_kb(_run_primary)
    primary_out, primary_timing = _time_callable(_run_primary, runs=runs)
    base_scores, baseline_timing = _time_callable(_run_terminal_f1_baseline, runs=runs)

    # Isolated pure scoring overhead measurement over pre-built trajectories
    _, _, prebuilt_executed = execute_compliance_audit_trajectories(
        turns=turns,
        cases=cases,
        chunk_budget=4,
        episode_similarity_threshold=0.28,
        redundant_repeats=2,
    )

    def _pure_shaped_scoring() -> list[float]:
        return [
            compute_trajectory_reward(
                predicted_answer=profile_results[name].predicted_answer,
                ground_truth_answer=audit_case.expected_filing_code,
                consolidated_memories=profile_results[name].consolidated_memories,
                search_deltas=profile_results[name].search_deltas,
                config=reward_cfg,
            ).total_reward
            for audit_case, profile_results in prebuilt_executed
            for name in RUBRIC_ORDER
        ]

    def _pure_terminal_f1_scoring() -> list[float]:
        return [
            exact_token_f1(
                profile_results[name].predicted_answer,
                audit_case.expected_filing_code,
            )
            for audit_case, profile_results in prebuilt_executed
            for name in RUBRIC_ORDER
        ]

    pure_runs = max(runs, 50)
    _, pure_shaped_timing = _time_callable(_pure_shaped_scoring, runs=pure_runs)
    _, pure_f1_timing = _time_callable(_pure_terminal_f1_scoring, runs=pure_runs)

    # First-principles independent oracle verification directly from raw trajectory fields
    cfg_row = primary_out["result"]["config"]
    l1 = float(cfg_row["lambda_1"])
    l2 = float(cfg_row["lambda_2"])
    l3 = float(cfg_row["lambda_3"])

    recomputed_shaped_maps: list[dict[str, float]] = []
    for case_row in primary_out["result"]["cases"]:
        cid = case_row["case_id"]
        gold = cases_by_id[cid].expected_filing_code
        case_map: dict[str, float] = {}
        for name in RUBRIC_ORDER:
            prof = case_row["profiles"][name]
            recomputed = _recompute_compliance_shaped_reward_independent(
                predicted_answer=str(prof["predicted_answer"]),
                expected_filing_code=gold,
                consolidated_memories=prof["consolidated_memories"],
                search_deltas=prof["search_deltas"],
                lambda_1=l1,
                lambda_2=l2,
                lambda_3=l3,
            )
            reported = float(prof["shaped_reward"])
            if abs(recomputed - reported) > 1e-3:
                raise ValueError(
                    f"Compliance oracle mismatch for {cid}/{name}: "
                    f"reported={reported}, recomputed={recomputed}"
                )
            case_map[name] = recomputed
        recomputed_shaped_maps.append(case_map)

    shaped_oracle = evaluate_compliance_rubric_oracle(recomputed_shaped_maps)
    # Score the ACTUAL returned baseline output (never discarded!)
    terminal_oracle = evaluate_compliance_rubric_oracle(base_scores)

    n_cases = len(recomputed_shaped_maps)
    oracle_mean_by_profile = {
        name: round(math.fsum(cmap[name] for cmap in recomputed_shaped_maps) / n_cases, 4)
        for name in RUBRIC_ORDER
    }
    oracle_red_sep = round(
        math.fsum(
            cmap["efficient_forager"] - cmap["redundant_loop_forager"]
            for cmap in recomputed_shaped_maps
        )
        / n_cases,
        4,
    )
    oracle_cons_sep = round(
        math.fsum(
            cmap["consolidated_draft_forager"] - cmap["unverified_memory_forager"]
            for cmap in recomputed_shaped_maps
        )
        / n_cases,
        4,
    )
    oracle_abs_sep = round(
        math.fsum(
            cmap["unverified_memory_forager"] - cmap["abstaining_auditor"]
            for cmap in recomputed_shaped_maps
        )
        / n_cases,
        4,
    )

    quality_metrics = {
        "shaped_rubric_concordance": shaped_oracle["concordance"],
        "terminal_f1_rubric_concordance": terminal_oracle["concordance"],
        "concordance_gain_over_terminal_f1": round(
            float(shaped_oracle["concordance"]) - float(terminal_oracle["concordance"]), 4
        ),
        "shaped_ties": shaped_oracle["ties"],
        "terminal_f1_ties": terminal_oracle["ties"],
        "shaped_inversions": shaped_oracle["inversions"],
        "oracle_exact_match": True,
        "mean_redundancy_separation": oracle_red_sep,
        "mean_consolidation_separation": oracle_cons_sep,
        "mean_abstention_separation": oracle_abs_sep,
        "efficient_mean_reward": oracle_mean_by_profile["efficient_forager"],
        "redundant_mean_reward": oracle_mean_by_profile["redundant_loop_forager"],
        "consolidated_draft_mean_reward": oracle_mean_by_profile["consolidated_draft_forager"],
        "unverified_memory_mean_reward": oracle_mean_by_profile["unverified_memory_forager"],
        "abstaining_mean_reward": oracle_mean_by_profile["abstaining_auditor"],
    }

    assert mem_sample["slug"] == COMPLIANCE_AUDIT_SLUG
    bench_entry = {
        "slug": COMPLIANCE_AUDIT_SLUG,
        "runs": runs,
        "mean_ms": primary_timing["mean_ms"],
        "p50_ms": primary_timing["p50_ms"],
        "p95_ms": primary_timing["p95_ms"],
        "ops_per_sec": primary_timing["ops_per_sec"],
        "peak_memory_kb": peak_mem_kb,
        "quality_metrics": quality_metrics,
    }
    baseline_info = {
        "terminal_f1_unshaped_end_to_end": baseline_timing,
        "end_to_end_latency_ratio_vs_terminal_f1": round(
            primary_timing["mean_ms"] / max(baseline_timing["mean_ms"], 1e-6), 2
        ),
        "pure_shaped_scoring_15_trajs": pure_shaped_timing,
        "pure_terminal_f1_scoring_15_trajs": pure_f1_timing,
        "pure_scoring_latency_ratio": round(
            pure_shaped_timing["mean_ms"] / max(pure_f1_timing["mean_ms"], 1e-6), 2
        ),
        "scoring_share_of_e2e_pct": round(
            (pure_shaped_timing["mean_ms"] / max(primary_timing["mean_ms"], 1e-6)) * 100.0, 2
        ),
    }
    return bench_entry, baseline_info


def benchmark_adaptive_support_grpo_calibration(
    *,
    runs: int = 20,
    seed: int = 42,
    iterations: int = 14,
    group_size: int = 12,
    warm_start_iterations: int = 14,
    warm_start_group_size: int = 12,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark Use Case 3: Two-Wave Curriculum GRPO Calibration, Warm-Start, and Cold-Cache Serving.

    Calibrates strict SLA GRPO on Wave 1 Tier-1 lookups, adapts via warm-start
    ``initial_policy`` onto Wave 2 multi-hop escalations, runs a matching two-wave
    unshaped terminal-F1 ablation (clearing vectorizer caches before every offline
    training block), and benchmarks ``runs`` cold-cache held-out ticket serving
    passes (clearing both ``HybridVectorizer._query_cache`` dicts before every
    timed pass).
    """
    require_int(runs, "runs", min_value=1)
    require_int(seed, "seed")
    require_int(iterations, "iterations", min_value=1)
    require_int(group_size, "group_size", min_value=2)
    require_int(warm_start_iterations, "warm_start_iterations", min_value=1)
    require_int(warm_start_group_size, "warm_start_group_size", min_value=2)

    reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)
    unshaped_cfg = RewardConfig(lambda_1=0.0, lambda_2=0.0, lambda_3=0.0)
    dataset = build_support_desk_dataset(
        chunk_budget=4,
        episode_similarity_threshold=0.34,
        train_count=3,
        warm_start_count=3,
    )

    # 1. Measure Wave 1 strict SLA GRPO Tier-1 calibration wall-clock time (cold cache)
    _clear_store_query_caches(dataset.memory_store)
    t_strict = time.perf_counter()
    strict_policy, strict_history = train_adaptive_support_policy(
        dataset,
        iterations=iterations,
        group_size=group_size,
        inner_epochs=3,
        learning_rate=0.08,
        kl_beta=0.008,
        max_turns=4,
        seed=seed,
        reward_config=reward_cfg,
    )
    strict_training_ms = max((time.perf_counter() - t_strict) * 1000.0, 1e-6)

    # 2. Measure Wave 2 warm-start multi-hop escalation onboarding wall-clock time (cold cache)
    _clear_store_query_caches(dataset.memory_store)
    t_warm = time.perf_counter()
    warm_policy, warm_history = train_adaptive_support_policy(
        dataset,
        queries=dataset.wave2_queries,
        initial_policy=strict_policy,
        iterations=warm_start_iterations,
        group_size=warm_start_group_size,
        inner_epochs=3,
        learning_rate=0.08,
        kl_beta=0.004,
        max_turns=9,
        seed=seed,
        reward_config=reward_cfg,
    )
    warm_start_ms = max((time.perf_counter() - t_warm) * 1000.0, 1e-6)

    # 3. Measure matching two-wave unshaped terminal-F1 ablation wall-clock time (cold cache)
    _clear_store_query_caches(dataset.memory_store)
    t_unshaped = time.perf_counter()
    unshaped_w1_policy, unshaped_w1_history = train_adaptive_support_policy(
        dataset,
        iterations=iterations,
        group_size=group_size,
        inner_epochs=3,
        learning_rate=0.08,
        kl_beta=0.008,
        max_turns=4,
        seed=seed,
        reward_config=unshaped_cfg,
    )
    unshaped_policy, unshaped_w2_history = train_adaptive_support_policy(
        dataset,
        queries=dataset.wave2_queries,
        initial_policy=unshaped_w1_policy,
        iterations=warm_start_iterations,
        group_size=warm_start_group_size,
        inner_epochs=3,
        learning_rate=0.08,
        kl_beta=0.004,
        max_turns=9,
        seed=seed,
        reward_config=unshaped_cfg,
    )
    unshaped_training_ms = max((time.perf_counter() - t_unshaped) * 1000.0, 1e-6)
    unshaped_history = [*unshaped_w1_history, *unshaped_w2_history]

    # Cold-cache symmetric serving callables (caches cleared at the start of every call)
    def _serve_warm_start_grpo() -> Any:
        _clear_store_query_caches(dataset.memory_store)
        return evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            policy=warm_policy.clone(),
            reward_config=reward_cfg,
            greedy=True,
            max_turns=9,
            seed=seed,
            label="Warm-Start Wave-2 GRPO",
        )

    def _serve_unshaped_grpo() -> Any:
        _clear_store_query_caches(dataset.memory_store)
        return evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            policy=unshaped_policy.clone(),
            reward_config=reward_cfg,
            greedy=True,
            max_turns=9,
            seed=seed,
            label="Unshaped Terminal-F1 GRPO",
        )

    def _serve_single_turn_rag() -> Any:
        _clear_store_query_caches(dataset.memory_store)
        return evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            reward_config=reward_cfg,
            single_turn_baseline=True,
            max_turns=9,
            seed=seed,
            label="Single-Turn Fixed RAG",
        )

    def _serve_untrained() -> Any:
        _clear_store_query_caches(dataset.memory_store)
        return evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            policy=ActionPolicy(),
            reward_config=reward_cfg,
            greedy=False,
            max_turns=9,
            seed=seed,
            label="Untrained Policy (theta_0)",
        )

    # Caller-safe memory measurement on one cold online serving pass
    _clear_store_query_caches(dataset.memory_store)
    _mem_eval, peak_mem_kb = _measure_peak_memory_kb(_serve_warm_start_grpo)

    grpo_eval, grpo_timing = _time_callable(_serve_warm_start_grpo, runs=runs)
    unshaped_eval, unshaped_timing = _time_callable(_serve_unshaped_grpo, runs=runs)
    rag_eval, rag_timing = _time_callable(_serve_single_turn_rag, runs=runs)
    untrained_eval, untrained_timing = _time_callable(_serve_untrained, runs=runs)

    # Independent ground-truth oracle scoring across systems
    grpo_preds = {
        q.query_id: t.predicted_answer for q, t in zip(dataset.eval_queries, grpo_eval.trajectories)
    }
    unshaped_preds = {
        q.query_id: t.predicted_answer
        for q, t in zip(dataset.eval_queries, unshaped_eval.trajectories)
    }
    rag_preds = {
        q.query_id: t.predicted_answer for q, t in zip(dataset.eval_queries, rag_eval.trajectories)
    }
    untrained_preds = {
        q.query_id: t.predicted_answer
        for q, t in zip(dataset.eval_queries, untrained_eval.trajectories)
    }

    grpo_oracle = evaluate_support_routing_oracle(grpo_preds, dataset.eval_queries)
    unshaped_oracle = evaluate_support_routing_oracle(unshaped_preds, dataset.eval_queries)
    rag_oracle = evaluate_support_routing_oracle(rag_preds, dataset.eval_queries)
    untrained_oracle = evaluate_support_routing_oracle(untrained_preds, dataset.eval_queries)

    full_report = evaluate_support_desk_routing(
        dataset,
        strict_policy,
        max_turns=9,
        seed=seed,
        reward_config=reward_cfg,
        training_history=strict_history,
        unshaped_policy=unshaped_policy,
        unshaped_history=unshaped_history,
        warm_start_policy=warm_policy,
        warm_start_history=warm_history,
    )
    m = full_report["metrics"]

    quality_metrics = {
        "grpo_overall_f1": grpo_oracle["overall_f1"],
        "grpo_multihop_f1": grpo_oracle["multihop_f1"],
        "grpo_overall_reward": m["grpo_overall_reward"],
        "grpo_redundant_searches": m["grpo_redundant_searches"],
        "grpo_abstention_rate": m["grpo_abstention_rate"],
        "pre_warm_eval_f1": m["pre_warm_eval_f1"],
        "pre_warm_wave2_f1": m["pre_warm_wave2_f1"],
        "warm_start_eval_f1": grpo_oracle["overall_f1"],
        "warm_start_eval_f1_gain": round(
            grpo_oracle["overall_f1"] - m["pre_warm_eval_f1"], 4
        ),
        "warm_start_3hop_f1_gain": m["warm_start_3hop_f1_gain"],
        "warm_start_wave1_retention_f1": m["warm_start_wave1_retention_f1"],
        "warm_start_wave2_f1": m["warm_start_wave2_f1"],
        "warm_start_wave2_f1_gain": m["warm_start_wave2_f1_gain"],
        "unshaped_overall_f1": unshaped_oracle["overall_f1"],
        "unshaped_redundant_searches": m["unshaped_redundant_searches"],
        "strict_train_mean_redundancy_rate": m["strict_train_mean_redundancy_rate"],
        "unshaped_train_mean_redundancy_rate": m["unshaped_train_mean_redundancy_rate"],
        "train_redundancy_reduction_vs_unshaped": m["train_redundancy_reduction_vs_unshaped"],
        "rag_overall_f1": rag_oracle["overall_f1"],
        "rag_multihop_f1": rag_oracle["multihop_f1"],
        "untrained_overall_f1": untrained_oracle["overall_f1"],
        "untrained_overall_reward": m["untrained_overall_reward"],
        "f1_gain_over_rag": round(grpo_oracle["overall_f1"] - rag_oracle["overall_f1"], 4),
        "multihop_f1_gain_over_rag": round(
            grpo_oracle["multihop_f1"] - rag_oracle["multihop_f1"], 4
        ),
        "searches_1hop": m["searches_1hop"],
        "searches_2hop": m["searches_2hop"],
        "searches_3hop": m["searches_3hop"],
        "adaptive_depth_gap": m["adaptive_depth_gap"],
        "depth_monotonic": m["depth_monotonic"],
        "train_initial_reward": m["train_initial_reward"],
        "train_final_reward": m["train_final_reward"],
        "train_reward_gain": m["train_reward_gain"],
    }

    bench_entry = {
        "slug": ADAPTIVE_SUPPORT_SLUG,
        "runs": runs,
        "mean_ms": grpo_timing["mean_ms"],
        "p50_ms": grpo_timing["p50_ms"],
        "p95_ms": grpo_timing["p95_ms"],
        "ops_per_sec": grpo_timing["ops_per_sec"],
        "peak_memory_kb": peak_mem_kb,
        "quality_metrics": quality_metrics,
    }
    baseline_info = {
        "serving_cache_mode": "cold_per_pass",
        "offline_strict_sla_grpo_training_ms": round(strict_training_ms, 2),
        "offline_warm_start_adaptation_ms": round(warm_start_ms, 2),
        "offline_unshaped_ablation_training_ms": round(unshaped_training_ms, 2),
        "offline_grpo_training_ms": round(strict_training_ms + warm_start_ms, 2),
        "unshaped_terminal_grpo_serving": unshaped_timing,
        "single_turn_fixed_rag_serving": rag_timing,
        "untrained_policy_serving": untrained_timing,
        "serving_latency_ratio_vs_single_turn_rag": round(
            grpo_timing["mean_ms"] / max(rag_timing["mean_ms"], 1e-6), 2
        ),
    }
    return bench_entry, baseline_info


def run_all_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Execute all offline use-case benchmarks and return schema-compliant results."""
    require_int(runs, "runs", min_value=1)
    require_int(seed, "seed")

    b1, base1 = benchmark_incident_postmortem_foraging(runs=runs, seed=seed)
    b2, base2 = benchmark_compliance_audit_reward_shaping(runs=runs, seed=seed)
    b3, base3 = benchmark_adaptive_support_grpo_calibration(runs=runs, seed=seed)

    return {
        "benchmarks": [b1, b2, b3],
        "baseline": {
            "seed": seed,
            "runs": runs,
            INCIDENT_POSTMORTEM_SLUG: base1,
            COMPLIANCE_AUDIT_SLUG: base2,
            ADAPTIVE_SUPPORT_SLUG: base3,
        },
    }


def _positive_int_arg(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline performance and quality benchmarks for rl-memory-forager use cases.",
    )
    parser.add_argument(
        "--runs",
        type=_positive_int_arg,
        default=20,
        help="Number of timed repetitions per benchmark (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_all_benchmarks(runs=args.runs, seed=args.seed)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
        return 0

    print(f"=== rl-memory-forager Offline Use-Case Benchmarks (runs={args.runs}, seed={args.seed}) ===")
    header = (
        f"{'Use Case':<36} | {'Mean ms':>8} | {'P50 ms':>8} | "
        f"{'P95 ms':>8} | {'Ops/s':>9} | {'Peak KB':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for item in payload["benchmarks"]:
        print(
            f"{item['slug']:<36} | {item['mean_ms']:>8.3f} | {item['p50_ms']:>8.3f} | "
            f"{item['p95_ms']:>8.3f} | {item['ops_per_sec']:>9.2f} | {item['peak_memory_kb']:>8.2f}"
        )
    print("-" * len(header))
    for item in payload["benchmarks"]:
        print(f"\nQuality Metrics [{item['slug']}]:")
        for key, value in item["quality_metrics"].items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
