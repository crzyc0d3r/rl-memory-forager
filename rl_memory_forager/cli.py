"""Command-line entrypoint comparing fixed single-turn retrieval against GRPO adaptive foraging."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Sequence

from .forager import ActionPolicy
from .llm_adapter import LLMAdapter
from .rewards import RewardConfig
from .trainer import (
    EvaluationMetrics,
    GRPOConfig,
    GRPOTrainer,
    build_multihop_benchmark,
    evaluate_policy,
)


def _format_metrics_table(evaluations: Sequence[EvaluationMetrics]) -> str:
    lines: list[str] = []
    header = (
        f"{'System':<28} | {'Overall F1':>10} | {'Reward':>8} | "
        f"{'1-Hop (F1 / n_s)':>16} | {'2-Hop (F1 / n_s)':>16} | {'3-Hop (F1 / n_s)':>16}"
    )
    sep = "-" * len(header)
    lines.append(sep)
    lines.append(header)
    lines.append(sep)

    for ev in evaluations:
        h1 = ev.by_hop.get(1)
        h2 = ev.by_hop.get(2)
        h3 = ev.by_hop.get(3)
        c1 = f"{h1.mean_f1:.2f} / {h1.mean_searches:.2f}" if h1 else "n/a"
        c2 = f"{h2.mean_f1:.2f} / {h2.mean_searches:.2f}" if h2 else "n/a"
        c3 = f"{h3.mean_f1:.2f} / {h3.mean_searches:.2f}" if h3 else "n/a"
        lines.append(
            f"{ev.label:<28} | {ev.overall_f1:>10.4f} | {ev.overall_reward:>8.4f} | "
            f"{c1:>16} | {c2:>16} | {c3:>16}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {val}")
    return val


def _unit_interval_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise argparse.ArgumentTypeError(f"Expected finite float in (0, 1], got {raw!r}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl_memory_forager",
        description=(
            "Adaptive Multi-Turn Foraging Over Hierarchical Episodic Memory: "
            "compare fixed single-turn RAG vs GRPO-trained multi-turn foraging."
        ),
    )
    parser.add_argument("--iterations", type=_positive_int, default=30, help="Outer GRPO training iterations (>= 1).")
    parser.add_argument("--group-size", type=_positive_int, default=12, help="Sampled trajectories per prompt group (>= 1).")
    parser.add_argument("--chunk-budget", type=_positive_int, default=4, help="Utterance budget B per chunk c_i (>= 1).")
    parser.add_argument("--rho", type=_unit_interval_float, default=0.30, help="Cosine threshold rho in (0, 1] for M_episode clustering.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Enable live stdlib urllib HTTP calls if OPENAI_API_KEY or ANTHROPIC_API_KEY+ANTHROPIC_MODEL is set.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    adapter = LLMAdapter(use_live=True if args.live_llm else False)
    dataset = build_multihop_benchmark(
        chunk_budget=args.chunk_budget,
        episode_similarity_threshold=args.rho,
        llm_adapter=adapter,
    )
    store = dataset.memory_store
    reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)

    single_turn_eval = evaluate_policy(
        memory_store=store,
        queries=dataset.eval_queries,
        reward_config=reward_cfg,
        single_turn_baseline=True,
        label="Single-Turn Fixed RAG",
    )

    untrained_eval = evaluate_policy(
        memory_store=store,
        queries=dataset.eval_queries,
        policy=ActionPolicy(),
        reward_config=reward_cfg,
        greedy=False,
        seed=args.seed,
        label="Untrained Policy (theta_0)",
    )

    grpo_cfg = GRPOConfig(
        group_size=args.group_size,
        iterations=args.iterations,
        seed=args.seed,
    )
    trainer = GRPOTrainer(
        memory_store=store,
        reward_config=reward_cfg,
        grpo_config=grpo_cfg,
    )
    trained_policy, history = trainer.train(dataset.train_queries)

    trained_eval = evaluate_policy(
        memory_store=store,
        queries=dataset.eval_queries,
        policy=trained_policy,
        reward_config=reward_cfg,
        greedy=True,
        seed=args.seed,
        label="GRPO Adaptive Forager",
    )

    boundary_dups = sum(1 for c in store.chunks if c.boundary_turn_id is not None)

    if args.json:
        payload = {
            "provider": adapter.active_provider,
            "memory_tiers": {
                "chunks": len(store.chunks),
                "boundary_duplicates": boundary_dups,
                "traces": len(store.traces),
                "episodes": len(store.episodes),
            },
            "training": {
                "initial_reward": history[0].mean_reward if history else 0.0,
                "final_reward": history[-1].mean_reward if history else 0.0,
                "final_f1": history[-1].mean_f1 if history else 0.0,
            },
            "evaluation": {
                ev.label: {
                    "overall_f1": ev.overall_f1,
                    "overall_reward": ev.overall_reward,
                    "overall_searches": ev.overall_searches,
                    "by_hop": {
                        str(h): {
                            "mean_f1": hm.mean_f1,
                            "mean_searches": hm.mean_searches,
                            "mean_redundant_searches": hm.mean_redundant_searches,
                        }
                        for h, hm in ev.by_hop.items()
                    },
                }
                for ev in (single_turn_eval, untrained_eval, trained_eval)
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== Adaptive Multi-Turn Foraging Over Hierarchical Episodic Memory ===")
    print(f"Adapter Mode : {adapter.active_provider}")
    print(
        f"Memory Store : |M_chunk|={len(store.chunks)} (boundary overlaps={boundary_dups}), "
        f"|M_trace|={len(store.traces)}, |M_episode|={len(store.episodes)} (rho={args.rho:.2f})"
    )
    if history:
        first = history[0]
        mid = history[len(history) // 2]
        last = history[-1]
        print("\nGRPO Training Progression (18 train queries, group_size=" f"{args.group_size}):")
        for st in (first, mid, last):
            print(
                f"  Iter {st.iteration:>2d}/{args.iterations} | "
                f"Reward={st.mean_reward:>6.3f} | F1={st.mean_f1:.3f} | "
                f"Searches={st.mean_searches:.2f} | Abstain={st.abstention_rate:.2%} | "
                f"Redundant={st.redundancy_rate:.2%} | MemBonus={st.consolidation_bonus_rate:.2%}"
            )

    print("\nHeld-Out Multi-Hop Benchmark (12 unseen 1/2/3-hop queries):")
    print(_format_metrics_table([single_turn_eval, untrained_eval, trained_eval]))

    # Display an example 3-hop trajectory from the trained policy
    three_hop_examples = [
        (q, t)
        for q, t in zip(dataset.eval_queries, trained_eval.trajectories)
        if q.hops == 3
    ]
    if three_hop_examples:
        sample_q, sample_traj = three_hop_examples[0]
        print(f"\nSample 3-Hop Adaptive Trajectory: {sample_q.question}")
        print(f"Expected Chain: {' -> '.join(sample_q.chain)}")
        search_idx = 0
        for step in sample_traj.steps:
            if step.action.kind == "search":
                search_idx += 1
                print(
                    f"  [Turn {step.step_index + 1}] {step.action_tag} "
                    f"(|Delta_{search_idx}|={len(step.new_evidence_ids)}, |E|={step.cumulative_evidence_count})"
                )
            else:
                print(f"  [Turn {step.step_index + 1}] {step.action_tag}")
        if sample_traj.reward is not None:
            print(
                f"  Grounded Chunks: {sample_traj.grounded_chunk_ids} | "
                f"Predicted='{sample_traj.predicted_answer}' (Gold='{sample_q.answer}') | "
                f"F1={sample_traj.reward.r_f1:.2f}, R={sample_traj.reward.total_reward:.2f}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
