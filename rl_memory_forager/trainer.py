"""Group-Relative Policy Optimization (GRPO) trainer and multi-hop benchmark.

Optimizes an ActionPolicy over sampled trajectory groups using group-normalized
advantages, clipped importance ratios, KL regularization toward a reference
policy, and per-parameter Adam updates across 1-hop, 2-hop, and 3-hop synthetic
conversational QA episodes.
"""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Sequence

from .forager import (
    ActionPolicy,
    ForagingEnvironment,
    TrajectoryResult,
    run_single_turn_baseline,
)
from .llm_adapter import LLMAdapter
from .memory import HierarchicalMemoryStore
from .rewards import RewardConfig


@dataclasses.dataclass(frozen=True)
class BenchmarkQuery:
    """Multi-hop conversational QA benchmark item."""

    query_id: str
    hops: int
    question: str
    answer: str
    seed_entity: str
    chain: tuple[str, ...]


@dataclasses.dataclass
class BenchmarkDataset:
    """Three-tier memory store paired with train and held-out 1/2/3-hop queries."""

    dialogue_turns: list[tuple[str, str]]
    memory_store: HierarchicalMemoryStore
    train_queries: list[BenchmarkQuery]
    eval_queries: list[BenchmarkQuery]


@dataclasses.dataclass(frozen=True)
class HopMetrics:
    """Aggregated performance for a single hop complexity tier."""

    hops: int
    count: int
    mean_f1: float
    mean_reward: float
    mean_searches: float
    mean_redundant_searches: float
    abstention_rate: float
    consolidation_rate: float


@dataclasses.dataclass(frozen=True)
class EvaluationMetrics:
    """Overall and per-hop foraging evaluation metrics."""

    label: str
    overall_f1: float
    overall_reward: float
    overall_searches: float
    overall_redundant_searches: float
    abstention_rate: float
    by_hop: dict[int, HopMetrics]
    trajectories: list[TrajectoryResult]


@dataclasses.dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for Group-Relative Policy Optimization."""

    group_size: int = 12
    iterations: int = 30
    inner_epochs: int = 3
    learning_rate: float = 0.08
    clip_eps: float = 0.25
    kl_beta: float = 0.008
    temperature: float = 1.0
    max_turns: int = 9
    seed: int = 42

    def __post_init__(self) -> None:
        for name, min_val in (
            ("group_size", 1),
            ("iterations", 1),
            ("inner_epochs", 1),
            ("max_turns", 2),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"{name} must be an int, got {type(val).__name__}")
            if val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        for name, positive_strict, max_val in (
            ("learning_rate", True, 100.0),
            ("clip_eps", True, 1.0),
            ("kl_beta", False, 1e4),
            ("temperature", True, 1e4),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{name} must be finite, got {val!r}")
            if positive_strict and fval <= 0.0:
                raise ValueError(f"{name} must be > 0.0, got {fval}")
            if not positive_strict and fval < 0.0:
                raise ValueError(f"{name} must be >= 0.0, got {fval}")
            if fval > max_val:
                raise ValueError(f"{name} must be <= {max_val}, got {fval}")


@dataclasses.dataclass(frozen=True)
class TrainingIterationStats:
    """Telemetry recorded at each outer GRPO iteration."""

    iteration: int
    mean_reward: float
    mean_f1: float
    mean_searches: float
    abstention_rate: float
    redundancy_rate: float
    consolidation_bonus_rate: float


_ECOSYSTEM_SPECS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # (service, region, vault, cipher, node, port)
    ("Service-Atlas", "eu-north-2", "Vault-Emerald", "ChaCha20-Poly1305", "Node-Titan", "9443"),
    ("Service-Helios", "us-west-4", "Vault-Cobalt", "AES-256-GCM", "Node-Hyperion", "8851"),
    ("Service-Borealis", "ap-south-1", "Vault-Amber", "Camellia-256", "Node-Phoebe", "7620"),
    ("Service-Zephyr", "ca-central-3", "Vault-Obsidian", "Twofish-256", "Node-Rhea", "9184"),
    ("Service-Orion", "sa-east-2", "Vault-Garnet", "Serpent-GCM", "Node-Dione", "8310"),
    ("Service-Nimbus", "eu-west-6", "Vault-Topaz", "ARIA-256-CTR", "Node-Tethys", "7905"),
    # Held-out evaluation ecosystems (unseen during GRPO training)
    ("Service-Vega", "ap-east-5", "Vault-Quartz", "Salsa20-Poly1305", "Node-Mimas", "9512"),
    ("Service-Kronos", "us-central-7", "Vault-Sapphire", "XChaCha20-GCM", "Node-Enceladus", "8640"),
    ("Service-Solis", "me-south-3", "Vault-Onyx", "Threefish-512", "Node-Iapetus", "7490"),
    ("Service-Aegis", "af-south-2", "Vault-Beryl", "KUZNYECHIK-CTR", "Node-Oberon", "9275"),
)


def build_multihop_benchmark(
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.30,
    llm_adapter: LLMAdapter | None = None,
) -> BenchmarkDataset:
    """Construct a deterministic 52-turn multi-session dialogue and 1/2/3-hop QA benchmark.

    Facts for each service ecosystem are dispersed across three distant dialogue
    phases separated by 15-20 turns, with cross-chunk pronoun co-references
    (``Its state persistence...``) crossing chunk boundaries.
    """
    adapter = llm_adapter if llm_adapter is not None else LLMAdapter(use_live=False)
    turns: list[tuple[str, str]] = [
        ("Alice", "Good morning, let's audit the production fleet architecture."),
    ]

    # Phase 1: Regional deployments & pronoun-linked vault bindings (crosses chunk boundaries)
    for svc, region, vault, _cipher, _node, _port in _ECOSYSTEM_SPECS:
        turns.append(("Alice", f"We deployed {svc} in cloud region {region}."))
        turns.append(("Bob", f"Its state persistence is routed to storage vault {vault}."))

    turns.append(("Carol", "Next, let's review the storage security and replication layer."))

    # Phase 2: Shifted order 20+ turns later for storage vault ciphers & failover nodes
    shifted_phase2 = list(_ECOSYSTEM_SPECS[3:]) + list(_ECOSYSTEM_SPECS[:3])
    for _svc, _region, vault, cipher, node, _port in shifted_phase2:
        turns.append(("Carol", f"Storage vault {vault} enforces encryption cipher {cipher}."))
        turns.append(("Dan", f"Storage vault {vault} replicates snapshots to failover node {node}."))

    # Phase 3: Reversed order 20+ turns later for failover node telemetry ports
    for _svc, _region, _vault, _cipher, node, port in reversed(_ECOSYSTEM_SPECS):
        turns.append(("Alice", f"Failover node {node} transmits telemetry on port {port}."))

    store = HierarchicalMemoryStore.from_dialogue(
        turns=turns,
        chunk_budget=chunk_budget,
        budget_mode="utterances",
        duplicate_boundary=True,
        episode_similarity_threshold=episode_similarity_threshold,
        llm_adapter=adapter,
    )

    train_queries: list[BenchmarkQuery] = []
    eval_queries: list[BenchmarkQuery] = []

    for idx, (svc, region, vault, cipher, node, port) in enumerate(_ECOSYSTEM_SPECS):
        target_list = train_queries if idx < 6 else eval_queries
        prefix = "train" if idx < 6 else "eval"

        target_list.append(
            BenchmarkQuery(
                query_id=f"{prefix}_{idx}_1hop",
                hops=1,
                question=f"What cloud region hosts {svc}?",
                answer=region,
                seed_entity=svc,
                chain=(svc, region),
            )
        )
        target_list.append(
            BenchmarkQuery(
                query_id=f"{prefix}_{idx}_2hop",
                hops=2,
                question=f"What encryption cipher is enforced by the storage vault persisting {svc}?",
                answer=cipher,
                seed_entity=svc,
                chain=(svc, vault, cipher),
            )
        )
        target_list.append(
            BenchmarkQuery(
                query_id=f"{prefix}_{idx}_3hop",
                hops=3,
                question=f"What telemetry port is used by the failover node of the storage vault persisting {svc}?",
                answer=port,
                seed_entity=svc,
                chain=(svc, vault, node, port),
            )
        )

    return BenchmarkDataset(
        dialogue_turns=turns,
        memory_store=store,
        train_queries=train_queries,
        eval_queries=eval_queries,
    )


class _AdamMatrixState:
    """Pure-Python Adam first/second moment accumulator for a 2D parameter matrix."""

    def __init__(self, rows: int, cols: int, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.rows = rows
        self.cols = cols
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [[0.0] * cols for _ in range(rows)]
        self.v = [[0.0] * cols for _ in range(rows)]
        self.step_count = 0

    def step_ascent(self, weights: list[list[float]], grads: list[list[float]], lr: float) -> None:
        self.step_count += 1
        b1_corr = 1.0 - (self.beta1 ** self.step_count)
        b2_corr = 1.0 - (self.beta2 ** self.step_count)

        for r in range(self.rows):
            for c in range(self.cols):
                g = grads[r][c]
                self.m[r][c] = self.beta1 * self.m[r][c] + (1.0 - self.beta1) * g
                self.v[r][c] = self.beta2 * self.v[r][c] + (1.0 - self.beta2) * (g * g)
                m_hat = self.m[r][c] / b1_corr
                v_hat = self.v[r][c] / b2_corr
                weights[r][c] += lr * m_hat / (math.sqrt(v_hat) + self.eps)


class GRPOTrainer:
    """Group-Relative Policy Optimization trainer for adaptive multi-turn foraging."""

    def __init__(
        self,
        memory_store: HierarchicalMemoryStore,
        reward_config: RewardConfig | None = None,
        grpo_config: GRPOConfig | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.reward_config = reward_config if reward_config is not None else RewardConfig()
        self.config = grpo_config if grpo_config is not None else GRPOConfig()

    def train(
        self,
        queries: Sequence[BenchmarkQuery],
        initial_policy: ActionPolicy | None = None,
    ) -> tuple[ActionPolicy, list[TrainingIterationStats]]:
        """Train an ActionPolicy via GRPO over multi-hop conversational queries."""
        policy = initial_policy.clone() if initial_policy is not None else ActionPolicy()
        ref_policy = policy.clone()
        rng = random.Random(self.config.seed)
        env = ForagingEnvironment(
            memory_store=self.memory_store,
            max_turns=self.config.max_turns,
            llm_adapter=LLMAdapter(use_live=False),
        )

        adam_action = _AdamMatrixState(ActionPolicy.NUM_ACTIONS, ForagingEnvironment.STATE_DIM)
        adam_query = _AdamMatrixState(ActionPolicy.NUM_QUERY_MODES, ForagingEnvironment.QUERY_DIM)
        history: list[TrainingIterationStats] = []

        for iteration in range(1, self.config.iterations + 1):
            old_policy = policy.clone()
            sampled_groups: list[tuple[TrajectoryResult, float]] = []

            all_rewards: list[float] = []
            all_f1s: list[float] = []
            all_searches: list[int] = []
            abstain_count = 0
            redundant_traj_count = 0
            consolidation_bonus_count = 0

            for q in queries:
                group: list[TrajectoryResult] = []
                for _ in range(self.config.group_size):
                    traj = old_policy.rollout(
                        env=env,
                        question=q.question,
                        ground_truth=q.answer,
                        reward_config=self.reward_config,
                        rng=rng,
                        greedy=False,
                        temperature=self.config.temperature,
                    )
                    group.append(traj)

                rewards = [
                    t.reward.total_reward if t.reward is not None else 0.0
                    for t in group
                ]
                mean_r = sum(rewards) / len(rewards)
                var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
                std_r = math.sqrt(var_r)

                for traj, r_val in zip(group, rewards):
                    adv = ((r_val - mean_r) / (std_r + 1e-6)) if std_r > 1e-8 else 0.0
                    sampled_groups.append((traj, adv))

                    all_rewards.append(r_val)
                    assert traj.reward is not None
                    all_f1s.append(traj.reward.r_f1)
                    all_searches.append(traj.num_searches)
                    if traj.num_searches == 0:
                        abstain_count += 1
                    if traj.reward.num_redundant_searches > 0:
                        redundant_traj_count += 1
                    if traj.reward.consolidation_bonus > 0.0:
                        consolidation_bonus_count += 1

            total_trajs = max(1, len(sampled_groups))
            for _epoch in range(self.config.inner_epochs):
                grad_a = [
                    [0.0] * ForagingEnvironment.STATE_DIM
                    for _ in range(ActionPolicy.NUM_ACTIONS)
                ]
                grad_q = [
                    [0.0] * ForagingEnvironment.QUERY_DIM
                    for _ in range(ActionPolicy.NUM_QUERY_MODES)
                ]

                for traj, adv in sampled_groups:
                    num_steps = max(1, len(traj.steps))
                    scale = 1.0 / (total_trajs * num_steps)

                    for step in traj.steps:
                        new_logp, _kl, g_lp_a, g_kl_a, g_lp_q, g_kl_q = policy.step_gradients(
                            step, ref_policy
                        )
                        log_ratio = max(-8.0, min(8.0, new_logp - step.log_prob))
                        ratio = math.exp(log_ratio)

                        clipped = (adv > 0.0 and ratio > (1.0 + self.config.clip_eps)) or (
                            adv < 0.0 and ratio < (1.0 - self.config.clip_eps)
                        )
                        surr_coeff = 0.0 if clipped else (ratio * adv)

                        for k in range(ActionPolicy.NUM_ACTIONS):
                            for d in range(ForagingEnvironment.STATE_DIM):
                                grad_a[k][d] += scale * (
                                    surr_coeff * g_lp_a[k][d] - self.config.kl_beta * g_kl_a[k][d]
                                )

                        if step.query_mode_idx is not None:
                            for m in range(ActionPolicy.NUM_QUERY_MODES):
                                for d in range(ForagingEnvironment.QUERY_DIM):
                                    grad_q[m][d] += scale * (
                                        surr_coeff * g_lp_q[m][d] - self.config.kl_beta * g_kl_q[m][d]
                                    )

                adam_action.step_ascent(policy.action_weights, grad_a, lr=self.config.learning_rate)
                adam_query.step_ascent(policy.query_weights, grad_q, lr=self.config.learning_rate)

            history.append(
                TrainingIterationStats(
                    iteration=iteration,
                    mean_reward=round(sum(all_rewards) / total_trajs, 4),
                    mean_f1=round(sum(all_f1s) / total_trajs, 4),
                    mean_searches=round(sum(all_searches) / total_trajs, 4),
                    abstention_rate=round(abstain_count / total_trajs, 4),
                    redundancy_rate=round(redundant_traj_count / total_trajs, 4),
                    consolidation_bonus_rate=round(consolidation_bonus_count / total_trajs, 4),
                )
            )

        return policy, history


def _summarize_trajectories(
    label: str,
    queries: Sequence[BenchmarkQuery],
    trajectories: list[TrajectoryResult],
) -> EvaluationMetrics:
    by_hop_buckets: dict[int, list[TrajectoryResult]] = {}
    for q, traj in zip(queries, trajectories):
        by_hop_buckets.setdefault(q.hops, []).append(traj)

    hop_summaries: dict[int, HopMetrics] = {}
    for hop in sorted(by_hop_buckets):
        bucket = by_hop_buckets[hop]
        n = len(bucket)
        hop_summaries[hop] = HopMetrics(
            hops=hop,
            count=n,
            mean_f1=round(sum((t.reward.r_f1 if t.reward else 0.0) for t in bucket) / n, 4),
            mean_reward=round(sum((t.reward.total_reward if t.reward else 0.0) for t in bucket) / n, 4),
            mean_searches=round(sum(t.num_searches for t in bucket) / n, 4),
            mean_redundant_searches=round(
                sum((t.reward.num_redundant_searches if t.reward else 0) for t in bucket) / n,
                4,
            ),
            abstention_rate=round(sum(1 for t in bucket if t.num_searches == 0) / n, 4),
            consolidation_rate=round(
                sum((t.reward.r_mem if t.reward else 0) for t in bucket) / n,
                4,
            ),
        )

    total_n = max(1, len(trajectories))
    return EvaluationMetrics(
        label=label,
        overall_f1=round(
            sum((t.reward.r_f1 if t.reward else 0.0) for t in trajectories) / total_n,
            4,
        ),
        overall_reward=round(
            sum((t.reward.total_reward if t.reward else 0.0) for t in trajectories) / total_n,
            4,
        ),
        overall_searches=round(sum(t.num_searches for t in trajectories) / total_n, 4),
        overall_redundant_searches=round(
            sum((t.reward.num_redundant_searches if t.reward else 0) for t in trajectories) / total_n,
            4,
        ),
        abstention_rate=round(sum(1 for t in trajectories if t.num_searches == 0) / total_n, 4),
        by_hop=hop_summaries,
        trajectories=trajectories,
    )


def evaluate_policy(
    memory_store: HierarchicalMemoryStore,
    queries: Sequence[BenchmarkQuery],
    policy: ActionPolicy | None = None,
    reward_config: RewardConfig | None = None,
    greedy: bool = True,
    single_turn_baseline: bool = False,
    max_turns: int = 9,
    seed: int = 123,
    label: str = "policy",
) -> EvaluationMetrics:
    """Evaluate either the single-turn retrieval baseline or a multi-turn ActionPolicy."""
    cfg = reward_config if reward_config is not None else RewardConfig()
    trajectories: list[TrajectoryResult] = []

    if single_turn_baseline:
        for q in queries:
            trajectories.append(
                run_single_turn_baseline(
                    memory_store=memory_store,
                    question=q.question,
                    ground_truth=q.answer,
                    reward_config=cfg,
                    top_k=2,
                )
            )
        return _summarize_trajectories(label=label, queries=queries, trajectories=trajectories)

    active_policy = policy if policy is not None else ActionPolicy()
    rng = random.Random(seed)
    env = ForagingEnvironment(memory_store=memory_store, max_turns=max_turns)

    for q in queries:
        trajectories.append(
            active_policy.rollout(
                env=env,
                question=q.question,
                ground_truth=q.answer,
                reward_config=cfg,
                rng=rng,
                greedy=greedy,
            )
        )
    return _summarize_trajectories(label=label, queries=queries, trajectories=trajectories)
