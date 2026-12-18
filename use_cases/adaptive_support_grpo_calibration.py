"""Use Case 3: Adaptive GRPO Policy Calibration & Warm-Start Tenant Onboarding.

Calibrates multi-turn foraging policies offline via ``GRPOTrainer`` over a
two-wave multi-tenant SaaS support operations handbook (Tenant -> SLA Plan,
Compute Cluster -> Escalation Queue -> Hotfix Remediation Ticket) and executes
a production curriculum-calibration workflow covering:

1. **Wave 1 — Tier-1 SLA Lookup Calibration**: Trains ``strict_sla_grpo`` (full
   shaped reward: abstention ``lambda_1``, marginal-gain redundancy ``lambda_2``,
   consolidation bonus ``lambda_3``) on Wave 1 tenants' 1-hop Tier-1 SLA lookup
   tickets under a fast-path 4-turn SLA budget (``wave1_max_turns=4``), learning
   the ``<search> -> <memory> -> <answer>`` cycle without exposure to 2/3-hop
   escalations.
2. **Wave 2 — Warm-Start Multi-Hop Escalation Onboarding (Wave 1 -> Wave 2)**:
   Adapts the calibrated ``strict_sla_grpo`` policy via
   ``GRPOTrainer.train(..., initial_policy=strict_policy)`` onto newly onboarded
   Wave 2 enterprise tenants' 2-hop and 3-hop escalation tickets (``max_turns=9``),
   measuring pre-vs-post warm-start F1 gain on both Wave 2 escalations and
   strictly disjoint held-out 1/2/3-hop tickets while verifying zero catastrophic
   forgetting on Wave 1 Tier-1 lookups.
3. **Competing SLA Regime & Serving Baselines**: Runs an apples-to-apples
   two-wave ``unshaped_terminal_grpo`` ablation (``lambda_1=lambda_2=lambda_3=0``)
   comparing training redundancy and held-out accuracy, alongside
   ``Single-Turn Fixed RAG`` and the zero-weight stochastic initial policy
   ``theta_0`` on strictly disjoint unseen 1/2/3-hop tickets.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_memory_forager import (
    ActionPolicy,
    BenchmarkQuery,
    GRPOConfig,
    GRPOTrainer,
    HierarchicalMemoryStore,
    LLMAdapter,
    RewardConfig,
    TrainingIterationStats,
    evaluate_policy,
)

from ._common import (
    MAX_KL_BETA,
    MAX_LEARNING_RATE,
    MAX_REWARD_MAGNITUDE,
    clamp01,
    require_finite_float,
    require_int,
    require_nonempty_str,
    require_sequence_not_str_mapping,
    validate_action_policy,
    validate_reward_config,
)

USE_CASE_SLUG = "adaptive_support_grpo_calibration"
USE_CASE_TITLE = "Adaptive GRPO Policy Calibration & Warm-Start Tenant Onboarding"
USE_CASE_SUMMARY = (
    "Calibrates strict-SLA vs. unshaped terminal-F1 GRPO policies on Wave 1 "
    "Tier-1 lookups, warm-starts via initial_policy onto Wave 2 multi-hop "
    "escalations with measurable F1 gain and zero Wave-1 forgetting, and "
    "validates exact 1/2/3-hop adaptive depth on strictly disjoint held-out tickets."
)


@dataclasses.dataclass(frozen=True)
class SupportRoutingSpec:
    """Ground-truth multi-tier enterprise support routing specification."""

    tenant: str
    support_plan: str
    host_cluster: str
    escalation_queue: str
    remediation_ticket: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenant", require_nonempty_str(self.tenant, "tenant"))
        object.__setattr__(
            self, "support_plan", require_nonempty_str(self.support_plan, "support_plan")
        )
        object.__setattr__(
            self, "host_cluster", require_nonempty_str(self.host_cluster, "host_cluster")
        )
        object.__setattr__(
            self,
            "escalation_queue",
            require_nonempty_str(self.escalation_queue, "escalation_queue"),
        )
        object.__setattr__(
            self,
            "remediation_ticket",
            require_nonempty_str(self.remediation_ticket, "remediation_ticket"),
        )


@dataclasses.dataclass
class SupportDeskDataset:
    """Multi-wave support handbook store paired with disjoint Wave 1, Wave 2, and held-out tickets."""

    specs: list[SupportRoutingSpec]
    dialogue_turns: list[tuple[str, str]]
    memory_store: HierarchicalMemoryStore
    train_queries: list[BenchmarkQuery]
    eval_queries: list[BenchmarkQuery]
    wave2_queries: list[BenchmarkQuery] = dataclasses.field(default_factory=list)


DEFAULT_SUPPORT_SPECS: tuple[SupportRoutingSpec, ...] = (
    # Wave 1 base Tier-1 onboarding tenants (3 accounts -> 3 1-hop SLA lookup tickets)
    SupportRoutingSpec("Tenant-Kestrel", "gold-sla", "Cluster-Cedar", "Quill-Desk", "9041"),
    SupportRoutingSpec("Tenant-Lark", "silver-pro", "Cluster-Birch", "Spire-Ops", "9182"),
    SupportRoutingSpec("Tenant-Osprey", "bronze-std", "Cluster-Maple", "Flint-SRE", "9273"),
    # Wave 2 multi-hop escalation onboarding tenants (3 accounts -> 6 2/3-hop escalation tickets)
    SupportRoutingSpec("Tenant-Merlin", "amber-plus", "Cluster-Alder", "Cairn-Net", "9310"),
    SupportRoutingSpec("Tenant-Goshawk", "platinum-vip", "Cluster-Willow", "Crest-Core", "9612"),
    SupportRoutingSpec("Tenant-Swift", "obsidian-max", "Cluster-Hazel", "Hearth-Guard", "9728"),
    # Strictly disjoint held-out evaluation tenants (3 accounts -> 9 unseen 1/2/3-hop eval tickets)
    SupportRoutingSpec("Tenant-Peregrine", "cobalt-ent", "Cluster-Rowan", "Anvil-Bridge", "9364"),
    SupportRoutingSpec("Tenant-Harrier", "crimson-gov", "Cluster-Linden", "Loom-Watch", "9455"),
    SupportRoutingSpec("Tenant-Falcon", "emerald-sec", "Cluster-Aspen", "Forge-Signal", "9546"),
)


def _validate_specs(
    specs: Sequence[SupportRoutingSpec],
    train_count: int,
    warm_start_count: int,
) -> list[SupportRoutingSpec]:
    seq = require_sequence_not_str_mapping(specs, "specs")
    if len(seq) < 2:
        raise ValueError("specs must contain at least 2 entries for disjoint train and eval splits")
    require_int(train_count, "train_count", min_value=1, max_value=len(seq) - 1)
    require_int(
        warm_start_count,
        "warm_start_count",
        min_value=0,
        max_value=len(seq) - train_count - 1,
    )

    seen_tenants: set[str] = set()
    seen_clusters: set[str] = set()
    seen_queues: set[str] = set()
    seen_tickets: set[str] = set()
    copied: list[SupportRoutingSpec] = []

    for idx, item in enumerate(seq):
        if not isinstance(item, SupportRoutingSpec):
            raise TypeError(f"specs[{idx}] must be SupportRoutingSpec, got {type(item).__name__}")
        norm_tenant = item.tenant.strip().lower()
        norm_cluster = item.host_cluster.strip().lower()
        norm_queue = item.escalation_queue.strip().lower()
        norm_ticket = item.remediation_ticket.strip().lower()
        if norm_tenant in seen_tenants:
            raise ValueError(f"Duplicate tenant detected: {item.tenant.strip()!r}")
        if norm_cluster in seen_clusters:
            raise ValueError(f"Duplicate host_cluster detected: {item.host_cluster.strip()!r}")
        if norm_queue in seen_queues:
            raise ValueError(
                f"Duplicate escalation_queue detected: {item.escalation_queue.strip()!r}"
            )
        if norm_ticket in seen_tickets:
            raise ValueError(
                f"Duplicate remediation_ticket detected: {item.remediation_ticket.strip()!r}"
            )
        seen_tenants.add(norm_tenant)
        seen_clusters.add(norm_cluster)
        seen_queues.add(norm_queue)
        seen_tickets.add(norm_ticket)
        copied.append(
            SupportRoutingSpec(
                tenant=item.tenant,
                support_plan=item.support_plan,
                host_cluster=item.host_cluster,
                escalation_queue=item.escalation_queue,
                remediation_ticket=item.remediation_ticket,
            )
        )
    return copied


def _validate_benchmark_queries(
    queries: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[BenchmarkQuery]:
    seq = require_sequence_not_str_mapping(queries, name, allow_empty=allow_empty)
    seen_ids: set[str] = set()
    validated: list[BenchmarkQuery] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, BenchmarkQuery):
            raise TypeError(
                f"{name}[{idx}] must be BenchmarkQuery, got {type(item).__name__}"
            )
        qid = require_nonempty_str(item.query_id, f"{name}[{idx}].query_id")
        qid_key = qid.lower()
        if qid_key in seen_ids:
            raise ValueError(f"Duplicate query_id detected in {name}: {qid!r}")
        seen_ids.add(qid_key)
        hops = require_int(item.hops, f"{name}[{idx}].hops", min_value=1)
        question = require_nonempty_str(item.question, f"{name}[{idx}].question")
        answer = require_nonempty_str(item.answer, f"{name}[{idx}].answer")
        chain_val = (
            tuple(item.chain)
            if isinstance(item.chain, Sequence)
            and not isinstance(item.chain, (str, bytes, bytearray))
            else ()
        )
        validated.append(
            BenchmarkQuery(
                query_id=qid,
                hops=hops,
                question=question,
                answer=answer,
                seed_entity=item.seed_entity if isinstance(item.seed_entity, str) else "",
                chain=chain_val,
            )
        )
    return validated


def _validate_dataset(
    dataset: Any,
    *,
    require_train: bool = False,
    require_eval: bool = False,
) -> tuple[list[BenchmarkQuery], list[BenchmarkQuery], list[BenchmarkQuery]]:
    if not isinstance(dataset, SupportDeskDataset):
        raise TypeError(f"dataset must be SupportDeskDataset, got {type(dataset).__name__}")
    if not isinstance(dataset.memory_store, HierarchicalMemoryStore):
        raise TypeError(
            f"dataset.memory_store must be HierarchicalMemoryStore, "
            f"got {type(dataset.memory_store).__name__}"
        )
    train_q = _validate_benchmark_queries(
        dataset.train_queries, "dataset.train_queries", allow_empty=not require_train
    )
    wave2_q = _validate_benchmark_queries(
        dataset.wave2_queries, "dataset.wave2_queries", allow_empty=True
    )
    eval_q = _validate_benchmark_queries(
        dataset.eval_queries, "dataset.eval_queries", allow_empty=not require_eval
    )
    return train_q, wave2_q, eval_q


def _validate_training_history(
    training_history: Any,
    name: str = "training_history",
) -> list[TrainingIterationStats]:
    if training_history is None:
        return []
    seq = require_sequence_not_str_mapping(training_history, name, allow_empty=True)
    validated: list[TrainingIterationStats] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, TrainingIterationStats):
            raise TypeError(
                f"{name}[{idx}] must be TrainingIterationStats, got {type(item).__name__}"
            )
        iteration = require_int(item.iteration, f"{name}[{idx}].iteration", min_value=1)
        mean_reward = require_finite_float(
            item.mean_reward,
            f"{name}[{idx}].mean_reward",
            min_value=-MAX_REWARD_MAGNITUDE,
            max_value=MAX_REWARD_MAGNITUDE,
        )
        mean_f1 = require_finite_float(
            item.mean_f1,
            f"{name}[{idx}].mean_f1",
            min_value=0.0,
            max_value=1.0,
        )
        mean_searches = require_finite_float(
            item.mean_searches,
            f"{name}[{idx}].mean_searches",
            min_value=0.0,
            max_value=MAX_REWARD_MAGNITUDE,
        )
        abstention_rate = require_finite_float(
            item.abstention_rate,
            f"{name}[{idx}].abstention_rate",
            min_value=0.0,
            max_value=1.0,
        )
        redundancy_rate = require_finite_float(
            item.redundancy_rate,
            f"{name}[{idx}].redundancy_rate",
            min_value=0.0,
            max_value=1.0,
        )
        consolidation_bonus_rate = require_finite_float(
            item.consolidation_bonus_rate,
            f"{name}[{idx}].consolidation_bonus_rate",
            min_value=0.0,
            max_value=1.0,
        )
        validated.append(
            TrainingIterationStats(
                iteration=iteration,
                mean_reward=mean_reward,
                mean_f1=mean_f1,
                mean_searches=mean_searches,
                abstention_rate=abstention_rate,
                redundancy_rate=redundancy_rate,
                consolidation_bonus_rate=consolidation_bonus_rate,
            )
        )
    return validated


def _build_queries_for_slice(
    specs_slice: Sequence[SupportRoutingSpec],
    prefix: str,
    start_index: int,
    *,
    allowed_hops: tuple[int, ...] = (1, 2, 3),
) -> list[BenchmarkQuery]:
    out: list[BenchmarkQuery] = []
    for offset, sp in enumerate(specs_slice):
        idx = start_index + offset
        if 1 in allowed_hops:
            out.append(
                BenchmarkQuery(
                    query_id=f"{prefix}_{idx}_1hop",
                    hops=1,
                    question=f"What support plan is assigned to {sp.tenant}?",
                    answer=sp.support_plan,
                    seed_entity=sp.tenant,
                    chain=(sp.tenant, sp.support_plan),
                )
            )
        if 2 in allowed_hops:
            out.append(
                BenchmarkQuery(
                    query_id=f"{prefix}_{idx}_2hop",
                    hops=2,
                    question=(
                        "What escalation queue is routed from the compute cluster "
                        f"of {sp.tenant}?"
                    ),
                    answer=sp.escalation_queue,
                    seed_entity=sp.tenant,
                    chain=(sp.tenant, sp.host_cluster, sp.escalation_queue),
                )
            )
        if 3 in allowed_hops:
            out.append(
                BenchmarkQuery(
                    query_id=f"{prefix}_{idx}_3hop",
                    hops=3,
                    question=(
                        "What remediation ticket is tracked by the escalation queue "
                        f"of the compute cluster of {sp.tenant}?"
                    ),
                    answer=sp.remediation_ticket,
                    seed_entity=sp.tenant,
                    chain=(
                        sp.tenant,
                        sp.host_cluster,
                        sp.escalation_queue,
                        sp.remediation_ticket,
                    ),
                )
            )
    return out


def build_support_desk_dataset(
    specs: Sequence[SupportRoutingSpec] | None = None,
    *,
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.34,
    train_count: int = 3,
    warm_start_count: int | None = None,
) -> SupportDeskDataset:
    """Construct a two-wave support handbook store with disjoint Wave 1, Wave 2, and held-out splits.

    When ``warm_start_count > 0`` (default ``3`` for the built-in 9-tenant registry),
    Wave 1 holds 1-hop Tier-1 SLA lookup tickets (``train_queries``), Wave 2 holds
    newly introduced 2-hop and 3-hop escalation tickets (``wave2_queries``), and
    ``eval_queries`` holds unseen 1/2/3-hop tickets on strictly disjoint tenants.
    When ``warm_start_count == 0`` (single-wave custom splits), ``train_queries``
    includes all 1/2/3-hop tickets directly.
    """
    require_int(chunk_budget, "chunk_budget", min_value=1)
    require_finite_float(
        episode_similarity_threshold,
        "episode_similarity_threshold",
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    resolved_warm_count = (
        (3 if specs is None else 0) if warm_start_count is None else warm_start_count
    )
    active_specs = _validate_specs(
        DEFAULT_SUPPORT_SPECS if specs is None else specs,
        train_count=train_count,
        warm_start_count=resolved_warm_count,
    )

    wave1_specs = active_specs[:train_count]
    wave2_specs = active_specs[train_count : train_count + resolved_warm_count]
    eval_specs = active_specs[train_count + resolved_warm_count :]

    turns: list[tuple[str, str]] = [
        ("Alice", "Opening multi-wave enterprise support onboarding log."),
    ]
    # Session A: Wave 1 initial enterprise accounts
    for sp in wave1_specs:
        turns.append(("Alice", f"We onboarded {sp.tenant} under support plan {sp.support_plan}."))
        turns.append(("Bob", f"Its workloads run on compute cluster {sp.host_cluster}."))

    # Session B: Wave 2 newly onboarded escalation accounts (when present)
    if wave2_specs:
        turns.append(("Carol", "Next wave of enterprise accounts joined production support."))
        for sp in wave2_specs:
            turns.append(
                ("Alice", f"We onboarded {sp.tenant} under support plan {sp.support_plan}.")
            )
            turns.append(("Bob", f"Its workloads run on compute cluster {sp.host_cluster}."))

    # Session C: Regional rollout accounts (strictly held-out evaluation split)
    turns.append(("Dan", "Regional rollout accounts entered the support registry."))
    for sp in eval_specs:
        turns.append(("Alice", f"We onboarded {sp.tenant} under support plan {sp.support_plan}."))
        turns.append(("Bob", f"Its workloads run on compute cluster {sp.host_cluster}."))

    # Session D: Cluster-to-queue routing table ordered alphabetically by cluster name
    turns.append(("Carol", "Logging cluster paging routes for escalation operations."))
    for sp in sorted(active_specs, key=lambda item: item.host_cluster):
        turns.append(
            (
                "Dan",
                f"Host cluster {sp.host_cluster} routes pages to escalation queue "
                f"{sp.escalation_queue}.",
            )
        )

    # Session E: Active hotfix registry ordered ascending by remediation ticket number
    turns.append(("Alice", "Logging active hotfix numbers for assigned responders."))
    for sp in sorted(active_specs, key=lambda item: item.remediation_ticket):
        turns.append(
            (
                "Carol",
                f"Responder {sp.escalation_queue} tracks remediation ticket "
                f"{sp.remediation_ticket}.",
            )
        )

    adapter = LLMAdapter(use_live=False)
    store = HierarchicalMemoryStore.from_dialogue(
        turns=turns,
        chunk_budget=chunk_budget,
        budget_mode="utterances",
        duplicate_boundary=True,
        episode_similarity_threshold=episode_similarity_threshold,
        llm_adapter=adapter,
    )

    if wave2_specs:
        # Two-wave curriculum shift: Wave 1 = Tier-1 1-hop lookups; Wave 2 = 2/3-hop escalations
        train_queries = _build_queries_for_slice(wave1_specs, "train", 0, allowed_hops=(1,))
        wave2_queries = _build_queries_for_slice(
            wave2_specs, "wave2", train_count, allowed_hops=(2, 3)
        )
    else:
        train_queries = _build_queries_for_slice(wave1_specs, "train", 0, allowed_hops=(1, 2, 3))
        wave2_queries = []

    eval_queries = _build_queries_for_slice(
        eval_specs, "eval", train_count + resolved_warm_count, allowed_hops=(1, 2, 3)
    )

    return SupportDeskDataset(
        specs=active_specs,
        dialogue_turns=turns,
        memory_store=store,
        train_queries=train_queries,
        eval_queries=eval_queries,
        wave2_queries=wave2_queries,
    )


def train_adaptive_support_policy(
    dataset: SupportDeskDataset,
    *,
    queries: Sequence[BenchmarkQuery] | None = None,
    initial_policy: ActionPolicy | None = None,
    iterations: int = 14,
    group_size: int = 12,
    inner_epochs: int = 3,
    learning_rate: float = 0.08,
    clip_eps: float = 0.25,
    kl_beta: float = 0.008,
    max_turns: int = 9,
    seed: int = 42,
    reward_config: RewardConfig | None = None,
) -> tuple[ActionPolicy, list[TrainingIterationStats]]:
    """Train or warm-start an ``ActionPolicy`` via offline ``GRPOTrainer``."""
    train_q, _wave2_q, _eval_q = _validate_dataset(dataset, require_train=(queries is None))
    target_queries = (
        _validate_benchmark_queries(queries, "queries", allow_empty=False)
        if queries is not None
        else train_q
    )
    safe_initial = (
        validate_action_policy(initial_policy, "initial_policy")
        if initial_policy is not None
        else None
    )
    require_int(iterations, "iterations", min_value=1)
    require_int(group_size, "group_size", min_value=2)
    require_int(inner_epochs, "inner_epochs", min_value=1)
    require_finite_float(
        learning_rate,
        "learning_rate",
        min_value=0.0,
        max_value=MAX_LEARNING_RATE,
        min_exclusive=True,
    )
    require_finite_float(
        clip_eps, "clip_eps", min_value=0.0, max_value=1.0, min_exclusive=True
    )
    require_finite_float(kl_beta, "kl_beta", min_value=0.0, max_value=MAX_KL_BETA)
    require_int(max_turns, "max_turns", min_value=2)
    require_int(seed, "seed")
    cfg = validate_reward_config(reward_config)

    grpo_cfg = GRPOConfig(
        group_size=group_size,
        iterations=iterations,
        inner_epochs=inner_epochs,
        learning_rate=learning_rate,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        max_turns=max_turns,
        seed=seed,
    )
    trainer = GRPOTrainer(
        memory_store=dataset.memory_store,
        reward_config=cfg,
        grpo_config=grpo_cfg,
    )
    return trainer.train(target_queries, initial_policy=safe_initial)


def evaluate_support_desk_routing(
    dataset: SupportDeskDataset,
    trained_policy: ActionPolicy,
    *,
    max_turns: int = 9,
    seed: int = 42,
    reward_config: RewardConfig | None = None,
    training_history: Sequence[TrainingIterationStats] | None = None,
    unshaped_policy: ActionPolicy | None = None,
    unshaped_history: Sequence[TrainingIterationStats] | None = None,
    warm_start_policy: ActionPolicy | None = None,
    warm_start_history: Sequence[TrainingIterationStats] | None = None,
) -> dict[str, Any]:
    """Evaluate calibrated policies on disjoint held-out tickets vs RAG, theta_0, and ablations."""
    train_queries, wave2_queries, eval_queries = _validate_dataset(dataset, require_eval=True)
    safe_policy = validate_action_policy(trained_policy, "trained_policy")
    safe_unshaped = (
        validate_action_policy(unshaped_policy, "unshaped_policy")
        if unshaped_policy is not None
        else None
    )
    safe_warm = (
        validate_action_policy(warm_start_policy, "warm_start_policy")
        if warm_start_policy is not None
        else None
    )
    hist_list = _validate_training_history(training_history, "training_history")
    unshaped_hist_list = _validate_training_history(unshaped_history, "unshaped_history")
    warm_hist_list = _validate_training_history(warm_start_history, "warm_start_history")

    require_int(max_turns, "max_turns", min_value=2)
    require_int(seed, "seed")
    cfg = validate_reward_config(reward_config)

    grpo_eval = evaluate_policy(
        memory_store=dataset.memory_store,
        queries=eval_queries,
        policy=safe_policy.clone(),
        reward_config=cfg,
        greedy=True,
        max_turns=max_turns,
        seed=seed,
        label="Strict SLA Wave-1 Base GRPO",
    )
    rag_eval = evaluate_policy(
        memory_store=dataset.memory_store,
        queries=eval_queries,
        reward_config=cfg,
        single_turn_baseline=True,
        max_turns=max_turns,
        seed=seed,
        label="Single-Turn Fixed RAG",
    )
    untrained_eval = evaluate_policy(
        memory_store=dataset.memory_store,
        queries=eval_queries,
        policy=ActionPolicy(),
        reward_config=cfg,
        greedy=False,
        max_turns=max_turns,
        seed=seed,
        label="Untrained Policy (theta_0)",
    )

    unshaped_eval = (
        evaluate_policy(
            memory_store=dataset.memory_store,
            queries=eval_queries,
            policy=safe_unshaped.clone(),
            reward_config=cfg,
            greedy=True,
            max_turns=max_turns,
            seed=seed,
            label="Unshaped Terminal-F1 GRPO",
        )
        if safe_unshaped is not None
        else None
    )

    pre_warm_wave2_f1 = 0.0
    if wave2_queries:
        pre_w2_eval = evaluate_policy(
            memory_store=dataset.memory_store,
            queries=wave2_queries,
            policy=safe_policy.clone(),
            reward_config=cfg,
            greedy=True,
            max_turns=max_turns,
            seed=seed,
            label="Pre-Warm-Start Wave-2 Base",
        )
        pre_warm_wave2_f1 = clamp01(pre_w2_eval.overall_f1)

    warm_eval = None
    warm_wave1_retention_f1 = 0.0
    warm_wave2_f1 = 0.0
    if safe_warm is not None:
        warm_eval = evaluate_policy(
            memory_store=dataset.memory_store,
            queries=eval_queries,
            policy=safe_warm.clone(),
            reward_config=cfg,
            greedy=True,
            max_turns=max_turns,
            seed=seed,
            label="Warm-Start Wave-2 GRPO",
        )
        if train_queries:
            ret_eval = evaluate_policy(
                memory_store=dataset.memory_store,
                queries=train_queries,
                policy=safe_warm.clone(),
                reward_config=cfg,
                greedy=True,
                max_turns=max_turns,
                seed=seed,
                label="Warm-Start Wave-1 Retention",
            )
            warm_wave1_retention_f1 = clamp01(ret_eval.overall_f1)
        if wave2_queries:
            w2_eval = evaluate_policy(
                memory_store=dataset.memory_store,
                queries=wave2_queries,
                policy=safe_warm.clone(),
                reward_config=cfg,
                greedy=True,
                max_turns=max_turns,
                seed=seed,
                label="Warm-Start Wave-2 Onboarding",
            )
            warm_wave2_f1 = clamp01(w2_eval.overall_f1)

    def _multihop_mean_f1(ev_by_hop: Mapping[int, Any]) -> float:
        total_f1 = 0.0
        total_cnt = 0
        for hop, hm in sorted(ev_by_hop.items()):
            if hop >= 2:
                total_f1 = math.fsum([total_f1, hm.mean_f1 * hm.count])
                total_cnt += hm.count
        return clamp01(total_f1 / total_cnt) if total_cnt > 0 else 0.0

    # Primary serving policy is warm_eval when warm-start ran, else strict grpo_eval
    active_eval = warm_eval if warm_eval is not None else grpo_eval

    grpo_multihop_f1 = _multihop_mean_f1(active_eval.by_hop)
    rag_multihop_f1 = _multihop_mean_f1(rag_eval.by_hop)
    untrained_multihop_f1 = _multihop_mean_f1(untrained_eval.by_hop)
    pre_warm_eval_f1 = clamp01(grpo_eval.overall_f1)
    pre_warm_3hop_f1 = (
        clamp01(grpo_eval.by_hop[3].mean_f1) if 3 in grpo_eval.by_hop else 0.0
    )

    searches_1hop = active_eval.by_hop[1].mean_searches if 1 in active_eval.by_hop else 0.0
    searches_2hop = active_eval.by_hop[2].mean_searches if 2 in active_eval.by_hop else 0.0
    searches_3hop = active_eval.by_hop[3].mean_searches if 3 in active_eval.by_hop else 0.0

    # Compute monotonicity and depth gap strictly across actually present hop tiers (never phantom 0.0 tiers)
    present_hops = sorted(active_eval.by_hop.keys())
    if len(present_hops) >= 2:
        hop_depths = [active_eval.by_hop[h].mean_searches for h in present_hops]
        depth_monotonic = bool(
            all(hop_depths[i] <= hop_depths[i + 1] for i in range(len(hop_depths) - 1))
            and hop_depths[-1] > hop_depths[0]
        )
        adaptive_depth_gap = hop_depths[-1] - hop_depths[0]
    else:
        depth_monotonic = False
        adaptive_depth_gap = 0.0

    combined_strict_hist = [*hist_list, *warm_hist_list] if warm_hist_list else list(hist_list)
    train_initial_reward = combined_strict_hist[0].mean_reward if combined_strict_hist else 0.0
    train_final_reward = combined_strict_hist[-1].mean_reward if combined_strict_hist else 0.0
    strict_train_mean_red = (
        math.fsum(st.redundancy_rate for st in combined_strict_hist) / len(combined_strict_hist)
        if combined_strict_hist
        else 0.0
    )
    unshaped_train_mean_red = (
        math.fsum(st.redundancy_rate for st in unshaped_hist_list) / len(unshaped_hist_list)
        if unshaped_hist_list
        else 0.0
    )

    metrics: dict[str, Any] = {
        "grpo_overall_f1": round(clamp01(active_eval.overall_f1), 4),
        "grpo_overall_reward": round(active_eval.overall_reward, 4),
        "grpo_multihop_f1": round(grpo_multihop_f1, 4),
        "grpo_overall_searches": round(active_eval.overall_searches, 4),
        "grpo_redundant_searches": round(active_eval.overall_redundant_searches, 4),
        "grpo_abstention_rate": round(clamp01(active_eval.abstention_rate), 4),
        "strict_base_overall_f1": round(pre_warm_eval_f1, 4),
        "strict_base_overall_reward": round(grpo_eval.overall_reward, 4),
        "pre_warm_eval_f1": round(pre_warm_eval_f1, 4),
        "pre_warm_eval_3hop_f1": round(pre_warm_3hop_f1, 4),
        "pre_warm_wave2_f1": round(pre_warm_wave2_f1, 4),
        "rag_overall_f1": round(clamp01(rag_eval.overall_f1), 4),
        "rag_multihop_f1": round(rag_multihop_f1, 4),
        "untrained_overall_f1": round(clamp01(untrained_eval.overall_f1), 4),
        "untrained_overall_reward": round(untrained_eval.overall_reward, 4),
        "untrained_multihop_f1": round(untrained_multihop_f1, 4),
        "f1_gain_over_rag": round(active_eval.overall_f1 - rag_eval.overall_f1, 4),
        "multihop_f1_gain_over_rag": round(grpo_multihop_f1 - rag_multihop_f1, 4),
        "reward_gain_over_untrained": round(
            active_eval.overall_reward - untrained_eval.overall_reward, 4
        ),
        "searches_1hop": round(searches_1hop, 4),
        "searches_2hop": round(searches_2hop, 4),
        "searches_3hop": round(searches_3hop, 4),
        "adaptive_depth_gap": round(adaptive_depth_gap, 4),
        "depth_monotonic": depth_monotonic,
        "train_initial_reward": round(train_initial_reward, 4),
        "train_final_reward": round(train_final_reward, 4),
        "train_reward_gain": round(train_final_reward - train_initial_reward, 4),
        "strict_train_mean_redundancy_rate": round(strict_train_mean_red, 4),
        "num_train_queries": len(train_queries),
        "num_wave2_queries": len(wave2_queries),
        "num_eval_queries": len(eval_queries),
        "num_chunks": len(dataset.memory_store.chunks),
        "num_traces": len(dataset.memory_store.traces),
        "num_episodes": len(dataset.memory_store.episodes),
    }

    if unshaped_eval is not None:
        metrics["unshaped_overall_f1"] = round(clamp01(unshaped_eval.overall_f1), 4)
        metrics["unshaped_overall_reward"] = round(unshaped_eval.overall_reward, 4)
        metrics["unshaped_redundant_searches"] = round(
            unshaped_eval.overall_redundant_searches, 4
        )
        metrics["unshaped_train_mean_redundancy_rate"] = round(unshaped_train_mean_red, 4)
        metrics["train_redundancy_reduction_vs_unshaped"] = round(
            unshaped_train_mean_red - strict_train_mean_red, 4
        )

    if warm_eval is not None:
        warm_eval_f1 = clamp01(warm_eval.overall_f1)
        warm_3hop_f1 = clamp01(warm_eval.by_hop[3].mean_f1) if 3 in warm_eval.by_hop else 0.0
        metrics["warm_start_overall_f1"] = round(warm_eval_f1, 4)
        metrics["warm_start_eval_f1"] = round(warm_eval_f1, 4)
        metrics["warm_start_multihop_f1"] = round(_multihop_mean_f1(warm_eval.by_hop), 4)
        metrics["warm_start_3hop_f1"] = round(warm_3hop_f1, 4)
        metrics["warm_start_overall_reward"] = round(warm_eval.overall_reward, 4)
        metrics["warm_start_wave1_retention_f1"] = round(warm_wave1_retention_f1, 4)
        metrics["warm_start_wave2_f1"] = round(warm_wave2_f1, 4)
        metrics["warm_start_eval_f1_gain"] = round(warm_eval_f1 - pre_warm_eval_f1, 4)
        metrics["warm_start_3hop_f1_gain"] = round(warm_3hop_f1 - pre_warm_3hop_f1, 4)
        metrics["warm_start_wave2_f1_gain"] = round(warm_wave2_f1 - pre_warm_wave2_f1, 4)

    def _serialize_eval(ev: Any) -> dict[str, Any]:
        return {
            "label": ev.label,
            "overall_f1": round(clamp01(ev.overall_f1), 4),
            "overall_reward": round(ev.overall_reward, 4),
            "overall_searches": round(ev.overall_searches, 4),
            "overall_redundant_searches": round(ev.overall_redundant_searches, 4),
            "abstention_rate": round(clamp01(ev.abstention_rate), 4),
            "by_hop": {
                str(hop): {
                    "count": hm.count,
                    "mean_f1": round(clamp01(hm.mean_f1), 4),
                    "mean_reward": round(hm.mean_reward, 4),
                    "mean_searches": round(hm.mean_searches, 4),
                    "mean_redundant_searches": round(hm.mean_redundant_searches, 4),
                    "abstention_rate": round(clamp01(hm.abstention_rate), 4),
                    "consolidation_rate": round(clamp01(hm.consolidation_rate), 4),
                }
                for hop, hm in sorted(ev.by_hop.items())
            },
        }

    def _serialize_history(hist: Sequence[TrainingIterationStats]) -> list[dict[str, Any]]:
        return [
            {
                "iteration": st.iteration,
                "mean_reward": st.mean_reward,
                "mean_f1": st.mean_f1,
                "mean_searches": st.mean_searches,
                "abstention_rate": st.abstention_rate,
                "redundancy_rate": st.redundancy_rate,
                "consolidation_bonus_rate": st.consolidation_bonus_rate,
            }
            for st in hist
        ]

    systems: dict[str, Any] = {
        "strict_sla_grpo": _serialize_eval(grpo_eval),
        "single_turn_fixed_rag": _serialize_eval(rag_eval),
        "untrained_policy": _serialize_eval(untrained_eval),
    }
    if unshaped_eval is not None:
        systems["unshaped_terminal_grpo"] = _serialize_eval(unshaped_eval)
    if warm_eval is not None:
        systems["warm_start_grpo"] = _serialize_eval(warm_eval)

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "config": {},
            "systems": systems,
            "training_progression": _serialize_history(hist_list),
            "unshaped_training_progression": _serialize_history(unshaped_hist_list),
            "warm_start_progression": _serialize_history(warm_hist_list),
            "held_out_predictions": [
                {
                    "query_id": q.query_id,
                    "hops": q.hops,
                    "expected_answer": q.answer,
                    "grpo_answer": traj.predicted_answer,
                    "grpo_searches": traj.num_searches,
                    "grpo_f1": round(traj.reward.r_f1, 4) if traj.reward is not None else 0.0,
                    "grounded_chunk_ids": list(traj.grounded_chunk_ids),
                }
                for q, traj in zip(eval_queries, active_eval.trajectories)
            ],
        },
    }


def run_adaptive_support_grpo_calibration(
    *,
    specs: Sequence[SupportRoutingSpec] | None = None,
    chunk_budget: int = 4,
    episode_similarity_threshold: float = 0.34,
    train_count: int = 3,
    warm_start_count: int | None = None,
    iterations: int = 14,
    group_size: int = 12,
    inner_epochs: int = 3,
    learning_rate: float = 0.08,
    clip_eps: float = 0.25,
    kl_beta: float = 0.008,
    wave1_max_turns: int = 4,
    warm_start_iterations: int = 14,
    warm_start_group_size: int = 12,
    warm_start_inner_epochs: int = 3,
    warm_start_learning_rate: float = 0.08,
    warm_start_kl_beta: float = 0.004,
    max_turns: int = 9,
    seed: int = 42,
    reward_config: RewardConfig | None = None,
    include_unshaped_ablation: bool = True,
) -> dict[str, Any]:
    """Run end-to-end two-wave curriculum GRPO calibration, warm-start onboarding, and evaluation."""
    if not isinstance(include_unshaped_ablation, bool):
        raise TypeError("include_unshaped_ablation must be a bool")
    require_int(iterations, "iterations", min_value=1)
    require_int(group_size, "group_size", min_value=2)
    require_int(inner_epochs, "inner_epochs", min_value=1)
    require_finite_float(
        learning_rate,
        "learning_rate",
        min_value=0.0,
        max_value=MAX_LEARNING_RATE,
        min_exclusive=True,
    )
    require_finite_float(
        clip_eps, "clip_eps", min_value=0.0, max_value=1.0, min_exclusive=True
    )
    require_finite_float(kl_beta, "kl_beta", min_value=0.0, max_value=MAX_KL_BETA)
    require_int(wave1_max_turns, "wave1_max_turns", min_value=2)
    require_int(warm_start_iterations, "warm_start_iterations", min_value=1)
    require_int(warm_start_group_size, "warm_start_group_size", min_value=2)
    require_int(warm_start_inner_epochs, "warm_start_inner_epochs", min_value=1)
    require_finite_float(
        warm_start_learning_rate,
        "warm_start_learning_rate",
        min_value=0.0,
        max_value=MAX_LEARNING_RATE,
        min_exclusive=True,
    )
    require_finite_float(
        warm_start_kl_beta, "warm_start_kl_beta", min_value=0.0, max_value=MAX_KL_BETA
    )
    require_int(max_turns, "max_turns", min_value=2)
    require_int(seed, "seed")
    strict_cfg = validate_reward_config(reward_config)

    dataset = build_support_desk_dataset(
        specs=specs,
        chunk_budget=chunk_budget,
        episode_similarity_threshold=episode_similarity_threshold,
        train_count=train_count,
        warm_start_count=warm_start_count,
    )
    effective_wave1_turns = wave1_max_turns if dataset.wave2_queries else max_turns

    # 1. Wave 1: Strict SLA shaped GRPO calibration on Tier-1 lookup tickets
    strict_policy, strict_history = train_adaptive_support_policy(
        dataset,
        iterations=iterations,
        group_size=group_size,
        inner_epochs=inner_epochs,
        learning_rate=learning_rate,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        max_turns=effective_wave1_turns,
        seed=seed,
        reward_config=strict_cfg,
    )

    # 2. Wave 2: Warm-start adaptation onto multi-hop escalation tickets via initial_policy
    warm_policy = None
    warm_history = None
    if dataset.wave2_queries:
        warm_policy, warm_history = train_adaptive_support_policy(
            dataset,
            queries=dataset.wave2_queries,
            initial_policy=strict_policy,
            iterations=warm_start_iterations,
            group_size=warm_start_group_size,
            inner_epochs=warm_start_inner_epochs,
            learning_rate=warm_start_learning_rate,
            clip_eps=clip_eps,
            kl_beta=warm_start_kl_beta,
            max_turns=max_turns,
            seed=seed,
            reward_config=strict_cfg,
        )

    # 3. Competing unshaped terminal-F1 GRPO regime ablation across the same curriculum
    unshaped_policy = None
    unshaped_history = None
    if include_unshaped_ablation:
        unshaped_cfg = RewardConfig(lambda_1=0.0, lambda_2=0.0, lambda_3=0.0)
        unshaped_w1_pol, unshaped_w1_hist = train_adaptive_support_policy(
            dataset,
            iterations=iterations,
            group_size=group_size,
            inner_epochs=inner_epochs,
            learning_rate=learning_rate,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            max_turns=effective_wave1_turns,
            seed=seed,
            reward_config=unshaped_cfg,
        )
        if dataset.wave2_queries:
            unshaped_policy, unshaped_w2_hist = train_adaptive_support_policy(
                dataset,
                queries=dataset.wave2_queries,
                initial_policy=unshaped_w1_pol,
                iterations=warm_start_iterations,
                group_size=warm_start_group_size,
                inner_epochs=warm_start_inner_epochs,
                learning_rate=warm_start_learning_rate,
                clip_eps=clip_eps,
                kl_beta=warm_start_kl_beta,
                max_turns=max_turns,
                seed=seed,
                reward_config=unshaped_cfg,
            )
            unshaped_history = [*unshaped_w1_hist, *unshaped_w2_hist]
        else:
            unshaped_policy = unshaped_w1_pol
            unshaped_history = unshaped_w1_hist

    payload = evaluate_support_desk_routing(
        dataset,
        strict_policy,
        max_turns=max_turns,
        seed=seed,
        reward_config=strict_cfg,
        training_history=strict_history,
        unshaped_policy=unshaped_policy,
        unshaped_history=unshaped_history,
        warm_start_policy=warm_policy,
        warm_start_history=warm_history,
    )
    resolved_warm_tenants = len(dataset.wave2_queries) // 2 if dataset.wave2_queries else 0
    payload["result"]["config"] = {
        "chunk_budget": chunk_budget,
        "episode_similarity_threshold": episode_similarity_threshold,
        "train_count": train_count,
        "warm_start_count": resolved_warm_tenants,
        "iterations": iterations,
        "group_size": group_size,
        "inner_epochs": inner_epochs,
        "learning_rate": learning_rate,
        "clip_eps": clip_eps,
        "kl_beta": kl_beta,
        "wave1_max_turns": effective_wave1_turns,
        "warm_start_iterations": warm_start_iterations,
        "warm_start_group_size": warm_start_group_size,
        "warm_start_inner_epochs": warm_start_inner_epochs,
        "warm_start_learning_rate": warm_start_learning_rate,
        "warm_start_kl_beta": warm_start_kl_beta,
        "max_turns": max_turns,
        "seed": seed,
        "include_unshaped_ablation": include_unshaped_ablation,
    }
    return payload
