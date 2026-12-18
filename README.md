# Adaptive Multi-Turn Foraging Over Hierarchical Episodic Memory

Hierarchical chunk-trace-episode memory store paired with a multi-turn foraging policy scored by abstention, redundancy, and consolidation rewards.

- **Paper (arXiv Abstract)**: [https://arxiv.org/abs/2612.23512](https://arxiv.org/abs/2612.23512)
- **Paper (arXiv HTML)**: [https://arxiv.org/html/2612.23512v1](https://arxiv.org/html/2612.23512v1)

---

## Problem Motivation

Long-horizon conversational agents degrade in two complementary ways when recalling facts across extended multi-session dialogues:

1. **Destructive summarization vs. boundary fragmentation**: Eagerly summarizing dialogue history discards low-salience identifiers, ports, and relational links that later become retrieval-critical, whereas naive fixed-window chunking severs cross-utterance anaphora (`"Its..."`, `"It..."`) across chunk boundaries.
2. **Single-turn fixed-depth RAG & sparse terminal rewards**: A single retrieval pass cannot dynamically expand search depth to match 2-hop or 3-hop relational chains, while terminal-only answer F1 fails to penalize redundant queries ($`\Delta_j = \emptyset`$), discourage zero-search abstention ($`n_s = 0`$), or credit intermediate working-memory consolidation (`<memory>`).

`rl-memory-forager` implements a zero-dependency Python reference system combining a three-tier provenance-linked episodic memory store $`\mathcal{M}`$ with a Group-Relative Policy Optimization (GRPO) multi-turn foraging agent.

---

## Mathematical Formulation

### 1. Three-Tier Episodic Memory

The store $`\mathcal{M} = (\mathcal{M}_{\mathrm{chunk}}, \mathcal{M}_{\mathrm{trace}}, \mathcal{M}_{\mathrm{episode}})`$ organizes an ordered dialogue $`(u_0, u_1, \dots, u_{T-1})`$ into three tiers.

**Chunk Tier ($`\mathcal{M}_{\mathrm{chunk}}`$)**: The store groups turns into chunks $`c_0, c_1, \dots, c_{K-1}`$ using an utterance or token budget $`B`$. By default, each chunk after the first repeats the last utterance of the previous chunk to preserve context for pronouns.

```math
c_i[0] = c_{i-1}[|c_{i-1}| - 1], \qquad 1 \le i < K.
```

**Atomic Trace Tier ($`\mathcal{M}_{\mathrm{trace}}`$)**: Each factual proposition $`d_{i,j}`$ points to its source chunk $`c_i`$ through $`\mathrm{link}(d_{i,j}) = c_i`$.

**Clustered Episode Tier ($`\mathcal{M}_{\mathrm{episode}}`$)**: The store compares traces using a hybrid similarity $`s`$ based on TF-IDF and BLAKE2b feature-hash cosines. It merges the closest clusters $`A`$ and $`C`$ while their average similarity meets the threshold $`\rho`$. Clusters spanning at least two chunks become summaries $`e_k`$ with links to the original traces and chunks.

```math
\frac{1}{|A|\,|C|}\sum_{a \in A}\sum_{b \in C} s(d_a, d_b) \ge \rho.
```

### 2. Structured Foraging Action Space & Trajectory Reward

At turn $`t`$, the policy $`\pi_\theta(a_t \mid s_t)`$ chooses one of three actions.

- `<search>` queries the trace or episode tier, or both, and links hits to source chunks. For search $`j`$ with result IDs $`H_j`$, cumulative evidence is $`E_j = E_{j-1} \cup H_j`$ and new evidence is $`\Delta_j = E_j \setminus E_{j-1}`$.
- `<memory>` filters and consolidates chain-connected propositions into working memory notes while promoting newly discovered bridge entities for subsequent hops.
- `<answer>` synthesizes the concise terminal prediction $`\hat{a}`$ and ends the trajectory.

The reward for a trajectory with $`n_s`$ searches penalizes both skipping search and repeating searches that yield no new evidence.

```math
R = R_{\mathrm{Ans}} - \lambda_1 \mathbb{I}[n_s = 0]
  - \lambda_2 \sum_{j=1}^{n_s} \mathbb{I}[\Delta_j = \emptyset].
```

The answer earns its token F1 score $`R_{\mathrm{F1}}`$ when positive. Otherwise it earns a consolidation bonus if the notes contain every normalized token in the nonempty reference answer, including repeated occurrences. The indicator $`R_{\mathrm{Mem}}`$ equals one when that condition holds and zero otherwise.

```math
R_{\mathrm{Ans}} =
\begin{cases}
R_{\mathrm{F1}} & \text{if } R_{\mathrm{F1}} > 0, \\[4pt]
\lambda_3 R_{\mathrm{Mem}} & \text{if } R_{\mathrm{F1}} = 0.
\end{cases}
```

### 3. Group-Relative Policy Optimization (GRPO)

For each training prompt $`q_i`$, the trainer samples $`G`$ trajectories from $`\pi_{\theta_{\mathrm{old}}}(\cdot \mid q_i)`$. It uses the group mean $`\mu_i`$ and population standard deviation $`\sigma_i`$ of the rewards to compute each advantage.

```math
\hat{A}_{i,g} =
\begin{cases}
\frac{R(\tau_{i,g}) - \mu_i}{\sigma_i + 10^{-6}} & \text{if } \sigma_i > 10^{-8}, \\[4pt]
0 & \text{otherwise}.
\end{cases}
```

The trainer updates the policy weights $`\theta`$ for action selection and bridge-entity query reformulation using a clipped importance-sampling objective with KL penalty $`\beta_{\mathrm{KL}} D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\mathrm{ref}})`$.

---

## Architecture Diagram

![The agent searches linked memory, consolidates facts and answers multi-hop queries. Group rewards update its policy.](docs/architecture.svg)

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `rl_memory_forager/__init__.py` | Public package exports across memory tiers, foraging environment, rewards, adapter, and GRPO trainer. |
| `rl_memory_forager/memory.py` | `HierarchicalMemoryStore` ($`\mathcal{M}_{\text{chunk}}, \mathcal{M}_{\text{trace}}, \mathcal{M}_{\text{episode}}`$), boundary utterance duplication, provenance $`\mathrm{link}(d_{i,j}) = c_i`$, and `HybridVectorizer` (TF-IDF, BM25, BLAKE2b dense feature hashing). |
| `rl_memory_forager/forager.py` | Stateful `ForagingEnvironment`, structured `<search>` / `<memory>` / `<answer>` tag parser, cumulative evidence tracker $`E_j`$ and $`\Delta_j`$, parameterized `ActionPolicy`, and single-turn RAG baseline. |
| `rl_memory_forager/rewards.py` | Exact token-F1 scorer (`exact_token_f1`), working-memory consolidation indicator ($`R_{\mathrm{Mem}}`$), abstention penalty ($`\lambda_1`$), and marginal-gain redundancy penalty ($`\lambda_2`$). |
| `rl_memory_forager/trainer.py` | `GRPOTrainer` (clipped surrogate objective + analytical KL gradients + Adam updates) and deterministic 1-hop, 2-hop, and 3-hop multi-session synthetic benchmark (`build_multihop_benchmark`). |
| `rl_memory_forager/llm_adapter.py` | Optional `urllib.request` live HTTP adapter for `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` + `ANTHROPIC_MODEL`, with deterministic offline co-reference, summarization, and answer synthesis fallback. |
| `rl_memory_forager/cli.py` | CLI benchmark runner comparing Single-Turn Fixed RAG, Untrained Policy, and GRPO Adaptive Forager across 1/2/3-hop held-out queries. |
| `rl_memory_forager/__main__.py` | Module execution entrypoint (`python -m rl_memory_forager`). |
| `use_cases/__init__.py` | Immutable public registry (`USE_CASE_REGISTRY`, `RUNNERS`) and runner exports for all operational use cases. |
| `use_cases/__main__.py` | CLI entrypoint (`python -m use_cases --json`) supporting `--seed` and `--case` selection. |
| `use_cases/_common.py` | Shared strict input/container/policy validators (`validate_action_policy`) and canonical deterministic reference `ActionPolicy` builder shared by Use Cases 1 and 2. |
| `use_cases/incident_postmortem_foraging.py` | Multi-shift production incident postmortem investigation exercising apples-to-apples boundary utterance duplication ablation, provenance grounding, 4 entity-grounded cross-chunk episodes, and 1/2/3-hop foraging. |
| `use_cases/compliance_audit_reward_shaping.py` | Multi-week enterprise compliance audit scoring five controlled auditor trajectory profiles (including an unverified-memory negative control) with shaped abstention, redundancy, and consolidation rewards against an independent rubric. |
| `use_cases/adaptive_support_grpo_calibration.py` | Two-wave curriculum offline GRPO calibration (Wave 1 Tier-1 1-hop lookups -> Wave 2 warm-start 2/3-hop escalations via `initial_policy`), strict-SLA vs. unshaped terminal-F1 ablation, and held-out 1/2/3-hop routing evaluation. |
| `benchmarks/__init__.py` | PEP 562 lazy public exports for offline use-case benchmark runners and independent ground-truth oracles (zero `runpy` import warnings). |
| `benchmarks/bench_use_cases.py` | Offline benchmark CLI (`python -m benchmarks.bench_use_cases --runs 20 --seed 42`) measuring real `perf_counter` latency (cold-cache symmetric serving), caller-safe `tracemalloc` memory, fair baselines, and independent oracle quality metrics. |
| `docs/architecture.svg` | Self-contained architecture diagram illustrating the three-tier memory store, multi-turn foraging loop, and GRPO update cycle. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_forager.py` | End-to-end unit and benchmark test suite covering boundary co-reference preservation, $`\lambda_2`$ redundancy penalties, $`\lambda_3`$ consolidation bonus & $`\lambda_1`$ abstention penalty, and 1/2/3-hop GRPO adaptive depth. |
| `tests/test_use_cases.py` | Mutation-resistant test suite covering all three operational use cases, oracle mutant sensitivity, input validation, defensive copying, caller-safe `tracemalloc`, and `PYTHONHASHSEED` determinism. |
| `requirements.txt` | Runtime dependency manifest (Python 3.10+ standard library only; zero external packages required). |

---

## Practical Use Cases

The `use_cases/` package applies `rl-memory-forager` to three distinct operational workflows, all executable 100% offline with deterministic local fallbacks:

1. **Multi-Shift Incident Postmortem & Runbook Investigation (`incident_postmortem_foraging`)**
   - **Core components exercised**: `HierarchicalMemoryStore` (apples-to-apples `duplicate_boundary=True` vs. `False` ablation, `HierarchicalMemoryStore.link()` provenance verification, 4 entity-grounded cross-chunk `Episode` clusters), `ForagingEnvironment`, `ActionPolicy`, `run_single_turn_baseline` (`tier="trace"`, `top_k=2`), and `compute_trajectory_reward`.
   - **Scenario**: Evaluates a hand-configured deterministic `ActionPolicy` (isolating memory and foraging mechanics rather than RL training) on 1-hop (`Incident -> Microservice`), 2-hop (`Incident -> Microservice -> Mitigation Playbook`), and 3-hop (`... -> Remediation Commit`) root-cause chains across a 29-turn multi-shift on-call log, tracking grounded chunk provenance and `expected_chain` entity recall. Shift handoff anaphora (`"Its primary affected component..."`) are aligned to `chunk_budget=4` flat chunk boundaries to cleanly isolate boundary-duplication impact while holding retrieval policy fixed.
2. **Compliance Escalation Audit & Trajectory Reward Shaping (`compliance_audit_reward_shaping`)**
   - **Core components exercised**: `HierarchicalMemoryStore`, `ForagingEnvironment`, structured `<search>` / `<memory>` / `<answer>` XML tag transitions (`ForagingAction.from_tag` / `to_tag`), `RewardConfig`, `compute_trajectory_reward`, `consolidation_indicator`, and `exact_token_f1`.
   - **Scenario**: Executes five controlled counterfactual auditor trajectory replays through `ForagingEnvironment` (`efficient_forager`, `redundant_loop_forager`, `consolidated_draft_forager`, `unverified_memory_forager`, and `abstaining_auditor`) over multi-week customer dispute transcripts. The `unverified_memory_forager` profile serves as a negative control with a non-empty `<memory>` note lacking ground-truth filing tokens (`r_mem == 0`), contrasting shaped trajectory rewards against unshaped terminal-only F1 on pairwise concordance with an independent compliance rubric.
3. **Adaptive GRPO Policy Calibration & Warm-Start Tenant Onboarding (`adaptive_support_grpo_calibration`)**
   - **Core components exercised**: `HierarchicalMemoryStore`, `GRPOTrainer` (both Wave-1 calibration and Wave-2 warm-start via `initial_policy`), `GRPOConfig`, `ActionPolicy`, `RewardConfig`, and `evaluate_policy`.
   - **Scenario**: Runs a two-wave curriculum onboarding workflow across 9 disjoint enterprise tenants (`3` Wave 1 / `3` Wave 2 / `3` Held-Out Eval). Wave 1 calibrates `strict_sla_grpo` on 1-hop Tier-1 SLA lookup tickets under a 4-turn SLA budget (`wave1_max_turns=4`), producing a policy that solves Tier-1 lookups (`1.0000`) but stops short on unseen 2/3-hop escalations (`0.0000` Wave-2 F1, `0.3333` held-out F1 at seed `42`). Wave 2 then warm-starts via `GRPOTrainer.train(..., initial_policy=strict_policy)` onto newly onboarded Wave-2 tenants' 2-hop and 3-hop escalation tickets (`max_turns=9`), adapting to `1.0000` Wave-2 F1 (`+1.0000` gain) and `1.0000` held-out F1 (`+0.6667` gain, exact `1.0 / 2.0 / 3.0` search depth) with zero Wave-1 forgetting (`1.0000` retention), compared against an apples-to-apples two-wave `unshaped_terminal_grpo` ablation (`RewardConfig(lambda_1=0.0, lambda_2=0.0, lambda_3=0.0)`), Single-Turn Fixed RAG (`tier="trace"`, `top_k=2`), and the untrained zero-weight `ActionPolicy()`.

Run all practical use cases (or filter to a single case):

```bash
python -m use_cases --json
python -m use_cases --case incident_postmortem_foraging
```

---

## Benchmarks

The offline benchmark suite in `benchmarks/bench_use_cases.py` measures wall-clock latency (`time.perf_counter`) and caller-safe memory allocation (`tracemalloc`) alongside deterministic quality metrics verified from first principles by independent ground-truth oracles against apples-to-apples baselines:

- **Use Case 1 (`incident_postmortem_foraging`)**: Compares end-to-end boundary-preserving multi-turn foraging against single-turn boundary RAG (`duplicate_boundary=True`, `tier="trace"`, `top_k=2`) and single-turn flat RAG (`duplicate_boundary=False`, `tier="trace"`, `top_k=2`), each building one store and answering the same 12 postmortem queries, separating apples-to-apples boundary duplication gain (holding single-turn RAG fixed) from multi-turn gain and verifying `expected_chain` entity recall.
- **Use Case 2 (`compliance_audit_reward_shaping`)**: Compares full shaped trajectory reward scoring against a genuine unshaped terminal-only `exact_token_f1` baseline over the exact same five auditor trajectories across all 3 compliance cases, aggregating oracle concordance and separation margins directly from first-principles recomputed rewards while reporting both end-to-end wall time and isolated pure reward-scoring overhead across the 15 pre-built trajectories.
- **Use Case 3 (`adaptive_support_grpo_calibration`)**: Measures one-time cold-cache offline calibration wall time separately for Wave-1 strict-SLA Tier-1 calibration, Wave-2 warm-start multi-hop adaptation, and the matching two-wave unshaped terminal-F1 ablation (clearing vectorizer query caches before every offline training block), then benchmarks `runs` **cold-cache** online held-out serving passes (clearing `trace_vectorizer._query_cache` and `episode_vectorizer._query_cache` before every timed pass and memory measurement) over the 9 unseen 1/2/3-hop tickets against Single-Turn Fixed RAG (`tier="trace"`, `top_k=2`), Unshaped Terminal-F1 GRPO, and the untrained policy.

### Reproduce

```bash
python -m benchmarks.bench_use_cases --runs 20 --seed 42
python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
```

### Measured Results (`--runs 20 --seed 42`, offline deterministic mode)

| Use Case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/sec | Peak Mem (KB) | Primary Quality Metric | Baseline Quality Metric | Latency Tradeoff vs. Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `incident_postmortem_foraging` | 25.11 | 25.08 | 25.47 | 39.82 | 402.68 | Overall F1 `1.0000` (multi-hop `1.0000`, chain entity recall `1.0000`, 4 entity episodes, boundary dup gain `+1.0000`) | Boundary 1-turn RAG (`tier="trace", top_k=2`) F1 `0.3333` (`1.0000` 1-hop); Flat 1-turn RAG F1 `0.0000` | `1.74x` vs. flat 1-turn RAG (`14.45 ms`); `1.72x` vs. boundary 1-turn RAG (`14.63 ms`) |
| `compliance_audit_reward_shaping` | 17.53 | 17.53 | 17.86 | 57.05 | 331.16 | Rubric concordance `1.0000` (`0` ties, `0` inversions; negative-control `r_mem == 0`; oracle exact match) | Genuine unshaped terminal-only F1 concordance `0.6000` (`12` ties) | `1.02x` end-to-end vs. terminal-only F1 (`17.21 ms`); isolated 15-trajectory scoring `0.233 ms` vs. `0.051 ms` (`4.53x`, `1.33%` of total runtime) |
| `adaptive_support_grpo_calibration` | 15.34 | 15.36 | 15.62 | 65.20 | 106.84 | Cold-cache held-out F1 `1.0000` (multi-hop `1.0000`, depth `1.0 / 2.0 / 3.0`, `0.0` redundant; warm-start gain `+0.6667` eval / `+1.0000` Wave-2 over pre-warm `0.3333` / `0.0000`; Wave-1 retention `1.0000`; train redundancy `3.97%` vs. `5.01%` unshaped) | Single-turn RAG (`tier="trace", top_k=2`) F1 `0.3333` (`0.0000` multi-hop); Untrained F1 `0.0370`; Pre-warm Wave-1 F1 `0.3333`; Unshaped GRPO F1 `1.0000` (`0.0` held-out redundant, `5.01%` train redundancy at seed `42`; `0.9778` mean F1 & `12.60%` train redundancy across seeds `0..19`) | `2.53x` cold-cache serving vs. 1-turn RAG (`6.05 ms`) + `260.71 ms` Wave-1 GRPO + `1124.85 ms` Wave-2 warm-start (`1385.56 ms` total vs. `1530.02 ms` unshaped) |

Across a full 20-seed consecutive sweep (`seeds 0..19`) of `run_adaptive_support_grpo_calibration`, **20/20 (100%)** seeds exhibit a genuine pre-warm distribution shift (mean pre-warm held-out F1 `0.3500`, mean pre-warm Wave-2 F1 `0.0250`) and after Wave-2 warm-start achieve `1.0000` held-out F1 (mean gain `+0.6500`), `1.0000` multi-hop F1, `0.0` held-out redundant searches, `1.0000` Wave-1 retention (zero catastrophic forgetting), `1.0000` Wave-2 onboarding F1 (mean gain `+0.9750`), monotonic search-depth scaling, and strictly lower training redundancy than the matching two-wave `unshaped_terminal_grpo` ablation (mean **`3.06%` vs. `12.60%`**); **15/20 (75%)** consecutive seeds (plus both reference seeds `42` and `123`) achieve exact `1.0 / 2.0 / 3.0` hop-matched search depth, while the remaining 5 seeds (`0`, `5`, `7`, `9`, `13`) achieve `1.0000` F1 with `0.0` redundancy at `1.0 / 2.0 / 4.0`. Under the same 20-seed sweep, `unshaped_terminal_grpo` achieves `1.0000` held-out F1 on **18/20 (90%)** seeds (mean `0.9778`, dropping to `0.8889` on seed `0` and `0.6667` on seed `1`, with `0.0` held-out redundancy on `19/20` seeds and `1.0000` F1 / `0.0` redundancy on reference seeds `42` and `123`).

---

## Run & Test Instructions

No third-party packages are required (Python 3.10+ standard library only).

### 1. Run the Multi-Hop Foraging Benchmark CLI

```bash
python -m rl_memory_forager
```

Emit machine-readable JSON metrics or customize GRPO hyperparameters:

```bash
python -m rl_memory_forager --iterations 30 --group-size 12 --rho 0.30 --json
```

### 2. Run the Full Verification Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Live LLM Adapter (Environment Variables)

By default, `rl-memory-forager` runs 100% offline using its deterministic co-reference trace extractor, episode synthesizer, and slot-residual answer generator. To enable live HTTP calls via `urllib.request` during CLI evaluation, configure either OpenAI or Anthropic credentials and pass `--live-llm`:

```bash
# Option A: OpenAI-compatible Chat Completions endpoint
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
python -m rl_memory_forager --live-llm

# Option B: Anthropic Messages endpoint (requires both key and model identifier)
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="your-anthropic-model-id"
python -m rl_memory_forager --live-llm
```
