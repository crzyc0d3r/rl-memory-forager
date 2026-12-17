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
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_forager.py` | End-to-end unit and benchmark test suite covering boundary co-reference preservation, $`\lambda_2`$ redundancy penalties, $`\lambda_3`$ consolidation bonus & $`\lambda_1`$ abstention penalty, and 1/2/3-hop GRPO adaptive depth. |
| `requirements.txt` | Runtime dependency manifest (Python 3.10+ standard library only; zero external packages required). |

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
