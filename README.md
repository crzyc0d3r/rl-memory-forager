# Adaptive Multi-Turn Foraging Over Hierarchical Episodic Memory

Hierarchical chunk-trace-episode memory store paired with a multi-turn foraging policy scored by abstention, redundancy, and consolidation rewards.

- **Paper (arXiv Abstract)**: [https://arxiv.org/abs/2612.23512](https://arxiv.org/abs/2612.23512)
- **Paper (arXiv HTML)**: [https://arxiv.org/html/2612.23512v1](https://arxiv.org/html/2612.23512v1)

---

## Problem Motivation

Long-horizon conversational agents degrade in two complementary ways when recalling facts across extended multi-session dialogues:

1. **Destructive summarization vs. boundary fragmentation**: Eagerly summarizing dialogue history discards low-salience identifiers, ports, and relational links that later become retrieval-critical, whereas naive fixed-window chunking severs cross-utterance anaphora (`"Its..."`, `"It..."`) across chunk boundaries.
2. **Single-turn fixed-depth RAG & sparse terminal rewards**: A single retrieval pass cannot dynamically expand search depth to match 2-hop or 3-hop relational chains, while terminal-only answer F1 fails to penalize redundant queries ($\Delta_t = \emptyset$), discourage zero-search abstention ($n_s = 0$), or credit intermediate working-memory consolidation (`<memory>`).

`rl-memory-forager` implements a zero-dependency Python reference system combining a three-tier provenance-linked episodic memory store $\mathcal{M}$ with a Group-Relative Policy Optimization (GRPO) multi-turn foraging agent.

---

## Mathematical Formulation

### 1. Three-Tier Episodic Memory $\mathcal{M} = (\mathcal{M}_{\text{chunk}}, \mathcal{M}_{\text{trace}}, \mathcal{M}_{\text{episode}})$

Given an ordered dialogue stream of utterances $(u_0, u_1, \dots, u_{T-1})$:

- **Chunk Tier ($\mathcal{M}_{\text{chunk}}$)**: Dialogue turns are segmented into utterance- or token-budget-$B$ chunks $c_0, c_1, \dots, c_{K-1}$. For every $i \ge 1$, the final utterance of $c_{i-1}$ is duplicated as the leading boundary utterance of $c_i$:
  $$c_i[0] = c_{i-1}[|c_{i-1}| - 1]$$
  preserving cross-chunk pronoun co-reference during fact extraction.
- **Atomic Trace Tier ($\mathcal{M}_{\text{trace}}$)**: Self-contained factual propositions $d_{i,j}$ are extracted from each chunk $c_i$ with an explicit provenance pointer:
  $$\text{link}(d_{i,j}) = c_i$$
- **Clustered Episode Tier ($\mathcal{M}_{\text{episode}}$)**: Traces are embedded via a local hybrid TF-IDF / Okapi BM25 + deterministic BLAKE2b signed feature-hashing vectorizer. Cross-chunk trace clusters whose average pairwise cosine similarity satisfies $\cos(d_a, d_b) \ge \rho$ are synthesized into episode summaries $e_k \in \mathcal{M}_{\text{episode}}$ retaining full provenance links to both constituent traces and source chunks.

### 2. Structured Foraging Action Space & Trajectory Reward $R$

At turn $t$, the policy $\pi_\theta(a_t \mid s_t)$ acts over the structured tag space $\{\texttt{<search>}, \texttt{<memory>}, \texttt{<answer>}\}$:

- $\texttt{<search>}$ queries $\mathcal{M}_{\text{trace}}$ and/or $\mathcal{M}_{\text{episode}}$, grounds hits to $\mathcal{M}_{\text{chunk}}$ via $\text{link}(d_{i,j}) = c_i$, updates cumulative evidence $E_t = E_{t-1} \cup R_t$, and records marginal gain $\Delta_t = E_t \setminus E_{t-1}$.
- $\texttt{<memory>}$ filters and consolidates chain-connected propositions into working memory notes while promoting newly discovered bridge entities for subsequent hops.
- $\texttt{<answer>}$ synthesizes the concise terminal prediction $\hat{a}$ and ends the trajectory.

A completed trajectory with $n_s$ search steps is scored by:

$$R = R_{\text{Ans}} - \lambda_1 \cdot \mathbb{I}[n_s = 0] - \lambda_2 \sum_{t=1}^{n_s} \mathbb{I}[\Delta_t = \emptyset]$$

where terminal and consolidation credit $R_{\text{Ans}}$ is defined via exact token-F1 ($R_{\text{F1}}$) with working-memory fallback ($\lambda_3 > 0$):

$$R_{\text{Ans}} = \begin{cases} R_{\text{F1}}(\hat{a}, a^*) & \text{if } R_{\text{F1}}(\hat{a}, a^*) > 0 \\ \lambda_3 \cdot \mathbb{I}[a^* \subseteq \mathcal{M}_{\text{work}}] & \text{if } R_{\text{F1}}(\hat{a}, a^*) = 0 \end{cases}$$

### 3. Group-Relative Policy Optimization (GRPO)

For each training prompt $q_i$, a group of $G$ trajectories $\{\tau_{i,1}, \dots, \tau_{i,G}\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q_i)$ is sampled and normalized into group-relative advantages:

$$\hat{A}_{i,g} = \frac{R(\tau_{i,g}) - \mu_i}{\sigma_i + \epsilon}$$

Policy weights $\theta$ (covering both the high-level $\{\texttt{<search>}, \texttt{<memory>}, \texttt{<answer>}\}$ head and the bridge-entity query-reformulation head) are updated via clipped importance-sampling surrogate ascent regularized by $\beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$.

---

## Architecture Diagram

```mermaid
flowchart TD
    D["Dialogue Stream (u_0 ... u_T)"] --> C["M_chunk: Budget-B Chunks c_i (Boundary Utterance Duplicated)"]
    C -->|"Anaphora-Resolved Extraction + link(d_ij) = c_i"| T["M_trace: Atomic Factual Propositions d_ij"]
    T -->|"Hybrid TF-IDF + Dense Hash Cosine >= rho"| E["M_episode: Cross-Chunk Summarized Episodes"]

    Q["Multi-Hop User Query q"] --> ENV["ForagingEnvironment State s_t (E_t, Bridges, Working Memory)"]
    ENV --> POL["Parameterized ActionPolicy pi_theta(a_t | s_t)"]

    POL -->|"<search>"| S["Query M_trace & M_episode + Ground to M_chunk"]
    S -->|"Update E_t and Delta_t = E_t \\ E_{t-1}"| ENV

    POL -->|"<memory>"| M["Consolidate Chain-Verified Facts & Unlock Bridge Entities"]
    M --> ENV

    POL -->|"<answer>"| A["Terminal Answer Prediction"]
    A --> REW["Trajectory Reward R: R_F1 / lambda_3 Mem Bonus - lambda_1 Abstain - lambda_2 Redundancy"]
    REW -->|"Group-Normalized Advantage A_hat + KL Penalty"| GRPO["GRPO Policy Updater"]
    GRPO -->|"Updated Weights theta"| POL
```

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `rl_memory_forager/__init__.py` | Public package exports across memory tiers, foraging environment, rewards, adapter, and GRPO trainer. |
| `rl_memory_forager/memory.py` | `HierarchicalMemoryStore` ($\mathcal{M}_{\text{chunk}}, \mathcal{M}_{\text{trace}}, \mathcal{M}_{\text{episode}}$), boundary utterance duplication, provenance `link(d_{i,j}) = c_i`, and `HybridVectorizer` (TF-IDF, BM25, BLAKE2b dense feature hashing). |
| `rl_memory_forager/forager.py` | Stateful `ForagingEnvironment`, structured `<search>` / `<memory>` / `<answer>` tag parser, cumulative evidence tracker $E_t$ and $\Delta_t$, parameterized `ActionPolicy`, and single-turn RAG baseline. |
| `rl_memory_forager/rewards.py` | Exact token-F1 scorer (`exact_token_f1`), working-memory consolidation indicator (`R_Mem`), abstention penalty ($\lambda_1$), and marginal-gain redundancy penalty ($\lambda_2$). |
| `rl_memory_forager/trainer.py` | `GRPOTrainer` (clipped surrogate objective + analytical KL gradients + Adam updates) and deterministic 1-hop, 2-hop, and 3-hop multi-session synthetic benchmark (`build_multihop_benchmark`). |
| `rl_memory_forager/llm_adapter.py` | Optional `urllib.request` live HTTP adapter for `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` + `ANTHROPIC_MODEL`, with deterministic offline co-reference, summarization, and answer synthesis fallback. |
| `rl_memory_forager/cli.py` | CLI benchmark runner comparing Single-Turn Fixed RAG, Untrained Policy, and GRPO Adaptive Forager across 1/2/3-hop held-out queries. |
| `rl_memory_forager/__main__.py` | Module execution entrypoint (`python -m rl_memory_forager`). |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_forager.py` | End-to-end unit and benchmark test suite covering boundary co-reference preservation, $\lambda_2$ redundancy penalties, $\lambda_3$ consolidation bonus & $\lambda_1$ abstention penalty, and 1/2/3-hop GRPO adaptive depth. |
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
