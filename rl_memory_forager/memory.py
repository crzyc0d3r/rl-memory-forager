"""Three-tier hierarchical episodic memory store M = (M_chunk, M_trace, M_episode).

Implements:
1. Dialogue chunking (M_chunk) under utterance or token budget B with boundary
   utterance duplication (c_{i-1}'s final utterance becomes c_i's leading
   boundary utterance) to preserve cross-chunk anaphora and co-reference.
2. Linked atomic factual trace extraction (M_trace) where every trace d_{i,j}
   stores an explicit provenance link link(d_{i,j}) = c_i.
3. Cross-chunk cosine-similarity clustering above threshold rho into summarized
   episodes (M_episode) using a local hybrid TF-IDF / Okapi BM25 + deterministic
   BLAKE2b signed feature-hashing dense vectorizer.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
from collections import Counter
from typing import Iterable, Sequence

from .llm_adapter import LLMAdapter, STOPWORDS, extract_entities, stem_word


@dataclasses.dataclass(frozen=True)
class Utterance:
    """Single dialogue turn within a conversation or chunk."""

    turn_id: int
    speaker: str
    text: str
    is_boundary_duplicate: bool = False

    @property
    def token_count(self) -> int:
        return len(re.findall(r"\S+", self.text)) + 1


@dataclasses.dataclass
class DialogueChunk:
    """Budget-bounded dialogue chunk c_i in M_chunk."""

    chunk_id: str
    chunk_index: int
    utterances: list[Utterance]
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    boundary_turn_id: int | None = None

    @property
    def turn_ids(self) -> list[int]:
        return [u.turn_id for u in self.utterances]

    @property
    def total_tokens(self) -> int:
        return sum(u.token_count for u in self.utterances)

    @property
    def text(self) -> str:
        return "\n".join(f"{u.speaker}: {u.text}" for u in self.utterances)


@dataclasses.dataclass
class AtomicTrace:
    """Atomic factual proposition d_{i,j} in M_trace with link(d_{i,j}) = c_i."""

    trace_id: str
    chunk_id: str
    trace_index: int
    text: str
    turn_span: tuple[int, int]
    entities: list[str]


@dataclasses.dataclass
class Episode:
    """Cross-chunk clustered episode e_k in M_episode retaining provenance links."""

    episode_id: str
    summary: str
    trace_ids: list[str]
    chunk_ids: list[str]
    entities: list[str]
    mean_similarity: float


@dataclasses.dataclass
class SearchHit:
    """Retrieved item from M_trace or M_episode grounded back to M_chunk."""

    evidence_id: str
    tier: str
    score: float
    text: str
    chunk_ids: list[str]
    grounded_chunks: list[DialogueChunk]
    entities: list[str]


class HybridVectorizer:
    """Local TF-IDF + Okapi BM25 + deterministic dense feature-hashing vectorizer."""

    def __init__(
        self,
        dense_dim: int = 128,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        if dense_dim < 16:
            raise ValueError("dense_dim must be >= 16")
        self.dense_dim = dense_dim
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self.num_docs: int = 0
        self.idf: dict[str, float] = {}
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        self.avg_doc_len: float = 1.0
        self.doc_tfidf: list[dict[str, float]] = []
        self.doc_dense: list[list[float]] = []
        self._query_cache: dict[str, list[float]] = {}

    @staticmethod
    def extract_features(text: str) -> list[str]:
        """Extract normalized lexical stems, identifier tokens, and entity anchors."""
        raw_tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", text)
        features: list[str] = []
        stems_in_order: list[str] = []

        for tok in raw_tokens:
            low = tok.lower()
            if low in STOPWORDS:
                continue
            stem = stem_word(low)
            features.append(stem)
            stems_in_order.append(stem)
            if "-" in low:
                for sub in low.split("-"):
                    if sub and sub not in STOPWORDS and len(sub) >= 2:
                        features.append(stem_word(sub))

        # Bigram features for local relational phrase sensitivity
        for i in range(len(stems_in_order) - 1):
            features.append(f"bg::{stems_in_order[i]}_{stems_in_order[i + 1]}")

        # Boosted entity anchor features for sharp cross-chunk entity clustering
        for ent in extract_entities(text):
            ent_key = f"ent::{ent.lower()}"
            features.append(ent_key)
            features.append(ent_key)

        return features

    def fit(self, documents: Sequence[str]) -> "HybridVectorizer":
        """Fit corpus statistics (IDF, BM25 lengths, sparse TF-IDF, dense projections)."""
        self.num_docs = len(documents)
        self.doc_term_freqs = []
        self.doc_lengths = []
        df: Counter[str] = Counter()

        for doc in documents:
            feats = self.extract_features(doc)
            counts = Counter(feats)
            self.doc_term_freqs.append(counts)
            self.doc_lengths.append(max(1, len(feats)))
            for term in counts:
                df[term] += 1

        self.avg_doc_len = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs > 0 else 1.0
        )
        self.idf = {
            term: math.log((self.num_docs + 1.0) / (count + 1.0)) + 1.0
            for term, count in df.items()
        }

        self.doc_tfidf = [self.tfidf_vector_from_counts(c) for c in self.doc_term_freqs]
        self.doc_dense = [self.dense_hash_vector(doc) for doc in documents]
        self._query_cache.clear()
        return self

    def tfidf_vector(self, text: str) -> dict[str, float]:
        counts = Counter(self.extract_features(text))
        return self.tfidf_vector_from_counts(counts)

    def tfidf_vector_from_counts(self, counts: Counter[str]) -> dict[str, float]:
        if not counts:
            return {}
        default_idf = math.log(self.num_docs + 2.0) + 1.0
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            weight = (1.0 + math.log(tf)) * self.idf.get(term, default_idf)
            vec[term] = weight
            norm_sq += weight * weight
        if norm_sq <= 0.0:
            return {}
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return {term: w * inv_norm for term, w in vec.items()}

    def dense_hash_vector(self, text: str) -> list[float]:
        """Compute deterministic L2-normalized signed feature-hashing vector via BLAKE2b."""
        vec = [0.0] * self.dense_dim
        feats = self.extract_features(text)
        # Include character 4-grams of identifiers for morphological resilience
        compact = re.sub(r"\s+", " ", text.lower()).strip()
        char_ngrams = [
            f"c4::{compact[i : i + 4]}"
            for i in range(max(0, len(compact) - 3))
            if " " not in compact[i : i + 4]
        ]

        default_idf = math.log(self.num_docs + 2.0) + 1.0
        for feat in feats:
            weight = self.idf.get(feat, default_idf)
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h_val = int.from_bytes(digest, "little")
            bucket = h_val % self.dense_dim
            sign = 1.0 if ((h_val >> 32) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        for ngram in char_ngrams:
            digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()
            h_val = int.from_bytes(digest, "little")
            bucket = h_val % self.dense_dim
            sign = 1.0 if ((h_val >> 32) & 1) == 0 else -1.0
            vec[bucket] += sign * 0.25

        norm_sq = sum(v * v for v in vec)
        if norm_sq <= 0.0:
            return vec
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [v * inv_norm for v in vec]

    @staticmethod
    def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())

    @staticmethod
    def dense_cosine(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(vec_a, vec_b))

    def hybrid_cosine_by_index(self, idx_a: int, idx_b: int) -> float:
        """Compute hybrid sparse TF-IDF + dense hash cosine similarity in [0, 1]."""
        s_cos = self.sparse_cosine(self.doc_tfidf[idx_a], self.doc_tfidf[idx_b])
        d_cos = max(0.0, self.dense_cosine(self.doc_dense[idx_a], self.doc_dense[idx_b]))
        return min(1.0, max(0.0, 0.78 * s_cos + 0.22 * d_cos))

    def bm25_score(self, query_features: Sequence[str], doc_idx: int) -> float:
        if doc_idx >= self.num_docs or not query_features:
            return 0.0
        tf_counter = self.doc_term_freqs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0
        for term in dict.fromkeys(query_features):
            tf = tf_counter.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (doc_len / self.avg_doc_len))
            score += idf * (tf * (self.bm25_k1 + 1.0)) / denom
        return score

    def score_query(self, query: str) -> list[float]:
        """Compute hybrid BM25 + TF-IDF + dense cosine scores across all indexed docs."""
        if self.num_docs == 0:
            return []
        cached = self._query_cache.get(query)
        if cached is not None:
            return list(cached)
        q_feats = self.extract_features(query)
        q_tfidf = self.tfidf_vector_from_counts(Counter(q_feats))
        q_dense = self.dense_hash_vector(query)

        bm25_raw = [self.bm25_score(q_feats, i) for i in range(self.num_docs)]
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0

        scores: list[float] = []
        for i in range(self.num_docs):
            norm_bm25 = (bm25_raw[i] / max_bm25) if max_bm25 > 0.0 else 0.0
            s_cos = self.sparse_cosine(q_tfidf, self.doc_tfidf[i])
            d_cos = max(0.0, self.dense_cosine(q_dense, self.doc_dense[i]))
            # Require genuine lexical/entity match if sparse overlap is zero
            if s_cos == 0.0 and bm25_raw[i] == 0.0:
                scores.append(0.0)
            else:
                scores.append(0.50 * norm_bm25 + 0.38 * s_cos + 0.12 * d_cos)
        if len(self._query_cache) < 4096:
            self._query_cache[query] = list(scores)
        return scores


class HierarchicalMemoryStore:
    """Three-tier memory architecture M = (M_chunk, M_trace, M_episode)."""

    def __init__(
        self,
        chunk_budget: int = 4,
        budget_mode: str = "utterances",
        duplicate_boundary: bool = True,
        episode_similarity_threshold: float = 0.30,
        dense_dim: int = 128,
        llm_adapter: LLMAdapter | None = None,
    ) -> None:
        if chunk_budget < 1:
            raise ValueError("chunk_budget must be >= 1")
        if budget_mode not in {"utterances", "tokens"}:
            raise ValueError("budget_mode must be 'utterances' or 'tokens'")
        if not (0.0 < episode_similarity_threshold <= 1.0):
            raise ValueError("episode_similarity_threshold must be in (0, 1]")

        self.chunk_budget = chunk_budget
        self.budget_mode = budget_mode
        self.duplicate_boundary = duplicate_boundary
        self.episode_similarity_threshold = episode_similarity_threshold
        self.dense_dim = dense_dim
        self.llm_adapter = llm_adapter if llm_adapter is not None else LLMAdapter(use_live=False)

        self.chunks: list[DialogueChunk] = []
        self.chunk_by_id: dict[str, DialogueChunk] = {}
        self.traces: list[AtomicTrace] = []
        self.trace_by_id: dict[str, AtomicTrace] = {}
        self.episodes: list[Episode] = []
        self.episode_by_id: dict[str, Episode] = {}

        self.trace_vectorizer = HybridVectorizer(dense_dim=dense_dim)
        self.episode_vectorizer = HybridVectorizer(dense_dim=dense_dim)

    @classmethod
    def from_dialogue(
        cls,
        turns: Iterable[Utterance | tuple[str, str] | dict[str, str]],
        chunk_budget: int = 4,
        budget_mode: str = "utterances",
        duplicate_boundary: bool = True,
        episode_similarity_threshold: float = 0.30,
        dense_dim: int = 128,
        llm_adapter: LLMAdapter | None = None,
    ) -> "HierarchicalMemoryStore":
        """Build all three memory tiers (M_chunk, M_trace, M_episode) from dialogue turns."""
        store = cls(
            chunk_budget=chunk_budget,
            budget_mode=budget_mode,
            duplicate_boundary=duplicate_boundary,
            episode_similarity_threshold=episode_similarity_threshold,
            dense_dim=dense_dim,
            llm_adapter=llm_adapter,
        )
        store.ingest_dialogue(turns)
        return store

    def ingest_dialogue(
        self,
        turns: Iterable[Utterance | tuple[str, str] | dict[str, str]],
    ) -> None:
        """Segment turns into M_chunk, extract linked M_trace, and cluster M_episode."""
        utterances = self._normalize_turns(turns)
        self.chunks = self._build_chunks(utterances)
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}

        self.traces = self._build_traces(self.chunks)
        self.trace_by_id = {t.trace_id: t for t in self.traces}
        self.trace_vectorizer.fit([t.text for t in self.traces])

        self.episodes = self._build_episodes(self.traces)
        self.episode_by_id = {e.episode_id: e for e in self.episodes}
        self.episode_vectorizer.fit([e.summary for e in self.episodes])

    @staticmethod
    def _normalize_turns(
        turns: Iterable[Utterance | tuple[str, str] | dict[str, str]],
    ) -> list[Utterance]:
        normalized: list[Utterance] = []
        for idx, item in enumerate(turns):
            if isinstance(item, Utterance):
                normalized.append(
                    Utterance(
                        turn_id=item.turn_id,
                        speaker=item.speaker,
                        text=item.text,
                        is_boundary_duplicate=False,
                    )
                )
            elif isinstance(item, tuple) and len(item) == 2:
                normalized.append(Utterance(turn_id=idx, speaker=str(item[0]), text=str(item[1])))
            elif isinstance(item, dict):
                normalized.append(
                    Utterance(
                        turn_id=int(item.get("turn_id", idx)),
                        speaker=str(item.get("speaker", "Speaker")),
                        text=str(item["text"]),
                    )
                )
            else:
                raise TypeError(f"Unsupported dialogue turn format: {type(item)!r}")
        return normalized

    def _build_chunks(self, utterances: Sequence[Utterance]) -> list[DialogueChunk]:
        """Segment dialogue into budget-B chunks duplicating c_{i-1}[-1] into c_i[0]."""
        if not utterances:
            return []

        chunks: list[DialogueChunk] = []
        cursor = 0
        n = len(utterances)

        while cursor < n:
            chunk_idx = len(chunks)
            chunk_utts: list[Utterance] = []
            boundary_tid: int | None = None

            if chunk_idx > 0 and self.duplicate_boundary:
                prev_last = chunks[-1].utterances[-1]
                boundary_copy = Utterance(
                    turn_id=prev_last.turn_id,
                    speaker=prev_last.speaker,
                    text=prev_last.text,
                    is_boundary_duplicate=True,
                )
                chunk_utts.append(boundary_copy)
                boundary_tid = prev_last.turn_id

            if self.budget_mode == "utterances":
                # Ensure at least one new utterance is consumed per chunk even if budget == 1
                capacity = (
                    max(1, self.chunk_budget - len(chunk_utts))
                    if self.chunk_budget > 1
                    else 1
                )
                end_cursor = min(n, cursor + capacity)
                chunk_utts.extend(utterances[cursor:end_cursor])
                cursor = end_cursor
            else:
                tokens_used = sum(u.token_count for u in chunk_utts)
                added_new = 0
                while cursor < n:
                    candidate = utterances[cursor]
                    if added_new > 0 and (tokens_used + candidate.token_count) > self.chunk_budget:
                        break
                    chunk_utts.append(candidate)
                    tokens_used += candidate.token_count
                    cursor += 1
                    added_new += 1

            chunk = DialogueChunk(
                chunk_id=f"chunk_{chunk_idx}",
                chunk_index=chunk_idx,
                utterances=chunk_utts,
                prev_chunk_id=chunks[-1].chunk_id if chunks else None,
                next_chunk_id=None,
                boundary_turn_id=boundary_tid,
            )
            if chunks:
                chunks[-1].next_chunk_id = chunk.chunk_id
            chunks.append(chunk)

        return chunks

    def _build_traces(self, chunks: Sequence[DialogueChunk]) -> list[AtomicTrace]:
        """Extract atomic factual traces d_{i,j} linked to their parent chunk c_i."""
        all_traces: list[AtomicTrace] = []
        for chunk in chunks:
            raw_utts = [
                (u.turn_id, u.speaker, u.text, u.is_boundary_duplicate)
                for u in chunk.utterances
            ]
            extracted = self.llm_adapter.extract_traces(raw_utts)
            for local_idx, (trace_text, turn_span, entities) in enumerate(extracted):
                trace = AtomicTrace(
                    trace_id=f"trace_{chunk.chunk_index}_{local_idx}",
                    chunk_id=chunk.chunk_id,
                    trace_index=len(all_traces),
                    text=trace_text,
                    turn_span=turn_span,
                    entities=entities,
                )
                all_traces.append(trace)
        return all_traces

    def _build_episodes(self, traces: Sequence[AtomicTrace]) -> list[Episode]:
        """Cluster cross-chunk traces above cosine threshold rho using average-linkage clustering."""
        m = len(traces)
        if m < 2:
            return []

        sim_matrix: list[list[float]] = [[0.0] * m for _ in range(m)]
        for i in range(m):
            sim_matrix[i][i] = 1.0
            for j in range(i + 1, m):
                sim = self.trace_vectorizer.hybrid_cosine_by_index(i, j)
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim

        clusters: list[list[int]] = [[i] for i in range(m)]

        while len(clusters) > 1:
            best_pair: tuple[int, int] | None = None
            best_sim = -1.0

            for ci in range(len(clusters)):
                for cj in range(ci + 1, len(clusters)):
                    # Prefer / require at least one cross-chunk pair when merging above rho
                    total_sim = 0.0
                    pair_count = 0
                    for idx_a in clusters[ci]:
                        for idx_b in clusters[cj]:
                            total_sim += sim_matrix[idx_a][idx_b]
                            pair_count += 1
                    avg_sim = total_sim / pair_count
                    if avg_sim >= self.episode_similarity_threshold and avg_sim > best_sim:
                        best_sim = avg_sim
                        best_pair = (ci, cj)

            if best_pair is None:
                break

            i_merge, j_merge = best_pair
            clusters[i_merge] = sorted(clusters[i_merge] + clusters[j_merge])
            del clusters[j_merge]

        episodes: list[Episode] = []
        for cluster_indices in clusters:
            if len(cluster_indices) < 2:
                continue
            member_traces = [traces[idx] for idx in cluster_indices]
            ordered_chunks: list[str] = []
            for tr in member_traces:
                if tr.chunk_id not in ordered_chunks:
                    ordered_chunks.append(tr.chunk_id)

            # Retain cross-chunk episode clusters spanning >= 2 chunks
            if len(ordered_chunks) < 2:
                continue

            pair_sims = [
                sim_matrix[cluster_indices[a]][cluster_indices[b]]
                for a in range(len(cluster_indices))
                for b in range(a + 1, len(cluster_indices))
            ]
            mean_sim = sum(pair_sims) / len(pair_sims)

            entity_counts: Counter[str] = Counter()
            ordered_entities: list[str] = []
            for tr in member_traces:
                for ent in tr.entities:
                    entity_counts[ent] += 1
                    if ent not in ordered_entities:
                        ordered_entities.append(ent)

            shared_entities = [e for e, count in entity_counts.most_common() if count >= 2]
            if not shared_entities:
                shared_entities = ordered_entities[:3]

            summary = self.llm_adapter.summarize_episode(
                [tr.text for tr in member_traces],
                shared_entities,
            )
            episodes.append(
                Episode(
                    episode_id=f"episode_{len(episodes)}",
                    summary=summary,
                    trace_ids=[tr.trace_id for tr in member_traces],
                    chunk_ids=ordered_chunks,
                    entities=ordered_entities,
                    mean_similarity=round(mean_sim, 4),
                )
            )

        return episodes

    def link(self, trace_or_id: AtomicTrace | str) -> DialogueChunk:
        """Resolve provenance mapping link(d_{i,j}) = c_i back to M_chunk."""
        trace = (
            self.trace_by_id[trace_or_id]
            if isinstance(trace_or_id, str)
            else trace_or_id
        )
        return self.chunk_by_id[trace.chunk_id]

    def trace_similarity(self, trace_id_a: str, trace_id_b: str) -> float:
        """Return the hybrid cosine similarity between two atomic traces."""
        tr_a = self.trace_by_id[trace_id_a]
        tr_b = self.trace_by_id[trace_id_b]
        return self.trace_vectorizer.hybrid_cosine_by_index(tr_a.trace_index, tr_b.trace_index)

    def search(
        self,
        query: str,
        tier: str = "both",
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> list[SearchHit]:
        """Search M_trace and/or M_episode and ground hits back to source chunks in M_chunk."""
        if tier not in {"trace", "episode", "both"}:
            raise ValueError("tier must be 'trace', 'episode', or 'both'")
        if top_k < 1 or not query.strip():
            return []

        candidates: list[SearchHit] = []

        if tier in {"trace", "both"} and self.traces:
            trace_scores = self.trace_vectorizer.score_query(query)
            for trace, sc in zip(self.traces, trace_scores):
                if sc >= min_score:
                    parent_chunk = self.link(trace)
                    candidates.append(
                        SearchHit(
                            evidence_id=trace.trace_id,
                            tier="trace",
                            score=round(sc, 6),
                            text=trace.text,
                            chunk_ids=[parent_chunk.chunk_id],
                            grounded_chunks=[parent_chunk],
                            entities=list(trace.entities),
                        )
                    )

        if tier in {"episode", "both"} and self.episodes:
            episode_scores = self.episode_vectorizer.score_query(query)
            for ep, sc in zip(self.episodes, episode_scores):
                if sc >= min_score:
                    grounded = [self.chunk_by_id[cid] for cid in ep.chunk_ids]
                    candidates.append(
                        SearchHit(
                            evidence_id=ep.episode_id,
                            tier="episode",
                            score=round(sc, 6),
                            text=ep.summary,
                            chunk_ids=list(ep.chunk_ids),
                            grounded_chunks=grounded,
                            entities=list(ep.entities),
                        )
                    )

        candidates.sort(key=lambda h: (-h.score, h.evidence_id))
        return candidates[:top_k]
