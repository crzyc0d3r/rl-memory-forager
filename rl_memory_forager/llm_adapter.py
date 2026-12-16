"""Optional stdlib HTTP LLM adapter with deterministic local fallback.

Supports live calls when ``OPENAI_API_KEY`` or ``ANTHROPIC_API_KEY`` (paired
with ``ANTHROPIC_MODEL``) is configured and ``use_live`` is enabled, using
only ``urllib.request`` from the Python standard library. Falls back to
deterministic syntactic extraction, co-reference resolution, episode
synthesis, and slot-residual answer extraction when offline or unset.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from typing import Sequence

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "across",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "for",
        "from",
        "further",
        "got",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "me",
        "more",
        "most",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "okay",
        "on",
        "once",
        "only",
        "onto",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "right",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "sure",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "today",
        "too",
        "under",
        "until",
        "up",
        "very",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "yes",
        "yesterday",
        "yet",
        "you",
        "your",
    }
)

NON_ENTITY_CAPITALIZED: frozenset[str] = frozenset(
    {
        "Alice",
        "Also",
        "And",
        "Archive",
        "Audit",
        "Bob",
        "But",
        "By",
        "Carol",
        "Cloud",
        "Cluster",
        "Dan",
        "Database",
        "Deployment",
        "Failover",
        "Finally",
        "Fyi",
        "FYI",
        "Good",
        "Got",
        "Great",
        "He",
        "Hello",
        "Her",
        "Here",
        "Hi",
        "His",
        "Host",
        "However",
        "In",
        "Ingress",
        "It",
        "Its",
        "Let",
        "Meanwhile",
        "Morning",
        "Next",
        "Node",
        "Note",
        "Now",
        "Okay",
        "On",
        "On-call",
        "Payload",
        "Please",
        "Production",
        "Region",
        "Right",
        "Service",
        "She",
        "Sounds",
        "Standby",
        "Storage",
        "Sure",
        "System",
        "Team",
        "Telemetry",
        "Thanks",
        "That",
        "The",
        "Their",
        "Then",
        "There",
        "These",
        "They",
        "This",
        "Today",
        "Vault",
        "We",
        "What",
        "When",
        "Where",
        "Which",
        "Who",
        "Why",
        "Yes",
        "Yesterday",
    }
)

CHATTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:thanks|thank you|sounds good|got it|good morning|hello|hi)\b[^0-9A-Z-]*$", re.IGNORECASE),
    re.compile(r"^let'?s\s+review\b", re.IGNORECASE),
    re.compile(r"\?\s*$"),
)

LEADING_FILLER_RE = re.compile(
    r"^(?:sure|right|okay|ok|great|also|meanwhile|finally|by the way|fyi|note that|and)\s*,\s*",
    re.IGNORECASE,
)

TRAILING_MODIFIERS = frozenset(
    {
        "across",
        "after",
        "at",
        "before",
        "during",
        "for",
        "in",
        "on",
        "today",
        "under",
        "while",
        "with",
        "yesterday",
    }
)

RELATIONAL_BOUNDARY_WORDS = frozenset(
    {
        "are",
        "assigned",
        "attached",
        "backed",
        "backing",
        "belongs",
        "configured",
        "connected",
        "connecting",
        "deployed",
        "did",
        "do",
        "does",
        "enforced",
        "enforces",
        "exposed",
        "exposes",
        "for",
        "forwarding",
        "forwards",
        "handled",
        "handles",
        "has",
        "have",
        "hosted",
        "hosting",
        "hosts",
        "in",
        "is",
        "leads",
        "managed",
        "manages",
        "maintaining",
        "maintains",
        "mirrors",
        "notified",
        "notifies",
        "of",
        "on",
        "owned",
        "owns",
        "persisted",
        "persisting",
        "persists",
        "protecting",
        "protects",
        "replicates",
        "routed",
        "routes",
        "running",
        "runs",
        "secured",
        "secures",
        "securing",
        "serving",
        "stores",
        "storing",
        "that",
        "transmits",
        "updated",
        "used",
        "uses",
        "using",
        "was",
        "were",
    }
)


def stem_word(token: str) -> str:
    """Apply lightweight deterministic suffix stemming for lexical alignment."""
    w = token.lower().strip(".,;:!?\"'()[]{}")
    if len(w) <= 3 or any(ch.isdigit() for ch in w) or "-" in w:
        return w
    for suffix in ("ingly", "edly", "ment", "tion", "sion", "ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            stem = w[: -len(suffix)]
            if stem.endswith("i"):
                stem = stem[:-1] + "y"
            return stem
    return w


def extract_entities(text: str) -> list[str]:
    """Extract ordered structured identifiers and named entities from text."""
    cleaned = re.sub(r"'s\b", "", text)
    found: list[str] = []
    seen_lower: set[str] = set()

    def _add(candidate: str) -> None:
        cand = candidate.strip(".,;:!?\"'()[]{}")
        if not cand or len(cand) < 2:
            return
        low = cand.lower()
        if low in STOPWORDS or cand in NON_ENTITY_CAPITALIZED:
            return
        if low not in seen_lower:
            seen_lower.add(low)
            found.append(cand)

    # 1. Hyphenated or hash-prefixed identifiers (e.g., Service-Atlas, eu-north-2, AES-256-GCM, #ops-pager)
    #    and Title + ProperName pairs (e.g., Project Orion, Service Helios, Elena Vance).
    combined_pattern = re.compile(
        r"(?:#[A-Za-z0-9_-]+)"
        r"|(?:[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)"
        r"|(?:(?:Project|Service|Module|Cluster|Vault|Node|Gateway|Team|Dr\.)\s+[A-Z][A-Za-z0-9_]*)"
        r"|(?:[A-Z][a-z]+\s+[A-Z][a-z]+)"
        r"|(?:\b[A-Z][A-Za-z0-9_]{2,}\b)"
    )
    for match in combined_pattern.finditer(cleaned):
        token = match.group(0)
        # Skip plain lowercase hyphenated durations or modifiers like "on-call" when checking bridge entities
        if token.lower() in {"on-call", "write-ahead-log", "real-time", "end-to-end", "multi-turn"}:
            continue
        _add(token)

    return found


def extract_target_attribute_stems(question: str) -> set[str]:
    """Identify target attribute stems requested near the question's interrogative head."""
    tokens = re.findall(r"[A-Za-z0-9#-]+", question)
    if not tokens:
        return set()

    wh_words = {"what", "which", "who", "where", "when", "how"}
    start_idx = 0
    for idx, tok in enumerate(tokens):
        if tok.lower() in wh_words:
            start_idx = idx + 1
            break

    attr_tokens: list[str] = []
    for tok in tokens[start_idx:]:
        low = tok.lower()
        if low in RELATIONAL_BOUNDARY_WORDS and attr_tokens:
            break
        if low not in STOPWORDS and low not in wh_words:
            # Stop if we hit a clear named seed entity
            if "-" in tok and tok[0].isupper():
                break
            attr_tokens.append(stem_word(low))
            if len(attr_tokens) >= 3:
                break

    if not attr_tokens and tokens[0].lower() == "who":
        for tok in tokens[1:4]:
            low = tok.lower()
            if low not in STOPWORDS and not (tok[0].isupper() and len(tok) > 2):
                attr_tokens.append(stem_word(low))

    return set(attr_tokens)


class LLMAdapter:
    """Stdlib ``urllib.request`` LLM adapter with deterministic local fallback."""

    def __init__(
        self,
        use_live: bool | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.openai_base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
        ).strip()

        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.anthropic_model = os.environ.get("ANTHROPIC_MODEL", "").strip()
        self.anthropic_base_url = os.environ.get(
            "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages"
        ).strip()

        has_openai = bool(self.openai_api_key)
        has_anthropic = bool(self.anthropic_api_key and self.anthropic_model)

        if use_live is None:
            self.use_live = has_openai or has_anthropic
        else:
            self.use_live = bool(use_live) and (has_openai or has_anthropic)

    @property
    def active_provider(self) -> str:
        """Return the active provider identifier ('openai', 'anthropic', or 'deterministic-local')."""
        if not self.use_live:
            return "deterministic-local"
        if self.openai_api_key:
            return f"openai:{self.openai_model}"
        if self.anthropic_api_key and self.anthropic_model:
            return f"anthropic:{self.anthropic_model}"
        return "deterministic-local"

    def _complete_live(self, system_prompt: str, user_prompt: str) -> str | None:
        """Issue an HTTP completion call via stdlib ``urllib.request``, returning None on failure."""
        if not self.use_live:
            return None

        try:
            if self.openai_api_key:
                payload = json.dumps(
                    {
                        "model": self.openai_model,
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    self.openai_base_url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.openai_api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()

            if self.anthropic_api_key and self.anthropic_model:
                payload = json.dumps(
                    {
                        "model": self.anthropic_model,
                        "max_tokens": 256,
                        "temperature": 0.0,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    self.anthropic_base_url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": self.anthropic_api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                blocks = body.get("content", [])
                if blocks and isinstance(blocks[0], dict):
                    return str(blocks[0].get("text", "")).strip()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, ValueError, OSError):
            return None
        return None

    def extract_traces(
        self,
        chunk_utterances: Sequence[tuple[int, str, str, bool]],
    ) -> list[tuple[str, tuple[int, int], list[str]]]:
        """Extract atomic factual traces ``(text, (start_turn, end_turn), entities)`` from a chunk.

        Resolves cross-utterance pronouns (``It``, ``Its``, ``They``, ``Their``)
        against preceding entities within the same chunk, enabling boundary
        utterance duplicates in ``c_i`` to preserve co-reference across chunks.
        """
        if not chunk_utterances:
            return []

        if self.use_live:
            formatted = "\n".join(
                f"[Turn {tid}] {spk}: {txt}" for tid, spk, txt, _ in chunk_utterances
            )
            live_out = self._complete_live(
                "Extract self-contained atomic factual propositions with pronouns resolved. "
                "Output one factual sentence per line without numbering.",
                formatted,
            )
            if live_out:
                start_t = chunk_utterances[0][0]
                end_t = chunk_utterances[-1][0]
                results: list[tuple[str, tuple[int, int], list[str]]] = []
                for line in live_out.splitlines():
                    cleaned_line = line.strip(" -*\t")
                    if len(cleaned_line) >= 6:
                        results.append((cleaned_line, (start_t, end_t), extract_entities(cleaned_line)))
                if results:
                    return results

        return self._deterministic_extract_traces(chunk_utterances)

    def _deterministic_extract_traces(
        self,
        chunk_utterances: Sequence[tuple[int, str, str, bool]],
    ) -> list[tuple[str, tuple[int, int], list[str]]]:
        traces: list[tuple[str, tuple[int, int], list[str]]] = []
        active_referent: str | None = None
        has_non_boundary = any(not is_dup for _, _, _, is_dup in chunk_utterances)

        for turn_id, _speaker, raw_text, is_boundary_duplicate in chunk_utterances:
            text = raw_text.strip()
            # Strip conversational filler prefixes repeatedly (e.g., "Right, also, ...")
            while True:
                updated = LEADING_FILLER_RE.sub("", text).strip()
                if updated == text:
                    break
                text = updated

            resolved = self._resolve_pronouns(text, active_referent)
            utterance_entities = extract_entities(resolved)
            if utterance_entities:
                active_referent = utterance_entities[0]

            # Boundary duplicate utterances serve as co-reference anchors for c_i;
            # their primary trace was already emitted in c_{i-1}.
            if is_boundary_duplicate and has_non_boundary:
                continue

            if any(pat.search(resolved) for pat in CHATTER_PATTERNS):
                continue

            clauses = [c.strip() for c in re.split(r";\s+|\.\s+(?=[A-Z0-9#])", resolved) if c.strip()]
            for clause in clauses:
                clause_clean = clause.rstrip(".") + "."
                words = re.findall(r"[A-Za-z0-9#-]+", clause_clean)
                if len(words) < 3:
                    continue
                if any(pat.search(clause_clean) for pat in CHATTER_PATTERNS):
                    continue
                c_entities = extract_entities(clause_clean)
                traces.append((clause_clean, (turn_id, turn_id), c_entities))

        return traces

    @staticmethod
    def _resolve_pronouns(text: str, active_referent: str | None) -> str:
        """Replace leading or clause-level anaphoric pronouns using the active chunk referent."""
        if not active_referent:
            return text

        # Leading possessive: "Its port..." -> "Project-Orion's port..."
        possessive_lead = re.match(r"^(?:Its|Their|His|Her)\b\s+(.*)$", text)
        if possessive_lead:
            return f"{active_referent}'s {possessive_lead.group(1)}"

        # Leading subject pronoun or demonstrative: "It forwards..." / "That service forwards..."
        subject_lead = re.match(
            r"^(?:It|They|He|She|(?:This|That)\s+[a-z][a-z0-9_-]*)\b\s+(.*)$",
            text,
        )
        if subject_lead:
            return f"{active_referent} {subject_lead.group(1)}"

        # Mid-sentence possessive when the referent is absent from the clause
        if active_referent.lower() not in text.lower() and re.search(r"\bits\b", text, re.IGNORECASE):
            return re.sub(r"\bits\b", f"{active_referent}'s", text, count=1, flags=re.IGNORECASE)

        return text

    def summarize_episode(self, trace_texts: Sequence[str], shared_entities: Sequence[str]) -> str:
        """Synthesize a cross-chunk episode summary from clustered atomic traces."""
        if not trace_texts:
            return ""

        if self.use_live:
            joined = "\n".join(f"- {t}" for t in trace_texts)
            live_summary = self._complete_live(
                "Summarize these related cross-chunk factual traces into one dense factual paragraph "
                "preserving every entity name, identifier, cipher, region, and port number.",
                joined,
            )
            if live_summary:
                return live_summary

        deduped: list[str] = []
        seen: set[str] = set()
        for trace in trace_texts:
            norm = trace.strip()
            key = norm.lower()
            if norm and key not in seen:
                seen.add(key)
                deduped.append(norm)

        digest = hashlib.sha256("||".join(deduped).encode("utf-8")).hexdigest()[:6]
        anchor = ", ".join(shared_entities[:3]) if shared_entities else f"cluster-{digest}"
        return f"Episode [{anchor}]: " + " | ".join(deduped)

    def synthesize_answer(
        self,
        question: str,
        consolidated_memories: Sequence[str],
        grounded_evidence: Sequence[str] = (),
    ) -> str:
        """Synthesize a concise answer to ``question`` from consolidated memories or evidence."""
        sources = list(consolidated_memories) if consolidated_memories else list(grounded_evidence)
        if not sources:
            return "unknown"

        if self.use_live:
            context_block = "\n".join(f"- {item}" for item in sources)
            live_ans = self._complete_live(
                "Answer the user question concisely using ONLY the exact entity, identifier, or value "
                "from the provided memory notes. If the answer is not present, output 'unknown'.",
                f"Memory Notes:\n{context_block}\n\nQuestion: {question}",
            )
            if live_ans:
                return live_ans

        return self._deterministic_synthesize_answer(question, sources)

    def _deterministic_synthesize_answer(
        self,
        question: str,
        sources: Sequence[str],
    ) -> str:
        target_stems = extract_target_attribute_stems(question)
        q_entities_lower = {e.lower() for e in extract_entities(question)}
        all_q_stems = {
            stem_word(tok)
            for tok in re.findall(r"[A-Za-z0-9#-]+", question)
            if tok.lower() not in STOPWORDS
        }

        # Split sources into atomic propositions while tracking chronological order
        clauses: list[str] = []
        for entry in sources:
             cleaned_entry = re.sub(r"^Episode\s*\[[^\]]*\]\s*:\s*", "", entry.strip())
             for part in re.split(r"\s*\|\s*|\n+|;\s+", cleaned_entry):
                 part_str = part.strip()
                 if part_str:
                     clauses.append(part_str)

        if not clauses:
            return "unknown"

        best_clause = ""
        best_score = -1.0

        for idx, clause in enumerate(clauses):
            if q_entities_lower and re.match(r"^(?:its|it|their|they)\b", clause.strip(), re.IGNORECASE):
                # Unresolved anaphoric subject cannot be safely attributed to a named query entity
                continue
            raw_tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", clause)
            clause_stems = {stem_word(t) for t in raw_tokens if t.lower() not in STOPWORDS}
            if target_stems:
                overlap = len(target_stems & clause_stems) / len(target_stems)
            else:
                overlap = len(all_q_stems & clause_stems) / max(1, len(all_q_stems))

            if overlap <= 0.0:
                continue

            # Ensure the clause contains at least one candidate answer token beyond target attribute words
            non_target_tokens = [
                t
                for t in raw_tokens
                if t.lower() not in STOPWORDS
                and stem_word(t) not in target_stems
                and t.lower() not in q_entities_lower
            ]
            if not non_target_tokens:
                continue

            # Bonus if a seed entity or later consolidated hop matches
            recency_bonus = 0.02 * idx
            seed_bonus = 0.05 if any(qe in clause.lower() for qe in q_entities_lower) else 0.0
            score = overlap + recency_bonus + seed_bonus
            if score >= best_score:
                best_score = score
                best_clause = clause

        if best_score <= 0.0 or not best_clause:
            return "unknown"

        return self._extract_value_from_clause(
            best_clause,
            target_stems=target_stems,
            all_q_stems=all_q_stems,
            q_entities_lower=q_entities_lower,
        )

    @staticmethod
    def _extract_value_from_clause(
        clause: str,
        target_stems: set[str],
        all_q_stems: set[str],
        q_entities_lower: set[str],
    ) -> str:
        """Extract the concise answer span from the highest-scoring factual proposition."""
        tokens = re.findall(r"#[A-Za-z0-9_-]+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", clause)
        if not tokens:
            return "unknown"

        # Strategy 1: Locate the last token matching target_stems and extract the value span following it.
        last_target_pos = -1
        for idx, tok in enumerate(tokens):
            if stem_word(tok) in target_stems:
                last_target_pos = idx

        if last_target_pos != -1 and last_target_pos + 1 < len(tokens):
            tail: list[str] = []
            bridge_verbs = {
                "is",
                "was",
                "are",
                "were",
                "to",
                "as",
                "of",
                "on",
                "in",
                "at",
                "via",
                "updated",
                "changed",
                "set",
                "configured",
                "equals",
                "named",
            }
            started = False
            for tok in tokens[last_target_pos + 1 :]:
                low = tok.lower()
                if not started and (low in bridge_verbs or low in STOPWORDS or stem_word(tok) in target_stems):
                    continue
                if started and (low in TRAILING_MODIFIERS or low in STOPWORDS):
                    break
                started = True
                tail.append(tok)
                # Single coded identifier or two-word proper name is sufficient
                if "-" in tok or any(ch.isdigit() for ch in tok) or tok.startswith("#") or len(tail) >= 2:
                    break
            if tail:
                return " ".join(tail)

        # Strategy 2: Residual extraction (non-stopword tokens absent from question stems and seed entities).
        clause_entities = extract_entities(clause)
        non_seed_entities = [e for e in clause_entities if e.lower() not in q_entities_lower]
        # In a clause like "Elena-Vance leads Team-Sentinel" or "Storage vault Vault-7 enforces ChaCha20",
        # if there are two non-seed entities, the later/unmentioned value or subject is chosen cleanly.
        residuals = [
            tok
            for tok in tokens
            if tok.lower() not in STOPWORDS
            and tok.lower() not in TRAILING_MODIFIERS
            and stem_word(tok) not in all_q_stems
            and tok.lower() not in q_entities_lower
        ]
        if residuals:
            # Prefer structured entity/value tokens among residuals
            coded = [
                r
                for r in residuals
                if "-" in r or any(ch.isdigit() for ch in r) or r.startswith("#") or r[0].isupper()
            ]
            if coded:
                # Return the last coded token (typically the object/value slot, or sole subject in "Who leads X?")
                return coded[-1]
            return " ".join(residuals[:2])

        if non_seed_entities:
            return non_seed_entities[-1]

        return tokens[-1]
