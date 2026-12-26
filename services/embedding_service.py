"""Milestone 14: Semantic Long-Term Memory Service using EmbeddingGemma 2.

Uses Sarvam Token Factory's OpenAI-compatible Embeddings API
(`POST https://api.sarvam.ai/v2/embeddings`) via `SarvamClientService.post_token_factory_json`.

Strict requirements enforced:
  - Model: `embeddinggemma-2` (configurable via `SARVAM_EMBEDDING_MODEL`)
  - Vector dimensionality: 768 floats (never passes unsupported `dimensions` parameter)
  - Mandatory task prefixes:
      * Document indexing: `"title: none | text: "`
      * Search queries:    `"task: search result | query: "`
  - Deduplication via SHA-256 `content_hash` + `UNIQUE(source_type, source_id)`
  - Batch embedding for incremental historical re-indexing
  - Safe norm-guarded cosine similarity retrieval with metadata filtering
  - Graceful degradation: embedding failures never crash core task/plan flows
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from database.db import Database, get_db, utc_now_iso
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)

DEFAULT_EMBEDDING_MODEL = "embeddinggemma-2"
EMBEDDINGS_API_PATH = "/v2/embeddings"
EXPECTED_DIMENSIONS = 768
MAX_INPUT_CHARS = 18000  # well within EmbeddingGemma 2's 8,192 estimated-token cap
DEFAULT_BATCH_SIZE = 24

# Mandatory prefixes per Sarvam EmbeddingGemma 2 specification.
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "

MemorySourceType = Literal["task_analysis", "sprint", "agent_plan"]


class EmbeddingValidationError(SarvamServiceError):
    """Raised when embedding inputs or returned vectors fail validation."""


class SemanticMemoryMatch(BaseModel):
    """Ranked semantic memory retrieval result linked to its original SQLite record."""

    memory_id: int
    source_type: MemorySourceType
    source_id: str
    title: str
    content_snippet: str
    similarity: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = ""


def compute_content_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()[:24]


def apply_document_prefix(text: str) -> str:
    clean = (text or "").strip()[:MAX_INPUT_CHARS]
    if clean.startswith(DOCUMENT_PREFIX):
        return clean
    return f"{DOCUMENT_PREFIX}{clean}"


def apply_query_prefix(query: str) -> str:
    clean = (query or "").strip()[:MAX_INPUT_CHARS]
    if clean.startswith(QUERY_PREFIX):
        return clean
    return f"{QUERY_PREFIX}{clean}"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Norm-guarded cosine similarity (exact dot product for unit-length vectors)."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def build_analysis_memory(row: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Build `(source_id, title, content_text, metadata)` from a `task_analyses` row."""
    source_id = str(row["id"])
    raw_task = str(row.get("raw_task") or "").strip()
    title = raw_task[:120] or f"Task Analysis #{source_id}"
    parts = [
        f"Task: {raw_task}",
        f"Summary: {row.get('task_summary', '')}",
        f"Blocker: {row.get('detected_blocker', 'Unknown or other')}",
        f"Explanation: {row.get('blocker_explanation', '')}",
        f"Intervention: {row.get('recommended_intervention', '')}",
        f"First action: {row.get('first_action', '')}",
    ]
    meta = {
        "detected_blocker": row.get("detected_blocker", ""),
        "complexity": row.get("complexity", ""),
        "estimated_time": row.get("estimated_time", ""),
        "first_action": str(row.get("first_action") or "")[:140],
        "recommended_intervention": str(row.get("recommended_intervention") or "")[:180],
        "created_at": row.get("created_at", ""),
    }
    return source_id, title, "\n".join(parts), meta


def build_sprint_memory(row: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Build `(source_id, title, content_text, metadata)` from a finalized `sprints` row."""
    source_id = str(row["id"])
    task_name = str(row.get("task_name") or "").strip()
    dur_min = round(int(row.get("actual_duration_sec") or 0) / 60.0, 1)
    title = task_name[:120] or f"Sprint #{source_id}"
    parts = [
        f"Sprint task: {task_name}",
        f"Objective: {row.get('sprint_objective', '')}",
        f"Blocker: {row.get('detected_blocker', 'Unknown or other')}",
        f"Status: {row.get('status', '')} ({row.get('completed_steps', 0)}/{row.get('total_steps', 0)} steps, {dur_min} min)",
        f"Outcome: {row.get('outcome') or ''}",
        f"Reflection: {row.get('reflection') or ''}",
    ]
    meta = {
        "detected_blocker": row.get("detected_blocker", ""),
        "status": row.get("status", ""),
        "outcome": row.get("outcome") or "",
        "completed_steps": int(row.get("completed_steps") or 0),
        "total_steps": int(row.get("total_steps") or 0),
        "actual_duration_min": dur_min,
        "reflection": str(row.get("reflection") or "")[:180],
        "start_time": row.get("start_time", ""),
    }
    return source_id, title, "\n".join(parts), meta


def build_agent_plan_memory(row: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Build `(source_id, title, content_text, metadata)` from an `agent_plans` row."""
    source_id = str(row["plan_id"])
    goal = str(row.get("goal") or "").strip()
    title = goal[:120] or f"Agent Plan {source_id}"
    verified = int(row.get("verified_steps") or 0)
    total = int(row.get("total_steps") or 0)
    parts = [
        f"Execution goal: {goal}",
        f"Summary: {row.get('summary', '')}",
        f"Status: {row.get('status', '')} ({verified}/{total} steps verified)",
    ]
    meta = {
        "status": row.get("status", ""),
        "verified_steps": verified,
        "total_steps": total,
        "failed_steps": int(row.get("failed_steps") or 0),
        "created_at": row.get("created_at", ""),
    }
    return source_id, title, "\n".join(parts), meta


class EmbeddingService:
    """Dedicated EmbeddingGemma 2 semantic memory service backed by SQLite."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        model: Optional[str] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_model = model

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model.strip()
        return self.ai.resolve_model_id("SARVAM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL, setting_key="sarvam_embedding_model")

    def embed_texts(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        feature: str = "embeddings",
    ) -> list[list[float]]:
        """Embed a non-empty batch of strings using mandatory EmbeddingGemma 2 prefixes."""
        if not texts:
            raise EmbeddingValidationError("Cannot embed an empty list of texts.")

        prefixed = [
            apply_query_prefix(t) if is_query else apply_document_prefix(t)
            for t in texts
        ]
        model = self.get_model()
        t0 = time.perf_counter()
        try:
            # Never send `dimensions` — Sarvam's /v2/embeddings returns 400 if set.
            response = self.ai.post_token_factory_json(
                EMBEDDINGS_API_PATH,
                {"model": model, "input": prefixed},
                timeout=45.0,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            data_items = response.get("data")
            if not isinstance(data_items, list) or len(data_items) != len(prefixed):
                raise EmbeddingValidationError(
                    "Embeddings API returned an unexpected number of vectors."
                )

            ordered = sorted(data_items, key=lambda item: int(item.get("index", 0)))
            vectors: list[list[float]] = []
            for item in ordered:
                vec = item.get("embedding")
                if not isinstance(vec, list) or len(vec) != EXPECTED_DIMENSIONS:
                    got = len(vec) if isinstance(vec, list) else "non-list"
                    raise EmbeddingValidationError(
                        f"Expected {EXPECTED_DIMENSIONS}-dim EmbeddingGemma 2 vector, got {got}."
                    )
                vectors.append([float(x) for x in vec])

            usage = response.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or prompt_tokens)
            self.ai.record_usage(
                feature=feature,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=total_tokens,
                success=True,
                latency_ms=latency_ms,
            )
            return vectors
        except (SarvamConfigError, EmbeddingValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self.ai.record_usage(feature=feature, model=model, success=False, error_message=str(exc), latency_ms=latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self.ai.record_usage(feature=feature, model=model, success=False, error_message=friendly, latency_ms=latency_ms)
            raise SarvamServiceError(friendly) from exc

    def _upsert_memory(
        self,
        *,
        source_type: MemorySourceType,
        source_id: str,
        title: str,
        content_text: str,
        content_hash: str,
        model: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        self.db.execute(
            """
            INSERT INTO semantic_memories (
                source_type, source_id, title, content_text, content_hash,
                model, dimensions, embedding_json, metadata_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_type, source_id) DO UPDATE SET
                title = excluded.title,
                content_text = excluded.content_text,
                content_hash = excluded.content_hash,
                model = excluded.model,
                dimensions = excluded.dimensions,
                embedding_json = excluded.embedding_json,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                source_type,
                source_id,
                title[:200],
                content_text[:MAX_INPUT_CHARS],
                content_hash,
                model,
                len(embedding),
                json.dumps(embedding),
                json.dumps(metadata, ensure_ascii=False),
                now,
                now,
            ),
        )

    def _get_existing_hashes(self) -> dict[tuple[str, str], str]:
        rows = self.db.fetch_all("SELECT source_type, source_id, content_hash FROM semantic_memories")
        return {(r["source_type"], r["source_id"]): r["content_hash"] for r in rows}

    def index_record(
        self,
        source_type: MemorySourceType,
        source_id: str,
        title: str,
        content_text: str,
        metadata: Optional[dict[str, Any]] = None,
        *,
        force: bool = False,
    ) -> bool:
        """Index one record if new or changed. Returns True if embedded, False if skipped."""
        clean_text = (content_text or "").strip()
        if not clean_text:
            return False
        content_hash = compute_content_hash(clean_text)
        if not force:
            existing = self.db.fetch_one(
                "SELECT content_hash FROM semantic_memories WHERE source_type = ? AND source_id = ?",
                (source_type, str(source_id)),
            )
            if existing and existing.get("content_hash") == content_hash:
                return False

        vector = self.embed_texts([clean_text], is_query=False, feature="embeddings_index")[0]
        self._upsert_memory(
            source_type=source_type,
            source_id=str(source_id),
            title=title,
            content_text=clean_text,
            content_hash=content_hash,
            model=self.get_model(),
            embedding=vector,
            metadata=metadata or {},
        )
        return True

    def reindex_all_history(
        self,
        *,
        force: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[str, int]:
        """Batch-index all new/updated analyses, finalized sprints, and agent plans."""
        existing = {} if force else self._get_existing_hashes()
        candidates: list[tuple[MemorySourceType, str, str, str, str, dict[str, Any]]] = []
        skipped = 0

        # 1. Task analyses
        for row in self.db.fetch_all("SELECT * FROM task_analyses ORDER BY id ASC"):
            sid, title, content, meta = build_analysis_memory(row)
            chash = compute_content_hash(content)
            if existing.get(("task_analysis", sid)) == chash:
                skipped += 1
            else:
                candidates.append(("task_analysis", sid, title, content, chash, meta))

        # 2. Finalized sprints (never index live in_progress/paused drafts)
        for row in self.db.fetch_all(
            "SELECT * FROM sprints WHERE status IN ('completed', 'partial', 'interrupted') ORDER BY id ASC"
        ):
            sid, title, content, meta = build_sprint_memory(row)
            chash = compute_content_hash(content)
            if existing.get(("sprint", sid)) == chash:
                skipped += 1
            else:
                candidates.append(("sprint", sid, title, content, chash, meta))

        # 3. Agent plans with step counts
        for row in self.db.fetch_all(
            """
            SELECT p.*,
                (SELECT COUNT(*) FROM agent_plan_steps s WHERE s.plan_id = p.plan_id) AS total_steps,
                (SELECT COUNT(*) FROM agent_plan_steps s WHERE s.plan_id = p.plan_id AND s.status = 'verified') AS verified_steps,
                (SELECT COUNT(*) FROM agent_plan_steps s WHERE s.plan_id = p.plan_id AND s.status = 'failed') AS failed_steps
            FROM agent_plans p
            ORDER BY p.created_at ASC
            """
        ):
            sid, title, content, meta = build_agent_plan_memory(row)
            chash = compute_content_hash(content)
            if existing.get(("agent_plan", sid)) == chash:
                skipped += 1
            else:
                candidates.append(("agent_plan", sid, title, content, chash, meta))

        indexed = 0
        failed = 0
        step = max(1, min(32, int(batch_size)))
        model = self.get_model()

        for i in range(0, len(candidates), step):
            chunk = candidates[i : i + step]
            texts = [item[3] for item in chunk]
            try:
                vectors = self.embed_texts(texts, is_query=False, feature="embeddings_batch")
                for item, vec in zip(chunk, vectors):
                    stype, sid, title, content, chash, meta = item
                    self._upsert_memory(
                        source_type=stype,
                        source_id=sid,
                        title=title,
                        content_text=content,
                        content_hash=chash,
                        model=model,
                        embedding=vec,
                        metadata=meta,
                    )
                    indexed += 1
            except SarvamServiceError:
                failed += len(chunk)

        stats = self.get_memory_stats()
        return {
            "indexed": indexed,
            "skipped": skipped,
            "failed": failed,
            "total_memories": stats["total_memories"],
        }

    def count_memories(self) -> int:
        row = self.db.fetch_one("SELECT COUNT(*) AS cnt FROM semantic_memories")
        return int(row["cnt"]) if row else 0

    def get_memory_stats(self) -> dict[str, Any]:
        rows = self.db.fetch_all(
            "SELECT source_type, COUNT(*) AS cnt FROM semantic_memories GROUP BY source_type"
        )
        by_type = {r["source_type"]: int(r["cnt"]) for r in rows}
        return {
            "total_memories": sum(by_type.values()),
            "by_type": by_type,
            "model": self.get_model(),
            "dimensions": EXPECTED_DIMENSIONS,
        }

    def search_similar(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.30,
        source_types: Optional[list[MemorySourceType]] = None,
    ) -> list[SemanticMemoryMatch]:
        """Embed query with mandatory search prefix and rank stored memories via cosine similarity."""
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        if source_types:
            placeholders = ",".join("?" for _ in source_types)
            rows = self.db.fetch_all(
                f"SELECT * FROM semantic_memories WHERE source_type IN ({placeholders})",
                tuple(source_types),
            )
        else:
            rows = self.db.fetch_all("SELECT * FROM semantic_memories")

        if not rows:
            return []

        query_vec = self.embed_texts([clean_query], is_query=True, feature="embeddings_search")[0]
        scored: list[SemanticMemoryMatch] = []
        for row in rows:
            try:
                stored_vec = json.loads(row["embedding_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            sim = cosine_similarity(query_vec, stored_vec)
            if sim < min_score:
                continue
            try:
                meta = json.loads(row.get("metadata_json") or "{}")
            except (json.JSONDecodeError, TypeError):
                meta = {}
            scored.append(
                SemanticMemoryMatch(
                    memory_id=int(row["id"]),
                    source_type=row["source_type"],
                    source_id=str(row["source_id"]),
                    title=str(row.get("title") or ""),
                    content_snippet=str(row.get("content_text") or "")[:240],
                    similarity=round(sim, 4),
                    metadata=meta,
                    updated_at=str(row.get("updated_at") or ""),
                )
            )
        scored.sort(key=lambda m: -m.similarity)
        return scored[: max(1, int(top_k))]

    def format_semantic_context_for_prompt(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_score: float = 0.42,
    ) -> list[str]:
        """Return factual prompt lines from semantically similar memories (never raises)."""
        if self.count_memories() == 0:
            return []
        try:
            matches = self.search_similar(query, top_k=top_k, min_score=min_score)
        except Exception:
            return []

        lines: list[str] = []
        for m in matches:
            pct = int(round(m.similarity * 100))
            meta = m.metadata
            if m.source_type == "sprint":
                lines.append(
                    f"- [semantic {pct}%] Past sprint '{m.title}' -> {meta.get('status', 'done')} "
                    f"({meta.get('completed_steps', 0)}/{meta.get('total_steps', 0)} steps, "
                    f"blocker: {meta.get('detected_blocker', 'n/a')})"
                    + (f" | Note: {meta['reflection'][:100]}" if meta.get("reflection") else "")
                )
            elif m.source_type == "task_analysis":
                lines.append(
                    f"- [semantic {pct}%] Past analysis '{m.title[:80]}' -> "
                    f"blocker: {meta.get('detected_blocker', 'n/a')} "
                    f"(first action: {str(meta.get('first_action', ''))[:80]})"
                )
            elif m.source_type == "agent_plan":
                lines.append(
                    f"- [semantic {pct}%] Past agent plan '{m.title[:80]}' -> "
                    f"{meta.get('status', 'n/a')} ({meta.get('verified_steps', 0)}/{meta.get('total_steps', 0)} verified)"
                )
        return lines
