"""SQLite persistence and optional Redis embedding cache for backend sessions."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class EmbeddingCache:
    """In-memory speaker embedding cache with optional Redis backing."""

    def __init__(self, redis_url: str | None = None, ttl_seconds: int = 3600) -> None:
        self._memory: dict[str, list[float]] = {}
        self._ttl = ttl_seconds
        self._redis = None
        if redis_url:
            try:
                import redis

                client = redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    def get(self, user_id: str) -> np.ndarray | None:
        if self._redis is not None:
            raw = self._redis.get(f"emb:{user_id}")
            if raw:
                return np.asarray(json.loads(raw), dtype=np.float32)
        vec = self._memory.get(user_id)
        return np.asarray(vec, dtype=np.float32) if vec is not None else None

    def set(self, user_id: str, embedding: np.ndarray) -> None:
        vec_list = np.asarray(embedding, dtype=np.float32).tolist()
        self._memory[user_id] = vec_list
        if self._redis is not None:
            self._redis.setex(f"emb:{user_id}", self._ttl, json.dumps(vec_list))


class BackendStore:
    """SQLite store for users, caregivers, speaker embeddings, sessions, and alerts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS caregivers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    phone TEXT,
                    fcm_token TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    user_id TEXT PRIMARY KEY,
                    embedding_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    duration_s REAL NOT NULL,
                    predicted_intent TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_emergency INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    intent_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    channel TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_user(self, user_id: str, name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, name, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET name = excluded.name
                """,
                (user_id, name, _utc_now()),
            )

    def add_caregiver(
        self,
        user_id: str,
        name: str,
        phone: str | None = None,
        fcm_token: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO caregivers (user_id, name, phone, fcm_token, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, name, phone, fcm_token, _utc_now()),
            )
            return int(cur.lastrowid)

    def list_caregivers(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, user_id, name, phone, fcm_token, created_at "
                "FROM caregivers WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_embedding(self, user_id: str, embedding: np.ndarray) -> None:
        vec_json = json.dumps(np.asarray(embedding, dtype=np.float32).tolist())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO embeddings (user_id, embedding_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE
                SET embedding_json = excluded.embedding_json,
                    updated_at = excluded.updated_at
                """,
                (user_id, vec_json, _utc_now()),
            )

    def get_embedding(self, user_id: str) -> np.ndarray | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT embedding_json FROM embeddings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            return np.asarray(json.loads(row["embedding_json"]), dtype=np.float32)

    def log_session(
        self,
        user_id: str,
        duration_s: float,
        predicted_intent: str,
        confidence: float,
        is_emergency: bool,
        latency_ms: float,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sessions
                (user_id, duration_s, predicted_intent, confidence, is_emergency, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    float(duration_s),
                    predicted_intent,
                    float(confidence),
                    int(bool(is_emergency)),
                    float(latency_ms),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def log_alert(
        self,
        user_id: str,
        intent_class: str,
        confidence: float,
        channel: str,
        status: str,
        detail: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts
                (user_id, intent_class, confidence, channel, status, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    intent_class,
                    float(confidence),
                    channel,
                    status,
                    detail,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def get_history(
        self, user_id: str, limit: int = 50
    ) -> dict[str, list[dict[str, Any]]]:
        with self._connect() as conn:
            sessions = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            alerts = conn.execute(
                "SELECT * FROM alerts WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return {
                "sessions": [dict(r) for r in sessions],
                "alerts": [dict(r) for r in alerts],
            }
