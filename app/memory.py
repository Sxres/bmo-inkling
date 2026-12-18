from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MEMORY_DIR = PROJECT_ROOT / "memory"

# Regex triggers for natural and explicit user memory statements.
_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z0-9_-]{1,27})\b", re.IGNORECASE),
    re.compile(r"\bcall\s+me\s+([A-Za-z][A-Za-z0-9_-]{1,27})\b", re.IGNORECASE),
)
_IMPERATIVE_REMEMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|[.!]\s*)(?:(?:hey|yo|ok|okay)[,\s]+)?(?:bmo[,:\s]+)?(?:please\s+)?remember\s+(?:that\s+)?(.+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.!]\s*)(?:(?:hey|yo|ok|okay)[,\s]+)?(?:bmo[,:\s]+)?(?:please\s+)?don'?t\s+forget\s+(?:that\s+)?(.+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.!]\s*)(?:(?:hey|yo|ok|okay)[,\s]+)?(?:bmo[,:\s]+)?keep\s+in\s+mind\s+(?:that\s+)?(.+)",
        re.IGNORECASE,
    ),
)
_PET_NAMED_RE = re.compile(
    r"\b(?:i\s+have\s+a|my)\s+(cat|dog|pet|bird|fish|hamster|rabbit|bunny|turtle|lizard)\s+"
    + r"(?:is\s+)?named\s+([A-Za-z][A-Za-z0-9_-]{1,24})\b",
    re.IGNORECASE,
)
_FAVORITE_RE = re.compile(
    r"\bmy\s+favou?rite\s+([a-z][a-z\s]{1,22}?)\s+is\s+([^.!?]{2,60})",
    re.IGNORECASE,
)
_LIVE_IN_RE = re.compile(
    r"\bi\s+live\s+in\s+([A-Za-z][A-Za-z\s,.-]{1,40})(?:[.!?]|$)",
    re.IGNORECASE,
)
_FROM_RE = re.compile(
    r"\bi(?:'m|\s+am)\s+from\s+([A-Za-z][A-Za-z\s,.-]{1,40})(?:[.!?]|$)",
    re.IGNORECASE,
)
_STUDY_RE = re.compile(
    r"\bi(?:'m|\s+am)?\s+(?:studying|majoring\s+in)\s+([^.!?]{2,60})",
    re.IGNORECASE,
)
_WORK_ON_RE = re.compile(
    r"\bi(?:'m|\s+am)\s+(?:building|working\s+on)\s+([^.!?]{3,80})",
    re.IGNORECASE,
)
_UPCOMING_RE = re.compile(
    r"\bi\s+have\s+(?:a|an)\s+([^.!?]{3,70}?\b(?:interview|exam|test|presentation|trip|meeting|deadline)\b[^.!?]{0,40})",
    re.IGNORECASE,
)

_QUESTION_STARTERS = (
    "when ",
    "what ",
    "who ",
    "where ",
    "why ",
    "how ",
    "if ",
    "whether ",
    "my name",
    "that ",
)

_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "again",
        "all",
        "also",
        "and",
        "any",
        "are",
        "ask",
        "asked",
        "back",
        "been",
        "before",
        "bmo",
        "but",
        "can",
        "could",
        "day",
        "did",
        "does",
        "doing",
        "dont",
        "earlier",
        "for",
        "from",
        "get",
        "good",
        "got",
        "had",
        "haha",
        "has",
        "have",
        "hello",
        "hey",
        "him",
        "his",
        "how",
        "into",
        "its",
        "just",
        "know",
        "last",
        "like",
        "lol",
        "make",
        "more",
        "nice",
        "not",
        "now",
        "okay",
        "one",
        "our",
        "out",
        "please",
        "really",
        "remember",
        "said",
        "say",
        "saying",
        "see",
        "she",
        "should",
        "some",
        "still",
        "talk",
        "talked",
        "talking",
        "tell",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "time",
        "today",
        "told",
        "too",
        "very",
        "want",
        "was",
        "way",
        "week",
        "were",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "yeah",
        "yes",
        "you",
        "your",
        "youre",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _clean_clause(raw: str, max_len: int = 120) -> str:
    return re.sub(r"\s+", " ", raw).strip().rstrip("?!.,;:")[:max_len].strip()


def extract_memory_facts(user_text: str) -> list[tuple[str | None, str]]:
    """Extract durable `(slot, fact)` tuples from a user message."""
    text = user_text.strip()
    if not text or len(text) > 260:
        return []

    found: list[tuple[str | None, str]] = []
    seen_slots: set[str] = set()

    def _add(slot: str | None, fact: str) -> None:
        cleaned = _clean_clause(fact, max_len=160)
        if len(cleaned) < 4:
            return
        if slot is not None:
            if slot in seen_slots:
                return
            seen_slots.add(slot)
        found.append((slot, cleaned))

    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            _add("name", f"The user's name is {m.group(1)}")
            break

    is_question = text.endswith("?")

    pet_m = _PET_NAMED_RE.search(text)
    if pet_m and not is_question:
        pet_kind = pet_m.group(1).lower()
        pet_name = pet_m.group(2)
        _add(f"pet:{pet_kind}", f"The user has a {pet_kind} named {pet_name}")

    fav_m = _FAVORITE_RE.search(text)
    if fav_m and not is_question:
        topic = _clean_clause(fav_m.group(1).lower(), max_len=24)
        val = _clean_clause(fav_m.group(2), max_len=60)
        if topic and val and not val.lower().startswith(_QUESTION_STARTERS):
            _add(f"favorite:{topic}", f"The user's favorite {topic} is {val}")

    live_m = _LIVE_IN_RE.search(text)
    if live_m and not is_question:
        place = _clean_clause(live_m.group(1), max_len=40)
        if place and place.lower() not in {"a", "the", "my", "here"}:
            _add("location", f"The user lives in {place}")

    from_m = _FROM_RE.search(text)
    if from_m and not is_question:
        origin = _clean_clause(from_m.group(1), max_len=40)
        if origin and origin.lower() not in {"a", "the", "here"}:
            _add("origin", f"The user is from {origin}")

    study_m = _STUDY_RE.search(text)
    if study_m and not is_question:
        subj = _clean_clause(study_m.group(1), max_len=60)
        if subj:
            _add("study", f"The user is studying {subj}")

    work_m = _WORK_ON_RE.search(text)
    if work_m and not is_question:
        proj = _clean_clause(work_m.group(1), max_len=80)
        if proj and not proj.lower().startswith(("it", "this", "that")):
            _add("project", f"The user is working on {proj}")

    up_m = _UPCOMING_RE.search(text)
    if up_m and not is_question:
        event = _clean_clause(up_m.group(1), max_len=90)
        if event:
            _add("upcoming", f"The user has a {event}")

    if not is_question:
        for pat in _IMPERATIVE_REMEMBER_PATTERNS:
            m = pat.search(text)
            if m:
                extracted = _clean_clause(m.group(1), max_len=160)
                lowered = extracted.lower()
                if (
                    4 <= len(extracted) <= 160
                    and not lowered.startswith(_QUESTION_STARTERS)
                    and not any(f.lower() == lowered for _, f in found)
                ):
                    _add(None, extracted)
                break

    return found


def extract_memory_fact(user_text: str) -> str | None:
    facts = extract_memory_facts(user_text)
    return facts[0][1] if facts else None


def _extract_query_terms(text: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for match in _WORD_RE.finditer(text.lower()):
        word = match.group(0)
        if len(word) < 3 or word in _FTS_STOPWORDS or word.isdigit():
            continue
        if word not in seen:
            seen.add(word)
            terms.append(word)
    return terms[:8]


def _as_int(val: object) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, (str, float)):
        return int(val)
    return 0


def _as_float(val: object) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return float(val)
    return 0.0


@dataclass(frozen=True)
class HistoryEntry:
    ts: str
    role: str
    text: str
    face: str | None = None
    prop: str | None = None


@dataclass(frozen=True)
class EpisodicMatch:
    ts: str
    user_text: str
    bmo_text: str
    score: float


class BmoMemoryStore:
    def __init__(self, memory_dir: Path = DEFAULT_MEMORY_DIR) -> None:
        self.memory_dir: Path = memory_dir
        self.db_path: Path = memory_dir / "bmo.db"
        self.history_path: Path = memory_dir / "history.jsonl"
        self.memories_path: Path = memory_dir / "bmo_memories.json"
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._migrate_legacy_files()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            _ = conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL DEFAULT 1,
                    ts TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    face TEXT,
                    prop TEXT
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    text,
                    content='messages',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts, rowid, text)
                    VALUES('delete', old.id, old.text);
                END;
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot TEXT UNIQUE,
                    fact TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT OR IGNORE INTO meta(key, value) VALUES ('active_session_id', '1');
                """
            )

    def _active_session_id(self, conn: sqlite3.Connection) -> int:
        row = cast(
            tuple[object, ...] | None,
            conn.execute(
                "SELECT value FROM meta WHERE key = 'active_session_id'"
            ).fetchone(),
        )
        return _as_int(row[0]) if row is not None else 1

    def _migrate_legacy_files(self) -> None:
        with self._connect() as conn:
            migrated = cast(
                tuple[object, ...] | None,
                conn.execute(
                    "SELECT value FROM meta WHERE key = 'legacy_migrated'"
                ).fetchone(),
            )
            if migrated is not None:
                return

            now_iso = datetime.now(UTC).isoformat()
            msg_row = cast(
                tuple[object, ...],
                conn.execute("SELECT COUNT(*) FROM messages").fetchone(),
            )
            msg_count = _as_int(msg_row[0])
            if msg_count == 0 and self.history_path.exists():
                for line in self.history_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    raw = cast(dict[object, object], json.loads(line))
                    ts = str(raw.get("ts", ""))
                    role = str(raw.get("role", "user"))
                    text = str(raw.get("text", ""))
                    face_val = raw.get("face")
                    prop_val = raw.get("prop")
                    _ = conn.execute(
                        "INSERT INTO messages(session_id, ts, created_at, role, text, face, prop) "
                        + "VALUES (1, ?, ?, ?, ?, ?, ?)",
                        (
                            ts,
                            now_iso,
                            role,
                            text,
                            str(face_val) if isinstance(face_val, str) else None,
                            str(prop_val) if isinstance(prop_val, str) else None,
                        ),
                    )

            mem_row = cast(
                tuple[object, ...],
                conn.execute("SELECT COUNT(*) FROM memories").fetchone(),
            )
            mem_count = _as_int(mem_row[0])
            if mem_count == 0 and self.memories_path.exists():
                raw_mems = cast(
                    object, json.loads(self.memories_path.read_text(encoding="utf-8"))
                )
                if isinstance(raw_mems, list):
                    for item in cast(list[object], raw_mems):
                        fact = str(item).strip().rstrip(".")
                        if not fact:
                            continue
                        slot = (
                            "name"
                            if fact.lower().startswith("the user's name is ")
                            else None
                        )
                        _ = conn.execute(
                            "INSERT OR IGNORE INTO memories(slot, fact, source, created_at, updated_at) "
                            + "VALUES (?, ?, 'legacy', ?, ?)",
                            (slot, fact, now_iso, now_iso),
                        )

            _ = conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('legacy_migrated', '1')"
            )

    def load_history(self, limit: int = 200) -> list[HistoryEntry]:
        with self._connect() as conn:
            sid = self._active_session_id(conn)
            rows = cast(
                list[tuple[object, ...]],
                conn.execute(
                    """
                    SELECT ts, role, text, face, prop
                    FROM (
                        SELECT id, ts, role, text, face, prop
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (sid, limit),
                ).fetchall(),
            )
        return [
            HistoryEntry(
                ts=str(r[0]),
                role=str(r[1]),
                text=str(r[2]),
                face=str(r[3]) if isinstance(r[3], str) else None,
                prop=str(r[4]) if isinstance(r[4], str) else None,
            )
            for r in rows
        ]

    def append_turn(
        self,
        user_text: str,
        bmo_text: str,
        face: str,
        prop: str | None,
    ) -> tuple[HistoryEntry, HistoryEntry]:
        now_local = datetime.now(UTC).astimezone().strftime("%I:%M %p").lstrip("0")
        now_iso = datetime.now(UTC).isoformat()
        u_entry = HistoryEntry(ts=now_local, role="user", text=user_text)
        b_entry = HistoryEntry(
            ts=now_local, role="assistant", text=bmo_text, face=face, prop=prop
        )
        with self._connect() as conn:
            sid = self._active_session_id(conn)
            _ = conn.execute(
                "INSERT INTO messages(session_id, ts, created_at, role, text, face, prop) "
                + "VALUES (?, ?, ?, 'user', ?, NULL, NULL)",
                (sid, now_local, now_iso, user_text),
            )
            _ = conn.execute(
                "INSERT INTO messages(session_id, ts, created_at, role, text, face, prop) "
                + "VALUES (?, ?, ?, 'assistant', ?, ?, ?)",
                (sid, now_local, now_iso, bmo_text, face, prop),
            )
        return u_entry, b_entry

    def clear_history(self) -> None:
        # Start a fresh active session while keeping archived turns searchable via FTS5.
        with self._connect() as conn:
            next_sid = self._active_session_id(conn) + 1
            _ = conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('active_session_id', ?)",
                (str(next_sid),),
            )

    def load_memories(self) -> list[str]:
        with self._connect() as conn:
            rows = cast(
                list[tuple[object, ...]],
                conn.execute("SELECT fact FROM memories ORDER BY id ASC").fetchall(),
            )
        return [str(r[0]) for r in rows]

    def _upsert_memory(
        self, fact: str, slot: str | None = None, source: str = "manual"
    ) -> list[str]:
        cleaned = _clean_clause(fact, max_len=160)
        if not cleaned:
            return self.load_memories()
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            if slot is not None:
                existing_slot = cast(
                    tuple[object, ...] | None,
                    conn.execute(
                        "SELECT id FROM memories WHERE slot = ?", (slot,)
                    ).fetchone(),
                )
                if existing_slot is not None:
                    _ = conn.execute(
                        "UPDATE memories SET fact = ?, source = ?, updated_at = ? WHERE id = ?",
                        (cleaned, source, now_iso, _as_int(existing_slot[0])),
                    )
                    return self.load_memories()

            dup = cast(
                tuple[object, ...] | None,
                conn.execute(
                    "SELECT id FROM memories WHERE LOWER(fact) = LOWER(?)", (cleaned,)
                ).fetchone(),
            )
            if dup is None:
                _ = conn.execute(
                    "INSERT INTO memories(slot, fact, source, created_at, updated_at) "
                    + "VALUES (?, ?, ?, ?, ?)",
                    (slot, cleaned, source, now_iso, now_iso),
                )
        return self.load_memories()

    def add_memory(self, fact: str) -> list[str]:
        extracted = extract_memory_facts(fact)
        slot = extracted[0][0] if len(extracted) == 1 else None
        return self._upsert_memory(fact, slot=slot, source="manual")

    def delete_memory(self, index: int) -> list[str]:
        with self._connect() as conn:
            rows = cast(
                list[tuple[object, ...]],
                conn.execute("SELECT id FROM memories ORDER BY id ASC").fetchall(),
            )
            if 0 <= index < len(rows):
                _ = conn.execute(
                    "DELETE FROM memories WHERE id = ?", (_as_int(rows[index][0]),)
                )
        return self.load_memories()

    def maybe_extract_memory(self, user_text: str) -> str | None:
        facts = extract_memory_facts(user_text)
        if not facts:
            return None
        for slot, fact in facts:
            _ = self._upsert_memory(fact, slot=slot, source="auto")
        return "; ".join(fact for _, fact in facts)

    def recall_episodic(
        self,
        query: str,
        exclude_recent: int = 0,
        limit: int = 2,
    ) -> list[EpisodicMatch]:
        terms = _extract_query_terms(query)
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)

        with self._connect() as conn:
            excluded_ids: set[int] = set()
            if exclude_recent > 0:
                sid = self._active_session_id(conn)
                recent_rows = cast(
                    list[tuple[object, ...]],
                    conn.execute(
                        "SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                        (sid, exclude_recent),
                    ).fetchall(),
                )
                excluded_ids = {_as_int(r[0]) for r in recent_rows}

            hits = cast(
                list[tuple[object, ...]],
                conn.execute(
                    """
                    SELECT m.id, m.session_id, m.ts, m.role, m.text, bm25(messages_fts) AS rank
                    FROM messages_fts
                    JOIN messages m ON m.id = messages_fts.rowid
                    WHERE messages_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT 16
                    """,
                    (fts_query,),
                ).fetchall(),
            )

            results: list[EpisodicMatch] = []
            seen_pair_ids: set[int] = set()

            for hit in hits:
                mid = _as_int(hit[0])
                if mid in excluded_ids:
                    continue
                sid = _as_int(hit[1])
                ts = str(hit[2])
                role = str(hit[3])
                hit_text = str(hit[4])
                rank = _as_float(hit[5])

                if role == "user":
                    partner = cast(
                        tuple[object, ...] | None,
                        conn.execute(
                            "SELECT id, text FROM messages WHERE id = ? AND session_id = ? AND role = 'assistant'",
                            (mid + 1, sid),
                        ).fetchone(),
                    )
                    if partner is None or _as_int(partner[0]) in excluded_ids:
                        continue
                    pair_key = mid
                    user_txt = hit_text
                    bmo_txt = str(partner[1])
                else:
                    partner = cast(
                        tuple[object, ...] | None,
                        conn.execute(
                            "SELECT id, text FROM messages WHERE id = ? AND session_id = ? AND role = 'user'",
                            (mid - 1, sid),
                        ).fetchone(),
                    )
                    if partner is None or _as_int(partner[0]) in excluded_ids:
                        continue
                    pair_key = _as_int(partner[0])
                    user_txt = str(partner[1])
                    bmo_txt = hit_text

                if pair_key in seen_pair_ids:
                    continue
                seen_pair_ids.add(pair_key)
                results.append(
                    EpisodicMatch(
                        ts=ts,
                        user_text=user_txt[:160],
                        bmo_text=bmo_txt[:200],
                        score=round(-rank, 3),
                    )
                )
                if len(results) >= limit:
                    break

        return results

    def total_message_count(self) -> int:
        with self._connect() as conn:
            row = cast(
                tuple[object, ...],
                conn.execute("SELECT COUNT(*) FROM messages").fetchone(),
            )
            return _as_int(row[0])
