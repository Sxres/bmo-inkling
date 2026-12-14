# Per-visitor session store and IP rate limiter for --public mode.

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime

from bmo_app.memory import HistoryEntry, extract_memory_fact

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

MAX_PUBLIC_TEXT_CHARS = 350
MAX_PUBLIC_MEMORY_CHARS = 120
MAX_PUBLIC_MEMORIES = 15
MAX_PUBLIC_HISTORY_ENTRIES = 80
MAX_PUBLIC_AUDIO_BYTES = 1_200_000  # ~37s of 16 kHz mono 16-bit WAV


@dataclass
class VisitorSession:
    session_id: str
    max_history_turns: int = 10
    prompt_history: list[tuple[str, str]] = field(default_factory=list)
    history_entries: list[HistoryEntry] = field(default_factory=list)
    memories: list[str] = field(default_factory=list)
    last_seen: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    def add_memory(self, fact: str) -> list[str]:
        self.touch()
        cleaned = fact.strip().rstrip(".")[:MAX_PUBLIC_MEMORY_CHARS]
        if not cleaned:
            return list(self.memories)
        if cleaned.lower() not in {m.lower() for m in self.memories}:
            if len(self.memories) >= MAX_PUBLIC_MEMORIES:
                _ = self.memories.pop(0)
            self.memories.append(cleaned)
        return list(self.memories)

    def delete_memory(self, index: int) -> list[str]:
        self.touch()
        if 0 <= index < len(self.memories):
            _ = self.memories.pop(index)
        return list(self.memories)

    def maybe_extract_memory(self, user_text: str) -> str | None:
        fact = extract_memory_fact(user_text)
        if fact is not None:
            _ = self.add_memory(fact)
            return fact[:MAX_PUBLIC_MEMORY_CHARS]
        return None

    def record_turn(
        self,
        user_text: str,
        bmo_text: str,
        face: str,
        prop: str | None,
    ) -> None:
        self.touch()
        self.prompt_history.append(("user", user_text))
        self.prompt_history.append(("assistant", f"[face:{face}] {bmo_text}"))
        max_msgs = self.max_history_turns * 2
        if len(self.prompt_history) > max_msgs:
            self.prompt_history = self.prompt_history[-max_msgs:]

        now = datetime.now(UTC).astimezone().strftime("%I:%M %p").lstrip("0")
        self.history_entries.append(HistoryEntry(ts=now, role="user", text=user_text))
        self.history_entries.append(
            HistoryEntry(ts=now, role="assistant", text=bmo_text, face=face, prop=prop)
        )
        if len(self.history_entries) > MAX_PUBLIC_HISTORY_ENTRIES:
            self.history_entries = self.history_entries[-MAX_PUBLIC_HISTORY_ENTRIES:]

    def clear_history(self) -> None:
        self.touch()
        self.prompt_history.clear()
        self.history_entries.clear()


class PublicSessionStore:
    def __init__(
        self,
        max_sessions: int = 256,
        ttl_sec: float = 4.0 * 3600.0,
        max_history_turns: int = 10,
    ) -> None:
        self.max_sessions: int = max_sessions
        self.ttl_sec: float = ttl_sec
        self.max_history_turns: int = max_history_turns
        self._sessions: OrderedDict[str, VisitorSession] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if (now - sess.last_seen) > self.ttl_sec
        ]
        for sid in expired:
            del self._sessions[sid]

    def resolve_session_id(self, raw_header: str | None, client_ip: str) -> str:
        if raw_header is not None:
            candidate = raw_header.strip()
            if _SESSION_ID_RE.match(candidate):
                return candidate
        digest = hashlib.sha256(f"bmo-ip:{client_ip}".encode()).hexdigest()[:24]
        return f"ip_{digest}"

    def get(self, session_id: str) -> VisitorSession:
        now = time.monotonic()
        self._evict_expired(now)
        sess = self._sessions.get(session_id)
        if sess is not None:
            sess.last_seen = now
            self._sessions.move_to_end(session_id)
            return sess

        while len(self._sessions) >= self.max_sessions:
            _ = self._sessions.popitem(last=False)

        sess = VisitorSession(
            session_id=session_id,
            max_history_turns=self.max_history_turns,
            last_seen=now,
        )
        self._sessions[session_id] = sess
        return sess

    @property
    def active_count(self) -> int:
        self._evict_expired(time.monotonic())
        return len(self._sessions)


class SlidingWindowRateLimiter:
    def __init__(self, max_per_minute: int = 10, max_per_hour: int = 60) -> None:
        self.max_per_minute: int = max_per_minute
        self.max_per_hour: int = max_per_hour
        self._hits: dict[str, deque[float]] = {}

    def check_and_record(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        bucket = self._hits.get(client_ip)
        if bucket is None:
            bucket = deque[float]()
            self._hits[client_ip] = bucket

        hour_cutoff = now - 3600.0
        while bucket and bucket[0] < hour_cutoff:
            _ = bucket.popleft()

        if len(bucket) >= self.max_per_hour:
            retry = max(1, int(3600.0 - (now - bucket[0])) + 1)
            return False, retry

        min_cutoff = now - 60.0
        recent_min = [ts for ts in bucket if ts >= min_cutoff]
        if len(recent_min) >= self.max_per_minute:
            retry = max(1, int(60.0 - (now - recent_min[0])) + 1)
            return False, retry

        bucket.append(now)

        if len(self._hits) > 2048:
            stale_ips = [
                ip for ip, q in self._hits.items() if not q or q[-1] < hour_cutoff
            ]
            for ip in stale_ips:
                del self._hits[ip]

        return True, 0


def extract_client_ip(
    cf_connecting_ip: str | None,
    x_forwarded_for: str | None,
    direct_host: str | None,
) -> str:
    if cf_connecting_ip and cf_connecting_ip.strip():
        return cf_connecting_ip.strip()
    if x_forwarded_for and x_forwarded_for.strip():
        first = x_forwarded_for.split(",", 1)[0].strip()
        if first:
            return first
    return direct_host or "unknown"
