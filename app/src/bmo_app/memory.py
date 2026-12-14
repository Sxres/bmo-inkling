from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEMORY_DIR = PROJECT_ROOT / "memory"

# Regex triggers for explicit user memory statements.
_NAME_PATTERN = re.compile(r"\bmy\s+name\s+is\s+([A-Za-z0-9_-]{2,28})\b", re.IGNORECASE)
_IMPERATIVE_REMEMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|[.!]\s*)(?:(?:hey|yo|ok|okay)[,\s]+)?(?:bmo[,:\s]+)?(?:please\s+)?remember\s+(?:that\s+)?(.+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.!]\s*)(?:(?:hey|yo|ok|okay)[,\s]+)?(?:bmo[,:\s]+)?(?:please\s+)?don'?t\s+forget\s+(?:that\s+)?(.+)",
        re.IGNORECASE,
    ),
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
)


def extract_memory_fact(user_text: str) -> str | None:
    text = user_text.strip()
    if len(text) > 220:
        return None

    name_match = _NAME_PATTERN.search(text)
    if name_match:
        return f"The user's name is {name_match.group(1)}"

    if text.endswith("?"):
        return None

    for pat in _IMPERATIVE_REMEMBER_PATTERNS:
        m = pat.search(text)
        if m:
            extracted = m.group(1).strip().rstrip("?!.")
            lowered = extracted.lower()
            if 4 <= len(extracted) <= 160 and not lowered.startswith(
                _QUESTION_STARTERS
            ):
                return extracted
    return None


@dataclass(frozen=True)
class HistoryEntry:
    ts: str
    role: str
    text: str
    face: str | None = None
    prop: str | None = None


class BmoMemoryStore:
    def __init__(self, memory_dir: Path = DEFAULT_MEMORY_DIR) -> None:
        self.memory_dir: Path = memory_dir
        self.history_path: Path = memory_dir / "history.jsonl"
        self.memories_path: Path = memory_dir / "bmo_memories.json"
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def load_history(self, limit: int = 200) -> list[HistoryEntry]:
        if not self.history_path.exists():
            return []
        entries: list[HistoryEntry] = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = cast(dict[object, object], json.loads(line))
            ts = str(raw.get("ts", ""))
            role = str(raw.get("role", "user"))
            text = str(raw.get("text", ""))
            face_val = raw.get("face")
            prop_val = raw.get("prop")
            entries.append(
                HistoryEntry(
                    ts=ts,
                    role=role,
                    text=text,
                    face=str(face_val) if isinstance(face_val, str) else None,
                    prop=str(prop_val) if isinstance(prop_val, str) else None,
                )
            )
        return entries[-limit:]

    def append_turn(
        self,
        user_text: str,
        bmo_text: str,
        face: str,
        prop: str | None,
    ) -> tuple[HistoryEntry, HistoryEntry]:
        now = datetime.now(UTC).astimezone().strftime("%I:%M %p").lstrip("0")
        u_entry = HistoryEntry(ts=now, role="user", text=user_text)
        b_entry = HistoryEntry(
            ts=now, role="assistant", text=bmo_text, face=face, prop=prop
        )
        with self.history_path.open("a", encoding="utf-8") as f:
            _ = f.write(json.dumps(asdict(u_entry), ensure_ascii=False) + "\n")
            _ = f.write(json.dumps(asdict(b_entry), ensure_ascii=False) + "\n")
        return u_entry, b_entry

    def clear_history(self) -> None:
        if self.history_path.exists():
            self.history_path.unlink()

    def load_memories(self) -> list[str]:
        if not self.memories_path.exists():
            return []
        raw = cast(object, json.loads(self.memories_path.read_text(encoding="utf-8")))
        if not isinstance(raw, list):
            return []
        return [
            str(item).strip() for item in cast(list[object], raw) if str(item).strip()
        ]

    def _save_memories(self, memories: list[str]) -> None:
        _ = self.memories_path.write_text(
            json.dumps(memories, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def add_memory(self, fact: str) -> list[str]:
        cleaned = fact.strip().rstrip(".")
        if not cleaned:
            return self.load_memories()
        memories = self.load_memories()
        if cleaned.lower() not in {m.lower() for m in memories}:
            memories.append(cleaned)
            self._save_memories(memories)
        return memories

    def delete_memory(self, index: int) -> list[str]:
        memories = self.load_memories()
        if 0 <= index < len(memories):
            _ = memories.pop(index)
            self._save_memories(memories)
        return memories

    def maybe_extract_memory(self, user_text: str) -> str | None:
        fact = extract_memory_fact(user_text)
        if fact is not None:
            _ = self.add_memory(fact)
        return fact
