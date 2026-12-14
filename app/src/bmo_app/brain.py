from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import tinker
from tml_renderers.tokenizers import H200kBaseChatTokenizer

from bmo_app.memory import BmoMemoryStore

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DPO_CHECKPOINT_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "training" / "runs" / "bmo_dpo" / "checkpoints.jsonl",
    REPO_ROOT.parent / "tinker-quickstart" / "runs" / "bmo_dpo" / "checkpoints.jsonl",
)

VALID_FACES: frozenset[str] = frozenset(
    {
        "happy",
        "excited",
        "curious",
        "thinking",
        "detective",
        "proud",
        "worried",
        "sad",
        "mischievous",
        "sleepy",
        "surprised",
        "love",
    }
)

FACE_TAG_RE = re.compile(r"^\[face:([a-zA-Z0-9_-]+)\]\s*(.+)$", re.DOTALL)
STOP_SEQUENCE = "\n\nUser:"

# Priority-ordered keyword triggers for screen props.
PROP_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "cowboy",
        (
            "cowboy",
            "yee-haw",
            "yeehaw",
            "sheriff",
            "deputy",
            "deputied",
            "lasso",
            "rodeo",
            "saddle",
            "wild west",
        ),
    ),
    (
        "detective",
        (
            "detective",
            "suspect",
            "clue",
            "mystery",
            "investigat",
            "magnifying",
            "fingerprints",
        ),
    ),
    (
        "pancakes",
        (
            "pancake",
            "bacon",
            "sandwich",
            "snack",
            "breakfast",
            "waffle",
            "toast",
            "pizza",
        ),
    ),
    (
        "mirror",
        (
            "football",
            "mirror",
            "reflection",
        ),
    ),
    (
        "spooky",
        (
            "ghost",
            "vampire",
            "monster",
            "spooky",
            "haunted",
            "lich",
            "skeleton",
        ),
    ),
    (
        "gaming",
        (
            "video game",
            "guardians of sunshine",
            "player one",
            "high score",
            "boss fight",
            "arcade",
            "controller",
            "level up",
        ),
    ),
    (
        "music",
        (
            "song",
            "sing",
            "music",
            "dance",
            "boogie",
            "melody",
            "soundtrack",
        ),
    ),
    (
        "sleepy_zzz",
        (
            "sleep",
            "nap",
            "goodnight",
            "bedtime",
            "battery",
            "batteries",
            "charge",
            "pillow",
        ),
    ),
)


@dataclass(frozen=True)
class BrainReply:
    face: str
    prop: str | None
    text: str
    raw_reply: str
    elapsed_sec: float
    saved_memory: str | None = None


def resolve_bmo_checkpoint(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    if env_ckpt := os.environ.get("BMO_CHECKPOINT"):
        return env_ckpt
    for ckpt_jsonl in DEFAULT_DPO_CHECKPOINT_PATHS:
        if ckpt_jsonl.exists():
            lines = [
                line.strip()
                for line in ckpt_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for line in reversed(lines):
                rec = cast(dict[object, object], json.loads(line))
                sp = rec.get("sampler_path")
                if isinstance(sp, str) and sp:
                    return sp
    raise RuntimeError(
        "No BMO checkpoint found. Pass --checkpoint <tinker://...>, "
        + "set BMO_CHECKPOINT, or run training/src/bmo_training/train_dpo_bmo.py first."
    )


def parse_face_and_text(raw: str) -> tuple[str, str]:
    cleaned = raw.strip()
    if cleaned.endswith(STOP_SEQUENCE):
        cleaned = cleaned[: -len(STOP_SEQUENCE)].strip()
    cleaned = cleaned.replace("<|endoftext|>", "").strip()

    match = FACE_TAG_RE.match(cleaned)
    if match and match.group(1).lower() in VALID_FACES:
        return match.group(1).lower(), match.group(2).strip()
    return "happy", cleaned


def detect_prop(text: str, face: str) -> str | None:
    lower = text.lower()
    for prop_name, keywords in PROP_RULES:
        if any(kw in lower for kw in keywords):
            return prop_name
    if face == "detective":
        return "detective"
    if face == "sleepy":
        return "sleepy_zzz"
    return None


class BmoBrain:
    def __init__(
        self,
        checkpoint: str | None = None,
        temperature: float = 0.75,
        max_tokens: int = 120,
        max_history_turns: int = 10,
        memory_store: BmoMemoryStore | None = None,
        load_personal_memory: bool = True,
    ) -> None:
        self.checkpoint: str = resolve_bmo_checkpoint(checkpoint)
        self.temperature: float = temperature
        self.max_tokens: int = max_tokens
        self.max_history_turns: int = max_history_turns
        self.memory: BmoMemoryStore = memory_store or BmoMemoryStore()
        self.tokenizer: H200kBaseChatTokenizer = H200kBaseChatTokenizer()
        self.history: list[tuple[str, str]] = (
            self._load_recent_history() if load_personal_memory else []
        )
        self._load_personal_memory: bool = load_personal_memory
        self._service_client: tinker.ServiceClient | None = None
        self._sampling_client: tinker.SamplingClient | None = None

    def _load_recent_history(self) -> list[tuple[str, str]]:
        entries = self.memory.load_history(limit=self.max_history_turns * 2)
        restored: list[tuple[str, str]] = []
        for entry in entries:
            if entry.role == "assistant":
                face = entry.face or "happy"
                restored.append(("assistant", f"[face:{face}] {entry.text}"))
            else:
                restored.append(("user", entry.text))
        return restored

    async def start(self) -> None:
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError(
                "Missing TINKER_API_KEY. Run: export TINKER_API_KEY='your-key'"
            )
        if self._load_personal_memory:
            print(
                f"[Brain] Connecting to Tinker BMO LoRA: {self.checkpoint} "
                + f"(restored {len(self.history) // 2} turns, "
                + f"{len(self.memory.load_memories())} long-term memories)"
            )
        else:
            print(
                f"[Brain] Connecting to Tinker BMO LoRA: {self.checkpoint} "
                + "(public mode, personal memory disabled)"
            )
        self._service_client = tinker.ServiceClient(display_name="BMO-Live-App")
        self._sampling_client = await self._service_client.create_sampling_client(
            model_path=self.checkpoint
        )
        print("[Brain] Ready")

    async def close(self) -> None:
        if self._service_client is not None:
            await self._service_client.close("success")
            self._service_client = None
            self._sampling_client = None

    def reset(self) -> None:
        self.history.clear()
        self.memory.clear_history()

    def _build_prompt(
        self,
        user_message: str,
        history: list[tuple[str, str]] | None = None,
        memories: list[str] | None = None,
    ) -> tinker.ModelInput:
        parts: list[str] = []
        active_memories = self.memory.load_memories() if memories is None else memories
        active_history = self.history if history is None else history

        if active_memories:
            facts = ". ".join(active_memories) + "."
            parts.append(f"User: Remember these facts about me: {facts}")
            parts.append(
                "Assistant: [face:happy] Got it! I wrote all of that down in my little brain!"
            )

        for role, content in active_history:
            prefix = "User" if role == "user" else "Assistant"
            parts.append(f"{prefix}: {content}")
        parts.append(f"User: {user_message}")
        prompt_text = "\n\n".join(parts) + "\n\nAssistant:"
        tokens = self.tokenizer.encode_ordinary(prompt_text)
        return tinker.ModelInput.from_ints(tokens)

    async def _sample_once(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        saved_memory: str | None,
    ) -> BrainReply:
        if self._sampling_client is None:
            raise RuntimeError("BmoBrain.start() must be called before reply().")

        t0 = time.perf_counter()
        prompt_input = self._build_prompt(
            user_message, history=history, memories=memories
        )
        params = tinker.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=[STOP_SEQUENCE],
        )
        response = await self._sampling_client.sample(
            prompt=prompt_input,
            num_samples=1,
            sampling_params=params,
        )
        seq = response.sequences[0]
        raw_reply = self.tokenizer.decode(seq.tokens).strip()
        face, spoken = parse_face_and_text(raw_reply)
        prop = detect_prop(spoken, face)
        elapsed = time.perf_counter() - t0
        return BrainReply(
            face=face,
            prop=prop,
            text=spoken,
            raw_reply=raw_reply,
            elapsed_sec=elapsed,
            saved_memory=saved_memory,
        )

    async def reply_for_session(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        saved_memory: str | None = None,
    ) -> BrainReply:
        return await self._sample_once(
            user_message=user_message,
            history=history,
            memories=memories,
            saved_memory=saved_memory,
        )

    async def reply(self, user_message: str) -> BrainReply:
        saved_memory = self.memory.maybe_extract_memory(user_message)
        result = await self._sample_once(
            user_message=user_message,
            history=self.history,
            memories=self.memory.load_memories(),
            saved_memory=saved_memory,
        )

        self.history.append(("user", user_message))
        self.history.append(("assistant", f"[face:{result.face}] {result.text}"))
        max_msgs = self.max_history_turns * 2
        if len(self.history) > max_msgs:
            self.history = self.history[-max_msgs:]

        _ = self.memory.append_turn(user_message, result.text, result.face, result.prop)
        return result
