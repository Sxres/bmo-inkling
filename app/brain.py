from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import httpx
import tinker
from tml_renderers.tokenizers import H200kBaseChatTokenizer

from memory import BmoMemoryStore, EpisodicMatch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DPO_CHECKPOINT_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "training" / "runs" / "bmo_dpo" / "checkpoints.jsonl",
    REPO_ROOT.parent / "tinker-quickstart" / "runs" / "bmo_dpo" / "checkpoints.jsonl",
)
DEFAULT_EDGE_GGUF_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "training" / "runs" / "edge_qwen3.5_2b" / "bmo-qwen3.5-2b.Q4_K_M.gguf",
    REPO_ROOT / "training" / "runs" / "edge_lfm2_2.6b" / "bmo-lfm2-2.6b.Q4_K_M.gguf",
    REPO_ROOT / "training" / "runs" / "edge_qwen3_0.6b" / "bmo-qwen3-0.6b.Q4_K_M.gguf",
)
DEFAULT_LLAMA_CPP_DIR = REPO_ROOT / "training" / "runs" / "llama_cpp"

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
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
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
        + "set BMO_CHECKPOINT, or run training/train_dpo_bmo.py first."
    )


def resolve_edge_gguf(explicit: Path | None = None) -> Path:
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise RuntimeError(f"GGUF model file not found: {resolved}")
        return resolved
    if env_gguf := os.environ.get("BMO_GGUF"):
        resolved = Path(env_gguf).expanduser().resolve()
        if resolved.is_file():
            return resolved
    for path in DEFAULT_EDGE_GGUF_PATHS:
        if path.is_file():
            return path
    raise RuntimeError(
        "No local BMO GGUF found. Pass --gguf <path>, set BMO_GGUF, "
        + "or run training/train_edge_bmo.py + training/export_gguf.py first."
    )


def has_default_edge_gguf() -> bool:
    env_gguf = os.environ.get("BMO_GGUF")
    if env_gguf and Path(env_gguf).expanduser().is_file():
        return True
    return any(path.is_file() for path in DEFAULT_EDGE_GGUF_PATHS)


def default_llama_threads() -> int:
    cpus = os.cpu_count() or 4
    return min(8, max(4, cpus // 2))


def _trim_history_chunked(
    history: list[tuple[str, str]],
    max_turns: int,
    trim_buffer: int = 6,
) -> list[tuple[str, str]]:
    # Trim in chunks instead of every turn so the prompt prefix stays stable
    # and llama-server reuses the KV / recurrent state cache across turns.
    if len(history) > (max_turns + trim_buffer) * 2:
        return history[-(max_turns * 2) :]
    return history


def _format_user_with_episodic(
    user_message: str, episodic: list[EpisodicMatch] | None
) -> str:
    if not episodic:
        return user_message
    lines = [f'- User: "{m.user_text}" / BMO: "{m.bmo_text}"' for m in episodic]
    return (
        "[Earlier conversation you remember:\n"
        + "\n".join(lines)
        + f"]\n{user_message}"
    )


def _find_llama_server_bin() -> Path:
    if DEFAULT_LLAMA_CPP_DIR.is_dir():
        for path in sorted(DEFAULT_LLAMA_CPP_DIR.rglob("llama-server")):
            if path.is_file():
                return path
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    raise RuntimeError(
        "llama-server binary not found in training/runs/llama_cpp or PATH. "
        + "Pass --llama-url pointing to a running llama-server instead."
    )


def parse_face_and_text(raw: str) -> tuple[str, str]:
    cleaned = THINK_BLOCK_RE.sub("", raw).strip()
    if cleaned.endswith(STOP_SEQUENCE):
        cleaned = cleaned[: -len(STOP_SEQUENCE)].strip()
    cleaned = cleaned.replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()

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
        episodic: list[EpisodicMatch] | None = None,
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
        parts.append(f"User: {_format_user_with_episodic(user_message, episodic)}")
        prompt_text = "\n\n".join(parts) + "\n\nAssistant:"
        tokens = self.tokenizer.encode_ordinary(prompt_text)
        return tinker.ModelInput.from_ints(tokens)

    async def _sample_once(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        saved_memory: str | None,
        episodic: list[EpisodicMatch] | None = None,
    ) -> BrainReply:
        if self._sampling_client is None:
            raise RuntimeError("BmoBrain.start() must be called before reply().")

        t0 = time.perf_counter()
        prompt_input = self._build_prompt(
            user_message, history=history, memories=memories, episodic=episodic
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
        episodic = self.memory.recall_episodic(
            user_message, exclude_recent=len(self.history), limit=2
        )
        result = await self._sample_once(
            user_message=user_message,
            history=self.history,
            memories=self.memory.load_memories(),
            saved_memory=saved_memory,
            episodic=episodic,
        )

        self.history.append(("user", user_message))
        self.history.append(("assistant", f"[face:{result.face}] {result.text}"))
        self.history = _trim_history_chunked(self.history, self.max_history_turns)

        _ = self.memory.append_turn(user_message, result.text, result.face, result.prop)
        return result


class BrainLike(Protocol):
    checkpoint: str
    memory: BmoMemoryStore
    history: list[tuple[str, str]]

    async def start(self) -> None: ...
    async def close(self) -> None: ...
    def reset(self) -> None: ...
    async def reply(self, user_message: str) -> BrainReply: ...
    async def reply_for_session(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        saved_memory: str | None = None,
    ) -> BrainReply: ...


class LocalLlamaBrain:
    def __init__(
        self,
        gguf_path: Path | None = None,
        llama_url: str | None = None,
        threads: int | None = None,
        port: int = 8081,
        ctx_size: int = 2048,
        temperature: float = 0.7,
        max_tokens: int = 120,
        max_history_turns: int = 10,
        memory_store: BmoMemoryStore | None = None,
        load_personal_memory: bool = True,
    ) -> None:
        self._external_url: str | None = (
            llama_url.rstrip("/") if llama_url is not None else None
        )
        self.gguf_path: Path | None = (
            None if self._external_url is not None else resolve_edge_gguf(gguf_path)
        )
        self.threads: int = threads if threads is not None else default_llama_threads()
        self.port: int = port
        self.ctx_size: int = ctx_size
        self.temperature: float = temperature
        self.max_tokens: int = max_tokens
        self.max_history_turns: int = max_history_turns
        self.memory: BmoMemoryStore = memory_store or BmoMemoryStore()
        self.history: list[tuple[str, str]] = (
            self._load_recent_history() if load_personal_memory else []
        )
        self._load_personal_memory: bool = load_personal_memory
        self.checkpoint: str = (
            f"llama-server:{self._external_url}"
            if self._external_url is not None
            else f"local:{self.gguf_path.name}"
            if self.gguf_path is not None
            else "local:gguf"
        )
        self._base_url: str = self._external_url or f"http://127.0.0.1:{self.port}"
        self._proc: asyncio.subprocess.Process | None = None
        self._http: httpx.AsyncClient | None = None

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
        self._http = httpx.AsyncClient(timeout=120.0)
        if self._external_url is None:
            assert self.gguf_path is not None
            server_bin = _find_llama_server_bin()
            env = dict(os.environ)
            lib_dir = str(server_bin.parent)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
            batch_threads = max(self.threads, min(12, os.cpu_count() or self.threads))
            print(
                f"[Brain] Starting local llama-server ({self.gguf_path.name}, "
                + f"threads={self.threads}/{batch_threads}, port={self.port})..."
            )
            self._proc = await asyncio.create_subprocess_exec(
                str(server_bin),
                "-m",
                str(self.gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "-c",
                str(self.ctx_size),
                "-np",
                "1",
                "-fa",
                "on",
                "-t",
                str(self.threads),
                "-tb",
                str(batch_threads),
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            for _ in range(120):
                if self._proc.returncode is not None:
                    err_bytes = (
                        await self._proc.stderr.read()
                        if self._proc.stderr is not None
                        else b""
                    )
                    raise RuntimeError(
                        "llama-server exited early:\n"
                        + err_bytes.decode("utf-8", errors="replace")[-1200:]
                    )
                try:
                    resp = await self._http.get(f"{self._base_url}/health")
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
            else:
                await self.close()
                raise RuntimeError("Timed out waiting for local llama-server /health.")
        else:
            print(f"[Brain] Connecting to llama-server at {self._base_url}...")

        if self._load_personal_memory:
            print(
                f"[Brain] Ready ({self.checkpoint}, "
                + f"restored {len(self.history) // 2} turns, "
                + f"{len(self.memory.load_memories())} long-term memories)"
            )
        else:
            print(f"[Brain] Ready ({self.checkpoint}, public mode)")

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._proc is not None:
            self._proc.terminate()
            try:
                _ = await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._proc.kill()
                _ = await self._proc.wait()
            self._proc = None

    def reset(self) -> None:
        self.history.clear()
        self.memory.clear_history()

    def _build_messages(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        episodic: list[EpisodicMatch] | None = None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if memories:
            facts = ". ".join(memories) + "."
            messages.append(
                {"role": "user", "content": f"Remember these facts about me: {facts}"}
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
                }
            )
        for role, content in history:
            messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": _format_user_with_episodic(user_message, episodic),
            }
        )
        return messages

    async def _sample_once(
        self,
        user_message: str,
        history: list[tuple[str, str]],
        memories: list[str],
        saved_memory: str | None,
        episodic: list[EpisodicMatch] | None = None,
    ) -> BrainReply:
        if self._http is None:
            raise RuntimeError("LocalLlamaBrain.start() must be called before reply().")

        t0 = time.perf_counter()
        messages = self._build_messages(user_message, history, memories, episodic)
        resp = await self._http.post(
            f"{self._base_url}/v1/chat/completions",
            json={
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "cache_prompt": True,
            },
        )
        _ = resp.raise_for_status()
        data = cast(dict[str, object], resp.json())
        choices = cast(list[dict[str, object]], data["choices"])
        msg = cast(dict[str, object], choices[0]["message"])
        raw_reply = str(msg.get("content", "")).strip()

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
        episodic = self.memory.recall_episodic(
            user_message, exclude_recent=len(self.history), limit=2
        )
        result = await self._sample_once(
            user_message=user_message,
            history=self.history,
            memories=self.memory.load_memories(),
            saved_memory=saved_memory,
            episodic=episodic,
        )

        self.history.append(("user", user_message))
        self.history.append(("assistant", f"[face:{result.face}] {result.text}"))
        self.history = _trim_history_chunked(self.history, self.max_history_turns)

        _ = self.memory.append_turn(user_message, result.text, result.face, result.prop)
        return result
