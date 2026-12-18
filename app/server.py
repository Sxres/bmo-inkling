from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal, cast

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from brain import (
    BmoBrain,
    BrainLike,
    BrainReply,
    LocalLlamaBrain,
    default_llama_threads,
    has_default_edge_gguf,
)
from ears import BmoEars
from public_guard import (
    MAX_PUBLIC_AUDIO_BYTES,
    MAX_PUBLIC_TEXT_CHARS,
    PublicSessionStore,
    SlidingWindowRateLimiter,
    VisitorSession,
    extract_client_ip,
)
from voice_engine import BmoVoiceEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    tts_model: Literal["0.6B", "1.7B"]
    voice_mode: Literal["icl", "xvec"]
    whisper_model: str
    checkpoint: str | None
    local_brain: bool
    gguf: Path | None
    llama_url: str | None
    llama_threads: int
    llama_port: int
    ref_audio: Path | None
    ref_text: str | None
    preload_whisper: bool
    public: bool = False
    rate_limit_rpm: int = 10
    rate_limit_rph: int = 60
    max_queue: int = 6


class ChatRequest(BaseModel):
    text: str
    retro_fx: bool = True


class MemoryRequest(BaseModel):
    fact: str


def _ndjson(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def create_app(cfg: ServerConfig) -> FastAPI:
    use_local = (
        cfg.local_brain
        or cfg.gguf is not None
        or cfg.llama_url is not None
        or (
            cfg.checkpoint is None
            and not os.environ.get("TINKER_API_KEY")
            and has_default_edge_gguf()
        )
    )
    brain: BrainLike
    if use_local:
        brain = LocalLlamaBrain(
            gguf_path=cfg.gguf,
            llama_url=cfg.llama_url,
            threads=cfg.llama_threads,
            port=cfg.llama_port,
            load_personal_memory=not cfg.public,
        )
    else:
        brain = BmoBrain(
            checkpoint=cfg.checkpoint,
            load_personal_memory=not cfg.public,
        )
    voice = BmoVoiceEngine(
        model_size=cfg.tts_model,
        voice_mode=cfg.voice_mode,
        ref_audio=cfg.ref_audio,
        ref_text=cfg.ref_text,
    )
    ears = BmoEars(model_size=cfg.whisper_model)
    gpu_lock = asyncio.Lock()
    sessions = PublicSessionStore()
    limiter = SlidingWindowRateLimiter(
        max_per_minute=cfg.rate_limit_rpm,
        max_per_hour=cfg.rate_limit_rph,
    )
    active_turns = 0

    def _client_ip(request: Request) -> str:
        direct_host = request.client.host if request.client is not None else None
        return extract_client_ip(
            request.headers.get("cf-connecting-ip"),
            request.headers.get("x-forwarded-for"),
            direct_host,
        )

    def _visitor(request: Request) -> VisitorSession:
        sid = sessions.resolve_session_id(
            request.headers.get("x-bmo-session"), _client_ip(request)
        )
        return sessions.get(sid)

    def _check_public_limits(request: Request) -> None:
        if not cfg.public:
            return
        if active_turns >= cfg.max_queue:
            raise HTTPException(
                status_code=429,
                detail="BMO is chatting with other friends right now, try again in a few seconds.",
            )
        allowed, retry_after = limiter.check_and_record(_client_ip(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Slow down! BMO's little batteries need {retry_after}s to cool down.",
                headers={"Retry-After": str(retry_after)},
            )

    async def _run_brain_turn(request: Request, user_text: str) -> BrainReply:
        if not cfg.public:
            return await brain.reply(user_text)
        visitor = _visitor(request)
        saved_mem = visitor.maybe_extract_memory(user_text)
        reply = await brain.reply_for_session(
            user_message=user_text,
            history=visitor.prompt_history,
            memories=visitor.memories,
            saved_memory=saved_mem,
        )
        visitor.record_turn(user_text, reply.text, reply.face, reply.prop)
        return reply

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        await brain.start()
        await asyncio.to_thread(voice.load)
        if cfg.preload_whisper:
            await asyncio.to_thread(ears.load)
        mode_line = (
            f"  Mode  : PUBLIC (isolated visitor sessions, {cfg.rate_limit_rpm} rpm / {cfg.rate_limit_rph} rph, personal memory hidden)\n"
            if cfg.public
            else "  Mode  : PERSONAL (saved locally in memory/)\n"
        )
        print(
            f"\nBMO running at http://localhost:{cfg.port}\n"
            + mode_line
            + f"  Brain : {brain.checkpoint}\n"
            + f"  Voice : FasterQwen3TTS {cfg.tts_model} (mode={cfg.voice_mode}, ref={voice.ref_audio.name})\n"
            + f"  Ears  : faster-whisper {cfg.whisper_model} (preloaded={cfg.preload_whisper})\n"
            + f"  Kiosk : http://localhost:{cfg.port}/?kiosk=1\n"
        )
        try:
            yield
        finally:
            await brain.close()

    app = FastAPI(title="BMO Live Console", lifespan=lifespan)

    async def stream_bmo_turn(
        reply: BrainReply,
        retro_fx: bool,
        transcript: str | None = None,
        stt_sec: float | None = None,
    ) -> AsyncGenerator[bytes]:
        nonlocal active_turns
        try:
            # Send face and caption first so the UI reacts before audio starts.
            yield _ndjson(
                {
                    "type": "meta",
                    "transcript": transcript,
                    "face": reply.face,
                    "prop": reply.prop,
                    "text": reply.text,
                    "stt_sec": round(stt_sec, 2) if stt_sec is not None else None,
                    "brain_sec": round(reply.elapsed_sec, 2),
                    "saved_memory": reply.saved_memory,
                }
            )

            # Stream PCM chunks from a worker thread over an asyncio queue.
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[bytes, int, float] | Exception | None] = (
                asyncio.Queue()
            )
            tts_start = time.perf_counter()

            def producer() -> None:
                try:
                    for item in voice.stream_pcm_chunks(reply.text, retro_fx=retro_fx):
                        _ = loop.call_soon_threadsafe(queue.put_nowait, item)
                except Exception as exc:  # noqa: BLE001
                    _ = loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
                    _ = loop.call_soon_threadsafe(queue.put_nowait, None)

            ttfa_ms: int | None = None
            total_audio_sec = 0.0
            async with gpu_lock:
                worker = asyncio.create_task(asyncio.to_thread(producer))
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        if isinstance(item, Exception):
                            yield _ndjson({"type": "error", "detail": str(item)})
                            break
                        pcm_bytes, sr, dur = item
                        if ttfa_ms is None:
                            ttfa_ms = int((time.perf_counter() - tts_start) * 1000)
                        total_audio_sec += dur
                        yield _ndjson(
                            {
                                "type": "audio",
                                "pcm_b64": base64.b64encode(pcm_bytes).decode("ascii"),
                                "sr": sr,
                            }
                        )
                finally:
                    await worker

            yield _ndjson(
                {
                    "type": "done",
                    "ttfa_ms": ttfa_ms or 0,
                    "tts_sec": round(time.perf_counter() - tts_start, 2),
                    "audio_sec": round(total_audio_sec, 2),
                }
            )
        finally:
            active_turns = max(0, active_turns - 1)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    async def status() -> dict[str, object]:
        if cfg.public:
            return {
                "ok": True,
                "public": True,
                "tts_model": voice.model_size,
                "voice_mode": voice.voice_mode,
                "active_sessions": sessions.active_count,
            }
        return {
            "ok": True,
            "public": False,
            "checkpoint": brain.checkpoint,
            "tts_model": voice.model_size,
            "voice_mode": voice.voice_mode,
            "whisper_model": ears.model_size,
            "history_turns": len(brain.history) // 2,
        }

    @app.post("/api/reset")
    async def reset(request: Request) -> dict[str, bool]:
        if cfg.public:
            _visitor(request).clear_history()
        else:
            brain.reset()
        return {"ok": True}

    @app.get("/api/history")
    async def get_history(request: Request) -> list[dict[str, object]]:
        if cfg.public:
            return [asdict(entry) for entry in _visitor(request).history_entries]
        return [asdict(entry) for entry in brain.memory.load_history(limit=200)]

    @app.get("/api/memories")
    async def get_memories(request: Request) -> list[str]:
        if cfg.public:
            return list(_visitor(request).memories)
        return brain.memory.load_memories()

    @app.post("/api/memories")
    async def add_memory(req: MemoryRequest, request: Request) -> list[str]:
        if not req.fact.strip():
            raise HTTPException(status_code=400, detail="Empty memory fact")
        if cfg.public:
            return _visitor(request).add_memory(req.fact)
        return brain.memory.add_memory(req.fact)

    @app.delete("/api/memories/{index}")
    async def delete_memory(index: int, request: Request) -> list[str]:
        if cfg.public:
            return _visitor(request).delete_memory(index)
        return brain.memory.delete_memory(index)

    @app.get("/api/memory/search")
    async def search_memory(q: str, limit: int = 4) -> list[dict[str, object]]:
        if cfg.public or not q.strip():
            return []
        capped = max(1, min(limit, 10))
        matches = brain.memory.recall_episodic(q, exclude_recent=0, limit=capped)
        return [asdict(m) for m in matches]

    @app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
        nonlocal active_turns
        user_text = req.text.strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="Empty message")
        if cfg.public and len(user_text) > MAX_PUBLIC_TEXT_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Message too long (max {MAX_PUBLIC_TEXT_CHARS} characters).",
            )
        _check_public_limits(request)
        active_turns += 1
        try:
            reply = await _run_brain_turn(request, user_text)
        except Exception:
            active_turns = max(0, active_turns - 1)
            raise
        return StreamingResponse(
            stream_bmo_turn(reply, retro_fx=req.retro_fx),
            media_type="application/x-ndjson",
        )

    @app.post("/api/voice")
    async def voice_chat(
        request: Request,
        audio: Annotated[UploadFile, File()],
        retro_fx: Annotated[bool, Form()] = True,
    ) -> StreamingResponse:
        nonlocal active_turns
        wav_in = await audio.read()
        if len(wav_in) < 1000:
            raise HTTPException(status_code=400, detail="Audio recording too short")
        if cfg.public and len(wav_in) > MAX_PUBLIC_AUDIO_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Audio recording too long, keep clips under 30 seconds.",
            )
        _check_public_limits(request)
        active_turns += 1
        try:
            transcript, stt_sec = await asyncio.to_thread(ears.transcribe_wav, wav_in)
            if not transcript:
                raise HTTPException(
                    status_code=422,
                    detail="Could not hear any speech, try holding talk a bit longer.",
                )
            if cfg.public and len(transcript) > MAX_PUBLIC_TEXT_CHARS:
                transcript = transcript[:MAX_PUBLIC_TEXT_CHARS]
            reply = await _run_brain_turn(request, transcript)
        except Exception:
            active_turns = max(0, active_turns - 1)
            raise
        return StreamingResponse(
            stream_bmo_turn(
                reply,
                retro_fx=retro_fx,
                transcript=transcript,
                stt_sec=stt_sec,
            ),
            media_type="application/x-ndjson",
        )

    return app


def parse_args() -> ServerConfig:
    parser = argparse.ArgumentParser(
        description="Run the live BMO desktop & hardware server."
    )
    _ = parser.add_argument("--host", type=str, default="127.0.0.1")
    _ = parser.add_argument("--port", type=int, default=8000)
    _ = parser.add_argument(
        "--tts-model",
        choices=("0.6B", "1.7B"),
        default="0.6B",
        help="Qwen3-TTS checkpoint size (0.6B or 1.7B).",
    )
    _ = parser.add_argument(
        "--voice-mode",
        choices=("icl", "xvec"),
        default="icl",
        help="Voice cloning mode: icl or xvec.",
    )
    _ = parser.add_argument(
        "--whisper-model",
        type=str,
        default="base.en",
        help="faster-whisper model size.",
    )
    _ = parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional tinker:// sampler checkpoint URI.",
    )
    _ = parser.add_argument(
        "--local-brain",
        action="store_true",
        help="Run the local distilled GGUF brain via llama-server (default when TINKER_API_KEY is unset).",
    )
    _ = parser.add_argument(
        "--gguf",
        type=Path,
        default=None,
        help="Path to a local .gguf model (implies --local-brain).",
    )
    _ = parser.add_argument(
        "--llama-url",
        type=str,
        default=None,
        help="Connect to an already-running llama-server URL (implies --local-brain).",
    )
    _ = parser.add_argument(
        "--llama-threads",
        type=int,
        default=default_llama_threads(),
        help="CPU threads for managed local llama-server (default: auto).",
    )
    _ = parser.add_argument(
        "--llama-port",
        type=int,
        default=8081,
        help="Local port for managed llama-server (default: 8081).",
    )
    _ = parser.add_argument("--ref-audio", type=Path, default=None)
    _ = parser.add_argument("--ref-text", type=str, default=None)
    _ = parser.add_argument(
        "--no-preload-whisper",
        action="store_true",
        help="Skip preloading Whisper at startup (lazy-load on first voice message instead).",
    )
    _ = parser.add_argument(
        "--public",
        action="store_true",
        help="Public sharing mode: isolated per-visitor sessions, rate limits, hides personal memory/.",
    )
    _ = parser.add_argument(
        "--rate-limit-rpm",
        type=int,
        default=10,
        help="Max turns per minute per visitor IP in --public mode (default: 10).",
    )
    _ = parser.add_argument(
        "--rate-limit-rph",
        type=int,
        default=60,
        help="Max turns per hour per visitor IP in --public mode (default: 60).",
    )
    _ = parser.add_argument(
        "--max-queue",
        type=int,
        default=6,
        help="Max simultaneous/queued turns in --public mode before returning HTTP 429 (default: 6).",
    )
    ns = parser.parse_args()
    return ServerConfig(
        host=cast(str, ns.host),
        port=cast(int, ns.port),
        tts_model=cast(Literal["0.6B", "1.7B"], ns.tts_model),
        voice_mode=cast(Literal["icl", "xvec"], ns.voice_mode),
        whisper_model=cast(str, ns.whisper_model),
        checkpoint=cast(str | None, ns.checkpoint),
        local_brain=cast(bool, ns.local_brain),
        gguf=cast(Path | None, ns.gguf),
        llama_url=cast(str | None, ns.llama_url),
        llama_threads=cast(int, ns.llama_threads),
        llama_port=cast(int, ns.llama_port),
        ref_audio=cast(Path | None, ns.ref_audio),
        ref_text=cast(str | None, ns.ref_text),
        preload_whisper=not cast(bool, ns.no_preload_whisper),
        public=cast(bool, ns.public),
        rate_limit_rpm=cast(int, ns.rate_limit_rpm),
        rate_limit_rph=cast(int, ns.rate_limit_rph),
        max_queue=cast(int, ns.max_queue),
    )


def main() -> None:
    cfg = parse_args()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
