# Edge BMO Roadmap (Raspberry Pi 5)

Build log and technical plan for taking BMO from a cloud-trained 26B MoE + desktop GPU setup to a standalone, offline Raspberry Pi 5 desk unit.

## Why this architecture

- **Why not a ~1M param model:** A standard token embedding matrix alone exceeds 1M parameters. Below ~0.5B, models lose multi-turn recall, world knowledge, and Adventure Time canon. The practical floor for BMO is **0.6B–2B** quantized to `Q4_K_M` (~0.4–1.3 GB RAM). Replies are 15–40 tokens, so 15–30 tok/s on CPU finishes in ~1–2s.
- **Why no Coral TPU / Hailo-8:** Coral Edge TPU has 8 MB on-chip SRAM and only runs static INT8 CNNs (TFLite) with no autoregressive transformer or KV-cache support. Hailo-8/8L targets vision CNNs. A Raspberry Pi 5 CPU runs a 2B GGUF directly via `llama.cpp` with no accelerator.
- **Why swap Qwen3-TTS:** `FasterQwen3TTS` needs CUDA graphs to stay fast. On the Pi we only ever need one voice (BMO), so we distill the RTX 4060 `Qwen3-TTS` clone into a ~40 MB single-speaker Piper (VITS) ONNX model and keep running `app/audio_fx.py` on top.

---

## Build order

Phases 0 through 1.5 are done. Phases 2 and 3 get built and benchmarked CPU-only on desktop before buying Pi hardware.

```mermaid
flowchart LR
    P0["DONE: 0. Teacher Model\n+ Live Desktop App"] --> P1["DONE: 1. Edge Brain\nQwen3.5-2B Q4_K_M"]
    P1 --> P15["DONE: 1.5 Local Runtime\nKV-Cache + SQLite FTS5"]
    P15 --> P2["NEXT: 2. Distill Voice\nQwen3-TTS to Piper ONNX"]
    P2 --> G2{"A/B voice +\naudio_fx OK?"}
    G2 -- No --> P2
    G2 -- Yes --> P3["3. Edge Backends\nserver.py --edge"]
    P3 --> G3{"CPU dry run\nunder 2.7 GB RAM\nunder 2.5s turn?"}
    G3 -- No --> P3
    G3 -- Yes --> P4["4. Pi 5 Bench Build\nLCD + I2S + GPIO"]
    P4 --> P5["5. 3D-Printed Shell\n+ systemd boot"]
```

---

## Distillation pipeline (desktop RTX 4060 -> Pi artifacts)

```mermaid
flowchart LR
    subgraph Desktop["Desktop / Tinker (Offline Build)"]
        T1["Inkling-2-Mini bmo_dpo\n(teacher + SFT/DPO data)"]
        D1["1,200 SFT convos + 300 DPO pairs\n+ 8 memory-priming examples"]
        S1["QLoRA NF4 SFT + DPO (RTX 4060)\nQwen3.5-2B (beat 0.6B & LFM2-2.6B)"]
        Q1["CPU bf16 merge + quantize\nllama.cpp Q4_K_M (1.23 GB)"]

        T2["Qwen3-TTS 1.7B (icl)\ndry audio, retro_fx=False"]
        D2["2k-4k BMO + English lines"]
        QC["faster-whisper WER filter\ndrop glitches / cutoffs"]
        S2["Fine-tune Piper VITS\n22.05 kHz ONNX"]

        T1 --> D1 --> S1 --> Q1
        D2 --> T2 --> QC --> S2
    end

    subgraph Pi["Raspberry Pi 5 (Offline Runtime)"]
        A1["bmo-qwen3.5-2b.Q4_K_M.gguf (DONE)"]
        A2["bmo-voice.onnx (NEXT)"]
    end

    Q1 --> A1
    S2 --> A2
```

---

## Runtime architecture on Raspberry Pi 5

```mermaid
flowchart LR
    BTN["GPIO Face Buttons"] --> CTRL["Button Daemon"]
    MIC["USB MEMS Mic"] --> STT["whisper.cpp / faster-whisper\ntiny.en or base.en int8"]
    CTRL -- "hold to talk" --> STT
    STT --> APP["app/server.py --edge"]

    APP <--> MEM["app/memory.py (DONE)\nSQLite WAL + FTS5 + slot facts"]
    APP <--> LLM["llama-server CPU (DONE)\nbmo-qwen3.5-2b.Q4_K_M.gguf"]

    APP -- "[face] + PROP_RULES" --> DISP["480x320 IPS LCD\n160x105 CRT @ 3x scale"]
    APP -- "normalized text" --> TTS["Piper ONNX CPU (NEXT)\nbmo-voice.onnx"]
    TTS --> DSP["app/audio_fx.py\nbandpass + comb filter"]
    DSP -- "RMS amplitude" --> DISP
    DSP --> AMP["MAX98357A I2S Amp"] --> SPK["3W 4-ohm Speaker"]
```

### Target turn timing (single voice turn)

```mermaid
sequenceDiagram
    participant U as User (GPIO Button)
    participant S as STT (CPU)
    participant M as SQLite FTS5 Memory
    participant B as llama-server (CPU, KV-cached)
    participant T as Piper + audio_fx (CPU)
    participant C as CRT Screen + Speaker

    U->>S: Release button (audio clip)
    S-->>M: Transcript (~0.3-0.6s)
    M-->>B: Slot facts + episodic recall (<1ms)
    B-->>C: [face] + prop + caption (~0.8-1.6s)
    B->>T: Spoken text (1-3 sentences)
    T-->>C: First PCM chunk (~0.08s) + lip-sync
```

---

## Resource budget (Pi 5 8GB)

| Component | Model / Backend | RAM | Target Latency | Status |
| :--- | :--- | :--- | :--- | :--- |
| Brain | `bmo-qwen3.5-2b.Q4_K_M.gguf` (`llama-server`, `-np 1 -fa on`) | ~1.5 GB | ~0.8–1.6s cached (20–35 tok) | Done |
| Memory | SQLite WAL + FTS5 (`memory/bmo.db`) | <10 MB | <1 ms recall & extraction | Done |
| Voice | Fine-tuned Piper VITS (`onnxruntime`) + `audio_fx.py` | ~80 MB | <100 ms TTFA | Next |
| Ears | `whisper.cpp` / `faster-whisper` (`tiny.en` or `base.en` int8) | ~150–300 MB | ~0.3–0.6s | Planned |
| Screen | Chromium `--kiosk` (or lightweight pygame/SDL port) | ~100–350 MB | 60 fps (`160x105`) | Planned |
| OS + FastAPI | Raspberry Pi OS Lite 64-bit + Python | ~400 MB | — | Planned |
| **Total** | | **~2.2–2.7 GB** | **~1.4–2.5s end-to-end** | |

---

## Completed phases

### Phase 0 (Done): Teacher model post-training & desktop companion

**What we built**
- Post-trained `thinkingmachines/Inkling-2-Mini-Base` (26B looped MoE, 3.4B active, raw pretrained base weights) into BMO with 12 expressions and unified canon.
- Built the desktop companion server with streaming zero-shot cloned BMO audio, stateful robot-speaker DSP, push-to-talk STT, a 160x105 pixel CRT web UI, and an isolated `--public` demo mode.

**How we did it**
- **Data & canon (`training/bmo_constitution.py`, `extract_bmo_lines.py`, `generate_dataset.py`):** Extracted 496 BMO dialogue anchors from Adventure Time transcripts and generated 1,200 multi-turn conversations covering 12 `[face:<mood>]` tags, consistent canon (MO Factory / Tree Fort past, user's desk present), and hard validators against repetition and AI-assistant phrasing.
- **LoRA SFT (`training/train_bmo.py`):** Trained rank-32 LoRA on Tinker for 2 epochs using the `inkling2_role_colon` renderer. `train_mean_nll` dropped from `2.55` to `1.13`.
- **On-policy DPO (`training/generate_dpo_data.py`, `train_dpo_bmo.py`):** Sampled 3 rollouts per prompt directly from the SFT checkpoint, judged 300 chosen/rejected pairs, and ran 1 epoch of DPO (`beta=0.1`, `lr=2e-5`). `dpo_loss` dropped from `0.693` to `0.649` (75% eval accuracy, `+0.102` reward margin).
- **Live app (`app/server.py`, `voice_engine.py`, `audio_fx.py`, `ears.py`, `static/index.html`):** Streamed 24 kHz PCM chunks over NDJSON from `FasterQwen3TTS` (~220 ms TTFA with CUDA graphs on an RTX 4060) through a stateful bandpass + short metallic comb filter (`audio_fx.py`) for console-speaker timbre. Built a 160x105 pixelated canvas screen with Web Audio RMS lip-sync, keyword props, 5 idle screensavers, and an instanced WebGL2 backdrop.

**Technologies used**
- Training: Tinker (`tinker-cookbook`, `transformers 5.x`), PyTorch, Python `uv`
- App: FastAPI, Uvicorn, `qwen-tts` (`FasterQwen3TTS`), `faster-whisper`, `scipy`, `numpy`, HTML5 Canvas, WebGL2, Web Audio API

---

### Phase 1 (Done): Edge brain distillation (`Qwen3.5-2B` GGUF)

**What we built**
- Built a fully local RTX 4060 (8 GB VRAM) QLoRA SFT + DPO + GGUF quantization pipeline (`training/train_edge_bmo.py`, `eval_edge_bmo.py`, `export_gguf.py`).
- Trained, quantized, and benchmarked three candidate architectures side-by-side (`Qwen3-0.6B`, `LFM2-2.6B`, `Qwen3.5-2B`) and picked **`Qwen/Qwen3.5-2B`** (`bmo-qwen3.5-2b.Q4_K_M.gguf`, `1,226 MB`) as the Phase 1 winner.

**How we did it**
- **Local QLoRA training (`training/train_edge_bmo.py`):** Loaded each base model in 4-bit NF4 (`bitsandbytes`) on the RTX 4060, trained SFT on the 1,200 v2 dialogues plus 8 memory-priming examples matching `app/brain.py`'s exact injection format (LoRA rank 32, 3 epochs, `lr=2e-4`, `assistant_only_loss=True`), merged SFT LoRA onto CPU `bf16` weights to avoid 4-bit merge degradation, then ran DPO on the 300 preference pairs (LoRA rank 16, 1 epoch, `beta=0.1`, `lr=2e-5`) and merged again onto CPU `bf16`.
- **Chat template & tokenizer fixes:** Qwen3/Qwen3.5 default templates emit `<think>` blocks and `trl` requires `{% generation %}` tags that `llama.cpp`'s `minja` template parser rejects. Used a custom `CLEAN_CHATML_TRAIN` template during SFT and wrote a clean `CLEAN_CHATML_INFER` template (preserving `bos_token` for LFM2) to `tokenizer_config.json` before export. Disabled `use_kernels=True` in `transformers 5.27` so offline local runs never try to fetch remote kernel hubs, and passed `add_special_tokens=False` in `eval_edge_bmo.py` to prevent double-BOS on LFM2.
- **GGUF export (`training/export_gguf.py`):** Converted each merged `bf16` checkpoint to F16 via `llama.cpp`'s `convert_hf_to_gguf.py` and quantized to `Q4_K_M` with `llama-quantize` (`llama.cpp` `b13435`), deleting the temporary F16 file automatically.

**Model comparison (RTX 4060 QLoRA SFT + DPO -> `Q4_K_M`, 4 CPU threads)**

| Candidate | GGUF Size | SFT Loss (train / val) | DPO Eval Acc / Margin | CPU Speed (`pp` / `tg`) | Eval Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3-0.6B` | 378 MB | `2.149` / `1.999` | `66.7%` / `+0.017` | `528.8` / `73.8 tok/s` | Fastest, but canon slips (confuses MO Factory / Adventure Time facts) |
| `LiquidAI/LFM2-2.6B` | 1,491 MB | `1.771` / `1.653` | `56.7%` / `+0.002` | `120.7` / `20.8 tok/s` | Good vibe, minor Jake canon slip, larger & slower than Qwen3.5-2B |
| **`Qwen/Qwen3.5-2B`** *(chosen)* | **1,226 MB** | **`1.585` / `1.771`** | **`63.3%` / `+0.024`** | **`184.3` / `23.7 tok/s`** | **100% canon, 10/10 face tags, tone, anti-slop, and memory recall** |

*(Note: `Qwen/Qwen3.5-2B` extracts down to a 1.88B pure-text `Qwen3_5ForCausalLM` backbone once vision weights are dropped.)*

**Technologies used**
- PyTorch, Hugging Face `transformers 5.27`, `peft`, `trl` (`SFTTrainer`, `DPOTrainer`), `bitsandbytes` (4-bit NF4 QLoRA), `accelerate`, `datasets`, `sentencepiece`, `gguf`, `llama.cpp` `b13435` (`convert_hf_to_gguf.py`, `llama-quantize`, `llama-bench`).

---

### Phase 1.5 (Done): Local `llama-server` backend, KV-cache fix & SQLite FTS5 auto-memory

**What we built**
- Wired `bmo-qwen3.5-2b.Q4_K_M.gguf` straight into the live app via `LocalLlamaBrain` (`--local-brain`, auto-selected when `TINKER_API_KEY` and `--checkpoint` are unset).
- Cut multi-turn CPU brain latency by ~2x by fixing KV-cache invalidation.
- Replaced flat `history.jsonl` + `bmo_memories.json` with a SQLite database (`memory/bmo.db`), Porter-stemmed FTS5 episodic search, automatic natural fact extraction, session archiving, and `GET /api/memory/search`.

**How we did it**
- **Local inference subprocess (`app/brain.py`, `app/server.py`):** `LocalLlamaBrain` starts/stops `llama-server` over `asyncio.create_subprocess_exec` with `-np 1 -fa on`, auto CPU thread sizing (`default_llama_threads()`), and talks to `/v1/chat/completions` over `httpx` with `cache_prompt: true` plus defensive `<think>` stripping.
- **KV-cache fix (`_trim_history_chunked` in `app/brain.py` and `app/public_guard.py`):** Sliding-window trimming (`history = history[-20:]`) shifted token positions on every single turn once the window filled, forcing `llama-server` to re-prefill the entire prompt (~2.3–2.5s every turn). Switching to chunked trimming (grow up to `max_turns + 6`, then drop a chunk at once) keeps the prompt prefix byte-identical across turns so `llama-server` reuses KV state (`cache_n` climbed `0 -> 426 -> 467 -> 501`, dropping turn latency from ~2.32s cold to **0.66–1.17s** cached).
- **SQLite + FTS5 + slot auto-memory (`app/memory.py`, `app/test_sqlite_memory.py`):**
  - Schema: WAL-mode SQLite (`memory/bmo.db`) with `messages`, `messages_fts` (`fts5` with `porter unicode61` tokenizer + insert/delete/update sync triggers so `"fishing"` matches `"fish"`/`"fished"`), `memories` keyed by unique `slot`, and `meta`.
  - One-time migration automatically imports existing `history.jsonl` and `bmo_memories.json` on startup without mutating the old files. Hitting `[clear]` archives the session instead of deleting it, keeping older chats searchable.
  - **Deterministic extraction over LLM extraction:** Because `bmo-qwen3.5-2b` is heavily fine-tuned to stay in character with `[face:...]`, asking it for JSON memory extraction risks broken JSON or hallucinated facts plus an extra generation pass. Instead, `extract_memory_facts()` uses deterministic slot patterns (names, pets like `pet:cat`, `favorite:<thing>`, location, origin, study, projects, upcoming events, and explicit remember/don't-forget statements) with slot upserts so updated facts overwrite stale ones in <1 ms.
  - **KV-cache-safe episodic recall:** `recall_episodic()` runs BM25-ranked FTS5 search over older turns and archived sessions (`exclude_recent` skips active window turns) and attaches recalled snippets ephemerally to the latest user turn only — never written into `self.history` or SQLite — so the cached prompt prefix never gets busted.

**Technologies used**
- Python stdlib `sqlite3` (WAL mode, FTS5 `porter unicode61`, BM25 ranking), `httpx`, `asyncio`, `llama.cpp` (`llama-server`), `unittest`, `ruff`, `basedpyright`.

---

## Upcoming phases

### Phase 2 (Next): Distill the voice (`Qwen3-TTS` -> Piper VITS ONNX)

**Plan**
- Gather `2,000–4,000` short lines (BMO dialogue + phonetically balanced English sentences so unseen words pronounce cleanly).
- Batch-synthesize dry audio (`retro_fx=False`) using `Qwen3-TTS 1.7B` (`icl` mode) on the RTX 4060.
- Run `faster-whisper` over every generated clip and drop anything with high WER, cutoffs, or trailing silence loops.
- Fine-tune from a 22.05 kHz English Piper checkpoint (`en_US-amy-medium` or `en_US-lessac-medium`) and export `.onnx` + `.onnx.json`.
- Pipe CPU Piper output through `StreamingBmoSpeakerFX` (`app/audio_fx.py`) + `normalize_text_for_tts` and A/B test against Qwen3-TTS.

**Target tech:** `qwen-tts`, `faster-whisper`, Piper training stack (VITS / PyTorch), `onnxruntime`, `scipy`.

---

### Phase 3: Full offline `--edge` CPU runtime

**Plan**
- Keep Tinker + Qwen3 working for desktop mode; add pluggable CPU backends behind `--edge`:
  - `LocalLlamaBrain` *(already done in Phase 1.5)*.
  - `PiperVoiceEngine`: matches `BmoVoiceEngine.stream_pcm_chunks()` using `piper-tts` (`onnxruntime`) + `StreamingBmoSpeakerFX`.
  - CPU STT check: benchmark existing `app/ears.py` (`faster-whisper` `tiny.en`/`base.en` int8) vs `whisper.cpp`.
- Add local ALSA/PipeWire mic capture + speaker playback driven by a GPIO button event (or optional `openWakeWord` `"Hey BMO"`), pushing face/caption/mouth-amplitude events to the screen over WebSocket/SSE.
- Dry-run the full `--edge` stack CPU-only on desktop and verify RAM (<2.7 GB) and turn latency (<2.5s).

**Target tech:** `piper-tts`, `onnxruntime`, `faster-whisper` / `whisper.cpp`, `sounddevice` / ALSA / PipeWire, `gpiod` / `gpiozero`, optional `openWakeWord`.

---

### Phase 4: Raspberry Pi 5 hardware BOM & bench test

| Part | Spec | Notes |
| :--- | :--- | :--- |
| Board | Raspberry Pi 5 (8GB) + Active Cooler | 8GB leaves >5 GB headroom with `Qwen3.5-2B` + browser |
| Power | 27W USB-C PD (optional: 5V/5A UPS HAT) | PiSugar 3 Plus or Waveshare UPS HAT for battery use |
| Display | 3.5" or 4.0" `480x320` IPS (DSI or HDMI) | Exact 3x integer scale of `160x105` (`480x315`) |
| Speaker + Amp | MAX98357A I2S 3W mono amp + 3W 4-ohm speaker | Enclosed mini speaker fits behind front grille |
| Mic | Mini USB MEMS microphone | Simpler than sharing I2S clocks with the amp on Pi 5 |
| Inputs | Tactile pushbuttons on GPIO | Talk, boop/cycle idle scene, volume, shutdown |

**Plan**
- Flash 64-bit Raspberry Pi OS Lite, run `llama-server` + `app/server.py --edge` + `http://localhost:8000/?kiosk=1` (or port the `160x105` renderer from `app/static/index.html` to pygame/SDL to drop Chromium overhead).
- Measure real Pi 5 thermals, sustained CPU clocks, and end-to-end turn latency on the bench.

---

### Phase 5: 3D-printed enclosure & appliance boot

**Plan**
- Adapt a multi-part 3D-printed BMO shell around the `3.5"`/`4.0"` screen with rear intake/exhaust slots for the Pi 5 active cooler, front speaker grille, and aligned button plungers.
- Wire `systemd` units so the Pi boots straight into the CRT screen in ~15–20s with no keyboard or mouse.
- Hook optional UPS battery telemetry into the `sleepy` face + `sleepy_zzz` charging indicator, and bind a 3-second button hold to a clean shutdown.
