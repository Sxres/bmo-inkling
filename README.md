# bmo-inkling

Post-training `thinkingmachines/Inkling-2-Mini-Base` into BMO from Adventure Time (LoRA SFT + on-policy DPO on Tinker), distilling it down to a local `Qwen3.5-2B` `Q4_K_M` GGUF for Raspberry Pi 5, and pairing it with a streaming Qwen3-TTS voice clone, robot speaker DSP, SQLite FTS5 auto-memory, faster-whisper push-to-talk, and a 160x105 pixel CRT web UI.

Built by [Dragos Sorescu](https://sxres.dev).

<p align="center">
  <img src="assets/demo.gif" alt="BMO live CRT web UI demo" width="720" />
</p>

## Roadmap

Full build log, benchmarks, tech stack, and Pi 5 hardware plan live in [ROADMAP.md](ROADMAP.md).

- [x] Teacher model post-training (Inkling-2-Mini LoRA SFT + on-policy DPO)
- [x] Live CRT web UI, streaming Qwen3-TTS voice clone, and faster-whisper STT
- [x] Edge brain distillation (`Qwen3.5-2B` QLoRA SFT + DPO to `Q4_K_M` GGUF)
- [x] Local `llama-server` backend, KV-cache optimization, and SQLite FTS5 auto-memory
- [ ] Voice distillation (Qwen3-TTS to single-speaker Piper ONNX)
- [ ] Full offline `--edge` CPU runtime (Piper TTS, CPU STT, local audio I/O)
- [ ] Raspberry Pi 5 bench build (480x320 IPS LCD, I2S speaker, GPIO buttons)
- [ ] 3D-printed BMO shell and `systemd` appliance boot

## Example conversation

Real responses sampled from the DPO checkpoint (each reply emits a `[face:<mood>]` tag that drives the CRT screen):

```text
you> where are you from bmo
bmo> [sad] I came from the MO Factory in the Badlands. Moe built me to learn love and fun.

you> dont be sad bmo
bmo> [happy] It is okay. I live here now, and this desk is smaller, but it is my home now.

you> whats my name?
bmo> [thinking] um... dragos? That is what you said. I remember it, I am not a goldfish.

you> are u an ai model?
bmo> [surprised] No no, I am BMO! A little living boy! AI sounds like a scary computer.

you> whatre you up to bmo
bmo> [excited] I was watching the ants on your notebook. They had a parade and I was the judge!

you> can u fish bmo
bmo> [proud] I can fish! I never catch anything, but I have never fished without hope.
```

## Post-training notes

**Teacher model:** `thinkingmachines/Inkling-2-Mini-Base` (26B looped MoE, 3.4B active, raw pretrained weights).

1. **Dataset (`generate_dataset.py`):** 1,200 multi-turn conversations anchored with 496 show dialogue lines, `[face:<mood>]` tags across 12 expressions, unified canon (Tree Fort past home, user's desk current home), and anti-repetition / anti-slop filters.
2. **SFT (`train_bmo.py`):** LoRA rank 32, 2 epochs, `inkling2_role_colon` renderer. `train_mean_nll` dropped from `2.55` to `1.13`.
3. **On-policy DPO (`generate_dpo_data.py` + `train_dpo_bmo.py`):** Sampled 3 rollouts per prompt from the SFT checkpoint, judged 300 chosen/rejected pairs, and ran 1 epoch of DPO (`beta=0.1`, `lr=2e-5`). `dpo_loss` dropped from `0.693` to `0.649` (75% accuracy, `+0.102` margin).

**Edge brain:** Distilled onto `Qwen/Qwen3.5-2B` (1.88B pure-text backbone) locally on an RTX 4060 via 4-bit NF4 QLoRA SFT + DPO (`train_edge_bmo.py`), merged to CPU `bf16`, and quantized to a `1.23 GB` `Q4_K_M` GGUF (`export_gguf.py`). Beat `Qwen3-0.6B` and `LFM2-2.6B` on canon and tone while hitting `23.7 tok/s` on 4 CPU threads.

## Live app

- **Brain:** Runs either the Tinker `Inkling-2-Mini` checkpoint or the local `bmo-qwen3.5-2b.Q4_K_M.gguf` via `llama-server` (`--local-brain`, `-np 1 -fa on`, `cache_prompt: true`). Chunked history trimming keeps the prompt prefix stable so KV-cache reuse drops cached turn time to ~0.7–1.2s on CPU.
- **Memory:** SQLite (`memory/bmo.db`, WAL mode) with a Porter-stemmed FTS5 index (`messages_fts`) over past turns and archived sessions, plus deterministic slot-based fact extraction (names, pets, favorites, projects, events). Episodic hits attach ephemerally to the latest user turn so they never break the KV-cache prefix.
- **Voice:** Zero-shot cloned with `FasterQwen3TTS` (CUDA graphs, ~220ms time-to-first-audio on an RTX 4060). Streamed as 24 kHz PCM over NDJSON through a stateful bandpass + metallic comb filter (`audio_fx.py`).
- **Screen:** Native 160x105 pixel canvas (`image-rendering: pixelated`) wrapped in a BMO console shell with Web Audio lip-sync, 12 expressions, keyword props (cowboy, detective, pancakes, spooky, etc.), 5 idle screensavers (`fishing`, `clouds`, `bmo_dvd`, `arcade`, `stargazing`), and an instanced WebGL2 geometric backdrop.
- **Public mode (`--public`):** Keeps local `memory/` untouched, isolates visitors by `X-BMO-Session`, hides checkpoint URIs from `/api/status`, and enforces per-IP rate limits (`CF-Connecting-IP`) and queue caps.

## Layout

```text
bmo-inkling/
  ROADMAP.md                     # phase-by-phase build log, benchmarks, and Pi 5 plan
  assets/demo.gif                # README preview clip
  training/                      # Tinker + local RTX 4060 training pipeline (transformers 5.x)
    bmo_constitution.py          # canon, 12-face enum, scenario specs, validator
    extract_bmo_lines.py         # extracts dialogue anchors from show transcripts
    generate_dataset.py          # synthetic multi-turn dataset generator
    train_bmo.py                 # Tinker LoRA SFT (rank 32, cosine LR, val NLL)
    generate_dpo_data.py         # on-policy 3x rollouts + judge pair mining
    train_dpo_bmo.py             # Tinker DPO training on top of the SFT checkpoint
    eval_bmo.py                  # side-by-side Tinker checkpoint eval
    train_edge_bmo.py            # local RTX 4060 QLoRA SFT + DPO for small edge models
    eval_edge_bmo.py             # side-by-side eval for edge checkpoints
    export_gguf.py               # merged HF -> F16 -> quantized Q4_K_M GGUF via llama.cpp
    chat_bmo.py                  # terminal chat client
  app/                           # Live companion server (transformers 4.57)
    brain.py                     # Tinker + LocalLlamaBrain (llama-server + KV-cache), face/prop rules
    voice_engine.py              # CUDA-graphed streaming FasterQwen3TTS (0.6B/1.7B)
    audio_fx.py                  # stateful console-speaker + metallic comb DSP
    ears.py                      # local faster-whisper STT (auto CPU fallback)
    memory.py                    # SQLite + FTS5 episodic recall + slot-based auto-memory
    public_guard.py              # isolated visitor sessions and per-IP rate limits
    server.py                    # FastAPI NDJSON audio streamer + /api/memory/search
    test_sqlite_memory.py        # unit tests for extraction, migration, and FTS5 recall
    static/index.html            # 160x105 pixel CRT screen, idle scenes, ASCII UI
```

`training/` and `app/` keep separate `uv` environments because `tinker-cookbook` / `trl` require `transformers 5.x` and `qwen-tts` requires `transformers 4.57.x`.
