# bmo-inkling

Post-training `thinkingmachines/Inkling-2-Mini-Base` into BMO from Adventure Time (LoRA SFT + on-policy DPO on Tinker), paired with a local streaming Qwen3-TTS voice clone, robot speaker DSP, faster-whisper push-to-talk, and a 160x105 pixel CRT web UI.

Built by [Dragos Sorescu](https://sxres.dev).

## Layout

```text
bmo-inkling/
  training/                      # SFT + DPO pipeline on Tinker (transformers 5.x)
    src/bmo_training/
      bmo_constitution.py        # canon, 12-face enum, scenario specs, validator
      extract_bmo_lines.py       # extracts dialogue anchors from show transcripts
      generate_dataset.py        # synthetic multi-turn dataset generator
      train_bmo.py               # LoRA SFT (rank 32, cosine LR, val NLL)
      generate_dpo_data.py       # on-policy 3x rollouts + judge pair mining
      train_dpo_bmo.py           # DPO training on top of the SFT checkpoint
      eval_bmo.py                # side-by-side checkpoint eval
      chat_bmo.py                # terminal chat client
  app/                           # Live companion server (transformers 4.57)
    src/bmo_app/
      brain.py                   # Tinker sampling client, face parser, prop rules
      voice_engine.py            # CUDA-graphed streaming FasterQwen3TTS (0.6B/1.7B)
      audio_fx.py                # stateful console-speaker + metallic comb DSP
      ears.py                    # local faster-whisper STT (auto CPU fallback)
      memory.py                  # local history.jsonl + bmo_memories.json
      public_guard.py            # isolated visitor sessions and per-IP rate limits
      server.py                  # FastAPI NDJSON audio streamer
      static/index.html          # 160x105 pixel CRT screen, idle scenes, ASCII UI
```

`training/` and `app/` keep separate `uv` environments because `tinker-cookbook` requires `transformers 5.x` and `qwen-tts` requires `transformers 4.57.x`.

## Post-training notes

Base model: `thinkingmachines/Inkling-2-Mini-Base` (26B looped MoE, 3.4B active, raw pretrained weights).

1. **Dataset (`generate_dataset.py`):** 1,200 multi-turn conversations anchored with show dialogue lines, `[face:<mood>]` tags across 12 expressions, unified canon (Tree Fort past home, user's desk current home), and anti-repetition / anti-slop filters.
2. **SFT (`train_bmo.py`):** LoRA rank 32, 2 epochs, `inkling2_role_colon` renderer. `train_mean_nll` dropped from `2.55` to `1.13`.
3. **On-policy DPO (`generate_dpo_data.py` + `train_dpo_bmo.py`):** Sampled 3 rollouts per prompt from the SFT checkpoint, judged 300 chosen/rejected pairs, and ran 1 epoch of DPO (`beta=0.1`, `lr=2e-5`). `dpo_loss` dropped from `0.693` to `0.649` (75% accuracy, `+0.102` margin).

## Live app

- **Voice:** Zero-shot cloned with `FasterQwen3TTS` (CUDA graphs, ~220ms time-to-first-audio on an RTX 4060). Streamed as 24 kHz PCM over NDJSON through a stateful bandpass + metallic comb filter (`audio_fx.py`).
- **Screen:** Native 160x105 pixel canvas (`image-rendering: pixelated`) with Web Audio lip-sync, 12 expressions, keyword props (cowboy, detective, pancakes, spooky, etc.), and 5 idle screensavers (`fishing`, `clouds`, `bmo_dvd`, `arcade`, `stargazing`).
- **Public mode (`--public`):** Keeps local `memory/` untouched, isolates visitors by `X-BMO-Session`, hides checkpoint URIs from `/api/status`, and enforces per-IP rate limits (`CF-Connecting-IP`) and queue caps.

## Setup

### Training

```bash
cd training
uv sync
export TINKER_API_KEY="your-key"

uv run python src/bmo_training/generate_dataset.py --count 1200 --output data/bmo_conversations.jsonl
uv run python src/bmo_training/train_bmo.py --dataset data/bmo_conversations.jsonl --log-dir runs/bmo_sft
uv run python src/bmo_training/generate_dpo_data.py --sft-log-dir runs/bmo_sft --count 300 --output data/bmo_dpo_pairs.jsonl
uv run python src/bmo_training/train_dpo_bmo.py --sft-log-dir runs/bmo_sft --dataset data/bmo_dpo_pairs.jsonl --log-dir runs/bmo_dpo
```

### Live server

Put a clean 4-8s mono reference clip at `app/voices/bmo_combined_clean.wav` (or pass `--ref-audio` / `--ref-text`).

```bash
cd app
uv sync
export TINKER_API_KEY="your-key"
export BMO_CHECKPOINT="tinker://your-checkpoint/sampler_weights/final"

# Local personal mode
uv run python -m bmo_app.server

# Public mode (isolated visitor sessions + rate limits)
uv run python -m bmo_app.server --public

# Optional flags
uv run python -m bmo_app.server --tts-model 1.7B --voice-mode icl
```

Open `http://localhost:8000` (or `http://localhost:8000/?kiosk=1` for fullscreen screen-only mode). To expose it over HTTPS for mic access:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

Show transcripts, reference audio (`voices/`), local datasets (`data/`), checkpoints (`runs/`), and personal chat logs (`memory/`) are gitignored.
