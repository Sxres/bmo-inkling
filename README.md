# bmo-inkling

Post-training `thinkingmachines/Inkling-2-Mini-Base` into BMO from Adventure Time (LoRA SFT + on-policy DPO on Tinker), paired with a local streaming Qwen3-TTS voice clone, robot speaker DSP, faster-whisper push-to-talk, and a 160x105 pixel CRT web UI.

Built by [Dragos Sorescu](https://sxres.dev).

<p align="center">
  <img src="assets/demo.gif" alt="BMO live CRT web UI demo" width="720" />
</p>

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

Base model: `thinkingmachines/Inkling-2-Mini-Base` (26B looped MoE, 3.4B active, raw pretrained weights).

1. **Dataset (`generate_dataset.py`):** 1,200 multi-turn conversations anchored with show dialogue lines, `[face:<mood>]` tags across 12 expressions, unified canon (Tree Fort past home, user's desk current home), and anti-repetition / anti-slop filters.
2. **SFT (`train_bmo.py`):** LoRA rank 32, 2 epochs, `inkling2_role_colon` renderer. `train_mean_nll` dropped from `2.55` to `1.13`.
3. **On-policy DPO (`generate_dpo_data.py` + `train_dpo_bmo.py`):** Sampled 3 rollouts per prompt from the SFT checkpoint, judged 300 chosen/rejected pairs, and ran 1 epoch of DPO (`beta=0.1`, `lr=2e-5`). `dpo_loss` dropped from `0.693` to `0.649` (75% accuracy, `+0.102` margin).

## Live app

- **Voice:** Zero-shot cloned with `FasterQwen3TTS` (CUDA graphs, ~220ms time-to-first-audio on an RTX 4060). Streamed as 24 kHz PCM over NDJSON through a stateful bandpass + metallic comb filter (`audio_fx.py`).
- **Screen:** Native 160x105 pixel canvas (`image-rendering: pixelated`) wrapped in a BMO console shell with Web Audio lip-sync, 12 expressions, keyword props (cowboy, detective, pancakes, spooky, etc.), 5 idle screensavers (`fishing`, `clouds`, `bmo_dvd`, `arcade`, `stargazing`), and an instanced WebGL2 geometric backdrop.
- **Public mode (`--public`):** Keeps local `memory/` untouched, isolates visitors by `X-BMO-Session`, hides checkpoint URIs from `/api/status`, and enforces per-IP rate limits (`CF-Connecting-IP`) and queue caps.

## Layout

```text
bmo-inkling/
  assets/demo.gif                # README preview clip
  training/                      # SFT + DPO pipeline on Tinker (transformers 5.x)
    bmo_constitution.py          # canon, 12-face enum, scenario specs, validator
    extract_bmo_lines.py         # extracts dialogue anchors from show transcripts
    generate_dataset.py          # synthetic multi-turn dataset generator
    train_bmo.py                 # LoRA SFT (rank 32, cosine LR, val NLL)
    generate_dpo_data.py         # on-policy 3x rollouts + judge pair mining
    train_dpo_bmo.py             # DPO training on top of the SFT checkpoint
    eval_bmo.py                  # side-by-side checkpoint eval
    chat_bmo.py                  # terminal chat client
  app/                           # Live companion server (transformers 4.57)
    brain.py                     # Tinker sampling client, face parser, prop rules
    voice_engine.py              # CUDA-graphed streaming FasterQwen3TTS (0.6B/1.7B)
    audio_fx.py                  # stateful console-speaker + metallic comb DSP
    ears.py                      # local faster-whisper STT (auto CPU fallback)
    memory.py                    # local history.jsonl + bmo_memories.json
    public_guard.py              # isolated visitor sessions and per-IP rate limits
    server.py                    # FastAPI NDJSON audio streamer
    static/index.html            # 160x105 pixel CRT screen, idle scenes, ASCII UI
```

`training/` and `app/` keep separate `uv` environments because `tinker-cookbook` requires `transformers 5.x` and `qwen-tts` requires `transformers 4.57.x`.
