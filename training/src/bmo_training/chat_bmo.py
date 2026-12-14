from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import tinker
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.renderers.base import Message, get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer

from bmo_training.bmo_constitution import FACE_TAG_RE

BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = PROJECT_ROOT / "runs" / "bmo_sft"

BMO_ASCII_FACES: dict[str, str] = {
    "happy": "  o   o  \n  \\___/  ",
    "excited": "  *   *  \n  \\___/  ",
    "curious": "  o   O  \n   ---   ",
    "thinking": "  o   o  \n   ~~~   ",
    "detective": "  -   -  \n   ---   ",
    "proud": "  ^   ^  \n  \\___/  ",
    "worried": "  o   o  \n  /---\\  ",
    "sad": "  ;   ;  \n  /---\\  ",
    "mischievous": "  >   <  \n  \\___/  ",
    "sleepy": "  -   -  \n   --- z ",
    "surprised": "  O   O  \n    o    ",
    "love": "  ^   ^  \n  \\___/  ",
}


@dataclass(frozen=True)
class ChatArgs:
    log_dir: Path
    checkpoint: str | None
    base: bool
    temperature: float
    max_tokens: int


def render_bmo_screen(face: str | None, text: str) -> str:
    mood = face or "unknown"
    art = BMO_ASCII_FACES.get(mood, "  ?   ?  \n   ---   ")
    top_line, bot_line = art.splitlines()
    return (
        f"  +---------+  [{mood}]\n"
        + f"  |{top_line}|\n"
        + f"  |{bot_line}|  BMO: {text}\n"
        + "  +---------+"
    )


def resolve_model_target(args: ChatArgs) -> tuple[str | None, str | None, str]:
    if args.base:
        return BASE_MODEL, None, f"RAW BASE ({BASE_MODEL})"
    if args.checkpoint:
        return None, args.checkpoint, f"CHECKPOINT ({args.checkpoint})"

    record = cast(
        checkpoint_utils.CheckpointRecord | None,
        checkpoint_utils.get_last_checkpoint(
            str(args.log_dir), required_key="sampler_path"
        ),
    )
    if record is None or not record.sampler_path:
        raise SystemExit(
            f"No saved sampler checkpoint found in {args.log_dir}.\n"
            + "Run train_bmo.py first, pass --checkpoint tinker://..., or pass --base."
        )
    return None, record.sampler_path, f"BMO LoRA ({record.sampler_path})"


def parse_face_tag(reply: str) -> tuple[str | None, str]:
    match = FACE_TAG_RE.match(reply.strip())
    if not match:
        return None, reply.strip()
    return match.group(1), match.group(2).strip()


def parse_args() -> ChatArgs:
    parser = argparse.ArgumentParser(description="Chat with your fine-tuned BMO!")
    _ = parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Training run dir containing checkpoints.jsonl (default: {DEFAULT_LOG_DIR}).",
    )
    _ = parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit tinker:// sampler checkpoint path (overrides --log-dir).",
    )
    _ = parser.add_argument(
        "--base",
        action="store_true",
        help="Chat with the raw untrained Inkling-2-Mini-Base instead.",
    )
    _ = parser.add_argument(
        "--temperature",
        type=float,
        default=0.75,
        help="Sampling temperature (default: 0.75).",
    )
    _ = parser.add_argument(
        "--max-tokens",
        type=int,
        default=180,
        help="Max tokens per BMO reply (default: 180).",
    )
    ns = parser.parse_args()
    return ChatArgs(
        log_dir=cast(Path, ns.log_dir),
        checkpoint=cast(str | None, ns.checkpoint),
        base=cast(bool, ns.base),
        temperature=cast(float, ns.temperature),
        max_tokens=cast(int, ns.max_tokens),
    )


async def run_chat(args: ChatArgs) -> None:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "Missing TINKER_API_KEY. Run: export TINKER_API_KEY='your-key'"
        )

    base_model, model_path, label = resolve_model_target(args)

    # Match the renderer used during SFT (inkling2_role_colon).
    renderer_name = model_info.get_recommended_renderer_name(BASE_MODEL)
    tokenizer = get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    stop_sequences = renderer.get_stop_sequences()

    service_client = tinker.ServiceClient(display_name="BMO-Chat")
    history: list[Message] = []

    try:
        sampling_client = await service_client.create_sampling_client(
            base_model=base_model,
            model_path=model_path,
        )
        params = tinker.SamplingParams(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stop=stop_sequences,
        )

        print(f"Connected to: {label}")
        print(
            "Type a message to talk to BMO (/reset to clear history, /quit to exit).\n"
        )

        while True:
            try:
                user_text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye, friend!")
                break

            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                print("BMO waves goodbye!")
                break
            if user_text == "/reset":
                history.clear()
                print("[cleared conversation history]\n")
                continue

            history.append({"role": "user", "content": user_text})
            prompt_input = renderer.build_generation_prompt(history)
            response = await sampling_client.sample(
                prompt=prompt_input,
                num_samples=1,
                sampling_params=params,
            )
            seq = response.sequences[0]
            parsed_msg, _termination = renderer.parse_response(seq.tokens)
            raw_reply = get_text_content(parsed_msg).strip()

            history.append({"role": "assistant", "content": raw_reply})
            face, spoken = parse_face_tag(raw_reply)
            print()
            print(render_bmo_screen(face, spoken))
            print()
    finally:
        await service_client.close("success")


if __name__ == "__main__":
    asyncio.run(run_chat(parse_args()))
