from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import tinker
from tinker_cookbook.renderers.base import get_text_content
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from bmo_training.bmo_constitution import (
    BMO_FACES,
    FACE_TAG_RE,
    build_generation_messages,
    load_style_anchors,
    parse_and_validate_conversation,
    pick_scenario,
)

DEFAULT_TEACHER_MODEL = "thinkingmachines/Inkling-2-Small"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANCHORS_PATH = PROJECT_ROOT / "data" / "bmo_show_lines.txt"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "bmo_preview.jsonl"


@dataclass(frozen=True)
class GenConfig:
    count: int
    output: Path
    anchors: Path
    teacher_model: str
    effort: float
    temperature: float
    concurrency: int
    seed: int
    overwrite: bool
    preview: bool
    preview_limit: int


@dataclass
class GenResult:
    scenario_name: str
    messages: list[dict[str, str]] | None
    rejection_reason: str | None


async def generate_one(
    sampling_client: tinker.SamplingClient,
    renderer: TmlV0Renderer,
    stop_sequences: list[int],
    anchors: list[str],
    effort: float,
    temperature: float,
    seed: int,
    semaphore: asyncio.Semaphore,
) -> GenResult:
    rng = random.Random(seed)
    scenario, subtopic, user_vibe, num_turns, target_face = pick_scenario(rng)
    chosen_anchors = rng.sample(anchors, k=min(5, len(anchors)))

    prompt_messages = build_generation_messages(
        scenario=scenario,
        subtopic=subtopic,
        user_vibe=user_vibe,
        num_turns=num_turns,
        style_anchors=chosen_anchors,
        target_face=target_face,
    )
    prompt_input = renderer.build_generation_prompt(prompt_messages, effort=effort)
    params = tinker.SamplingParams(
        max_tokens=950,
        temperature=temperature,
        stop=stop_sequences,
    )

    async with semaphore:
        response = await sampling_client.sample(
            prompt=prompt_input,
            num_samples=1,
            sampling_params=params,
        )

    seq = response.sequences[0]
    parsed_msg, _termination = renderer.parse_response(seq.tokens)
    raw_text = get_text_content(parsed_msg)
    messages, reason = parse_and_validate_conversation(raw_text)
    return GenResult(
        scenario_name=scenario.name,
        messages=messages,
        rejection_reason=reason,
    )


def print_conversation(
    index: int, scenario_name: str, messages: list[dict[str, str]]
) -> None:
    print(f"\n[example {index} | {scenario_name}]")
    for msg in messages:
        speaker = "User" if msg["role"] == "user" else "BMO"
        print(f"  {speaker}: {msg['content']}")


async def run_generation(cfg: GenConfig) -> None:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "Missing TINKER_API_KEY. Run: export TINKER_API_KEY='your-key'"
        )

    anchors = load_style_anchors(cfg.anchors)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)

    # Count existing lines if appending so we can resume smoothly.
    existing_count = 0
    if cfg.output.exists() and not cfg.overwrite:
        existing_count = sum(
            1
            for line in cfg.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    elif cfg.output.exists() and cfg.overwrite:
        cfg.output.unlink()

    print(f"Teacher model : {cfg.teacher_model} (effort={cfg.effort})")
    print(f"Style anchors : {len(anchors)} real BMO lines from {cfg.anchors}")
    print(
        f"Output JSONL  : {cfg.output} "
        + f"(existing={existing_count}, generating={cfg.count})"
    )

    tokenizer = get_tokenizer(cfg.teacher_model)
    renderer = TmlV0Renderer(tokenizer)
    raw_stops = renderer.get_stop_sequences()
    stop_sequences = [s for s in raw_stops if isinstance(s, int)]

    service_client = tinker.ServiceClient(display_name="BMO-Dataset-Gen")
    accepted = 0
    attempted = 0
    rejections: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    face_counts: Counter[str] = Counter()

    semaphore = asyncio.Semaphore(cfg.concurrency)

    try:
        sampling_client = await service_client.create_sampling_client(
            base_model=cfg.teacher_model
        )

        # Cap total attempts so bad prompts cannot loop forever.
        max_attempts = max(cfg.count * 3, cfg.count + 20)
        with cfg.output.open("a", encoding="utf-8") as out_file:
            while accepted < cfg.count and attempted < max_attempts:
                remaining = cfg.count - accepted
                wave_size = min(remaining + max(2, remaining // 5), cfg.concurrency * 2)
                wave_size = min(wave_size, max_attempts - attempted)

                tasks = [
                    asyncio.create_task(
                        generate_one(
                            sampling_client=sampling_client,
                            renderer=renderer,
                            stop_sequences=stop_sequences,
                            anchors=anchors,
                            effort=cfg.effort,
                            temperature=cfg.temperature,
                            seed=cfg.seed + attempted + offset,
                            semaphore=semaphore,
                        )
                    )
                    for offset in range(wave_size)
                ]
                attempted += wave_size

                for task in asyncio.as_completed(tasks):
                    result = await task
                    if result.messages is None:
                        rejections[result.rejection_reason or "unknown"] += 1
                        continue
                    if accepted >= cfg.count:
                        continue

                    record = {"messages": result.messages}
                    _ = out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_file.flush()

                    accepted += 1
                    scenario_counts[result.scenario_name] += 1
                    for msg in result.messages:
                        if msg["role"] == "assistant":
                            match = FACE_TAG_RE.match(msg["content"])
                            if match:
                                face_counts[match.group(1)] += 1

                    if cfg.preview and accepted <= cfg.preview_limit:
                        print_conversation(
                            accepted, result.scenario_name, result.messages
                        )
                    elif accepted % 25 == 0 or accepted == cfg.count:
                        print(
                            f"  progress: {accepted}/{cfg.count} accepted "
                            + f"({attempted} attempts, {sum(rejections.values())} rejected)"
                        )
    finally:
        await service_client.close("success")

    print("\n[dataset summary]")
    print(f"Accepted : {accepted}/{attempted} ({accepted / max(1, attempted):.0%})")
    print(f"Total in {cfg.output}: {existing_count + accepted} conversations")

    if rejections:
        print("\nTop rejection reasons:")
        for reason, count in rejections.most_common(5):
            print(f"  - {count:3d}x {reason}")

    print("\nScenario distribution:")
    for name, count in scenario_counts.most_common():
        print(f"  - {name:22s}: {count}")

    print("\nHardware [face:<mood>] distribution:")
    for face in BMO_FACES:
        count = face_counts.get(face, 0)
        bar = "#" * min(count, 40)
        print(f"  - {face:12s}: {count:4d} {bar}")


def parse_args() -> GenConfig:
    parser = argparse.ArgumentParser(
        description="Generate style-anchored BMO conversations via Tinker."
    )
    _ = parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of validated conversations to generate (default: 20).",
    )
    _ = parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSONL path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    _ = parser.add_argument(
        "--anchors",
        type=Path,
        default=DEFAULT_ANCHORS_PATH,
        help=f"Path to real BMO lines file (default: {DEFAULT_ANCHORS_PATH}).",
    )
    _ = parser.add_argument(
        "--teacher-model",
        type=str,
        default=DEFAULT_TEACHER_MODEL,
        help=f"Teacher model ID on Tinker (default: {DEFAULT_TEACHER_MODEL}).",
    )
    _ = parser.add_argument(
        "--effort",
        type=float,
        default=0.0,
        help="Inkling thinking effort in [0.0, 1.0) (default: 0.0 for fast, natural dialogue).",
    )
    _ = parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
        help="Sampling temperature for creative variety (default: 0.95).",
    )
    _ = parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent Tinker sampling requests (default: 8).",
    )
    _ = parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for scenario & anchor selection (default: 42).",
    )
    _ = parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file instead of appending.",
    )
    _ = parser.add_argument(
        "--preview",
        action="store_true",
        help="Print generated conversations to the terminal as they arrive.",
    )
    _ = parser.add_argument(
        "--preview-limit",
        type=int,
        default=10,
        help="Max conversations to print when --preview is set (default: 10).",
    )
    ns = parser.parse_args()
    return GenConfig(
        count=cast(int, ns.count),
        output=cast(Path, ns.output),
        anchors=cast(Path, ns.anchors),
        teacher_model=cast(str, ns.teacher_model),
        effort=cast(float, ns.effort),
        temperature=cast(float, ns.temperature),
        concurrency=cast(int, ns.concurrency),
        seed=cast(int, ns.seed),
        overwrite=cast(bool, ns.overwrite),
        preview=cast(bool, ns.preview),
        preview_limit=cast(int, ns.preview_limit),
    )


if __name__ == "__main__":
    asyncio.run(run_generation(parse_args()))
