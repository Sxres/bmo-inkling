from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "bmo_conversations.jsonl"
DEFAULT_LOG_DIR = PROJECT_ROOT / "runs" / "bmo_sft"


@dataclass(frozen=True)
class TrainArgs:
    dataset: Path
    log_dir: Path
    epochs: int
    batch_size: int
    learning_rate: float
    lora_rank: int
    test_size: int
    max_length: int
    eval_every: int
    save_every: int
    lr_schedule: Literal["linear", "cosine", "constant"]
    if_exists: Literal["delete", "resume", "ask", "raise"]


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        raise SystemExit(
            f"Dataset not found: {path}\n"
            + "Generate it first with generate_dataset.py!"
        )
    rows = sum(
        1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    if rows < 4:
        raise SystemExit(f"Dataset {path} only has {rows} rows (need at least 4).")
    return rows


def parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(
        description="Fine-tune Inkling-2-Mini-Base into BMO using tinker-cookbook."
    )
    _ = parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Training JSONL path (default: {DEFAULT_DATASET_PATH}).",
    )
    _ = parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Output run/checkpoint log dir (default: {DEFAULT_LOG_DIR}).",
    )
    _ = parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of SFT epochs (default: 2; 1-3 is the sweet spot for character LoRA).",
    )
    _ = parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Conversations per gradient step (default: 32).",
    )
    _ = parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Peak LoRA learning rate (default: 3e-4; calibrated base LR is ~4.7e-4).",
    )
    _ = parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank (default: 32).",
    )
    _ = parser.add_argument(
        "--test-size",
        type=int,
        default=100,
        help="Held-out validation conversations (auto-capped to 10%% on tiny datasets).",
    )
    _ = parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Max sequence length in tokens (default: 2048, stays on cheap 64K tier).",
    )
    _ = parser.add_argument(
        "--eval-every",
        type=int,
        default=10,
        help="Run validation NLL check every N steps (default: 10).",
    )
    _ = parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Save a Tinker checkpoint every N steps (default: 20).",
    )
    _ = parser.add_argument(
        "--lr-schedule",
        choices=("linear", "cosine", "constant"),
        default="cosine",
        help="Learning rate decay schedule (default: cosine).",
    )
    _ = parser.add_argument(
        "--if-exists",
        choices=("delete", "resume", "ask", "raise"),
        default="ask",
        help="Behavior if --log-dir already exists (default: ask).",
    )
    ns = parser.parse_args()
    return TrainArgs(
        dataset=cast(Path, ns.dataset),
        log_dir=cast(Path, ns.log_dir),
        epochs=cast(int, ns.epochs),
        batch_size=cast(int, ns.batch_size),
        learning_rate=cast(float, ns.learning_rate),
        lora_rank=cast(int, ns.lora_rank),
        test_size=cast(int, ns.test_size),
        max_length=cast(int, ns.max_length),
        eval_every=cast(int, ns.eval_every),
        save_every=cast(int, ns.save_every),
        lr_schedule=cast(Literal["linear", "cosine", "constant"], ns.lr_schedule),
        if_exists=cast(Literal["delete", "resume", "ask", "raise"], ns.if_exists),
    )


def main() -> None:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "Missing TINKER_API_KEY. Run: export TINKER_API_KEY='your-key'"
        )

    args = parse_args()
    total_rows = count_jsonl_rows(args.dataset)
    # Cap test_size on small smoke-test files.
    effective_test_size = min(args.test_size, max(1, total_rows // 10))
    train_rows = total_rows - effective_test_size
    effective_batch_size = min(args.batch_size, max(1, train_rows))

    renderer_name = model_info.get_recommended_renderer_name(BASE_MODEL)
    print(f"Base model  : {BASE_MODEL} (renderer={renderer_name})")
    print(
        f"Dataset     : {args.dataset} "
        + f"({train_rows} train / {effective_test_size} val)"
    )
    print(
        f"Hyperparams : epochs={args.epochs}, batch_size={effective_batch_size}, "
        + f"lr={args.learning_rate}, schedule={args.lr_schedule}, rank={args.lora_rank}"
    )
    print(f"Log dir     : {args.log_dir}")

    cli_utils.check_log_dir(str(args.log_dir), behavior_if_exists=args.if_exists)

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=BASE_MODEL,
        renderer_name=renderer_name,
        max_length=args.max_length,
        batch_size=effective_batch_size,
        # Train only on assistant turns (user turns get weight 0).
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset_builder = FromConversationFileBuilder(
        common_config=common_config,
        file_path=str(args.dataset),
        test_size=effective_test_size,
        shuffle_seed=42,
    )

    config = train.Config(
        log_path=str(args.log_dir),
        model_name=BASE_MODEL,
        recipe_name="bmo_sft",
        renderer_name=renderer_name,
        dataset_builder=dataset_builder,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        num_epochs=args.epochs,
        lora_rank=args.lora_rank,
        eval_every=args.eval_every,
        save_every=args.save_every,
        ttl_seconds=None,
        session_name="bmo-sft",
    )

    asyncio.run(cast(Coroutine[object, object, None], train.main(config)))
    print(
        "\nDone. Chat with the checkpoint:\n"
        + f"    uv run python src/bmo_training/chat_bmo.py --log-dir {args.log_dir}"
    )


if __name__ == "__main__":
    main()
