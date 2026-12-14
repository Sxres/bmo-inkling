from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, override

import chz
import datasets  # pyright: ignore[reportMissingTypeStubs]
from tinker_cookbook import checkpoint_utils, cli_utils, model_info
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
from tinker_cookbook.preference.preference_datasets import ComparisonDatasetBuilder
from tinker_cookbook.preference.types import Comparison, LabeledComparison
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SFT_LOG_DIR = PROJECT_ROOT / "runs" / "bmo_sft_v2"
DEFAULT_DPO_DATA = PROJECT_ROOT / "data" / "bmo_dpo_pairs.jsonl"
DEFAULT_DPO_LOG_DIR = PROJECT_ROOT / "runs" / "bmo_dpo"


@chz.chz
class BmoJsonlComparisonBuilder(ComparisonDatasetBuilder):
    file_path: str
    test_size: int = 30
    shuffle_seed: int = 42

    @override
    def get_train_and_test_datasets(
        self,
    ) -> tuple[datasets.Dataset, datasets.Dataset | None]:
        rows: list[dict[str, str]] = []
        path = Path(self.file_path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = cast(dict[object, object], json.loads(line))
            rows.append(
                {
                    "prompt_json": json.dumps(raw["prompt"]),
                    "chosen": str(raw["chosen"]),
                    "rejected": str(raw["rejected"]),
                }
            )

        ds = datasets.Dataset.from_list(rows).shuffle(seed=self.shuffle_seed)  # pyright: ignore[reportUnknownMemberType]
        if self.test_size > 0 and len(ds) > self.test_size + 2:
            test_ds = ds.select(range(self.test_size))  # pyright: ignore[reportUnknownMemberType]
            train_ds = ds.select(range(self.test_size, len(ds)))  # pyright: ignore[reportUnknownMemberType]
            return train_ds, test_ds
        return ds, None

    @override
    def example_to_labeled_comparison(
        self, example: dict[str, str]
    ) -> LabeledComparison | None:
        raw_prompt = cast(list[dict[str, str]], json.loads(example["prompt_json"]))
        prompt_convo: list[Message] = [
            {"role": m["role"], "content": m["content"]} for m in raw_prompt
        ]
        chosen_msg: list[Message] = [
            {"role": "assistant", "content": example["chosen"]}
        ]
        rejected_msg: list[Message] = [
            {"role": "assistant", "content": example["rejected"]}
        ]
        return LabeledComparison(
            comparison=Comparison(
                prompt_conversation=prompt_convo,
                completion_A=chosen_msg,
                completion_B=rejected_msg,
            ),
            label="A",
        )


@dataclass(frozen=True)
class DpoTrainArgs:
    dpo_data: Path
    sft_log_dir: Path
    sft_state_path: str | None
    log_dir: Path
    epochs: int
    batch_size: int
    learning_rate: float
    dpo_beta: float
    lora_rank: int
    test_size: int
    eval_every: int
    save_every: int
    if_exists: Literal["delete", "resume", "ask", "raise"]


def resolve_sft_state_path(args: DpoTrainArgs) -> str:
    if args.sft_state_path:
        return args.sft_state_path
    record = cast(
        checkpoint_utils.CheckpointRecord | None,
        checkpoint_utils.get_last_checkpoint(
            str(args.sft_log_dir), required_key="state_path"
        ),
    )
    if record is None or not record.state_path:
        raise SystemExit(
            f"No trainable SFT state_path found in {args.sft_log_dir}.\n"
            + "Run train_bmo.py first, or pass --sft-state-path tinker://..."
        )
    return record.state_path


def parse_args() -> DpoTrainArgs:
    parser = argparse.ArgumentParser(
        description="Polish BMO with DPO on top of your SFT LoRA checkpoint."
    )
    _ = parser.add_argument("--dpo-data", type=Path, default=DEFAULT_DPO_DATA)
    _ = parser.add_argument("--sft-log-dir", type=Path, default=DEFAULT_SFT_LOG_DIR)
    _ = parser.add_argument(
        "--sft-state-path",
        type=str,
        default=None,
        help="Explicit tinker:// state_path to initialize DPO from.",
    )
    _ = parser.add_argument("--log-dir", type=Path, default=DEFAULT_DPO_LOG_DIR)
    _ = parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="DPO epochs (default: 1; DPO converges very quickly).",
    )
    _ = parser.add_argument("--batch-size", type=int, default=16)
    _ = parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Gentle DPO learning rate (default: 2e-5; ~15x smaller than SFT).",
    )
    _ = parser.add_argument(
        "--dpo-beta",
        type=float,
        default=0.1,
        help="KL regularization strength beta (default: 0.1).",
    )
    _ = parser.add_argument("--lora-rank", type=int, default=32)
    _ = parser.add_argument("--test-size", type=int, default=30)
    _ = parser.add_argument("--eval-every", type=int, default=5)
    _ = parser.add_argument("--save-every", type=int, default=10)
    _ = parser.add_argument(
        "--if-exists",
        choices=("delete", "resume", "ask", "raise"),
        default="ask",
    )
    ns = parser.parse_args()
    return DpoTrainArgs(
        dpo_data=cast(Path, ns.dpo_data),
        sft_log_dir=cast(Path, ns.sft_log_dir),
        sft_state_path=cast(str | None, ns.sft_state_path),
        log_dir=cast(Path, ns.log_dir),
        epochs=cast(int, ns.epochs),
        batch_size=cast(int, ns.batch_size),
        learning_rate=cast(float, ns.learning_rate),
        dpo_beta=cast(float, ns.dpo_beta),
        lora_rank=cast(int, ns.lora_rank),
        test_size=cast(int, ns.test_size),
        eval_every=cast(int, ns.eval_every),
        save_every=cast(int, ns.save_every),
        if_exists=cast(Literal["delete", "resume", "ask", "raise"], ns.if_exists),
    )


def main() -> None:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "Missing TINKER_API_KEY. Run: export TINKER_API_KEY='your-key'"
        )

    args = parse_args()
    if not args.dpo_data.exists():
        raise SystemExit(
            f"DPO dataset not found: {args.dpo_data}\n"
            + "Run generate_dpo_data.py first!"
        )

    rows = sum(
        1
        for line in args.dpo_data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    effective_test_size = min(args.test_size, max(1, rows // 10))
    effective_batch = min(args.batch_size, max(1, rows - effective_test_size))
    sft_state_path = resolve_sft_state_path(args)
    renderer_name = model_info.get_recommended_renderer_name(BASE_MODEL)

    print(f"Starting from  : {sft_state_path}")
    print(
        f"DPO dataset    : {args.dpo_data} ({rows - effective_test_size} train / {effective_test_size} val)"
    )
    print(
        f"Hyperparams    : epochs={args.epochs}, batch={effective_batch}, "
        + f"lr={args.learning_rate}, beta={args.dpo_beta}, rank={args.lora_rank}"
    )
    print(f"Output log dir : {args.log_dir}")

    cli_utils.check_log_dir(str(args.log_dir), behavior_if_exists=args.if_exists)

    comparison_builder = BmoJsonlComparisonBuilder(
        file_path=str(args.dpo_data),
        test_size=effective_test_size,
        shuffle_seed=42,
    )
    dataset_builder = DPODatasetBuilderFromComparisons(
        comparison_builder=comparison_builder,
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=BASE_MODEL,
            renderer_name=renderer_name,
            max_length=2048,
            batch_size=effective_batch,
        ),
    )

    config = train_dpo.Config(
        log_path=str(args.log_dir),
        model_name=BASE_MODEL,
        recipe_name="bmo_dpo",
        load_checkpoint_path=sft_state_path,
        renderer_name=renderer_name,
        dataset_builder=dataset_builder,
        learning_rate=args.learning_rate,
        lr_schedule="cosine",
        num_epochs=args.epochs,
        dpo_beta=args.dpo_beta,
        lora_rank=args.lora_rank,
        eval_every=args.eval_every,
        save_every=args.save_every,
        ttl_seconds=None,
        session_name="bmo-dpo",
    )

    train_dpo.main(config)
    print(
        "\nDone. Chat with the DPO checkpoint:\n"
        + f"    uv run python src/bmo_training/chat_bmo.py --log-dir {args.log_dir}"
    )


if __name__ == "__main__":
    main()
