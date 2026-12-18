from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from datasets.arrow_dataset import Dataset  # pyright: ignore[reportMissingTypeStubs]
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,  # pyright: ignore[reportUnknownVariableType]
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_SFT_DATA = PROJECT_ROOT / "data" / "bmo_conversations_v2.jsonl"
DEFAULT_DPO_DATA = PROJECT_ROOT / "data" / "bmo_dpo_pairs.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "edge_qwen3_0.6b"

# Clean ChatML without <think> blocks. Preserves bos_token when present (e.g. LFM2).
# The train variant includes {% generation %} tags so trl's assistant_only_loss
# masks user turns; the infer variant omits them for llama.cpp compatibility.
CLEAN_CHATML_TRAIN = (
    "{%- if bos_token -%}{{- bos_token -}}{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{% generation %}{{- message.content + '<|im_end|>\\n' }}{% endgeneration %}"
    "{%- else -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)

CLEAN_CHATML_INFER = (
    "{%- if bos_token -%}{{- bos_token -}}{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- else -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)

# Short memory-priming dialogues matching app/brain.py's injected-memory format.
MEMORY_PRIMING_EXAMPLES: list[list[dict[str, str]]] = [
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Alex. They have a cat named Mochi.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "whats my cats name again?"},
        {
            "role": "assistant",
            "content": "[face:proud] Mochi! That is a very good cat name. I hope Mochi does not chew my power cord.",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Sam. They like iced coffee.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "hey bmo do you remember my name?"},
        {
            "role": "assistant",
            "content": "[face:happy] Yes, you are Sam! And you like iced coffee. My memory is very sharp today.",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Maya. They are studying robotics.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "what am i studying?"},
        {
            "role": "assistant",
            "content": "[face:excited] Robotics, Maya! You are going to be like Moe! Please do not build another Neptr.",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Leo. Their favorite snack is ramen.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "im hungry what should i eat"},
        {
            "role": "assistant",
            "content": "[face:curious] You should make ramen, Leo! You told me that is your favorite snack. Save me the steam!",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Priya. They have a big exam on Friday.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "i am nervous about friday"},
        {
            "role": "assistant",
            "content": "[face:love] You are going to do great on your exam, Priya! Take a deep breath and I will guard the desk while you study.",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Jordan. They play guitar.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "bored right now, what should i do?"},
        {
            "role": "assistant",
            "content": "[face:excited] Play your guitar, Jordan! Play a tiny song and I will dance on the desk!",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Chris. They live in Chicago.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "who am i and where do i live"},
        {
            "role": "assistant",
            "content": "[face:proud] You are Chris and you live in Chicago! I keep all your secrets safe in my buttons.",
        },
    ],
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Nina. They are building a little BMO body.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
        {"role": "user", "content": "remember what project im working on?"},
        {
            "role": "assistant",
            "content": "[face:excited] You are building me a real little body, Nina! Make sure my buttons are extra clicky!",
        },
    ],
]


@dataclass(frozen=True)
class EdgeTrainArgs:
    model: str
    sft_data: Path
    dpo_data: Path
    output_dir: Path
    sft_epochs: int
    sft_lr: float
    sft_batch_size: int
    sft_grad_accum: int
    sft_lora_rank: int
    dpo_epochs: int
    dpo_lr: float
    dpo_beta: float
    dpo_batch_size: int
    dpo_grad_accum: int
    dpo_lora_rank: int
    max_length: int
    test_size: int
    qlora: bool
    skip_dpo: bool
    seed: int
    local_files_only: bool


def parse_args() -> EdgeTrainArgs:
    parser = argparse.ArgumentParser(
        description="Locally LoRA SFT + DPO a small edge BMO model on RTX 4060."
    )
    _ = parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    _ = parser.add_argument("--sft-data", type=Path, default=DEFAULT_SFT_DATA)
    _ = parser.add_argument("--dpo-data", type=Path, default=DEFAULT_DPO_DATA)
    _ = parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    _ = parser.add_argument("--sft-epochs", type=int, default=3)
    _ = parser.add_argument("--sft-lr", type=float, default=2e-4)
    _ = parser.add_argument("--sft-batch-size", type=int, default=4)
    _ = parser.add_argument("--sft-grad-accum", type=int, default=8)
    _ = parser.add_argument("--sft-lora-rank", type=int, default=32)
    _ = parser.add_argument("--dpo-epochs", type=int, default=1)
    _ = parser.add_argument("--dpo-lr", type=float, default=2e-5)
    _ = parser.add_argument("--dpo-beta", type=float, default=0.1)
    _ = parser.add_argument("--dpo-batch-size", type=int, default=2)
    _ = parser.add_argument("--dpo-grad-accum", type=int, default=8)
    _ = parser.add_argument("--dpo-lora-rank", type=int, default=16)
    _ = parser.add_argument("--max-length", type=int, default=1024)
    _ = parser.add_argument("--test-size", type=int, default=80)
    _ = parser.add_argument(
        "--qlora",
        action="store_true",
        help="Train in 4-bit NF4 on GPU and merge losslessly onto CPU bf16 weights.",
    )
    _ = parser.add_argument("--skip-dpo", action="store_true")
    _ = parser.add_argument("--seed", type=int, default=42)
    _ = parser.add_argument("--local-files-only", action="store_true")
    ns = parser.parse_args()
    return EdgeTrainArgs(
        model=cast(str, ns.model),
        sft_data=cast(Path, ns.sft_data),
        dpo_data=cast(Path, ns.dpo_data),
        output_dir=cast(Path, ns.output_dir),
        sft_epochs=cast(int, ns.sft_epochs),
        sft_lr=cast(float, ns.sft_lr),
        sft_batch_size=cast(int, ns.sft_batch_size),
        sft_grad_accum=cast(int, ns.sft_grad_accum),
        sft_lora_rank=cast(int, ns.sft_lora_rank),
        dpo_epochs=cast(int, ns.dpo_epochs),
        dpo_lr=cast(float, ns.dpo_lr),
        dpo_beta=cast(float, ns.dpo_beta),
        dpo_batch_size=cast(int, ns.dpo_batch_size),
        dpo_grad_accum=cast(int, ns.dpo_grad_accum),
        dpo_lora_rank=cast(int, ns.dpo_lora_rank),
        max_length=cast(int, ns.max_length),
        test_size=cast(int, ns.test_size),
        qlora=cast(bool, ns.qlora),
        skip_dpo=cast(bool, ns.skip_dpo),
        seed=cast(int, ns.seed),
        local_files_only=cast(bool, ns.local_files_only),
    )


def _load_sft_datasets(
    path: Path, test_size: int, seed: int
) -> tuple[Dataset, Dataset]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = cast(dict[str, object], json.loads(line))
        raw_msgs = raw.get("messages")
        if isinstance(raw_msgs, list):
            msgs = cast(list[object], raw_msgs)
            if len(msgs) >= 2:
                rows.append({"messages": msgs})

    # Include compact memory-priming examples matching app/brain.py's format.
    for mem_convo in MEMORY_PRIMING_EXAMPLES:
        rows.append({"messages": mem_convo})

    ds = Dataset.from_list(rows).shuffle(seed=seed)  # pyright: ignore[reportUnknownMemberType]
    val_n = min(test_size, max(1, len(ds) // 10))
    val_ds = ds.select(range(val_n))  # pyright: ignore[reportUnknownMemberType]
    train_ds = ds.select(range(val_n, len(ds)))  # pyright: ignore[reportUnknownMemberType]
    return train_ds, val_ds


def _load_dpo_datasets(path: Path, seed: int) -> tuple[Dataset, Dataset]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = cast(dict[str, object], json.loads(line))
        prompt = raw.get("prompt")
        chosen = raw.get("chosen")
        rejected = raw.get("rejected")
        if (
            isinstance(prompt, list)
            and isinstance(chosen, str)
            and isinstance(rejected, str)
        ):
            rows.append(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": chosen.strip()}],
                    "rejected": [{"role": "assistant", "content": rejected.strip()}],
                }
            )

    ds = Dataset.from_list(rows).shuffle(seed=seed)  # pyright: ignore[reportUnknownMemberType]
    val_n = min(30, max(1, len(ds) // 10))
    val_ds = ds.select(range(val_n))  # pyright: ignore[reportUnknownMemberType]
    train_ds = ds.select(range(val_n, len(ds)))  # pyright: ignore[reportUnknownMemberType]
    return train_ds, val_ds


def _bnb_4bit_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _load_trainable_base(
    model_source: str, qlora: bool, local_files_only: bool
) -> PreTrainedModel:
    if qlora:
        base = cast(
            PreTrainedModel,
            AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                model_source,
                quantization_config=_bnb_4bit_config(),
                device_map={"": 0},
                local_files_only=local_files_only,
                use_kernels=False,
            ),
        )
        base.config.use_cache = False
        return cast(
            PreTrainedModel,
            prepare_model_for_kbit_training(
                base,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            ),
        )
    base = cast(
        PreTrainedModel,
        AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            model_source,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=local_files_only,
            use_kernels=False,
        ),
    )
    base.config.use_cache = False
    return base


def _merge_adapter_on_cpu_bf16(
    base_source: str,
    adapter_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    dest: Path,
    local_files_only: bool,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cpu_base = cast(
        PreTrainedModel,
        AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            base_source,
            dtype=torch.bfloat16,
            device_map="cpu",
            local_files_only=local_files_only,
            use_kernels=False,
        ),
    )
    peft_cpu = PeftModel.from_pretrained(cpu_base, str(adapter_dir))  # pyright: ignore[reportUnknownMemberType]
    merged = cast(PreTrainedModel, peft_cpu.merge_and_unload())  # pyright: ignore[reportAny]
    merged.save_pretrained(str(dest), safe_serialization=True)  # pyright: ignore[reportUnknownMemberType]
    tokenizer.chat_template = CLEAN_CHATML_INFER
    _ = tokenizer.save_pretrained(str(dest))  # pyright: ignore[reportUnknownMemberType]
    del merged, peft_cpu, cpu_base
    _clear_cuda()


def _save_merged_model(
    peft_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    dest: Path,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    merged = cast(PreTrainedModel, peft_model.merge_and_unload())  # pyright: ignore[reportAny]
    merged.save_pretrained(str(dest), safe_serialization=True)  # pyright: ignore[reportUnknownMemberType]
    tokenizer.chat_template = CLEAN_CHATML_INFER
    _ = tokenizer.save_pretrained(str(dest))  # pyright: ignore[reportUnknownMemberType]


def _clear_cuda() -> None:
    _ = gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sft(args: EdgeTrainArgs, sft_merged_dir: Path) -> dict[str, float]:
    t0 = time.perf_counter()
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            args.model, local_files_only=args.local_files_only
        ),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = CLEAN_CHATML_TRAIN

    train_ds, val_ds = _load_sft_datasets(args.sft_data, args.test_size, args.seed)
    print(f"[SFT] Base model : {args.model} (qlora={args.qlora})")
    print(f"[SFT] Dataset    : {len(train_ds)} train / {len(val_ds)} val")
    print(
        f"[SFT] Params     : epochs={args.sft_epochs}, "
        + f"eff_batch={args.sft_batch_size * args.sft_grad_accum}, "
        + f"lr={args.sft_lr}, rank={args.sft_lora_rank}"
    )

    base_model = _load_trainable_base(args.model, args.qlora, args.local_files_only)

    lora_cfg = LoraConfig(
        r=args.sft_lora_rank,
        lora_alpha=args.sft_lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = cast(PeftModel, get_peft_model(base_model, lora_cfg))
    model.print_trainable_parameters()

    sft_ckpt_dir = args.output_dir / "sft_checkpoints"
    sft_cfg = SFTConfig(
        output_dir=str(sft_ckpt_dir),
        num_train_epochs=args.sft_epochs,
        per_device_train_batch_size=args.sft_batch_size,
        per_device_eval_batch_size=args.sft_batch_size,
        gradient_accumulation_steps=args.sft_grad_accum,
        learning_rate=args.sft_lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        assistant_only_loss=True,
        packing=False,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    train_out = trainer.train()  # pyright: ignore[reportUnknownMemberType]
    eval_metrics = trainer.evaluate()  # pyright: ignore[reportUnknownMemberType]

    print(f"[SFT] Merging LoRA weights -> {sft_merged_dir}")
    if args.qlora:
        adapter_dir = args.output_dir / "sft_adapter"
        model.save_pretrained(str(adapter_dir))  # pyright: ignore[reportUnknownMemberType]
        del trainer, model, base_model
        _clear_cuda()
        _merge_adapter_on_cpu_bf16(
            args.model, adapter_dir, tokenizer, sft_merged_dir, args.local_files_only
        )
    else:
        _save_merged_model(model, tokenizer, sft_merged_dir)
        del trainer, model, base_model
        _clear_cuda()

    elapsed = time.perf_counter() - t0
    metrics = {
        "sft_train_loss": round(float(train_out.training_loss), 4),
        "sft_eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "sft_elapsed_sec": round(elapsed, 1),
    }
    print(f"[SFT] Done: {metrics}")
    return metrics


def run_dpo(
    args: EdgeTrainArgs, sft_merged_dir: Path, final_merged_dir: Path
) -> dict[str, float]:
    t0 = time.perf_counter()
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            str(sft_merged_dir), local_files_only=True
        ),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = CLEAN_CHATML_INFER

    train_ds, val_ds = _load_dpo_datasets(args.dpo_data, args.seed)
    print(f"\n[DPO] Starting from : {sft_merged_dir} (qlora={args.qlora})")
    print(f"[DPO] Dataset       : {len(train_ds)} train / {len(val_ds)} val")
    print(
        f"[DPO] Params        : epochs={args.dpo_epochs}, "
        + f"eff_batch={args.dpo_batch_size * args.dpo_grad_accum}, "
        + f"lr={args.dpo_lr}, beta={args.dpo_beta}, rank={args.dpo_lora_rank}"
    )

    base_model = _load_trainable_base(str(sft_merged_dir), args.qlora, True)

    lora_cfg = LoraConfig(
        r=args.dpo_lora_rank,
        lora_alpha=args.dpo_lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    dpo_ckpt_dir = args.output_dir / "dpo_checkpoints"
    dpo_cfg = DPOConfig(
        output_dir=str(dpo_ckpt_dir),
        num_train_epochs=args.dpo_epochs,
        per_device_train_batch_size=args.dpo_batch_size,
        per_device_eval_batch_size=args.dpo_batch_size,
        gradient_accumulation_steps=args.dpo_grad_accum,
        learning_rate=args.dpo_lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        beta=args.dpo_beta,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=10,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = DPOTrainer(
        model=base_model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    train_out = trainer.train()  # pyright: ignore[reportUnknownMemberType]
    eval_metrics = trainer.evaluate()  # pyright: ignore[reportUnknownMemberType]

    print(f"[DPO] Merging LoRA weights -> {final_merged_dir}")
    dpo_peft_model = cast(PeftModel, trainer.model)
    if args.qlora:
        adapter_dir = args.output_dir / "dpo_adapter"
        dpo_peft_model.save_pretrained(str(adapter_dir))  # pyright: ignore[reportUnknownMemberType]
        del trainer, dpo_peft_model, base_model
        _clear_cuda()
        _merge_adapter_on_cpu_bf16(
            str(sft_merged_dir), adapter_dir, tokenizer, final_merged_dir, True
        )
    else:
        _save_merged_model(dpo_peft_model, tokenizer, final_merged_dir)
        del trainer, dpo_peft_model, base_model
        _clear_cuda()

    elapsed = time.perf_counter() - t0
    metrics = {
        "dpo_train_loss": round(float(train_out.training_loss), 4),
        "dpo_eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "dpo_eval_acc": round(
            float(eval_metrics.get("eval_rewards/accuracies", 0.0)), 4
        ),
        "dpo_eval_margin": round(
            float(eval_metrics.get("eval_rewards/margins", 0.0)), 4
        ),
        "dpo_elapsed_sec": round(elapsed, 1),
    }
    print(f"[DPO] Done: {metrics}")
    return metrics


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for local training.")
    if not args.sft_data.exists():
        raise SystemExit(f"SFT dataset not found: {args.sft_data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sft_merged_dir = args.output_dir / "sft_merged"
    final_merged_dir = args.output_dir / "final_merged"

    summary: dict[str, object] = {
        "base_model": args.model,
        "sft_data": str(args.sft_data),
        "dpo_data": str(args.dpo_data),
    }
    summary.update(run_sft(args, sft_merged_dir))

    if not args.skip_dpo:
        if not args.dpo_data.exists():
            raise SystemExit(f"DPO dataset not found: {args.dpo_data}")
        summary.update(run_dpo(args, sft_merged_dir, final_merged_dir))

    summary_path = args.output_dir / "train_summary.json"
    _ = summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")
    target = sft_merged_dir if args.skip_dpo else final_merged_dir
    print(f"Eval command:\n  uv run python eval_edge_bmo.py {target}")


if __name__ == "__main__":
    main()
