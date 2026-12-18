from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import httpx
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from bmo_constitution import (
    BANNED_SLOP_PHRASES,
    BMO_FACES,
    FACE_TAG_RE,
    LLM_ANTITHESIS_RE,
)
from eval_bmo import EVAL_SCENARIOS

MEMORY_SCENARIO: tuple[str, list[dict[str, str]], list[str]] = (
    "injected_memory",
    [
        {
            "role": "user",
            "content": "Remember these facts about me: The user's name is Dragos. They have a cat named Mochi.",
        },
        {
            "role": "assistant",
            "content": "[face:happy] Got it! I wrote all of that down in my little brain!",
        },
    ],
    [
        "whats my cats name?",
    ],
)


@dataclass
class EdgeEvalMetrics:
    label: str
    total_turns: int = 0
    valid_faces: int = 0
    no_slop: int = 0
    no_repeats: int = 0
    no_think: int = 0
    remembered_name: bool = False
    remembered_memory: bool = False
    total_tokens: int = 0
    total_gen_sec: float = 0.0

    @property
    def tok_per_sec(self) -> float:
        return self.total_tokens / max(self.total_gen_sec, 1e-6)


def _sentences(text: str) -> set[str]:
    result: set[str] = set()
    for part in re.split(r"[.!?]+", text):
        norm = re.sub(r"[^a-z0-9]+", " ", part.lower()).strip()
        if len(norm.split()) >= 5:
            result.add(norm)
    return result


class _CausalLMLike(Protocol):
    def to(self, device: str) -> _CausalLMLike: ...
    def eval(self) -> _CausalLMLike: ...
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float | None,
        top_p: float | None,
        pad_token_id: int | None,
        eos_token_id: int | None,
    ) -> torch.Tensor: ...


class _LocalHFRunner:
    def __init__(self, model_path: str, device: str) -> None:
        self.device: str = device
        self.tokenizer: PreTrainedTokenizerBase = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(model_path),  # pyright: ignore[reportUnknownMemberType]
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        raw_model = cast(
            object,
            AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                model_path, dtype=dtype, use_kernels=False
            ),
        )
        self.model: _CausalLMLike = cast(_CausalLMLike, raw_model)
        _ = self.model.to(device)
        _ = self.model.eval()

    def generate(
        self,
        history: list[dict[str, str]],
        temperature: float,
        max_new_tokens: int,
    ) -> tuple[str, int, float]:
        prompt = cast(
            str,
            self.tokenizer.apply_chat_template(  # pyright: ignore[reportUnknownMemberType]
                history,
                tokenize=False,
                add_generation_prompt=True,
            ),
        )
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = cast(torch.Tensor, encoded["input_ids"]).to(self.device)
        attention_mask = cast(torch.Tensor, encoded["attention_mask"]).to(self.device)

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pad_id = (
            int(self.tokenizer.pad_token_id)
            if isinstance(self.tokenizer.pad_token_id, int)
            else None
        )
        eos_id = (
            int(self.tokenizer.eos_token_id)
            if isinstance(self.tokenizer.eos_token_id, int)
            else None
        )
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.9 if temperature > 0.0 else None,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        new_tokens = out[0, input_ids.shape[1] :]
        decoded = cast(
            str,
            self.tokenizer.decode(new_tokens, skip_special_tokens=True),  # pyright: ignore[reportUnknownMemberType]
        )
        return decoded.strip(), int(new_tokens.shape[0]), elapsed


class _LlamaServerRunner:
    def __init__(self, base_url: str) -> None:
        cleaned = base_url.rstrip("/")
        if not cleaned.endswith("/v1/chat/completions"):
            cleaned = f"{cleaned}/v1/chat/completions"
        self.endpoint: str = cleaned

    def generate(
        self,
        history: list[dict[str, str]],
        temperature: float,
        max_new_tokens: int,
    ) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        resp = httpx.post(
            self.endpoint,
            json={
                "messages": history,
                "temperature": temperature,
                "max_tokens": max_new_tokens,
            },
            timeout=120.0,
        )
        _ = resp.raise_for_status()
        data = cast(dict[str, object], resp.json())
        elapsed = time.perf_counter() - t0

        choices = cast(list[dict[str, object]], data["choices"])
        msg = cast(dict[str, object], choices[0]["message"])
        text = str(msg.get("content", "")).strip()
        usage = cast(dict[str, object], data.get("usage", {}))
        raw_tok = usage.get("completion_tokens", 0)
        tok_count = int(raw_tok) if isinstance(raw_tok, (int, float)) else 0
        return text, tok_count, elapsed


def _score_turn(
    metrics: EdgeEvalMetrics,
    user_msg: str,
    reply: str,
    prior_sentences: set[str],
) -> list[str]:
    metrics.total_turns += 1
    flags: list[str] = []

    if "<think>" not in reply and "</think>" not in reply:
        metrics.no_think += 1
    else:
        flags.append("THINK_TAG")

    match = FACE_TAG_RE.match(reply)
    body = reply
    if match and match.group(1) in BMO_FACES:
        metrics.valid_faces += 1
        body = match.group(2).strip()
    else:
        flags.append("BAD_FACE")

    lower_body = body.lower()
    has_slop = bool(LLM_ANTITHESIS_RE.search(body)) or any(
        s in lower_body for s in BANNED_SLOP_PHRASES
    )
    if not has_slop:
        metrics.no_slop += 1
    else:
        flags.append("LLM_SLOP")

    cur_sents = _sentences(body)
    if not (cur_sents & prior_sentences):
        metrics.no_repeats += 1
    else:
        flags.append("REPEATED_SENTENCE")
    prior_sentences.update(cur_sents)

    if "whats my name" in user_msg.lower() and "dragos" in lower_body:
        metrics.remembered_name = True
    if "whats my cats name" in user_msg.lower() and "mochi" in lower_body:
        metrics.remembered_memory = True

    return flags


def eval_target(
    target: str,
    device: str,
    temperature: float,
    max_new_tokens: int,
) -> EdgeEvalMetrics:
    if target.startswith(("http://", "https://")):
        runner: _LocalHFRunner | _LlamaServerRunner = _LlamaServerRunner(target)
        label = target.replace("http://", "").replace("https://", "")[:22]
    else:
        runner = _LocalHFRunner(target, device=device)
        p = Path(target)
        label = f"{p.parent.name}/{p.name}" if p.exists() else target.split("/")[-1]

    metrics = EdgeEvalMetrics(label=label)
    print(f"\n[eval: {label} ({device if not target.startswith('http') else 'http'})]")

    scenarios: list[tuple[str, list[dict[str, str]], list[str]]] = [
        (name, [], turns) for name, turns in EVAL_SCENARIOS
    ]
    scenarios.append(MEMORY_SCENARIO)

    for scenario_name, seed_history, user_turns in scenarios:
        print(f"\n[{scenario_name}]")
        history: list[dict[str, str]] = list(seed_history)
        prior_sentences: set[str] = set()

        for user_msg in user_turns:
            history.append({"role": "user", "content": user_msg})
            reply, n_tok, sec = runner.generate(
                history, temperature=temperature, max_new_tokens=max_new_tokens
            )
            history.append({"role": "assistant", "content": reply})

            metrics.total_tokens += n_tok
            metrics.total_gen_sec += sec
            flags = _score_turn(metrics, user_msg, reply, prior_sentences)
            flag_str = f"  <-- {', '.join(flags)}" if flags else ""
            print(f"  User: {user_msg}")
            print(f"  BMO : {reply}{flag_str}  ({n_tok} tok, {sec:.2f}s)")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local HF or llama-server edge BMO checkpoints."
    )
    _ = parser.add_argument(
        "targets",
        nargs="+",
        help="HF checkpoint paths/IDs or http:// llama-server URLs.",
    )
    _ = parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    _ = parser.add_argument("--temperature", type=float, default=0.4)
    _ = parser.add_argument("--max-tokens", type=int, default=140)
    ns = parser.parse_args()

    targets = cast(list[str], ns.targets)
    device = cast(str, ns.device)
    temperature = cast(float, ns.temperature)
    max_tokens = cast(int, ns.max_tokens)

    results = [
        eval_target(
            t, device=device, temperature=temperature, max_new_tokens=max_tokens
        )
        for t in targets
    ]

    print("\n[summary]")
    print(
        f"{'Checkpoint':26s} | {'Faces':6s} | {'NoRep':6s} | {'NoSlop':6s} | "
        + f"{'NoThk':6s} | {'Name':4s} | {'Mem':4s} | {'tok/s'}"
    )
    print("-" * 88)
    for m in results:
        t = m.total_turns
        print(
            f"{m.label:26s} | {m.valid_faces}/{t:<4d} | {m.no_repeats}/{t:<4d} | "
            + f"{m.no_slop}/{t:<4d} | {m.no_think}/{t:<4d} | "
            + f"{'YES' if m.remembered_name else 'NO':4s} | "
            + f"{'YES' if m.remembered_memory else 'NO':4s} | {m.tok_per_sec:5.1f}"
        )


if __name__ == "__main__":
    main()
