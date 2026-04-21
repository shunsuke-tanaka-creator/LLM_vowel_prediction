#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from typing import List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from morph_utils import extract_content_words

PROMPT_CTX_NONE = "<NONE>"
VALID_KEYS = {"a", "i", "u", "e", "o", "n"}


def validate_vowels(v: str) -> bool:
    toks = v.strip().split()
    return all(t in VALID_KEYS for t in toks)


def normalize_ctx(ctx: str, ctx_len: int = 4) -> str:
    if not ctx:
        return PROMPT_CTX_NONE
    items = extract_content_words(ctx)
    words = [w for (w, _, _) in items]
    if not words:
        return PROMPT_CTX_NONE
    return " ".join(words[-ctx_len:])


def build_prompt(ctx_norm: str, vowels: str, cands: List[str]) -> str:
    lines = []
    lines.append("あなたは日本語IMEの予測器です。")
    lines.append("出力は候補番号のみ。")
    lines.append(f"CTX: {ctx_norm}")
    lines.append(f"VOWELS: {vowels}")
    lines.append("CANDIDATES:")
    for i, w in enumerate(cands, start=1):
        lines.append(f"{i}) {w}")
    lines.append("ANSWER:\n")
    prompt = "\n".join(lines)
    # 追加: プロンプト可視化用のデバッグ出力
    print("===== BUILT PROMPT =====")
    print(prompt)
    print("===== END PROMPT =====")
    return prompt


@torch.no_grad()
def score(model, tok, prompt: str):
    inp = tok(prompt, return_tensors="pt").to(model.device)
    out = model(**inp)
    return out.logits[0, -1, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-14B")
    ap.add_argument("--lora_dir", default="lora_rerank_out")
    ap.add_argument("--vowel2cands", default="vowel2cands.json")
    ap.add_argument("--ctx", default="今日は冬だ。")
    ap.add_argument("--vowels", default="a u i")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--num_cands", type=int, default=32)
    args = ap.parse_args()

    if not validate_vowels(args.vowels):
        print("Invalid vowel sequence.")
        return

    with open(args.vowel2cands, "r", encoding="utf-8") as f:
        v2 = json.load(f)

    if args.vowels not in v2:
        print("No candidates.")
        return

    cands = v2[args.vowels][: args.num_cands]

    tok = AutoTokenizer.from_pretrained(args.base_model)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, args.lora_dir)
    model.eval()

    ctx_norm = normalize_ctx(args.ctx)
    prompt = build_prompt(ctx_norm, args.vowels, cands)

    logits = score(model, tok, prompt)
    print("logits", logits)
    print("logits.shape", logits.shape)

    scored = []
    for i in range(1, len(cands) + 1):
        ids = tok(str(i), add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        scored.append((i, float(logits[ids[0]].item())))

    scored.sort(key=lambda x: x[1], reverse=True)

    print("TOP:")
    for rank, (idx, sc) in enumerate(scored[: args.k], start=1):
        print(f"{rank}. {cands[idx-1]}  score={sc:.3f}")


if __name__ == "__main__":
    main()
