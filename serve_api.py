from __future__ import annotations

import json
from typing import List, Optional

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from morph_utils import extract_content_words

PROMPT_CTX_NONE = "<NONE>"

app = FastAPI()


class Req(BaseModel):
    ctx: Optional[str] = None
    vowels: str
    k: int = 5
    num_cands: int = 32
    ctx_len: int = 4


class Resp(BaseModel):
    best: str
    candidates: List[str]


def normalize_ctx(ctx: Optional[str], ctx_len: int) -> str:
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
    lines.append("助詞・句読点・記号は出力しません。出力は候補番号のみ。")
    lines.append(f"CTX: {ctx_norm}")
    lines.append(f"VOWELS: {vowels}")
    lines.append("CANDIDATES:")
    for i, w in enumerate(cands, start=1):
        lines.append(f"{i}) {w}")
    lines.append("ANSWER:\n")
    return "\n".join(lines)


# --- globals (load once) ---
MODEL = None
TOK = None
V2 = None


def load_all(base_model: str, lora_dir: str, vowel2cands_path: str):
    global MODEL, TOK, V2
    with open(vowel2cands_path, "r", encoding="utf-8") as f:
        V2 = json.load(f)

    TOK = AutoTokenizer.from_pretrained(base_model)
    if TOK.pad_token is None:
        TOK.pad_token = TOK.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    MODEL = PeftModel.from_pretrained(base, lora_dir)
    MODEL.eval()


@torch.no_grad()
def topk_words(ctx_norm: str, vowels: str, k: int, num_cands: int) -> List[str]:
    if vowels not in V2:
        return []
    cands = V2[vowels][:num_cands]
    prompt = build_prompt(ctx_norm, vowels, cands)

    inp = TOK(prompt, return_tensors="pt").to(MODEL.device)
    out = MODEL(**inp)
    logits = out.logits[0, -1, :]

    scored = []
    for i in range(1, len(cands) + 1):
        ids = TOK(str(i), add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        scored.append((i, float(logits[ids[0]].item())))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = [cands[i - 1] for (i, _) in scored[:k]]
    return top


@app.on_event("startup")
def _startup():
    # 必要に応じて env にする
    load_all(
        base_model="Qwen/Qwen2.5-14B",
        lora_dir="lora_rerank_out_300k/checkpoint-2000",
        vowel2cands_path="vowel2cands.json",
    )


@app.post("/predict", response_model=Resp)
def predict(req: Req):
    ctx_norm = normalize_ctx(req.ctx, req.ctx_len)
    cands = topk_words(ctx_norm, req.vowels, req.k, req.num_cands)
    if not cands:
        return Resp(best="", candidates=[])
    return Resp(best=cands[0], candidates=cands)
