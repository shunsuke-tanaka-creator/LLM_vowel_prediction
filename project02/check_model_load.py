#!/usr/bin/env python3
# 事前学習済み MiniCPM4-0.5B の取得・ロード・疎通確認用スクリプト
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL = "openbmb/MiniCPM4-0.5B"
# コメントに追加: 最新リビジョン(5253c7f)は transformers の新API(CacheLayerMixin)に依存。
# 現環境(transformers 4.46.3)で動く 1 つ前の安定リビジョンに pin。
REVISION = "2aaa97c53d"

print("[1] tokenizer load:", MODEL, "rev:", REVISION)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, revision=REVISION)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print("    pad_token:", tok.pad_token, "eos_token:", tok.eos_token)

print("[2] model load (bf16, device_map=auto)")
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    revision=REVISION,
).eval()

p0 = next(model.parameters())
print("    params:", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M")
print("    dtype/device:", p0.dtype, p0.device)

print("[3] generate sanity check")
prompt = "CTX: 今日は冬だ。\nVOWELS: a u i\nANSWER:"
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=8, do_sample=False)
print("    [gen]", tok.decode(out[0], skip_special_tokens=True))

if torch.cuda.is_available():
    print("    vram MB:", round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1))

print("[OK] check_model_load done")
