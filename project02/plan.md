# project02 — Qwen2.5-14B から MiniCPM4 への差し替え手順（母音→単語予測 / IMEリランカ）

## 進捗

- [x] 事前学習済みモデル取得・ロード/疎通確認 (`openbmb/MiniCPM4-0.5B`, rev `2aaa97c53d`)
  - params 433.9M / bfloat16 / cuda:0 / VRAM 1233MB / generate 疎通OK
  - 確認スクリプト: [project02/check_model_load.py](check_model_load.py)
- [x] LoRA スモーク学習(5k件) — 約8秒で完走 / train_loss 1.79 → [project02/lora_out_minicpm4_smoke/](lora_out_minicpm4_smoke/)
- [x] LoRA 本学習(1M件 / 0.5 epoch / 15625 steps) — **約2h37m で完走**
  - 出力: [project02/lora_out_minicpm4/](lora_out_minicpm4/)
  - eval_loss 推移: 0.708 → 0.593 → 0.546 → 0.525 → 0.510 → 0.501 → 0.494 → 0.488 → ... → 0.465 → ... → **0.446** (step15500)
  - trainable params: 16.7M / 全体 450.6M (3.71%)
  - 最終 LR: 1.6e-7 (cosine 完了)
- [x] 推論動作確認 (`infer_ime.py` 差し替え + 1件実行)
  - スクリプト: [project02/infer_ime.py](infer_ime.py)
  - 入力: `--ctx "今日は冬だ。" --vowels "a u i"`
  - TOP1: 「暑い」(score 17.25) / TOP2-5: 「悪い」「祭り」「厚い」「麻酔」(同点 15.31)
  - 学習済み LoRA で候補番号ごとに有意な logits 差が出ることを確認(=動作OK)
- [x] 多桁候補対応のスコアリングに修正(`prompt + str(i)` の対数尤度合計) + 5パターン動作確認
  - 修正点: `score_candidate()` 関数を追加。各候補番号 i について `prompt + str(i)` を tokenize し、`str(i)` のトークン列の対数尤度を合算。1桁(1〜9)/2桁(10〜32) 両方で正しく差がつくようになった。
  - 5パターン結果:
    - `今日は冬だ。 / a a i` → TOP1 話 / 場合, 花火, 高い, 長い
    - `朝ご飯を食べた。 / a u i` → TOP1 暑い / 安い, 悪い, 寒い, 歌舞伎
    - `図書館で本を / o o u` → TOP1 思う / 多く, 残る, 届く, 所得
    - `駅まで歩いて / i a i` → TOP1 理解 / 実際, 時代, 以外, 南
    - `彼女は会社に / i a u` → TOP1 しまう / 違う, いたす, 磨く, 比較
  - 所見: スコアに有意差は出る(=推論パイプラインOK)が、文脈に強く依存した候補(「寒い」「読む」など)を選べる例は限定的。0.5B + 0.5 epoch ゆえの文脈反映の弱さと推測。
- [ ] eval セット全体での Top-1 / Top-5 正解率測定(任意)
- [ ] `serve_api.py` の差し替え(任意)

### 推論時にハマった点(メモ)

1. **`PYTHONPATH=.`** が必要。`project02/infer_ime.py` は親ディレクトリの `morph_utils.py` を import するため、リポジトリ root から `PYTHONPATH=. python project02/infer_ime.py` で実行する。
2. **`use_cache=False`** を `model(**inp, ...)` に明示。MiniCPM4 のリモートコードは新 `Cache` クラス専用で、現環境(transformers 4.46.3)が暗黙に渡す古いタプル形式の `past_key_values` で `ValueError` になる。1発 forward なので `use_cache=False` で回避。
3. **数字トークンの参照位置**。MiniCPM4 のトークナイザは `tok("1", add_special_tokens=False)` で `[▁(59320), '1'(59345)]` のように先頭に空白プレフィックストークンを付ける。学習時のプロンプトは `"...ANSWER:\n<digit>"` で `▁` は付かないので、`ids[0]`(=▁) ではなく **`ids[1]`** を logits 参照位置として使う。`ids[0]` を使うと全候補が同一スコア(=空白トークンの logit)になる罠。

> **重要**: 最新リビジョン (`5253c7f`, 2025-10-20) の `modeling_minicpm.py` は `transformers.cache_utils.CacheLayerMixin` に依存し、現環境 `transformers 4.46.3` ではロード不可。  
> 当面 `revision="2aaa97c53d"` (2025-06-10) で **pin** する。`transformers>=4.50` にアップグレードすれば最新版を使える。

## 目的

既存の「文脈（直前の内容語）+ 母音列 → 候補語の番号」を当てる **テキスト専用 LoRA リランカ** のベースモデルを、`Qwen/Qwen2.5-14B` から **MiniCPM4 系（テキスト専用・軽量最速）** に差し替える。  
学習データ（`train.jsonl.gz` / `eval.jsonl.gz`）と既存の `train_rerank_lora.py` は **そのまま流用** する方針。

> 補足: `plan.md` 旧版に書かれていた `MiniCPM-V 4.6` の `finetune_lora.sh` は **マルチモーダル（画像+テキスト）専用** で、本タスク（テキストのみ）には不要。HuggingFace `transformers` + `peft` で素直に LoRA する方針に統一する。

---

## 採用モデル

- **`openbmb/MiniCPM4-0.5B`**（既定 / 軽量最速）
  - テキスト専用、`AutoModelForCausalLM` + `trust_remote_code=True` で読める
  - `chat_template` は ChatML 互換（`<|im_start|>...<|im_end|>`）、`eos_token=<|im_end|>`、`pad_token=null`
  - RTX 5090（VRAM 32GB）なら **bf16 フル精度のまま** LoRA 可（QLoRA 不要）
- 必要に応じて差し替え可能（`--model_name` 引数のみ変更）
  - `openbmb/MiniCPM4-8B`（精度重視）
  - `openbmb/MiniCPM4.1-8B`（最新、推論モード切替あり / `transformers>=4.56` 必須）

---

## 環境（venv）

```bash
source ~/Desktop/venv/modelA_v1.0/bin/activate
```

> ユーザールールに従い **必ず venv 内で実行**。グローバルに pip しない。

依存の追加が必要な場合のみ（既に入っているはずだが念のため）:

```bash
pip install -U "transformers>=4.44" peft accelerate bitsandbytes datasets sentencepiece
```

`MiniCPM4.1-8B` を使う場合のみ `transformers>=4.56` が必要。

---

## データ（既存をそのまま利用）

- `train.jsonl.gz` / `eval.jsonl.gz`（`{ctx, vowels, cands, answer}` 形式）はそのまま使える。
- `train_rerank_lora.py` の `format_example()` がテキストプロンプトに整形しているので、モデル側のチャットテンプレートは **使わずプレーンテキストで CausalLM 学習**する（Qwen 学習時と同じ挙動を維持）。

---

## 変更点（最小差分）

### 1. `train_rerank_lora.py` のデフォルトモデル名のみ変更

旧:

```python
ap.add_argument("--model_name", default="Qwen/Qwen2.5-14B")
```

新:

```python
ap.add_argument("--model_name", default="openbmb/MiniCPM4-0.5B")
```

その他の **LoRA target_modules（q/k/v/o_proj, gate/up/down_proj）はそのまま**（MiniCPM4 も Llama 系構造）。  
**`AutoTokenizer` / `AutoModelForCausalLM` の引数に `trust_remote_code=True` を必ず付ける** こと。

```python
tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, trust_remote_code=True)
...
model = AutoModelForCausalLM.from_pretrained(
    args.model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,   # ← 追加
    # 0.5B は QLoRA 不要なので quantization_config はコメントアウト or 削除
)
```

`pad_token` の処理は既存のまま（`tok.pad_token = tok.eos_token`）。

### 2. （0.5B の場合）QLoRA を切る

5090 + 0.5B は bf16 フル精度で十分載るので、QLoRA（4bit `BitsAndBytesConfig`）は **外してよい**。  
8B 系を使う場合は既存の 4bit QLoRA 設定をそのまま使う。

### 3. ハイパラの目安（RTX 5090, MiniCPM4-0.5B）

| 項目 | 値 |
|---|---|
| `--batch` | 8〜16 |
| `--grad_accum` | 2〜4 |
| `--max_seq_len` | 384（既存と同じ） |
| `--lr` | 1e-4（既存と同じ） |
| `--epochs` | 0.5〜1.0 |
| `--lora_r` / `--lora_alpha` | 32 / 64（既存と同じ） |
| `--max_train_records` | 動作確認時 5_000、フル学習 1_000_000 |

---

## 実行手順

1. **venv 有効化**

   ```bash
   source ~/Desktop/venv/modelA_v1.0/bin/activate
   ```

2. **動作確認（小規模）**

   ```bash
   python train_rerank_lora.py \
     --model_name openbmb/MiniCPM4-0.5B \
     --train_path train.jsonl.gz \
     --eval_path  eval.jsonl.gz \
     --out_dir    project02/lora_out_minicpm4_smoke \
     --max_train_records 5000 \
     --max_eval_records  500 \
     --batch 8 --grad_accum 2 \
     --epochs 0.1
   ```

   ログに `trainable params:` が表示され、loss が下がり始めれば OK。

3. **本学習**

   ```bash
   python train_rerank_lora.py \
     --model_name openbmb/MiniCPM4-0.5B \
     --train_path train.jsonl.gz \
     --eval_path  eval.jsonl.gz \
     --out_dir    project02/lora_out_minicpm4 \
     --max_train_records 1000000 \
     --max_eval_records  20000 \
     --batch 8 --grad_accum 4 \
     --epochs 0.5
   ```

4. **チェックポイント**: `project02/lora_out_minicpm4/checkpoint-XXXX` に LoRA アダプタが出力される。

---

## 推論側（後で差し替え）

今回は **学習までを範囲** とする。学習後に `infer_ime.py` / `serve_api.py` を切り替える際は次の差分のみ：

```python
# infer_ime.py / serve_api.py
base = AutoModelForCausalLM.from_pretrained(
    "openbmb/MiniCPM4-0.5B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,   # ← 追加
)
tok = AutoTokenizer.from_pretrained(
    "openbmb/MiniCPM4-0.5B", trust_remote_code=True,  # ← 追加
)
model = PeftModel.from_pretrained(base, "project02/lora_out_minicpm4/checkpoint-XXXX")
```

候補番号トークンのロジット参照（`tok(str(i), add_special_tokens=False)`）は **そのままで動く**（数字は単一トークン化されることが多い）。  
ただし、念のため学習後に `tok("1")["input_ids"]` 等を確認し、複数トークンに分かれる場合は `ids[-1]` の参照に変える。

---

## チェックリスト

- [ ] venv 有効化済み
- [ ] `transformers / peft / accelerate` バージョン確認
- [ ] `train_rerank_lora.py` の `--model_name` デフォルト変更（または CLI で指定）
- [ ] `from_pretrained` に `trust_remote_code=True` を追加
- [ ] 0.5B なら QLoRA 設定を外す
- [ ] 小規模スモーク → フル学習
- [ ] チェックポイント保存先を `project02/lora_out_minicpm4/`

---

## 補足

- `train_rerank_lora.py` の `format_example()` は **チャット形式に変えない**。理由: 既存学習済みアダプタとの比較・推論コード互換性を保つため、Qwen 学習時と同じプレーンテキストプロンプトのまま LoRA する。
- どうしても精度が出ない場合の次の一手:
  1. `--model_name openbmb/MiniCPM4-8B` にスケールアップ（QLoRA 4bit を有効化）
  2. プロンプトを ChatML（`<|im_start|>system ... <|im_end|>`）に揃えて再学習
  3. `lora_r=64, lora_alpha=128` に増やす
