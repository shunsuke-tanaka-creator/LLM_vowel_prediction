# 日本語 IME リランク（Qwen2.5-14B + LoRA）

文脈（直前の内容語）と母音列から、候補語を並べ替える実験用コードです。ベースモデルは **Qwen/Qwen2.5-14B**、学習は **LoRA**、推論では候補番号トークンのロジットでスコアします。

## 必要環境

- Python 3.10+ 想定（未固定）
- CUDA がある GPU を推奨（14B + 学習・推論）
- 形態素解析: `fugashi` + `unidic`（`requirements.txt` 参照）

依存のインストール:

```bash
pip install -r requirements.txt
```

（プロジェクト方針に合わせ、グローバルではなく **venv 内**で実行してください。）

## リポジトリ構成

| ファイル | 説明 |
|----------|------|
| `build_vocab_from_cc100.py` | Hugging Face `range3/cc100-ja` から `vocab_freq.jsonl` と `vowel2cands.json` を生成 |
| `make_rerank_dataset_cc100.py` | 学習用 `train.jsonl.gz` / `eval.jsonl.gz` を生成 |
| `train_rerank_lora.py` | LoRA 学習（入力は jsonl.gz） |
| `infer_ime.py` | CLI で 1 件推論 |
| `serve_api.py` | FastAPI + `POST /predict` |
| `morph_utils.py` | 内容語抽出など |
| `vowel_utils.py` | 読み→母音列など |
| `vocab_freq.jsonl` | 語彙（語・母音・読み等） |
| `vowel2cands.json` | 母音列 → 候補語リスト（IME 用） |
| `lora_rerank_out_300k/checkpoint-*` | 学習済み LoRA アダプタ |

## データ作成 → 学習

1. **語彙・候補表**（初回や語彙を変えたいとき）

   ```bash
   python build_vocab_from_cc100.py
   ```

   負荷を下げるなら `--max_rows` を小さくする。

2. **学習データ**

   ```bash
   python make_rerank_dataset_cc100.py
   ```

3. **学習**

   ```bash
   python train_rerank_lora.py --train_path train.jsonl.gz --eval_path eval.jsonl.gz --out_dir lora_rerank_out
   ```

   メモリに応じて `--max_train_records`, `--batch`, `--grad_accum` などを調整。

## 推論（CLI）

```bash
python infer_ime.py \
  --base_model Qwen/Qwen2.5-14B \
  --lora_dir lora_rerank_out_300k/checkpoint-5000 \
  --vowel2cands vowel2cands.json \
  --ctx "今日は冬だ。" \
  --vowels "a u i"
```

`--vowels` は `a i u e o n` のトークンをスペース区切り（例: `a u i`）。

## HTTP API

```bash
uvicorn serve_api:app --host 0.0.0.0 --port 8000
```

`POST /predict` の JSON 例:

```json
{
  "ctx": "今日は冬だ。",
  "vowels": "a u i",
  "k": 5,
  "num_cands": 32,
  "ctx_len": 4
}
```

応答: `best`（先頭候補）と `candidates`（上位 `k`）。

**注意:** `serve_api.py` の起動時 `lora_dir` がリポジトリ内のチェックポイント名と一致しない場合があります。存在するディレクトリ（例: `lora_rerank_out_300k/checkpoint-5000`）に合わせて `load_all(..., lora_dir=...)` を編集してください。

## ライセンス・データ

- ベースモデル・CC100 の利用は各配布元のライセンスに従ってください。
- チェックポイント配下の `README.md` は Hugging Face のテンプレートが含まれる場合があります。実装の正は Python ソースを優先してください。
