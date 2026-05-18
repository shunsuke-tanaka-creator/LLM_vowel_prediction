# project02 — IME 予測 API サーバ運用メモ

## 現状

- LoRA 学習・CLI 推論済み (詳細は [plan.md](plan.md))
- リポジトリ root の [serve_api.py](../serve_api.py) を MiniCPM4-0.5B + LoRA `checkpoint-15500` (eval_loss 最低 0.4463) + 多桁スコアリング (`score_candidate`) に差し替え済み
- LAN IP: `192.168.100.103` (enp129s0) / Port: `8000`

## 起動

```bash
source ~/Desktop/venv/modelA_v1.0/bin/activate
cd ~/Desktop/tanaka/20260217
PYTHONPATH=. uvicorn serve_api:app --host 0.0.0.0 --port 8000
```

初回モデルロードは ~30秒。`Application startup complete.` が出れば準備完了。

## API の叩き方

エンドポイント: `POST /predict` (JSON)

### 同マシンから

```bash
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"ctx":"今日は冬だ。","vowels":"a u i","k":5,"num_cands":32}'
```

### LAN 内の別端末 / iOS から

```bash
curl -s http://192.168.100.103:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"ctx":"朝ご飯を食べた。","vowels":"a u i"}'
```

### リクエスト

| key | 型 | 既定 | 備考 |
|---|---|---|---|
| ctx | str/null | null | 直前の文脈 (例: "今日は冬だ。") |
| vowels | str | 必須 | 母音列スペース区切り (例: "a u i"、`a i u e o n`) |
| k | int | 5 | 上位件数 |
| num_cands | int | 32 | 候補プール上限 |
| ctx_len | int | 4 | 文脈に使う直近内容語数 |

### レスポンス

```json
{"best":"暑い","candidates":["暑い","寒い","安い","歌舞伎","閣議"]}
```

## 停止 (kill)

```bash
# プロセス確認
pgrep -af uvicorn
ss -tlnp | grep ':8000'

# 停止 (SIGTERM)
pkill -f 'uvicorn serve_api:app'
# または PID 直指定 (現行: 2886260)
kill 2886260
```

落ちなければ `kill -9 <pid>`。

## iOS から叩く際の注意

- App Transport Security: `Info.plist` に `NSAppTransportSecurity > NSAllowsLocalNetworking = true` (LAN の平文 HTTP 許可)
- ufw が有効になっている場合のみ: `sudo ufw allow 8000/tcp`
  - 現状はまだ未確認 (sudo パスワード要)。別端末から繋がらなかったら最初に疑う

## モデル/パスのハードコード箇所

[serve_api.py](../serve_api.py) の `_startup()` 内:

```python
load_all(
    base_model="openbmb/MiniCPM4-0.5B",
    lora_dir="project02/lora_out_minicpm4/checkpoint-15500",
    vowel2cands_path="vowel2cands.json",
)
```

`revision="2aaa97c53d"` を pin (transformers 4.46.3 互換のため、外すとロード失敗)。

## 動作確認済みサンプル

- `今日は冬だ。 / a u i` → TOP1 「暑い」
- `朝ご飯を食べた。 / a u i` → TOP1 「暑い」
