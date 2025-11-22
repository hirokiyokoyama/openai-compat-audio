E2E テスト実行手順

前提:
- Docker と Docker Compose が動作すること
- 必要に応じて `OPENAI_COMPAT_API_KEY` を `.env` に設定しておくこと

ローカル実行:

```bash
# (オプション) 仮想環境を作って依存を入れる
python -m venv .venv
source .venv/bin/activate
pip install -r tests/requirements.txt

# テストを実行（デフォルトは docker compose を使用してスタックを起動）
# 既にスタックを起動していれば --maxfail=1 -k などで対象テストだけ実行できます
pytest tests/e2e_test.py -q
```

注意:
- テストは `docker compose` コマンドを呼び出してスタックを起動・停止します。CI 環境で実行する場合は Docker の権限とリソース（GPU 等）に注意してください。
- Gateway のホスト・ポートを変更した場合は `GATEWAY_URL` 環境変数で上書きできます。
