# Whisper Service

このディレクトリには Whisper ベースの STT サービス用 Dockerfile・エントリポイントを配置します。

予定している構成:
- `Dockerfile`: CUDA 対応の Python ベースイメージに Whisper をインストール。
- `requirements.txt`: サービス固有の Python 依存関係。
- `server.py`: HTTP API を提供し、`config/whisper.models.yml` を読み込んでモデルを初期化。
