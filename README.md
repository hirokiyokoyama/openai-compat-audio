# OpenAI-Compatible Audio Gateway

このリポジトリは OpenAI API v1 と互換性のある音声合成 (text-to-speech; TTS) および音声認識 (speech-to-text; STT) エンドポイントを提供するゲートウェイを構築します。Docker Compose 上で以下の 3 サービスを連携させます。

- **gateway**: FastAPI ベースの OpenAI 互換エンドポイント。音声ファイルの一時保存、Voicevox/Whisper との仲介、OpenAI 形式のレスポンス整形を担当します。
- **voicevox**: 公式コンテナ `voicevox/voicevox_engine:nvidia-latest` をそのまま利用し、TTS 出力を提供します。
- **whisper**: OpenAI Whisper 実装をベースにしたカスタムサービス。設定ファイルで複数モデルを宣言し、リクエストごとにモデルを切り替え可能です。

## 機能方針

- OpenAI API v1 `/v1/audio/speech` と `/v1/audio/transcriptions` に互換のリクエスト/レスポンスをサポート。
- 起動時設定ファイルで Whisper モデルリストを指定 (Option B)。GPU/CPU をモデルごとに割り当て可能。
- CPU fallback を Compose プロファイルと Whisper 設定で許容。
- 音声ファイルは毎リクエスト一時ディレクトリに保存し、処理後にクリーンアップ (ephemeral)。
- OpenAI API Key 互換のシンプルな認証を gateway で実装。

## リポジトリ構成 (予定)

```
.
├── config/
│   └── whisper.models.example.yml   # Whisper モデル宣言テンプレート
├── gateway/
│   └── (FastAPI 実装)
├── services/
│   ├── voicevox/                   # 追加スクリプトが必要な場合に利用
│   └── whisper/                    # Dockerfile やエントリポイント
├── docker-compose.yml
├── .env.example
└── README.md
```

## セットアップ要件

- Docker 24+ / Docker Compose v2+
- NVIDIA GPU (任意・推奨) と対応ドライバ。GPU を使用しない場合は CPU fallback プロファイルを利用可能。
- Python 3.11+ (gateway のローカル開発用)

## 使い方 (概要)

1. `.env.example` を `.env` にコピーし、必要な値 (API キーなど) を設定。
2. Whisper モデル定義を `config/whisper.models.yml` で調整。`cpu_fallback` に CPU 用モデル名を設定すると、自動フォールバックが有効になります。
3. GPU を使う場合は `VOICEVOX_GPU_COUNT` / `WHISPER_GPU_COUNT` を 1 以上に設定し、NVIDIA Container Toolkit が設定されたホストで `docker compose up --build` を実行してください。Whisper を CPU で動かす場合は `WHISPER_GPU_COUNT=0` とし、`WHISPER_DEVICE_OVERRIDE=` のままにします。
4. サービス起動後、`http://localhost:8080/health` で gateway のヘルスを確認します。

> **TIP:** Voicevox コンテナは `voicevox/voicevox_engine:nvidia-latest` を利用するため、GPU が必須です。CPU 環境での動作はサポートしていません。Whisper のみ CPU fallback を提供します。

## 主な環境変数

| 変数 | 役割 |
| --- | --- |
| `OPENAI_COMPAT_API_KEY` | OpenAI 互換エンドポイントで期待される API キー。`Authorization: Bearer` または `X-API-Key` で検証します。|
| `VOICEVOX_BASE_URL` | Voicevox エンジンのベース URL。デフォルトは `http://voicevox:50021`。|
| `VOICEVOX_DEFAULT_SPEAKER` | `voice` が指定されない場合に使用する speaker ID。|
| `VOICEVOX_VOICE_MAPPING` | `voice` 名称を speaker ID にマッピングするカンマ区切り文字列 (`alloy:1,amber:3` など)。|
| `VOICEVOX_MODEL_ID` | `/v1/models` に公開する Voicevox TTS モデル ID。デフォルトは `gpt-4o-mini-tts`。|
| `WHISPER_BASE_URL` | Whisper サービス URL。|
| `WHISPER_DEFAULT_MODEL` | `/v1/audio/transcriptions` でモデル未指定時に利用するモデル名。|
| `TMP_AUDIO_DIR` | 一時ファイル保存先。gateway と whisper の両方で共有されます。|
| `WHISPER_GPU_COUNT` | Whisper コンテナに割り当てる GPU 数 (0 で CPU)。|
| `VOICEVOX_GPU_COUNT` | Voicevox コンテナで要求する GPU 数。|

## API 使用例

### Text-to-Speech

```bash
curl -L http://localhost:8080/v1/audio/speech \\
	-H "Authorization: Bearer $OPENAI_COMPAT_API_KEY" \\
	-H "Content-Type: application/json" \\
	-o speech.wav \\
	-d '{
		"model": "gpt-4o-mini-tts",
		"voice": "alloy",
		"input": "こんにちは、OpenAI 互換ゲートウェイです"
	}'
```

### Speech-to-Text

```bash
curl -L http://localhost:8080/v1/audio/transcriptions \\
	-H "Authorization: Bearer $OPENAI_COMPAT_API_KEY" \\
	-F "file=@sample.wav" \\
	-F "model=medium" \\
	-F "response_format=json"
```

### Models API

OpenAI 互換のモデル一覧も提供しています。Voicevox は 1 つの TTS モデルとして露出し、Whisper は `/health` が報告するモデルをそのまま列挙します。

```bash
curl -L http://localhost:8080/v1/models \
	-H "Authorization: Bearer $OPENAI_COMPAT_API_KEY"
```

レスポンス例:

```json
{
	"object": "list",
	"data": [
		{
			"id": "gpt-4o-mini-tts",
			"object": "model",
			"type": "tts",
			"status": "ready",
			"metadata": {
				"default_speaker": 1,
				"voices": [
					{"alias": "alloy", "speaker_id": 1},
					{"alias": null, "speaker_id": 1}
				]
			}
		},
		{
			"id": "medium",
			"object": "model",
			"type": "stt",
			"status": "ready",
			"metadata": {
				"default": true,
				"device_override": "auto",
				"cuda": true
			}
		}
	]
}
```

個別参照は `/v1/models/{id}` に GET してください。Whisper の `/health` が応答できない場合は `status: "unavailable"` が返ってくるため、運用監視にも再利用できます。

## 次のステップ

1. Docker Compose および Whisper カスタムイメージの定義。
2. gateway サービス (FastAPI) 実装。
3. E2E テストとドキュメント整備。

コントリビューションや仕様変更案があれば issue / PR で提案してください。
