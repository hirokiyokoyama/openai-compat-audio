# Gateway Service

FastAPI ベースで OpenAI 互換の `/v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/models` を提供します。実装は以下を予定しています。

- OpenAI API key 互換ヘッダ (`Authorization: Bearer ...`) の検証。
- Whisper/Voicevox との連携とエラーハンドリング。
- `/v1/models` `/v1/models/{id}` で Voicevox/Whisper の公開モデルを列挙。
- 一時ファイル管理とストリーミングレスポンス。
- 設定ファイル (`config/whisper.models.yml` など) のロード。
