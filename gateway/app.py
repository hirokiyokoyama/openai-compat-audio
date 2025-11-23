"""FastAPI gateway exposing OpenAI-compatible audio endpoints."""

from __future__ import annotations
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated, Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field


VOICEVOX_BASE_URL = os.getenv("VOICEVOX_BASE_URL", "http://voicevox:50021")
VOICEVOX_DEFAULT_SPEAKER = int(os.getenv("VOICEVOX_DEFAULT_SPEAKER", "1"))
VOICEVOX_VOICE_MAPPING_RAW = os.getenv("VOICEVOX_VOICE_MAPPING", "")
WHISPER_BASE_URL = os.getenv("WHISPER_BASE_URL", "http://whisper:9000")
WHISPER_DEFAULT_MODEL = os.getenv("WHISPER_DEFAULT_MODEL", "medium")
VOICEVOX_MODEL_ID = os.getenv("VOICEVOX_MODEL_ID", "gpt-4o-mini-tts")
TMP_AUDIO_DIR = Path(os.getenv("TMP_AUDIO_DIR", "/tmp/audio"))
TMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("OPENAI_COMPAT_API_KEY")
MODEL_CREATED_AT = int(time.time())

HTTP_TIMEOUT = httpx.Timeout(120.0, connect=10.0)

VOICE_NAME_MAP: Dict[str, int] = {}
for token in filter(None, VOICEVOX_VOICE_MAPPING_RAW.split(",")):
    if ":" not in token:
        continue
    alias, value = token.split(":", 1)
    try:
        VOICE_NAME_MAP[alias.strip()] = int(value.strip())
    except ValueError:
        continue

MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
}

MODEL_OBJECT = "model"


def voice_alias_entries() -> List[dict]:
    aliases = []
    seen = set()
    for alias, speaker_id in sorted(VOICE_NAME_MAP.items()):
        key = (alias, speaker_id)
        if key in seen:
            continue
        aliases.append({"alias": alias, "speaker_id": speaker_id})
        seen.add(key)
    default_present = any(entry["speaker_id"] == VOICEVOX_DEFAULT_SPEAKER for entry in aliases)
    if not default_present:
        aliases.append({"alias": None, "speaker_id": VOICEVOX_DEFAULT_SPEAKER})
    return aliases


def build_voicevox_model_descriptor() -> dict:
    return {
        "id": VOICEVOX_MODEL_ID,
        "object": MODEL_OBJECT,
        "created": MODEL_CREATED_AT,
        "owned_by": "voicevox",
        "type": "tts",
        "status": "ready",
        "metadata": {
            "base_url": VOICEVOX_BASE_URL.rstrip("/"),
            "default_speaker": VOICEVOX_DEFAULT_SPEAKER,
            "voices": voice_alias_entries(),
        },
    }


async def fetch_whisper_model_descriptors() -> List[dict]:
    client: httpx.AsyncClient = app.state.http
    try:
        resp = await client.get(f"{WHISPER_BASE_URL.rstrip('/')}/health", timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        reason = str(exc)
        return [
            {
                "id": WHISPER_DEFAULT_MODEL,
                "object": MODEL_OBJECT,
                "created": MODEL_CREATED_AT,
                "owned_by": "whisper",
                "type": "stt",
                "status": "unavailable",
                "metadata": {
                    "base_url": WHISPER_BASE_URL.rstrip("/"),
                    "reason": reason,
                },
            }
        ]

    available = payload.get("available_models") or []
    default_model = payload.get("default_model", WHISPER_DEFAULT_MODEL)
    device_override = payload.get("device_override", "auto")
    cuda_enabled = payload.get("cuda")
    descriptors: List[dict] = []

    for name in available:
        descriptors.append(
            {
                "id": name,
                "object": MODEL_OBJECT,
                "created": MODEL_CREATED_AT,
                "owned_by": "whisper",
                "type": "stt",
                "status": "ready",
                "metadata": {
                    "base_url": WHISPER_BASE_URL.rstrip("/"),
                    "default": name == default_model,
                    "device_override": device_override,
                    "cuda": cuda_enabled,
                },
            }
        )

    if not descriptors:
        descriptors.append(
            {
                "id": default_model,
                "object": MODEL_OBJECT,
                "created": MODEL_CREATED_AT,
                "owned_by": "whisper",
                "type": "stt",
                "status": "unavailable",
                "metadata": {
                    "base_url": WHISPER_BASE_URL.rstrip("/"),
                    "reason": "No models advertised by Whisper /health",
                },
            }
        )

    return descriptors


async def collect_models() -> Dict[str, dict]:
    models: Dict[str, dict] = {}
    voice_model = build_voicevox_model_descriptor()
    models[voice_model["id"]] = voice_model
    for descriptor in await fetch_whisper_model_descriptors():
        models[descriptor["id"]] = descriptor
    return models


def normalize_bool(value: Optional[object]) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class SpeechRequest(BaseModel):
    model: str = Field(..., description="OpenAI audio model name")
    input: str = Field(..., description="テキスト入力")
    voice: Optional[str] = Field(None, description="Voice alias or speaker id")
    response_format: str = Field("wav", description="wav/mp3/ogg")
    speed: float = Field(1.0, ge=0.25, le=4.0)
    speaker_id: Optional[int] = Field(None, description="Voicevox speaker id override")


app = FastAPI(title="OpenAI Compatible Audio Gateway", version="0.1.0")


@app.on_event("startup")
async def startup_event() -> None:
    app.state.http = httpx.AsyncClient(timeout=HTTP_TIMEOUT)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    client: httpx.AsyncClient = app.state.http
    await client.aclose()


def parse_bearer(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    parts = token.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


async def ensure_api_key(
    authorization: Annotated[Optional[str], Header()] = None,
    x_api_key: Annotated[Optional[str], Header(convert_underscores=False)] = None,
) -> None:
    if not API_KEY:
        return
    provided = parse_bearer(authorization) or (x_api_key or None)
    if not provided or provided != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def resolve_speaker(requested_voice: Optional[str], explicit_id: Optional[int]) -> int:
    if explicit_id is not None:
        return explicit_id
    if requested_voice:
        if requested_voice.isdigit():
            return int(requested_voice)
        mapped = VOICE_NAME_MAP.get(requested_voice)
        if mapped is not None:
            return mapped
    return VOICEVOX_DEFAULT_SPEAKER


async def voicevox_audio_query(text: str, speaker: int) -> dict:
    client: httpx.AsyncClient = app.state.http
    resp = await client.post(
        f"{VOICEVOX_BASE_URL.rstrip('/')}/audio_query",
        params={"speaker": speaker, "text": text},
    )
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Voicevox audio_query failed: {exc.response.text}") from exc
    return resp.json()


async def voicevox_synthesis(query: dict, speaker: int) -> bytes:
    client: httpx.AsyncClient = app.state.http
    resp = await client.post(
        f"{VOICEVOX_BASE_URL.rstrip('/')}/synthesis",
        params={"speaker": speaker},
        json=query,
    )
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Voicevox synthesis failed: {exc.response.text}") from exc
    return resp.content


def transcode_audio(wav_bytes: bytes, target_format: str) -> tuple[bytes, str]:
    fmt = target_format.lower()
    if fmt == "wav":
        return wav_bytes, MEDIA_TYPES["wav"]
    if fmt not in ("mp3", "ogg"):
        raise HTTPException(status_code=400, detail=f"Unsupported response_format '{target_format}'")

    suffix = ".wav"
    with tempfile.NamedTemporaryFile(dir=TMP_AUDIO_DIR, suffix=suffix, delete=False) as src:
        src.write(wav_bytes)
        src_path = Path(src.name)

    dst_suffix = f".{fmt}"
    with tempfile.NamedTemporaryFile(dir=TMP_AUDIO_DIR, suffix=dst_suffix, delete=False) as dst:
        dst_path = Path(dst.name)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
    ]
    if fmt == "mp3":
        cmd.extend(["-codec:a", "libmp3lame", "-b:a", "192k"])
    elif fmt == "ogg":
        cmd.extend(["-c:a", "libopus"])
    cmd.append(str(dst_path))

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        payload = dst_path.read_bytes()
    except subprocess.CalledProcessError as exc:
        raise HTTPException(status_code=500, detail="Failed to transcode audio") from exc
    finally:
        src_path.unlink(missing_ok=True)
        dst_path.unlink(missing_ok=True)

    return payload, MEDIA_TYPES[fmt]


def format_timestamp(timestamp: float, separator: str = ",") -> str:
    total_ms = int(timestamp * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def segments_to_srt(segments: list[dict]) -> str:
    lines = []
    for idx, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.get("start", 0.0))
        end = format_timestamp(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines).strip() + "\n"


def segments_to_vtt(segments: list[dict]) -> str:
    lines = ["WEBVTT\n"]
    for seg in segments:
        start = format_timestamp(seg.get("start", 0.0), ".")
        end = format_timestamp(seg.get("end", 0.0), ".")
        text = (seg.get("text") or "").strip()
        lines.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(lines).strip() + "\n"


async def proxy_whisper(
    file: UploadFile,
    model: str,
    language: Optional[str],
    temperature: float,
    translate: bool,
) -> dict:
    client: httpx.AsyncClient = app.state.http
    payload = {
        "model": model,
        "temperature": str(temperature),
        "translate": "true" if translate else "false",
    }
    if language:
        payload["language"] = language
    file_bytes = await file.read()
    files = {"file": (file.filename or "audio.wav", file_bytes, file.content_type or "application/octet-stream")}
    resp = await client.post(
        f"{WHISPER_BASE_URL.rstrip('/')}/transcribe",
        data=payload,
        files=files,
    )
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        raise HTTPException(status_code=502, detail=f"Whisper service error: {detail}") from exc
    return resp.json()


@app.get("/health")
async def health() -> dict:
    client: httpx.AsyncClient = app.state.http
    voicevox_ok = True
    whisper_ok = True
    try:
        await client.get(f"{VOICEVOX_BASE_URL.rstrip('/')}/speakers", timeout=HTTP_TIMEOUT)
    except httpx.HTTPError:
        voicevox_ok = False
    try:
        await client.get(f"{WHISPER_BASE_URL.rstrip('/')}/health", timeout=HTTP_TIMEOUT)
    except httpx.HTTPError:
        whisper_ok = False
    return {
        "status": "ok" if voicevox_ok and whisper_ok else "degraded",
        "voicevox": voicevox_ok,
        "whisper": whisper_ok,
        "default_whisper_model": WHISPER_DEFAULT_MODEL,
    }


@app.get("/v1/models")
async def list_models(
    _: Annotated[None, Depends(ensure_api_key)],
):
    models = await collect_models()
    return {
        "object": "list",
        "data": list(models.values()),
    }


@app.get("/v1/models/{model_id}")
async def retrieve_model(
    model_id: str,
    _: Annotated[None, Depends(ensure_api_key)],
):
    models = await collect_models()
    model = models.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    return model


@app.post("/v1/audio/speech")
async def create_speech(
    payload: SpeechRequest,
    _: Annotated[None, Depends(ensure_api_key)],
):
    if not payload.input.strip():
        raise HTTPException(status_code=400, detail="input must not be empty")

    speaker = resolve_speaker(payload.voice, payload.speaker_id)
    query = await voicevox_audio_query(payload.input, speaker)
    query["speedScale"] = payload.speed
    wav_bytes = await voicevox_synthesis(query, speaker)
    audio_bytes, media_type = transcode_audio(wav_bytes, payload.response_format)

    filename = f"speech.{payload.response_format.lower()}"
    headers = {"Content-Disposition": f"attachment; filename={filename}"}
    return StreamingResponse(iter([audio_bytes]), media_type=media_type, headers=headers)


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    _: Annotated[None, Depends(ensure_api_key)],
    file: UploadFile = File(...),
    model: str = Form(WHISPER_DEFAULT_MODEL),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    language: Optional[str] = Form(None),
    translate: Optional[bool] = Form(False),
):
    result = await proxy_whisper(
        file=file,
        model=model,
        language=language,
        temperature=temperature,
        translate=normalize_bool(translate),
    )

    fmt = response_format.lower()
    segments = result.get("segments", [])

    if fmt == "text":
        return PlainTextResponse(result.get("text", ""))
    if fmt == "verbose_json":
        return result
    if fmt == "srt":
        return PlainTextResponse(segments_to_srt(segments), media_type="application/x-subrip")
    if fmt == "vtt":
        return PlainTextResponse(segments_to_vtt(segments), media_type="text/vtt")
    if fmt != "json":
        raise HTTPException(status_code=400, detail=f"Unsupported response_format '{response_format}'")

    return {
        "text": result.get("text", ""),
        "language": result.get("language"),
        "model": result.get("model", model),
        "segments": segments,
    }
