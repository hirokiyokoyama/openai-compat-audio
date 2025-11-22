import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

import torch
import whisper
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logger = logging.getLogger("whisper-service")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

CONFIG_PATH = Path(os.getenv("WHISPER_CONFIG_PATH", "/app/config/whisper.models.yml"))
DEFAULT_MODEL = os.getenv("WHISPER_DEFAULT_MODEL")
DEVICE_OVERRIDE = os.getenv("WHISPER_DEVICE_OVERRIDE")
TMP_AUDIO_DIR = Path(os.getenv("TMP_AUDIO_DIR", "/tmp/audio"))
TMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Whisper Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


class ModelSpec(BaseModel):
    name: str
    path: str
    device: str = "cuda"
    default: bool = False


class WhisperSettings(BaseModel):
    models: list[ModelSpec]
    cpu_fallback: Optional[str] = None


def load_settings(path: Path) -> WhisperSettings:
    if not path.exists():
        raise FileNotFoundError(f"Whisper config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return WhisperSettings(**raw)


SETTINGS = load_settings(CONFIG_PATH)
MODEL_MAP: Dict[str, ModelSpec] = {spec.name: spec for spec in SETTINGS.models}
if not MODEL_MAP:
    raise RuntimeError("Whisper config must declare at least one model")

default_candidate = next((spec.name for spec in SETTINGS.models if spec.default), None)
if DEFAULT_MODEL and DEFAULT_MODEL not in MODEL_MAP:
    logger.warning("Environment default model '%s' missing from config; ignoring", DEFAULT_MODEL)
    DEFAULT_MODEL_NAME = default_candidate or next(iter(MODEL_MAP))
else:
    DEFAULT_MODEL_NAME = DEFAULT_MODEL or default_candidate or next(iter(MODEL_MAP))

MODEL_CACHE: Dict[str, whisper.Whisper] = {}
CACHE_LOCK = asyncio.Lock()


def resolve_model(requested: Optional[str]) -> ModelSpec:
    target = requested or DEFAULT_MODEL_NAME
    spec = MODEL_MAP.get(target)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Unknown model '{target}'")
    return spec


def resolve_device(spec: ModelSpec) -> tuple[ModelSpec, str]:
    target_device = DEVICE_OVERRIDE or spec.device
    if target_device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(
            "CUDA requested for model %s but unavailable; attempting CPU fallback",
            spec.name,
        )
        fallback_name = SETTINGS.cpu_fallback
        fallback_spec = MODEL_MAP.get(fallback_name) if fallback_name else None
        if fallback_spec:
            return fallback_spec, "cpu"
        return spec, "cpu"
    return spec, target_device


async def get_model(spec: ModelSpec, device: str) -> whisper.Whisper:
    cache_key = f"{spec.name}:{device}"
    async with CACHE_LOCK:
        model = MODEL_CACHE.get(cache_key)
        if model:
            return model

    loop = asyncio.get_event_loop()
    loaded = await loop.run_in_executor(
        None, lambda: whisper.load_model(spec.path, device=device)
    )

    async with CACHE_LOCK:
        MODEL_CACHE[cache_key] = loaded
    return loaded


async def run_transcription(
    model: whisper.Whisper,
    audio_path: Path,
    language: Optional[str],
    temperature: float,
    translate: bool,
):
    loop = asyncio.get_event_loop()
    task = "translate" if translate else "transcribe"
    return await loop.run_in_executor(
        None,
        lambda: model.transcribe(
            str(audio_path),
            language=language,
            temperature=temperature,
            task=task,
        ),
    )


@app.on_event("startup")
async def warmup_default_model() -> None:
    try:
        spec = resolve_model(DEFAULT_MODEL_NAME)
        selected_spec, device = resolve_device(spec)
        await get_model(selected_spec, device)
        logger.info("Preloaded Whisper model '%s' on %s", selected_spec.name, device)
    except Exception as exc:
        logger.exception("Failed to preload Whisper model: %s", exc)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "default_model": DEFAULT_MODEL_NAME,
        "available_models": list(MODEL_MAP.keys()),
        "device_override": DEVICE_OVERRIDE or "auto",
        "cuda": torch.cuda.is_available(),
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    temperature: float = Form(0.0),
    translate: bool = Form(False),
):
    spec = resolve_model(model)
    selected_spec, device = resolve_device(spec)
    whisper_model = await get_model(selected_spec, device)

    suffix = Path(file.filename or "audio").suffix or ".wav"
    with tempfile.NamedTemporaryFile(dir=TMP_AUDIO_DIR, suffix=suffix, delete=False) as tmp:
        contents = await file.read()
        tmp.write(contents)
        temp_path = Path(tmp.name)

    try:
        result = await run_transcription(
            whisper_model,
            temp_path,
            language=language,
            temperature=temperature,
            translate=translate,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    return {
        "text": result.get("text"),
        "language": result.get("language"),
        "segments": result.get("segments", []),
        "model": selected_spec.name,
        "device": device,
    }
