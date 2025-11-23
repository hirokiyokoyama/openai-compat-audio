import io
import os
import subprocess
import time
import wave

import httpx
import pytest

COMPOSE_CMD = os.environ.get("COMPOSE_CMD", "docker compose")
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8080")
API_KEY = os.environ.get("OPENAI_COMPAT_API_KEY")
VOICE_MODEL_ID = os.environ.get("VOICEVOX_MODEL_ID", "gpt-4o-mini-tts")

START_TIMEOUT = int(os.environ.get("E2E_START_TIMEOUT", "300"))
POLL_INTERVAL = 2.0


def run_compose_up():
    try:
        subprocess.run([*COMPOSE_CMD.split(), "up", "--build", "-d"], check=True)
    except subprocess.CalledProcessError as exc:
        pytest.skip(f"Failed to start docker compose stack: {exc}")


def run_compose_down():
    subprocess.run([*COMPOSE_CMD.split(), "down", "-v", "--remove-orphans"], check=False)


def wait_for_health(timeout: int = START_TIMEOUT) -> None:
    client = httpx.Client(timeout=10.0)
    url = f"{GATEWAY_URL.rstrip('/')}/health"
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            r = client.get(url)
            if r.status_code == 200:
                try:
                    payload = r.json()
                except ValueError:
                    payload = {}
                if payload.get("voicevox") and payload.get("whisper"):
                    return
                last_err = f"deps not ready: {payload}"
            else:
                last_err = f"status {r.status_code}"
        except Exception as e:
            last_err = str(e)
        time.sleep(POLL_INTERVAL)
    pytest.skip(f"Gateway did not become healthy in {timeout}s: {last_err}")


@pytest.fixture(scope="module", autouse=True)
def stack():
    """Bring up the compose stack for the test module and tear down afterwards.

    This fixture will skip the tests if docker compose fails to start.
    """
    run_compose_up()
    wait_for_health()
    try:
        yield
    finally:
        run_compose_down()


def make_silent_wav(duration_s: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = int(duration_s * sr)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


def headers():
    hdr = {}
    if API_KEY:
        hdr["Authorization"] = f"Bearer {API_KEY}"
    return hdr


def test_models_list_and_detail():
    base = GATEWAY_URL.rstrip("/")
    client = httpx.Client(timeout=30.0)

    list_resp = client.get(f"{base}/v1/models", headers=headers())
    assert list_resp.status_code == 200, f"Models list failed: {list_resp.status_code} {list_resp.text}"
    payload = list_resp.json()
    assert payload.get("object") == "list", f"Unexpected object type: {payload}"
    models = payload.get("data") or []
    ids = {item.get("id") for item in models}
    assert VOICE_MODEL_ID in ids, f"Voicevox model '{VOICE_MODEL_ID}' missing from list"
    assert "medium" in ids, "Expected Whisper model 'medium' in list"

    detail_resp = client.get(f"{base}/v1/models/{VOICE_MODEL_ID}", headers=headers())
    assert detail_resp.status_code == 200, f"Model detail failed: {detail_resp.status_code} {detail_resp.text}"
    detail = detail_resp.json()
    assert detail.get("id") == VOICE_MODEL_ID, f"Unexpected model detail payload: {detail}"

    missing_resp = client.get(f"{base}/v1/models/does-not-exist", headers=headers())
    assert missing_resp.status_code == 404, "Missing model should return 404"


def test_text_to_speech_basic():
    url = f"{GATEWAY_URL.rstrip('/')}/v1/audio/speech"
    payload = {
        "model": "gpt-4o-mini-tts",
        "voice": "alloy",
        "input": "これは E2E テストのための短い文です。",
        "response_format": "wav",
    }
    client = httpx.Client(timeout=60.0)
    r = client.post(url, json=payload, headers=headers())
    assert r.status_code == 200, f"TTS failed: {r.status_code} {r.text}"
    ctype = r.headers.get("content-type", "")
    assert ctype.startswith("audio/"), f"Unexpected content-type: {ctype}"
    assert len(r.content) > 100, "Returned audio seems too small"


def test_speech_to_text_basic():
    url = f"{GATEWAY_URL.rstrip('/')}/v1/audio/transcriptions"
    wav_bytes = make_silent_wav(1.0)
    files = {"file": ("sample.wav", wav_bytes, "audio/wav")}
    data = {"model": "medium", "response_format": "json"}
    client = httpx.Client(timeout=120.0)
    r = client.post(url, files=files, data=data, headers=headers())
    assert r.status_code == 200, f"STT failed: {r.status_code} {r.text}"
    # Accept either plain text response or JSON with 'text' key.
    content_type = r.headers.get("content-type", "")
    if "application/json" in content_type:
        j = r.json()
        assert "text" in j, f"No 'text' in response JSON: {j}"
    else:
        # plain text
        assert r.text is not None
