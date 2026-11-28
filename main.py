"""FastAPI server for Local Vietnamese PDF-to-MP3 TTS (Edge TTS + FFmpeg)."""

from __future__ import annotations

import hashlib
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from services.pdf_processor import get_pdf_page_count
from services.tts_engine import (
    BASE_DIR,
    DEFAULT_VOICE,
    MODELS_DIR,
    OUTPUT_DIR,
    SUPPORTED_VOICES,
    TEMP_CHUNKS_DIR,
    tts_engine,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local-pdf-tts")

STATIC_DIR = BASE_DIR / "static"
UPLOADS_TEMP_DIR = TEMP_CHUNKS_DIR / "_uploads"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize directories, verify FFmpeg, and prepare Edge TTS engine on startup."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        tts_engine.initialize()
    except Exception as exc:
        logger.error("Không thể khởi tạo TTS Engine khi khởi động: %s", exc)
    yield


app = FastAPI(
    title="Local Vietnamese PDF to MP3 TTS",
    description="Chuyển đổi sách/truyện PDF tiếng Việt sang MP3 với Edge TTS (Neural) & FFmpeg.",
    version="1.1.0",
    lifespan=lifespan,
)


def _validate_pdf_upload(file: UploadFile, content: bytes) -> None:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file định dạng .pdf.")
    if not content:
        raise HTTPException(status_code=400, detail="File PDF trống.")
    if not content.lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File tải lên không đúng định dạng PDF hợp lệ.")


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    """Serve the single-page web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy static/index.html.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def health_check() -> dict[str, object]:
    """Return runtime environment status (Edge TTS & FFmpeg)."""
    return {
        "status": "ok",
        "tts_engine": "edge-tts",
        "engine_ready": tts_engine.engine_ready,
        "default_voice": DEFAULT_VOICE,
        "voices": SUPPORTED_VOICES,
        "ffmpeg_available": tts_engine.ffmpeg_available,
    }


@app.post("/api/inspect")
async def inspect_pdf(file: UploadFile = File(...)) -> dict[str, object]:
    """Inspect a dropped PDF file and return filename, size, and total page count."""
    content = await file.read()
    _validate_pdf_upload(file, content)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        total_pages = get_pdf_page_count(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc file PDF: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return {
        "filename": file.filename,
        "total_pages": total_pages,
        "file_size_bytes": len(content),
    }


@app.post("/api/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    speed: float = Form(1.0),
    voice: str = Form(DEFAULT_VOICE),
) -> dict[str, object]:
    """Accept a PDF file, speaking speed, and Vietnamese voice; start background TTS job."""
    if not (0.8 <= speed <= 1.5):
        raise HTTPException(status_code=400, detail="Tốc độ đọc phải nằm trong khoảng 0.8 đến 1.5.")
    if voice not in SUPPORTED_VOICES:
        raise HTTPException(
            status_code=400,
            detail=f"Giọng đọc không hợp lệ. Chọn một trong: {', '.join(SUPPORTED_VOICES.keys())}",
        )

    content = await file.read()
    _validate_pdf_upload(file, content)

    # Deterministic job_id based on PDF content + speed + voice for safe checkpoint/resume
    hasher = hashlib.sha256()
    hasher.update(content)
    hasher.update(f"|speed={speed:.2f}|voice={voice}".encode("utf-8"))
    job_id = hasher.hexdigest()[:16]

    existing = tts_engine.get_job(job_id)
    if existing and existing.status in {"queued", "extracting", "synthesizing", "merging"}:
        return {
            "job_id": existing.job_id,
            "filename": existing.filename,
            "total_pages": existing.total_pages,
            "speed": existing.speed,
            "voice": existing.voice,
            "output_filename": existing.output_filename,
            "message": "Tác vụ cho file này đang chạy.",
        }

    UPLOADS_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = UPLOADS_TEMP_DIR / f"{job_id}.pdf"
    pdf_path.write_bytes(content)

    try:
        total_pages = get_pdf_page_count(pdf_path)
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Không thể mở file PDF: {exc}") from exc

    job = tts_engine.create_job(
        job_id=job_id,
        filename=file.filename or "audiobook.pdf",
        total_pages=total_pages,
        speed=round(speed, 2),
        voice=voice,
    )

    background_tasks.add_task(tts_engine.process_pdf_job, job_id, pdf_path, round(speed, 2), voice)

    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "total_pages": total_pages,
        "speed": job.speed,
        "voice": job.voice,
        "output_filename": job.output_filename,
    }


@app.get("/api/progress/{job_id}")
async def get_progress(job_id: str) -> dict[str, object]:
    """Return live JSON progress for a conversion job."""
    job = tts_engine.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ với job_id này.")
    return job.to_api_dict()


@app.get("/api/audio/{filename}")
async def serve_audio(
    filename: str,
    download: int = Query(default=0),
) -> FileResponse:
    """Stream or download a generated MP3 file from output/."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")

    file_path = (OUTPUT_DIR / safe_name).resolve()
    if file_path.parent != OUTPUT_DIR.resolve() or not file_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file MP3.")

    headers: dict[str, str] = {}
    if download == 1:
        encoded = quote(safe_name)
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{encoded}"

    return FileResponse(
        path=file_path,
        media_type="audio/mpeg",
        headers=headers,
    )
