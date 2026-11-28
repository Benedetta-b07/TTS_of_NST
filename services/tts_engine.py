"""Edge TTS engine, checkpoint manager, and FFmpeg MP3 assembler (Python 3.15 compatible)."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import edge_tts

from services.pdf_processor import TextChunk, extract_chunks_from_pdf

logger = logging.getLogger("local-pdf-tts")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TEMP_CHUNKS_DIR = BASE_DIR / "temp_chunks"
OUTPUT_DIR = BASE_DIR / "output"

SUPPORTED_VOICES: dict[str, str] = {
    "vi-VN-HoaiMyNeural": "Hoài Mỹ (Nữ - Tiếng Việt Neural)",
    "vi-VN-NamMinhNeural": "Nam Minh (Nam - Tiếng Việt Neural)",
}
DEFAULT_VOICE = "vi-VN-HoaiMyNeural"

SHORT_PAUSE_MS = 300
LONG_PAUSE_MS = 800
EDGE_TTS_SAMPLE_RATE = 24000
MAX_CHUNK_RETRIES = 3


@dataclass
class JobState:
    """Tracks live progress of a PDF-to-MP3 conversion job."""

    job_id: str
    filename: str
    output_filename: str
    speed: float
    voice: str = DEFAULT_VOICE
    status: str = "queued"  # queued | extracting | synthesizing | merging | completed | error
    current_chunk: int = 0
    total_chunks: int = 0
    current_page: int = 0
    total_pages: int = 0
    percent: float = 0.0
    eta_seconds: int | None = None
    download_url: str | None = None
    message: str = "Đang chờ xử lý..."
    error: str | None = None
    resumed_chunks: int = 0

    def to_api_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["current_page_or_chunk"] = (
            f"Câu {self.current_chunk}/{self.total_chunks} (Trang {self.current_page}/{self.total_pages})"
            if self.total_chunks > 0
            else f"Trang {self.current_page}/{self.total_pages}"
        )
        data["eta"] = format_eta(self.eta_seconds)
        return data


def format_eta(seconds: int | None) -> str:
    """Format remaining seconds as human-readable mm:ss or hh:mm:ss."""
    if seconds is None or seconds < 0:
        return "--:--"
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def sanitize_filename(name: str) -> str:
    """Sanitize a book filename to a safe cross-platform stem."""
    stem = Path(name).stem.strip()
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem)
    stem = re.sub(r"[\s_]+", "_", stem)
    stem = stem.strip("._")
    return stem[:120] or "audiobook"


def speed_to_edge_rate(speed: float) -> str:
    """Convert numeric speed (0.8..1.5) to edge-tts rate string (e.g. '-20%', '+0%', '+25%')."""
    clamped = max(0.5, min(2.0, speed))
    pct = round((clamped - 1.0) * 100)
    return f"{pct:+d}%"


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on PATH and log a clear warning if missing."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        logger.info("FFmpeg detected at: %s", ffmpeg_path)
        return True

    warning_banner = (
        "\n"
        "=====================================================================\n"
        " [CẢNH BÁO] KHÔNG TÌM THẤY FFmpeg TRONG HỆ THỐNG (PATH)!\n"
        " Ứng dụng cần FFmpeg để ghép các đoạn âm thanh và xuất file .mp3.\n"
        " Hướng dẫn cài đặt nhanh:\n"
        "   - Windows (winget): winget install Gyan.FFmpeg\n"
        "   - Windows (choco):  choco install ffmpeg\n"
        "   - macOS (Homebrew): brew install ffmpeg\n"
        "   - Ubuntu/Debian:    sudo apt install ffmpeg\n"
        " Sau khi cài đặt, hãy mở lại terminal và khởi động lại server.\n"
        "=====================================================================\n"
    )
    logger.warning(warning_banner)
    return False


class TTSEngine:
    """Manages Edge TTS synthesis, checkpointed chunk rendering, and FFmpeg assembly."""

    def __init__(self) -> None:
        self.ffmpeg_available: bool = False
        self.engine_ready: bool = False
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def initialize(self) -> None:
        """Create directories and verify FFmpeg availability on startup."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        TEMP_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.ffmpeg_available = check_ffmpeg()
        self.engine_ready = True
        logger.info(
            "Edge TTS engine sẵn sàng (giọng mặc định: %s).",
            DEFAULT_VOICE,
        )

    async def _synthesize_chunk_async(
        self,
        text: str,
        mp3_path: Path,
        voice: str,
        rate_str: str,
    ) -> None:
        """Render a single text chunk to an MP3 file using edge-tts with retries."""
        tmp_path = mp3_path.with_suffix(".mp3.tmp")
        last_exc: Exception | None = None

        for attempt in range(1, MAX_CHUNK_RETRIES + 1):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
                await communicate.save(str(tmp_path))

                if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                    raise RuntimeError("Edge TTS trả về file âm thanh rỗng.")

                tmp_path.replace(mp3_path)
                return
            except Exception as exc:
                last_exc = exc
                tmp_path.unlink(missing_ok=True)
                if attempt < MAX_CHUNK_RETRIES:
                    wait_sec = attempt * 1.5
                    logger.warning(
                        "Lỗi Edge TTS (thử %d/%d): %s. Thử lại sau %.1fs...",
                        attempt,
                        MAX_CHUNK_RETRIES,
                        exc,
                        wait_sec,
                    )
                    await asyncio.sleep(wait_sec)

        raise RuntimeError(
            f"Không thể tạo âm thanh bằng Edge TTS sau {MAX_CHUNK_RETRIES} lần thử: {last_exc}"
        ) from last_exc

    async def _synthesize_all_chunks_async(
        self,
        job_id: str,
        chunks: list[TextChunk],
        total_pages: int,
        job_temp_dir: Path,
        voice: str,
        speed: float,
    ) -> None:
        """Iterate through all chunks with checkpoint/resume and live progress updates."""
        total_chunks = len(chunks)
        rate_str = speed_to_edge_rate(speed)

        rendered_count = 0
        resumed_count = 0
        render_elapsed_total = 0.0

        for idx, chunk in enumerate(chunks):
            chunk_mp3 = job_temp_dir / f"chunk_{chunk.index:05d}.mp3"

            # Checkpoint / Resume: skip already rendered valid MP3 chunks
            if chunk_mp3.exists() and chunk_mp3.stat().st_size > 128:
                resumed_count += 1
            else:
                t0 = time.perf_counter()
                await self._synthesize_chunk_async(
                    text=chunk.text,
                    mp3_path=chunk_mp3,
                    voice=voice,
                    rate_str=rate_str,
                )
                render_elapsed_total += time.perf_counter() - t0
                rendered_count += 1

            completed = idx + 1
            remaining = total_chunks - completed
            if rendered_count > 0:
                avg_per_chunk = render_elapsed_total / rendered_count
                eta_seconds = int(round(avg_per_chunk * remaining))
            else:
                eta_seconds = None

            # Map synthesis progress to 5% .. 92%
            percent = round(5.0 + (completed / total_chunks) * 87.0, 1)
            self._update_job(
                job_id,
                current_chunk=completed,
                current_page=chunk.page,
                percent=percent,
                eta_seconds=eta_seconds,
                resumed_chunks=resumed_count,
                message=f"Đang đọc câu {completed}/{total_chunks} (Trang {chunk.page}/{total_pages})...",
            )

    def _create_silence_mp3(self, mp3_path: Path, duration_ms: int) -> None:
        """Generate a mono 24kHz MP3 silence file matching Edge TTS output."""
        if mp3_path.exists() and mp3_path.stat().st_size > 128:
            return
        duration_sec = f"{duration_ms / 1000.0:.3f}"
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={EDGE_TTS_SAMPLE_RATE}:cl=mono",
            "-t",
            duration_sec,
            "-c:a",
            "libmp3lame",
            "-b:a",
            "48k",
            str(mp3_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            err_tail = (result.stderr or "").strip()[-400:]
            raise RuntimeError(f"FFmpeg tạo file khoảng lặng thất bại: {err_tail}")

    def create_job(
        self,
        job_id: str,
        filename: str,
        total_pages: int,
        speed: float,
        voice: str = DEFAULT_VOICE,
    ) -> JobState:
        """Register a new job state in memory."""
        output_filename = f"{sanitize_filename(filename)}.mp3"
        job = JobState(
            job_id=job_id,
            filename=filename,
            output_filename=output_filename,
            speed=speed,
            voice=voice,
            status="queued",
            total_pages=total_pages,
            message="Đã nhận file PDF, chuẩn bị trích xuất văn bản...",
        )
        with self._jobs_lock:
            self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> JobState | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def _update_job(self, job_id: str, **kwargs: Any) -> None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in kwargs.items():
                setattr(job, key, value)

    def process_pdf_job(
        self,
        job_id: str,
        pdf_path: Path,
        speed: float,
        voice: str = DEFAULT_VOICE,
    ) -> None:
        """Full pipeline: extract PDF -> synthesize chunks with resume -> assemble MP3 -> cleanup."""
        job_temp_dir = TEMP_CHUNKS_DIR / job_id
        try:
            self._update_job(
                job_id,
                status="extracting",
                percent=2.0,
                message="Đang đọc PDF, làm sạch văn bản và tách câu thông minh...",
            )

            chunks, total_pages = extract_chunks_from_pdf(pdf_path)
            if not chunks:
                raise ValueError(
                    "Không trích xuất được văn bản tiếng Việt từ file PDF này "
                    "(file có thể là PDF dạng ảnh scan chưa OCR)."
                )

            total_chunks = len(chunks)
            self._update_job(
                job_id,
                status="synthesizing",
                total_chunks=total_chunks,
                total_pages=total_pages,
                percent=5.0,
                message=f"Đã tách thành {total_chunks} câu. Bắt đầu tạo giọng đọc ({voice})...",
            )

            job_temp_dir.mkdir(parents=True, exist_ok=True)

            # Run async edge-tts synthesis inside this background worker thread
            asyncio.run(
                self._synthesize_all_chunks_async(
                    job_id=job_id,
                    chunks=chunks,
                    total_pages=total_pages,
                    job_temp_dir=job_temp_dir,
                    voice=voice,
                    speed=speed,
                )
            )

            # Stage 4: Assemble final MP3 via FFmpeg concat demuxer
            self._update_job(
                job_id,
                status="merging",
                percent=94.0,
                eta_seconds=5,
                message="Đang ghép âm thanh và xuất file MP3 bằng FFmpeg...",
            )

            job_snapshot = self.get_job(job_id)
            output_filename = job_snapshot.output_filename if job_snapshot else f"{job_id}.mp3"
            output_mp3_path = OUTPUT_DIR / output_filename

            self._assemble_mp3(
                chunks=chunks,
                job_temp_dir=job_temp_dir,
                output_mp3_path=output_mp3_path,
            )

            # Cleanup temporary chunks directory after successful export
            shutil.rmtree(job_temp_dir, ignore_errors=True)

            self._update_job(
                job_id,
                status="completed",
                percent=100.0,
                eta_seconds=0,
                download_url=f"/api/audio/{output_filename}",
                message="Chuyển đổi hoàn tất! Bạn có thể nghe thử hoặc tải file MP3.",
            )
            logger.info("Hoàn tất job %s -> %s", job_id, output_mp3_path)

        except Exception as exc:
            logger.exception("Lỗi khi xử lý job %s: %s", job_id, exc)
            self._update_job(
                job_id,
                status="error",
                eta_seconds=None,
                error=str(exc),
                message=f"Có lỗi xảy ra: {exc}",
            )
        finally:
            try:
                pdf_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _assemble_mp3(
        self,
        chunks: list[TextChunk],
        job_temp_dir: Path,
        output_mp3_path: Path,
    ) -> None:
        """Generate silence clips, build FFmpeg concat list, and export final MP3 on disk."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "Không tìm thấy FFmpeg trong hệ thống PATH. "
                "Vui lòng cài FFmpeg (ví dụ: winget install Gyan.FFmpeg) và khởi động lại server."
            )

        silence_short_path = job_temp_dir / f"silence_{SHORT_PAUSE_MS}ms.mp3"
        silence_long_path = job_temp_dir / f"silence_{LONG_PAUSE_MS}ms.mp3"
        self._create_silence_mp3(silence_short_path, SHORT_PAUSE_MS)
        self._create_silence_mp3(silence_long_path, LONG_PAUSE_MS)

        concat_list_path = job_temp_dir / "concat_list.txt"

        def _ff_escape(path: Path) -> str:
            return path.resolve().as_posix().replace("'", "'\\''")

        short_entry = f"file '{_ff_escape(silence_short_path)}'\n"
        long_entry = f"file '{_ff_escape(silence_long_path)}'\n"

        with open(concat_list_path, "w", encoding="utf-8") as f:
            last_idx = len(chunks) - 1
            for i, chunk in enumerate(chunks):
                chunk_mp3 = job_temp_dir / f"chunk_{chunk.index:05d}.mp3"
                f.write(f"file '{_ff_escape(chunk_mp3)}'\n")
                if i < last_idx:
                    f.write(long_entry if chunk.pause_type == "long" else short_entry)

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-c:a",
            "libmp3lame",
            "-q:a",
            "4",
            str(output_mp3_path),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            err_tail = (result.stderr or "").strip()[-800:]
            raise RuntimeError(f"FFmpeg ghép file thất bại (code {result.returncode}): {err_tail}")


# Global singleton instance initialized on FastAPI startup
tts_engine = TTSEngine()
