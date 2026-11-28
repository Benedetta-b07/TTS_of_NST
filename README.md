# Local Vietnamese PDF-to-MP3 TTS (Edge TTS + FFmpeg)

Ứng dụng Web Localhost chuyển đổi sách/truyện `.pdf` tiếng Việt sang file âm thanh `.mp3` hoàn chỉnh bằng **Edge TTS (Microsoft Neural Voices)**, **PyMuPDF**, **FastAPI**, và **FFmpeg** — chạy mượt trên **Python 3.10 – 3.15** mà không cần `onnxruntime`.

## Yêu cầu môi trường

- **Python 3.10+** (tương thích tốt với Python 3.15)
- **FFmpeg** đã được cài đặt và thêm vào `PATH`:
  - **Windows (winget):** `winget install Gyan.FFmpeg`
  - **Windows (choco):** `choco install ffmpeg`
  - **macOS (Homebrew):** `brew install ffmpeg`
  - **Ubuntu/Debian:** `sudo apt install ffmpeg`

## Giọng đọc tiếng Việt hỗ trợ

- `vi-VN-HoaiMyNeural` — Giọng nữ (mặc định)
- `vi-VN-NamMinhNeural` — Giọng nam

## Cài đặt

```bash
pip install -r requirements.txt
```

## Khởi chạy ứng dụng

```bash
uvicorn main:app --reload
```

Sau khi server khởi động, mở trình duyệt tại: **http://127.0.0.1:8000**

## Cấu trúc thư mục

```text
├── temp_chunks/             # File .mp3 tạm & checkpoint (tự dọn sau khi ghép)
├── output/                  # File .mp3 thành phẩm
├── static/
│   └── index.html           # Giao diện Drag & Drop, chọn giọng, tốc độ, tiến độ & audio player
├── services/
│   ├── pdf_processor.py     # Trích xuất PDF, làm sạch rác, chuẩn hóa & tách câu
│   └── tts_engine.py        # Edge TTS, checkpoint resume & ghép FFmpeg
├── main.py                  # FastAPI server & API endpoints
├── requirements.txt
└── README.md
```
