"""
Project 2 — Standalone Frontend Static Server (tách biệt hoàn toàn khỏi Backend Project 1).

Mục đích:
- Phục vụ giao diện Demo tương tác (HTML/Tailwind/JS) trên port riêng (mặc định: 3000).
- Frontend gọi hoàn toàn qua REST API & WebSocket sang Project 1 (mặc định: http://127.0.0.1:8000).

Cách chạy từ thư mục gốc `drowsiness_project/`:
    python frontend/serve.py --port 3000
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent


class QuietHandler(SimpleHTTPRequestHandler):
    """Static file handler với header chống cache khi phát triển."""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy giao diện Frontend (Project 2) độc lập cho Study Focus & Drowsiness Detection."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=3000, help="Cổng chạy Frontend (mặc định: 3000)")
    args = parser.parse_args()

    handler = partial(QuietHandler, directory=str(FRONTEND_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)

    print("=" * 68)
    print("  PROJECT 2 — FRONTEND DEMO UI (Study Focus & Drowsiness Detection)")
    print("=" * 68)
    print(f"  Frontend URL : http://{args.host}:{args.port}")
    print("  Backend API  : http://127.0.0.1:8000 (có thể đổi ngay trên thanh Header)")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=" * 68)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng Frontend server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
