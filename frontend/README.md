# Project 2 — Frontend Demo UI

Giao diện web tương tác theo phong cách **Hugging Face Space** kết hợp trợ lý tập trung học tập, tách biệt hoàn toàn với Backend và giao tiếp 100% qua REST API / WebSocket của **Project 1** (`http://127.0.0.1:8000`).

## 1. Tính năng (3 Tabs)

1. **Image Demo (REST API):** Upload hoặc chụp ảnh mẫu → chọn 1 mô hình (`XGBoost`, `YOLO11n-cls`, `DDAMFN`) hoặc so sánh cả 3 → hiển thị Bounding Box, xác suất, chỉ số sinh trắc (`EAR`, `MAR`, `Head Pose`), Raw JSON, lệnh `curl` và bảng benchmark (`GET /api/v1/reports`).
2. **Feature Simulator (Tabular API):** Kéo 7 thanh trượt đặc trưng hoặc chọn 4 kịch bản mẫu (*Tỉnh táo*, *Ngủ gật*, *Ngáp dài*, *Gục đầu*) để gọi `POST /api/v1/predict/features` và xem JSON tức thì.
3. **Study Focus Real-Time:** Giám sát Webcam qua `WS /ws/detect`, đồng hồ Pomodoro, thống kê trực tiếp, cảnh báo âm thanh Web Audio API, thông báo trình duyệt và nhật ký phiên học.

## 2. Cách chạy

1. Khởi chạy **Project 1 Backend** (cổng `8000`):
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
2. Mở terminal thứ 2 tại thư mục gốc dự án và chạy Frontend (cổng `3000`):
   ```bash
   python frontend/serve.py --port 3000
   ```
3. Mở trình duyệt tại **http://127.0.0.1:3000** (có thể đổi URL Backend API ngay trên Header).
