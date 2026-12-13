# Project 2 — Frontend Demo Application (Application with UI)

Ứng dụng giao diện tương tác người dùng được thiết kế theo phong cách **Hugging Face Space** kết hợp trợ lý học tập real-time, **tách biệt hoàn toàn** với Backend và tiêu thụ 100% REST API & WebSocket từ **Project 1 (`http://127.0.0.1:8000`)**.

## 1. Ba chế độ tương tác trong giao diện

1. **Tab 1 — Image Demo (REST API — kiểu Hugging Face Space):**
   - Kéo thả / tải ảnh khuôn mặt mẫu hoặc chụp nhanh từ Webcam.
   - Chọn 1 mô hình (`XGBoost`, `YOLO11n-cls`, `DDAMFN`) hoặc chọn **So sánh đồng thời cả 3 mô hình**.
   - Gọi `POST /api/v1/predict/image` hoặc `POST /api/v1/predict/compare`, vẽ khung khuôn mặt, hiển thị thanh xác suất, chỉ số sinh trắc (`EAR`, `MAR`, `Pitch/Yaw/Roll`), **Raw JSON Output** và lệnh `curl` tương ứng.
   - Hiển thị bảng tổng hợp benchmark từ Project 3 thông qua `GET /api/v1/reports`.
2. **Tab 2 — Feature Simulator (Tabular REST API):**
   - Tương tác trực tiếp qua 7 thanh trượt đặc trưng hình học + 4 kịch bản mẫu (*Tỉnh táo*, *Nhắm mắt ngủ gật*, *Ngáp dài*, *Gục đầu*).
   - Gọi `POST /api/v1/predict/features` với Input JSON và hiển thị trực quan Output JSON theo thời gian thực.
3. **Tab 3 — Study Focus Real-Time (Webcam + Pomodoro + Dashboard):**
   - Giám sát Webcam real-time qua WebSocket `WS /ws/detect`, đồng hồ Pomodoro tự thu gọn/mở rộng, Live Stats, chuông đánh thức Web Audio API, Browser Push Notification và nhật ký phiên học.

## 2. Cách chạy độc lập Project 2

1. Đảm bảo **Project 1 Backend** đang chạy ở cổng `8000`:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
2. Mở terminal thứ hai tại thư mục gốc `drowsiness_project/` và chạy Frontend ở cổng `3000`:
   ```bash
   python frontend/serve.py --port 3000
   ```
3. Truy cập trình duyệt: **http://127.0.0.1:3000** (có thể thay đổi URL Backend API ngay trên thanh Header).
