# Project 1 — Backend REST API (No UI, FastAPI)

Dịch vụ REST API thuần JSON triển khai 3 mô hình phát hiện buồn ngủ (**XGBoost**, **YOLO11n-cls**, **DDAMFN**).

- **Input:** Ảnh khuôn mặt (multipart file / Base64) hoặc vector 7 đặc trưng (`EAR_left`, `EAR_right`, `EAR_avg`, `MAR`, `Pitch`, `Yaw`, `Roll`).
- **Output:** JSON chuẩn hóa bằng Pydantic v2.

## 1. Cấu trúc & Endpoints

- `main.py`, `schemas.py`, `dependencies.py`, `model_service.py`: Khởi tạo FastAPI, quản lý vòng đời & nạp nóng mô hình (Plug-and-Play).
- `routers/health.py`: `GET /`, `GET /health`
- `routers/models.py`: `GET /api/v1/models`, `POST /api/v1/models/reload`, `GET /api/v1/reports`
- `routers/predict.py`: `POST /api/v1/predict/image`, `/image-base64`, `/features`, `/compare`
- `routers/realtime.py`: `WS /ws/detect` (streaming cho Webcam Real-Time)

## 2. Khởi chạy

Tại thư mục gốc dự án:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- API Root: `http://127.0.0.1:8000/`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## 3. Ví dụ gọi API

**Dự đoán từ 7 đặc trưng (`POST /api/v1/predict/features`):**
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/features" \
  -H "Content-Type: application/json" \
  -d '{"EAR_left": 0.15, "EAR_right": 0.16, "MAR": 0.65, "Pitch": 16.0, "Yaw": -1.5, "Roll": 2.0, "threshold": 0.5}'
```

**Dự đoán từ ảnh (`POST /api/v1/predict/image`):**
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/image" \
  -F "file=@sample_face.jpg" -F "model_id=yolo" -F "threshold=0.5"
```

**So sánh 3 mô hình trên 1 ảnh (`POST /api/v1/predict/compare`):**
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/compare" \
  -F "file=@sample_face.jpg" -F "threshold=0.5"
```

## 4. Kiểm thử tự động

```bash
python -m unittest discover -s tests -v
```
