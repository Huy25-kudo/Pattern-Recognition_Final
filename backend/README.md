# Project 1 — Backend REST API (No UI, Python / FastAPI)

Triển khai các mô hình phát hiện buồn ngủ đã huấn luyện (**XGBoost**, **YOLO11n-cls**, **DDAMFN**) thành dịch vụ **REST API thuần JSON (không kèm giao diện UI)** theo kiến trúc tham khảo từ *Building Data Science Applications with FastAPI*.

- **Input:** Mẫu dữ liệu (`sample`): ảnh khuôn mặt (multipart file hoặc Base64) hoặc vector 7 đặc trưng hình học dạng bảng (`EAR_left`, `EAR_right`, `EAR_avg`, `MAR`, `Pitch`, `Yaw`, `Roll`).
- **Output:** Dữ liệu **JSON** chuẩn hóa bằng Pydantic v2.

## 1. Cấu trúc module

```text
backend/
├── main.py             # FastAPI app, lifespan (load/cleanup), CORS, Swagger /docs
├── schemas.py          # Pydantic v2 Request / Response schemas + OpenAPI examples
├── dependencies.py     # FastAPI Dependency Injection (get_model_service)
├── model_service.py    # Plug-and-Play ModelManager + MediaPipe FaceProcessor
└── routers/
    ├── health.py       # GET /, GET /health
    ├── models.py       # GET /api/v1/models, POST /api/v1/models/reload, GET /api/v1/reports
    ├── predict.py      # POST /api/v1/predict/image, /image-base64, /features, /compare
    └── realtime.py     # WS /ws/detect (streaming real-time cho Project 2)
```

## 2. Khởi chạy Backend API

Đứng tại thư mục gốc `drowsiness_project/`:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Thông tin API (JSON): `http://127.0.0.1:8000/`
- Tài liệu Swagger UI tương tác: `http://127.0.0.1:8000/docs`
- Tài liệu ReDoc: `http://127.0.0.1:8000/redoc`

## 3. Ví dụ gọi REST API

### A. Dự đoán từ mẫu bảng 7 đặc trưng (`POST /api/v1/predict/features`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/features" \
  -H "Content-Type: application/json" \
  -d '{
    "EAR_left": 0.15,
    "EAR_right": 0.16,
    "MAR": 0.65,
    "Pitch": 16.0,
    "Yaw": -1.5,
    "Roll": 2.0,
    "threshold": 0.5
  }'
```

### B. Dự đoán từ file ảnh mẫu (`POST /api/v1/predict/image`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/image" \
  -F "file=@sample_face.jpg" \
  -F "model_id=yolo" \
  -F "threshold=0.5"
```

### C. So sánh đồng thời cả 3 mô hình trên 1 ảnh (`POST /api/v1/predict/compare`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict/compare" \
  -F "file=@sample_face.jpg" \
  -F "threshold=0.5"
```
