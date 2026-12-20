"""
Pydantic v2 Request & Response Schemas cho Project 1 (FastAPI REST API).

Mọi endpoint đều nhận dữ liệu mẫu (sample) chuẩn hóa và trả về JSON data có cấu trúc rõ ràng,
tự động sinh tài liệu tương tác Swagger UI tại /docs và ReDoc tại /redoc.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import DEFAULT_ALERT_SECONDS, DROWSY_PROB_THRESHOLD

ModelIdType = Literal["xgb", "yolo", "ddamfn"]
InferenceModeType = Literal["ml_model", "heuristic_ear_mar_fallback", "no_face", "unavailable"]


# ==============================================================================
# 1. SYSTEM & MODEL CATALOG SCHEMAS
# ==============================================================================
class ApiInfoResponse(BaseModel):
    """Thông tin tổng quan về REST API (GET /)."""

    project: str = Field(..., description="Tên dự án Backend API")
    version: str = Field(..., description="Phiên bản API")
    mode: str = Field(default="backend-only-json", description="Chế độ triển khai không kèm UI")
    docs_url: str = Field(default="/docs", description="Đường dẫn Swagger UI để kiểm thử API")
    redoc_url: str = Field(default="/redoc", description="Đường dẫn ReDoc")
    endpoints: Dict[str, str] = Field(..., description="Danh sách các endpoint chính")


class HealthResponse(BaseModel):
    """Trạng thái hoạt động của Backend Service (GET /health)."""

    status: Literal["ok", "degraded"] = Field(..., description="Trạng thái dịch vụ")
    face_processor_ready: bool = Field(..., description="Trạng thái MediaPipe Face Mesh")
    loaded_models_count: int = Field(..., ge=0, description="Số lượng mô hình đã nạp thành công")
    available_model_ids: List[str] = Field(default_factory=list, description="Danh sách ID mô hình sẵn sàng")
    default_model_id: Optional[str] = Field(default=None, description="Mô hình mặc định đang kích hoạt")


class ModelStatusItem(BaseModel):
    """Thông tin trạng thái của 1 mô hình trong thư mục saved_models/."""

    id: str = Field(..., description="Mã định danh mô hình (xgb | yolo | ddamfn)")
    label: str = Field(..., description="Tên đầy đủ mô hình")
    short_name: str = Field(..., description="Tên viết tắt")
    input_type: str = Field(..., description="Loại dữ liệu đầu vào của mô hình")
    file_name: str = Field(..., description="Tên file trọng số trong saved_models/")
    available: bool = Field(..., description="True nếu đã nạp trọng số thành công")
    status: str = Field(..., description="Mô tả trạng thái nạp")


class ModelCatalogResponse(BaseModel):
    """Danh mục 3 mô hình Plug-and-Play (GET /api/v1/models)."""

    models: List[ModelStatusItem]
    default_model_id: Optional[str] = None
    threshold: float = Field(default=DROWSY_PROB_THRESHOLD, ge=0.0, le=1.0)
    default_alert_seconds: float = Field(default=DEFAULT_ALERT_SECONDS, gt=0.0)


# ==============================================================================
# 2. INPUT SAMPLE SCHEMAS (REQUESTS)
# ==============================================================================
class FeatureSampleRequest(BaseModel):
    """
    Mẫu dữ liệu dạng bảng 7 đặc trưng hình học khuôn mặt (Input cho Thành viên 1 — XGBoost).

    Nếu không truyền `EAR_avg`, API sẽ tự động tính trung bình `(EAR_left + EAR_right) / 2`.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "EAR_left": 0.16,
                    "EAR_right": 0.17,
                    "EAR_avg": 0.165,
                    "MAR": 0.28,
                    "Pitch": 14.5,
                    "Yaw": -2.0,
                    "Roll": 1.2,
                    "threshold": 0.5,
                    "allow_heuristic_fallback": True,
                }
            ]
        }
    )

    EAR_left: float = Field(..., ge=0.0, le=1.5, description="Eye Aspect Ratio mắt trái")
    EAR_right: float = Field(..., ge=0.0, le=1.5, description="Eye Aspect Ratio mắt phải")
    EAR_avg: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.5,
        description="EAR trung bình 2 mắt (tự tính nếu bỏ trống)",
    )
    MAR: float = Field(..., ge=0.0, le=2.5, description="Mouth Aspect Ratio (tỷ lệ mở miệng)")
    Pitch: float = Field(default=0.0, ge=-180.0, le=180.0, description="Góc cúi/ngửa đầu (độ)")
    Yaw: float = Field(default=0.0, ge=-180.0, le=180.0, description="Góc quay trái/phải (độ)")
    Roll: float = Field(default=0.0, ge=-180.0, le=180.0, description="Góc nghiêng đầu (độ)")
    threshold: float = Field(
        default=DROWSY_PROB_THRESHOLD,
        ge=0.05,
        le=0.95,
        description="Ngưỡng xác suất phân loại Buồn ngủ",
    )
    allow_heuristic_fallback: bool = Field(
        default=True,
        description="Cho phép ước lượng tạm bằng quy tắc EAR/MAR nếu chưa có file member1_xgb.joblib",
    )

    @model_validator(mode="after")
    def compute_default_ear_avg(self) -> "FeatureSampleRequest":
        if self.EAR_avg is None:
            self.EAR_avg = round((self.EAR_left + self.EAR_right) / 2.0, 4)
        return self


class Base64ImageRequest(BaseModel):
    """Mẫu đầu vào ảnh khuôn mặt mã hóa Base64 (Input JSON cho REST API)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD...",
                    "model_id": "xgb",
                    "threshold": 0.5,
                    "allow_heuristic_fallback": True,
                }
            ]
        }
    )

    image: str = Field(..., min_length=16, description="Chuỗi ảnh Base64 hoặc Data URL (JPEG/PNG)")
    model_id: Optional[ModelIdType] = Field(
        default=None,
        description="ID mô hình muốn dùng (xgb | yolo | ddamfn). Bỏ trống để dùng mặc định.",
    )
    threshold: float = Field(
        default=DROWSY_PROB_THRESHOLD,
        ge=0.05,
        le=0.95,
        description="Ngưỡng xác suất phân loại Buồn ngủ",
    )
    allow_heuristic_fallback: bool = Field(
        default=True,
        description="Nếu chưa có file trọng số trong saved_models/, dùng ước lượng EAR/MAR tạm thời",
    )
    include_visualizations: bool = Field(
        default=False,
        description="Trả kèm ảnh quét khuôn mặt và ảnh đầu vào thực tế của mô hình (Data URL base64)",
    )


# ==============================================================================
# 3. PREDICTION OUTPUT SCHEMAS (JSON RESPONSES)
# ==============================================================================
class FaceMetrics(BaseModel):
    """Các đặc trưng sinh trắc học trích xuất bởi MediaPipe Face Mesh."""

    ear_left: float = Field(default=0.0, description="Eye Aspect Ratio mắt trái")
    ear_right: float = Field(default=0.0, description="Eye Aspect Ratio mắt phải")
    ear_avg: float = Field(default=0.0, description="Eye Aspect Ratio trung bình")
    mar: float = Field(default=0.0, description="Mouth Aspect Ratio (ngáp)")
    pitch: float = Field(default=0.0, description="Góc cúi/ngửa đầu (độ)")
    yaw: float = Field(default=0.0, description="Góc quay đầu trái/phải (độ)")
    roll: float = Field(default=0.0, description="Góc nghiêng đầu (độ)")
    bbox: Optional[List[float]] = Field(
        default=None,
        description="Khung khuôn mặt chuẩn hóa [x1, y1, x2, y2] trong khoảng [0, 1]",
    )
    eye_state: str = Field(default="Unknown", description="Nhận định nhanh trạng thái mắt từ EAR")
    yawn_detected: bool = Field(default=False, description="True nếu MAR viền môi trong vượt ngưỡng ngáp (>= 0.20)")


class PreprocessingVizItem(BaseModel):
    """Ảnh minh họa cách mô hình quét khuôn mặt và dữ liệu đầu vào thực tế (Data URL base64)."""

    model_id: str
    title: str
    scan_image: Optional[str] = Field(
        default=None,
        description="Ảnh quét khuôn mặt kèm khung/landmarks/ROI (JPEG Data URL)",
    )
    scan_caption: Optional[str] = None
    model_input_image: Optional[str] = Field(
        default=None,
        description="Ảnh thực tế nạp vào mô hình (PNG Data URL; None với XGBoost dạng bảng)",
    )
    model_input_caption: Optional[str] = None
    extra_info: Optional[str] = None


class PredictionResponse(BaseModel):
    """Kết quả dự đoán chuẩn JSON cho 1 mẫu đầu vào (Ảnh hoặc Vector đặc trưng)."""

    face_detected: bool = Field(..., description="Có phát hiện khuôn mặt hợp lệ hay không")
    prediction_class: Optional[int] = Field(
        default=None,
        description="Nhãn dự đoán: 0 = Tỉnh táo (Alert), 1 = Buồn ngủ (Drowsy), null nếu không thấy mặt",
    )
    prediction_label: str = Field(..., description="Nhãn hiển thị dễ đọc")
    drowsy_prob: float = Field(..., ge=0.0, le=1.0, description="Xác suất lớp 1 (Buồn ngủ)")
    alert_prob: float = Field(..., ge=0.0, le=1.0, description="Xác suất lớp 0 (Tỉnh táo)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Độ tin cậy của nhãn được chọn")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Ngưỡng phân loại áp dụng")
    model_id: Optional[str] = Field(default=None, description="ID mô hình thực tế đã chạy")
    model_name: str = Field(..., description="Tên mô hình thực tế đã chạy")
    model_ready: bool = Field(..., description="True nếu dùng trọng số ML đã huấn luyện trong saved_models/")
    inference_mode: InferenceModeType = Field(
        ...,
        description="Nguồn suy luận: ml_model | heuristic_ear_mar_fallback | no_face | unavailable",
    )
    latency_ms: float = Field(..., ge=0.0, description="Tổng thời gian xử lý + suy luận (ms)")
    metrics: FaceMetrics = Field(..., description="Các chỉ số EAR, MAR, Head Pose & Bounding Box")
    warning: Optional[str] = Field(default=None, description="Cảnh báo bổ sung (nếu có)")
    preprocessing_viz: Optional[PreprocessingVizItem] = Field(
        default=None,
        description="Ảnh minh họa quá trình quét & ảnh đầu vào thực tế của mô hình (khi bật include_visualizations)",
    )


class SingleModelCompareItem(BaseModel):
    """Kết quả của 1 mô hình trong API so sánh nhiều mô hình trên cùng 1 ảnh mẫu."""

    model_id: str
    model_name: str
    available: bool
    status: str
    prediction_class: Optional[int] = None
    prediction_label: str
    drowsy_prob: Optional[float] = None
    alert_prob: Optional[float] = None
    latency_ms: Optional[float] = None


class ComparePredictionResponse(BaseModel):
    """Kết quả chạy đồng thời cả 3 mô hình (XGBoost, YOLO11n-cls, DDAMFN) trên cùng 1 mẫu ảnh."""

    face_detected: bool
    threshold: float
    preprocessing_ms: float
    metrics: FaceMetrics
    results: List[SingleModelCompareItem]
    consensus_label: str = Field(..., description="Kết luận đa số từ các mô hình sẵn sàng")
    warning: Optional[str] = None
    preprocessing_viz: Optional[List[PreprocessingVizItem]] = Field(
        default=None,
        description="Danh sách ảnh minh họa quá trình quét & đầu vào của cả 3 mô hình",
    )


# ==============================================================================
# 4. EVALUATION REPORTS SCHEMAS (TỪ NOTEBOOK PROJECT 3 -> reports/*.json)
# ==============================================================================
class ReportSummaryItem(BaseModel):
    """Báo cáo đánh giá 1 mô hình trên tập Test (đọc từ reports/*.json)."""

    model_name: str
    file_name: str
    timestamp: Optional[str] = None
    num_test_samples: Optional[int] = None
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    roc_auc: Optional[float] = None
    latency_ms: Optional[float] = None
    fps: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    extra: Optional[Dict[str, Any]] = None


class ReportsResponse(BaseModel):
    """Tổng hợp toàn bộ báo cáo đánh giá mô hình trong thư mục reports/."""

    count: int
    reports: List[ReportSummaryItem]
