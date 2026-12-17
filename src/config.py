"""
Cấu hình trung tâm cho toàn bộ dự án Study Focus & Drowsiness Detection.

Tất cả các Notebook (01 -> 05), module huấn luyện và ứng dụng Web FastAPI
đều dùng chung các hằng số đường dẫn, kích thước ảnh và ngưỡng cảnh báo tại đây
để đảm bảo tính đồng nhất giữa 3 thành viên.
"""

from pathlib import Path

# ==============================================================================
# 1. ĐƯỜNG DẪN THƯ MỤC CHUẨN
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_CSV = DATA_DIR / "splits.csv"
TABULAR_DIR = DATA_DIR / "tabular"
TABULAR_CSV = TABULAR_DIR / "features.csv"
IMAGES_RGB_DIR = DATA_DIR / "images_rgb"
IMAGES_ALIGNED_DIR = DATA_DIR / "images_aligned"
SAMPLES_RAW_DIR = DATA_DIR / "samples_raw"

MODEL_DIR = PROJECT_ROOT / "saved_models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Đảm bảo các thư mục chính tồn tại khi import config
for _dir in (DATA_DIR, TABULAR_DIR, IMAGES_RGB_DIR, IMAGES_ALIGNED_DIR, SAMPLES_RAW_DIR, MODEL_DIR, REPORT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. ĐƯỜNG DẪN FILE TRỌNG SỐ CỦA 3 THÀNH VIÊN
# ==============================================================================
MEMBER1_MODEL_PATH = MODEL_DIR / "member1_xgb.joblib"
MEMBER2_MODEL_PATH = MODEL_DIR / "member2_yolo.pt"
MEMBER3_MODEL_PATH = MODEL_DIR / "member3_ddamfn.pt"

# Trọng số khởi tạo cho DDAMFN: checkpoint DDAMFN++ chính thức (nhận diện biểu cảm khuôn mặt),
# trích từ https://github.com/SainingZhang/DDAMFN. Chỉ dùng khi huấn luyện lại, không cần cho Web App.
PRETRAINED_DIR = MODEL_DIR / "pretrained"
DDAMFN_PRETRAINED_PATH = PRETRAINED_DIR / "ddamfn_affectnet8.pth"

# ==============================================================================
# 3. THÔNG SỐ DỮ LIỆU & TIỀN XỬ LÝ
# ==============================================================================
RANDOM_SEED = 42

# Tỷ lệ chia tập cố định (tổng = 1.0)
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# Ánh xạ nhãn chuẩn trên toàn hệ thống
# 0: Tỉnh táo (Non-Drowsy / Alert), 1: Buồn ngủ (Drowsy)
CLASS_FOLDER_NAMES = {
    0: "0_alert",
    1: "1_drowsy",
}

CLASS_DISPLAY_NAMES = {
    0: "Tỉnh táo (Alert)",
    1: "Buồn ngủ (Drowsy)",
}

# Danh sách 7 đặc trưng hình học cho Thành viên 1 (Tabular / XGBoost)
FEATURE_COLUMNS = [
    "EAR_left",
    "EAR_right",
    "EAR_avg",
    "MAR",
    "Pitch",
    "Yaw",
    "Roll",
]

# Kích thước ảnh chuẩn cho Thành viên 2 (YOLO11n-cls) và Thành viên 3 (DDAMFN)
YOLO_IMG_SIZE = 224
DDAMFN_IMG_SIZE = 112

# Hệ số chuẩn hóa ImageNet dùng cho DDAMFN (PyTorch)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ==============================================================================
# 4. NGƯỠNG CẢNH BÁO REAL-TIME (WEB APP)
# ==============================================================================
DROWSY_PROB_THRESHOLD = 0.50       # Ngưỡng xác suất buồn ngủ (0.0 -> 1.0)
DEFAULT_ALERT_SECONDS = 2.0        # Thời gian buồn ngủ liên tục để kích hoạt cảnh báo
FACE_CROP_MARGIN = 0.20            # Mở rộng khung crop khuôn mặt thêm 20% để giữ trọn cằm/trán
MAR_YAWN_THRESHOLD = 0.20          # Ngưỡng MAR (viền môi trong) kích hoạt phát hiện ngáp
MAR_YAWN_RESET_THRESHOLD = 0.12    # Ngưỡng hồi trễ (hysteresis) kết thúc 1 lần ngáp
