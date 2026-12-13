"""
================================================================================
[HƯỚNG DẪN THÀNH VIÊN PHỤ TRÁCH MODEL 1 — XGBOOST (NHẸ NHẤT — CHẠY CPU)]
================================================================================
1. Điều kiện trước khi chạy:
   - Đã có file `data/tabular/features.csv` (từ Bước 0: `01_prepare_data.ipynb`).
2. Những chỗ thành viên ĐƯỢC PHÉP tùy chỉnh để nâng cao F1-Score / Recall:
   - Trong `build_xgb_pipeline()`: chỉnh `n_estimators`, `max_depth`, `learning_rate`,
     `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda`.
   - Có thể thử thêm kỹ thuật chọn ngưỡng (`threshold`) trên tập `val`.
3. Những chỗ KHÔNG ĐƯỢC ĐỔI (để Backend & Frontend nạp nóng tự động):
   - Tên 7 cột đặc trưng `FEATURE_COLUMNS` trong `src/config.py`.
   - Đường dẫn file xuất ra:
       + Trọng số: `saved_models/member1_xgb.joblib`
       + Báo cáo : `reports/member1_xgboost_report.json`
4. Cách chạy:
   - Cách A (khuyên dùng — có biểu đồ minh họa): mở `notebooks/02_train_member1_xgb.ipynb` và Run All.
   - Cách B (chạy nhanh qua terminal từ thư mục gốc):
       python -m src.training.train_xgb --n-estimators 300 --max-depth 6 --lr 0.05
5. Sản phẩm cần nộp lại cho nhóm trưởng:
   - `saved_models/member1_xgb.joblib` và `reports/member1_xgboost_report.json`.
================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CLASS_DISPLAY_NAMES,
    FEATURE_COLUMNS,
    MEMBER1_MODEL_PATH,
    RANDOM_SEED,
)
from src.data_loader import load_tabular
from src.utils import save_report, set_seed


def build_xgb_pipeline(
    scale_pos_weight: float = 1.0,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    min_child_weight: int = 3,
    reg_lambda: float = 1.0,
    seed: int = RANDOM_SEED,
) -> Pipeline:
    """Khởi tạo Pipeline chuẩn hóa StandardScaler + XGBClassifier cho Model 1."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    min_child_weight=min_child_weight,
                    reg_lambda=reg_lambda,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_xgboost_model(
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    min_child_weight: int = 3,
    reg_lambda: float = 1.0,
    threshold: float = 0.5,
    output_path: Path = MEMBER1_MODEL_PATH,
    csv_path: Optional[Path] = None,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Huấn luyện đầy đủ mô hình XGBoost, đánh giá trên tập Test, đo single-sample latency,
    lưu trọng số `.joblib` và xuất báo cáo JSON vào `reports/`.
    """
    set_seed(seed)
    splits = load_tabular(csv_path=csv_path)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    pipeline = build_xgb_pipeline(
        scale_pos_weight=scale_pos_weight,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        seed=seed,
    )
    pipeline.fit(X_train, y_train)
    val_acc = float(pipeline.score(X_val, y_val))

    # Đánh giá trên tập Test
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
    )

    # Lưu mô hình
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    # Đo latency 1 mẫu (giống real-time REST/WebSocket)
    n_bench = min(500, len(X_test))
    sample_rows = [X_test.iloc[[i]] for i in range(n_bench)]
    _ = pipeline.predict_proba(sample_rows[0])

    t0 = time.perf_counter()
    for row_df in sample_rows:
        _ = pipeline.predict_proba(row_df)
    avg_latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_bench, 1)

    model_size_mb = output_path.stat().st_size / (1024 * 1024)
    report = save_report(
        model_name="Member1_XGBoost",
        y_true=y_test,
        y_pred=y_pred,
        latency_ms=avg_latency_ms,
        y_prob=y_prob,
        extra_metrics={"model_size_mb": round(model_size_mb, 3), "val_accuracy": round(val_acc, 4)},
    )

    importances = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "Importance": pipeline.named_steps["xgb"].feature_importances_}
    ).sort_values("Importance", ascending=True)

    return {
        "pipeline": pipeline,
        "val_accuracy": val_acc,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "classification_report": cls_report_text,
        "feature_importances": importances,
        "model_path": output_path,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Model 1 — XGBoost (Tabular EAR/MAR/Head Pose)")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()

    res = train_xgboost_model(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
    )
    print(res["classification_report"])


if __name__ == "__main__":
    main()
