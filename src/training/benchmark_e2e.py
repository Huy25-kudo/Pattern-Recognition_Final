"""
Benchmark tốc độ End-to-End công bằng trên CÙNG phần cứng & CÙNG tập ảnh gốc Test cho cả 3 mô hình:
  1. Member 1 — XGBoost     : MediaPipe FaceMesh -> TabularPreprocessor -> XGBDrowsinessWrapper
  2. Member 2 — YOLO11n-cls : OpenCV YuNet -> YOLOPreprocessor (Roll + 4-Grid) -> YOLODrowsinessWrapper
  3. Member 3 — DDAMFN      : MediaPipe FaceMesh -> DDAMFNPreprocessor (ArcFace 112) -> DDAMFNWrapper

Đo tách bạch:
  - `preprocess_ms` : Thời gian phát hiện mặt & tiền xử lý riêng của từng mô hình
  - `infer_only_ms` : Thời gian suy luận thuần túy của mô hình
  - `e2e_latency_ms`: Tổng thời gian End-to-End cho 1 khung hình gốc BGR -> xác suất buồn ngủ
  - `e2e_fps`       : Throughput End-to-End thực tế (1000 / e2e_latency_ms)

Kết quả được lưu vào `reports/benchmarks/e2e_benchmark.json` (không lẫn vào `reports/*.json`)
và tùy chọn cập nhật trường `extra.e2e_benchmark` vào từng báo cáo của 3 mô hình.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import (
    MEMBER1_MODEL_PATH,
    MEMBER2_MODEL_PATH,
    MEMBER3_MODEL_PATH,
    REPORT_DIR,
    SAMPLES_RAW_DIR,
    SPLITS_CSV,
)
from src.models.ddamfn_wrapper import DDAMFNWrapper
from src.models.xgb_wrapper import XGBDrowsinessWrapper
from src.models.yolo_wrapper import YOLODrowsinessWrapper
from src.preprocessing import (
    DDAMFNPreprocessor,
    FaceLandmarkExtractor,
    TabularPreprocessor,
    YOLOPreprocessor,
)


def _load_benchmark_frames(num_frames: int = 120) -> List[np.ndarray]:
    """Đọc đều `num_frames` ảnh gốc từ tập Test trong `data/splits.csv` (fallback `data/samples_raw/`)."""
    paths: List[Path] = []
    if SPLITS_CSV.exists():
        df = pd.read_csv(SPLITS_CSV)
        test_df = df[df["split"] == "test"] if "split" in df.columns else df
        raw_list = test_df["image_path"].astype(str).tolist()
        if raw_list:
            idxs = np.linspace(0, len(raw_list) - 1, min(num_frames * 2, len(raw_list)), dtype=int)
            for idx in idxs:
                p = Path(raw_list[int(idx)])
                if p.exists():
                    paths.append(p)
                if len(paths) >= num_frames:
                    break

    if not paths and SAMPLES_RAW_DIR.exists():
        paths = sorted(p for p in SAMPLES_RAW_DIR.rglob("*.jpg") if p.is_file())

    frames: List[np.ndarray] = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is not None:
            frames.append(im)
        if len(frames) >= num_frames:
            break
    return frames


def _summarize(times_ms: List[float], warmup: int = 5) -> Dict[str, float]:
    arr = np.asarray(times_ms[warmup:] if len(times_ms) > warmup * 2 else times_ms, dtype=float)
    if arr.size == 0:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _sync_device(device_str: str) -> None:
    if device_str != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_e2e_benchmark(
    num_frames: int = 100,
    device: Optional[str] = None,
    update_model_reports: bool = True,
) -> Dict[str, Any]:
    """Chạy benchmark End-to-End đồng bộ trên cùng phần cứng cho cả 3 mô hình."""
    frames = _load_benchmark_frames(num_frames=num_frames)
    if not frames:
        raise RuntimeError("Không tìm thấy ảnh gốc nào để chạy benchmark End-to-End.")

    target_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    device_label = (
        f"CUDA ({torch.cuda.get_device_name(0)})"
        if target_device != "cpu" and torch.cuda.is_available()
        else f"CPU ({platform.processor() or platform.machine() or 'CPU'})"
    )

    results: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "num_frames": len(frames),
        "device": target_device,
        "device_label": device_label,
        "models": {},
    }

    # 1. Member 1 — XGBoost (MediaPipe FaceMesh + TabularPreprocessor + XGBoost)
    if MEMBER1_MODEL_PATH.exists():
        xgb_model = XGBDrowsinessWrapper(model_path=MEMBER1_MODEL_PATH)
        tab_prep = TabularPreprocessor()
        prep_ms: List[float] = []
        inf_ms: List[float] = []
        e2e_ms: List[float] = []
        with FaceLandmarkExtractor(static_image_mode=True, min_detection_confidence=0.5) as ext:
            for bgr in frames:
                t0 = time.perf_counter()
                pts = ext.extract(bgr)
                if pts is None:
                    continue
                tab_out = tab_prep.transform(bgr, pts)
                t1 = time.perf_counter()
                _ = xgb_model.predict_drowsy_prob({"face_detected": True, **tab_out})
                t2 = time.perf_counter()
                prep_ms.append((t1 - t0) * 1000.0)
                inf_ms.append((t2 - t1) * 1000.0)
                e2e_ms.append((t2 - t0) * 1000.0)
        e2e_sum = _summarize(e2e_ms)
        results["models"]["member1_xgboost"] = {
            "report_file": "member1_xgboost_report.json",
            "pipeline": "MediaPipe FaceMesh -> TabularPreprocessor -> XGBoost",
            "device": "cpu",
            "preprocess": _summarize(prep_ms),
            "infer_only": _summarize(inf_ms),
            "e2e": e2e_sum,
            "e2e_fps": round(1000.0 / max(e2e_sum["mean_ms"], 1e-6), 2),
        }

    # 2. Member 2 — YOLO11n-cls (OpenCV YuNet + Roll + 4-Grid Gray Z-Score + YOLO11n-cls)
    if MEMBER2_MODEL_PATH.exists():
        yolo_model = YOLODrowsinessWrapper(model_path=MEMBER2_MODEL_PATH, enable_pose_eye_calibration=False)
        yolo_prep = YOLOPreprocessor(use_yunet=True, use_multi_roi=True, use_eye_mouth_gray=True)
        prep_ms = []
        inf_ms = []
        e2e_ms = []
        for bgr in frames:
            t0 = time.perf_counter()
            yolo_out = yolo_prep.transform_from_image(bgr)
            if yolo_out is None:
                continue
            t1 = time.perf_counter()
            _ = yolo_model.predict_drowsy_prob({"face_detected": True, "face_rgb": yolo_out["face_rgb"]})
            _sync_device(target_device)
            t2 = time.perf_counter()
            prep_ms.append((t1 - t0) * 1000.0)
            inf_ms.append((t2 - t1) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)
        e2e_sum = _summarize(e2e_ms)
        results["models"]["member2_yolo11n"] = {
            "report_file": "member2_yolo11n_report.json",
            "pipeline": "OpenCV YuNet -> YOLOPreprocessor (4-Grid Gray) -> YOLO11n-cls (TTA)",
            "device": target_device,
            "preprocess": _summarize(prep_ms),
            "infer_only": _summarize(inf_ms),
            "e2e": e2e_sum,
            "e2e_fps": round(1000.0 / max(e2e_sum["mean_ms"], 1e-6), 2),
        }

    # 3. Member 3 — DDAMFN (MediaPipe FaceMesh + ArcFace 112x112 + DDAMFN)
    if MEMBER3_MODEL_PATH.exists():
        ddamfn_model = DDAMFNWrapper(model_path=MEMBER3_MODEL_PATH, device=target_device)
        ddamfn_prep = DDAMFNPreprocessor()
        prep_ms = []
        inf_ms = []
        e2e_ms = []
        with FaceLandmarkExtractor(static_image_mode=True, min_detection_confidence=0.5) as ext:
            for bgr in frames:
                t0 = time.perf_counter()
                pts = ext.extract(bgr)
                if pts is None:
                    continue
                dd_out = ddamfn_prep.transform(bgr, pts)
                t1 = time.perf_counter()
                _ = ddamfn_model.predict_drowsy_prob({"face_detected": True, "aligned_face": dd_out["aligned_face"]})
                _sync_device(target_device)
                t2 = time.perf_counter()
                prep_ms.append((t1 - t0) * 1000.0)
                inf_ms.append((t2 - t1) * 1000.0)
                e2e_ms.append((t2 - t0) * 1000.0)
        e2e_sum = _summarize(e2e_ms)
        results["models"]["member3_ddamfn"] = {
            "report_file": "member3_ddamfn_report.json",
            "pipeline": "MediaPipe FaceMesh -> DDAMFNPreprocessor (ArcFace 112) -> DDAMFN",
            "device": target_device,
            "preprocess": _summarize(prep_ms),
            "infer_only": _summarize(inf_ms),
            "e2e": e2e_sum,
            "e2e_fps": round(1000.0 / max(e2e_sum["mean_ms"], 1e-6), 2),
        }

    # Lưu bản tổng hợp trong thư mục con (không lẫn vào reports/*.json của 3 mô hình)
    bench_path = REPORT_DIR / "benchmarks" / "e2e_benchmark.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if update_model_reports:
        for entry in results["models"].values():
            rp = REPORT_DIR / entry["report_file"]
            if not rp.exists():
                continue
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
                extra = data.setdefault("extra", {})
                extra["e2e_benchmark"] = {
                    "pipeline": entry["pipeline"],
                    "device": entry["device"],
                    "device_label": device_label,
                    "num_frames": len(frames),
                    "preprocess_ms": entry["preprocess"]["mean_ms"],
                    "infer_only_ms": entry["infer_only"]["mean_ms"],
                    "e2e_latency_ms": entry["e2e"]["mean_ms"],
                    "e2e_p95_ms": entry["e2e"]["p95_ms"],
                    "e2e_fps": entry["e2e_fps"],
                }
                rp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark End-to-End latency & FPS cho cả 3 mô hình.")
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--device", type=str, default=None, help="cpu | cuda")
    parser.add_argument("--no-update-reports", action="store_true")
    args = parser.parse_args()

    res = run_e2e_benchmark(
        num_frames=args.num_frames,
        device=args.device,
        update_model_reports=not args.no_update_reports,
    )
    print("=" * 80)
    print(f"END-TO-END BENCHMARK ({res['num_frames']} frames | {res['device_label']})")
    print("=" * 80)
    for k, v in res["models"].items():
        print(
            f"  {k:18s} | prep={v['preprocess']['mean_ms']:6.2f} ms | "
            f"infer={v['infer_only']['mean_ms']:6.2f} ms | "
            f"E2E={v['e2e']['mean_ms']:6.2f} ms (~{v['e2e_fps']:5.1f} FPS)"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
