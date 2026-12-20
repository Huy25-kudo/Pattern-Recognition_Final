"""
Bộ kiểm thử tự động cho Project 1 (FastAPI REST API — No UI),
Project 2 (Frontend files) và Project 3 (Notebooks).

Chạy:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import unittest

import cv2
from fastapi.testclient import TestClient
import nbformat
import numpy as np

from backend.main import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_jpeg_bytes() -> bytes:
    img = np.full((224, 224, 3), 160, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestProject1BackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_root_returns_json_api_info_no_ui(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("application/json", resp.headers.get("content-type", ""))
        data = resp.json()
        self.assertEqual(data["mode"], "backend-only-json")
        self.assertIn("predict_image_upload", data["endpoints"])
        self.assertIn("predict_features", data["endpoints"])

    def test_health_and_cors_headers(self) -> None:
        resp = self.client.get("/health", headers={"Origin": "http://127.0.0.1:3000"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")
        data = resp.json()
        self.assertIn(data["status"], ("ok", "degraded"))
        self.assertTrue(data["face_processor_ready"])

    def test_models_catalog_and_reload(self) -> None:
        resp = self.client.get("/api/v1/models")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        ids = [m["id"] for m in data["models"]]
        self.assertEqual(ids, ["xgb", "yolo", "ddamfn"])

        reload_resp = self.client.post("/api/v1/models/reload")
        self.assertEqual(reload_resp.status_code, 200)
        self.assertEqual(len(reload_resp.json()["models"]), 3)

    def test_reports_endpoint(self) -> None:
        resp = self.client.get("/api/v1/reports")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("count", data)
        self.assertIsInstance(data["reports"], list)

    def test_predict_features_alert_vs_drowsy(self) -> None:
        alert_payload = {
            "EAR_left": 0.31,
            "EAR_right": 0.32,
            "MAR": 0.01,
            "Pitch": 1.0,
            "Yaw": 0.0,
            "Roll": 0.0,
            "threshold": 0.5,
            "allow_heuristic_fallback": True,
        }
        r_alert = self.client.post("/api/v1/predict/features", json=alert_payload)
        self.assertEqual(r_alert.status_code, 200)
        d_alert = r_alert.json()
        self.assertTrue(d_alert["face_detected"])
        self.assertFalse(d_alert["metrics"]["yawn_detected"])
        self.assertEqual(d_alert["prediction_class"], 0)
        self.assertAlmostEqual(d_alert["drowsy_prob"] + d_alert["alert_prob"], 1.0, places=3)

        drowsy_payload = {
            "EAR_left": 0.13,
            "EAR_right": 0.14,
            "MAR": 0.28,
            "Pitch": 22.0,
            "Yaw": -2.0,
            "Roll": 4.0,
            "threshold": 0.5,
            "allow_heuristic_fallback": True,
        }
        r_drowsy = self.client.post("/api/v1/predict/features", json=drowsy_payload)
        self.assertEqual(r_drowsy.status_code, 200)
        d_drowsy = r_drowsy.json()
        self.assertTrue(d_drowsy["metrics"]["yawn_detected"])
        self.assertEqual(d_drowsy["prediction_class"], 1)
        self.assertGreater(d_drowsy["drowsy_prob"], d_alert["drowsy_prob"])

    def test_predict_image_base64_rejects_oversized_payload(self) -> None:
        oversized_b64 = "data:image/jpeg;base64," + ("A" * (14 * 1024 * 1024))
        resp = self.client.post(
            "/api/v1/predict/image-base64",
            json={"image": oversized_b64, "threshold": 0.5},
        )
        self.assertEqual(resp.status_code, 413)

    def test_predict_features_validation_error(self) -> None:
        bad_payload = {"EAR_left": -5.0, "EAR_right": 0.3, "MAR": 0.2}
        resp = self.client.post("/api/v1/predict/features", json=bad_payload)
        self.assertEqual(resp.status_code, 422)

    def test_predict_image_upload_and_base64_and_compare(self) -> None:
        img_bytes = _make_sample_jpeg_bytes()

        r_up = self.client.post(
            "/api/v1/predict/image",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            data={"threshold": "0.5", "allow_heuristic_fallback": "true"},
        )
        self.assertEqual(r_up.status_code, 200)
        d_up = r_up.json()
        self.assertIn("face_detected", d_up)
        self.assertIn("drowsy_prob", d_up)
        self.assertIn("metrics", d_up)

        b64_str = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
        r_b64 = self.client.post(
            "/api/v1/predict/image-base64",
            json={"image": b64_str, "threshold": 0.5},
        )
        self.assertEqual(r_b64.status_code, 200)
        self.assertIn("latency_ms", r_b64.json())

        r_cmp = self.client.post(
            "/api/v1/predict/compare",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            data={"threshold": "0.5"},
        )
        self.assertEqual(r_cmp.status_code, 200)
        d_cmp = r_cmp.json()
        self.assertEqual(len(d_cmp["results"]), 3)
        self.assertIn("consensus_label", d_cmp)
        self.assertIsNone(d_cmp.get("preprocessing_viz"))

        # Khi bật include_visualizations=true trên ảnh không thấy mặt vẫn trả 200 an toàn
        r_viz = self.client.post(
            "/api/v1/predict/image",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            data={"threshold": "0.5", "include_visualizations": "true"},
        )
        self.assertEqual(r_viz.status_code, 200)
        self.assertIsNone(r_viz.json().get("preprocessing_viz"))

    def test_build_preprocessing_viz_all_models(self) -> None:
        from backend.model_service import build_preprocessing_viz

        dummy_bgr = np.full((300, 300, 3), 140, dtype=np.uint8)
        dummy_pts = np.zeros((468, 2), dtype=np.float32)
        dummy_pts[:, 0] = np.linspace(80, 220, 468)
        dummy_pts[:, 1] = np.linspace(80, 220, 468)
        dummy_5pts = np.array(
            [[100, 120], [180, 120], [140, 160], [115, 200], [165, 200]],
            dtype=np.float32,
        )
        processed = {
            "face_detected": True,
            "work_bgr": dummy_bgr,
            "landmarks_468": dummy_pts,
            "landmarks_5pts": dummy_5pts,
            "yolo_landmarks_5pts": dummy_5pts,
            "yolo_roll_deg": 0.5,
            "yolo_detector": "yunet",
            "bbox": (60, 60, 240, 240),
            "face_rgb": np.full((224, 224, 3), 128, dtype=np.uint8),
            "aligned_face": np.full((112, 112, 3), 128, dtype=np.uint8),
            "pitch": 1.0,
            "yaw": 2.0,
            "roll": 0.5,
        }

        v_xgb = build_preprocessing_viz("xgb", processed)
        self.assertIsNotNone(v_xgb)
        self.assertTrue(v_xgb.scan_image.startswith("data:image/jpeg;base64,"))
        self.assertIsNone(v_xgb.model_input_image)

        v_yolo = build_preprocessing_viz("yolo", processed)
        self.assertIsNotNone(v_yolo)
        self.assertTrue(v_yolo.scan_image.startswith("data:image/jpeg;base64,"))
        self.assertTrue(v_yolo.model_input_image.startswith("data:image/png;base64,"))

        v_ddamfn = build_preprocessing_viz("ddamfn", processed)
        self.assertIsNotNone(v_ddamfn)
        self.assertTrue(v_ddamfn.scan_image.startswith("data:image/jpeg;base64,"))
        self.assertTrue(v_ddamfn.model_input_image.startswith("data:image/png;base64,"))

    def test_predict_image_rejects_invalid_bytes(self) -> None:
        resp = self.client.post(
            "/api/v1/predict/image",
            files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)


class TestProject2And3Structure(unittest.TestCase):
    def test_frontend_assets_exist(self) -> None:
        for rel in (
            "frontend/index.html",
            "frontend/serve.py",
            "frontend/static/config.js",
            "frontend/static/api_demo.js",
            "frontend/static/realtime_focus.js",
        ):
            self.assertTrue((PROJECT_ROOT / rel).exists(), f"Missing {rel}")

    def test_all_notebooks_are_valid_nbformat(self) -> None:
        nb_files = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(nb_files), 7)
        for nb_path in nb_files:
            nb = nbformat.read(nb_path, as_version=4)
            self.assertGreater(len(nb.cells), 0, f"Empty notebook: {nb_path.name}")

    def test_separated_preprocessing_and_training_modules(self) -> None:
        from src.preprocessing import (
            DDAMFNPreprocessor,
            FaceLandmarkExtractor,
            FaceProcessor,
            TabularPreprocessor,
            YOLOPreprocessor,
        )
        from src.training import (
            build_synced_datasets,
            create_splits,
            train_ddamfn_model,
            train_xgboost_model,
            train_yolo_model,
        )

        # Kiểm tra 3 bộ tiền xử lý hoạt động độc lập trên điểm landmark giả lập
        dummy_bgr = np.full((300, 300, 3), 140, dtype=np.uint8)
        dummy_pts = np.zeros((468, 2), dtype=np.float32)
        dummy_pts[:, 0] = np.linspace(80, 220, 468)
        dummy_pts[:, 1] = np.linspace(80, 220, 468)

        tab_prep = TabularPreprocessor()
        tab_out = tab_prep.transform(dummy_bgr, dummy_pts)
        self.assertEqual(tab_out["landmark_vec"].shape, (7,))
        self.assertEqual(tab_prep.visualize(dummy_bgr, dummy_pts).shape, (300, 300, 3))

        yolo_prep = YOLOPreprocessor()
        yolo_out = yolo_prep.transform(dummy_bgr, dummy_pts)
        self.assertEqual(yolo_out["face_rgb"].shape, (224, 224, 3))
        self.assertEqual(len(yolo_prep.demo_training_augmentations(yolo_out["face_rgb"])), 4)

        ddamfn_prep = DDAMFNPreprocessor()
        ddamfn_out = ddamfn_prep.transform(dummy_bgr, dummy_pts)
        self.assertEqual(ddamfn_out["aligned_face"].shape, (112, 112, 3))
        self.assertEqual(ddamfn_out["landmarks_5pts"].shape, (5, 2))
        self.assertEqual(len(ddamfn_prep.demo_training_tensors(ddamfn_out["aligned_face"], n_samples=2)), 2)

        # Xác nhận các hàm huấn luyện tách riêng có thể import sạch sẽ
        for fn in (
            FaceLandmarkExtractor,
            FaceProcessor,
            build_synced_datasets,
            create_splits,
            train_xgboost_model,
            train_yolo_model,
            train_ddamfn_model,
        ):
            self.assertTrue(callable(fn))


if __name__ == "__main__":
    unittest.main()
