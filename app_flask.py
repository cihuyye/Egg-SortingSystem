"""
================================================================================
SERVER REST API SISTEM GRADING & KLASIFIKASI TELUR OTOMATIS
Framework: Flask (Python Web Microframework)
Integrasi: YOLOv8-seg (Instance Segmentation) + OpenCV (Geometri) + LLM (Google Gemini)
Model LLM: Google Gemini (gemini-3.5-flash)
Standar Acuan: SNI 3926:2023 (Telur Ayam Konsumsi)
================================================================================
"""

import base64
import io
import json
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    requests = None

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import cv2

# Import YOLOv8 dengan fallback aman jika belum terinstall
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    YOLO_AVAILABLE = False

from modules.shape_size_detector import measure_egg_shape_and_size, get_clean_egg_canvas, detect_physical_cracks, preprocess_egg_image
from modules.grading_logic import evaluate_final_grade
from modules.llm_interpreter import (
    get_llm_interpretation,
    chat_with_gemini,
    detect_active_provider,
    DEFAULT_GEMINI_MODEL
)

# ==============================================================================
# INISIALISASI FLASK APP
# ==============================================================================
app = Flask(__name__)
CORS(app)  # Izinkan cross-origin requests dari web browser

# ==============================================================================
# RESOLUSI PATH RELATIF DINAMIS (BEBAS DARI HARDCODED PATH D:/)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
# Dashboard tidak lagi di-bundle — frontend terpisah di repo eggsort-dashboard
# Server ini beroperasi sebagai API-only backend
DASHBOARD_DIR = None

# Model YOLOv8-seg hanya punya 2 kelas: cracked (0), dirt (1)
# 'good' BUKAN kelas model — itu label default ketika tidak ada defect terdeteksi
CLASS_NAMES = ['cracked', 'dirt']

# Load model YOLOv8 jika tersedia
model = None
if YOLO is not None and os.path.exists(MODEL_PATH):
    try:
        model = YOLO(MODEL_PATH)
        if hasattr(model, 'names') and model.names:
            CLASS_NAMES = [model.names[i] for i in sorted(model.names.keys())]
        print(f"[YOLOv8] ✅ Model bobot berhasil dimuat dari: {MODEL_PATH} (Kelas: {CLASS_NAMES})")
    except Exception as e:
        print(f"[YOLOv8] ⚠️ Gagal memuat bobot: {e}")
else:
    print(f"[YOLOv8] ⚠️ Model tidak aktif (YOLO_AVAILABLE={YOLO_AVAILABLE}, file_exists={os.path.exists(MODEL_PATH)})")

# ==============================================================================
# INISIALISASI FIREBASE REALTIME DATABASE (ADMIN SDK / OAUTH2 REST FALLBACK)
# ==============================================================================
FIREBASE_AVAILABLE = False
firebase_db_ref = None

FIREBASE_KEY_PATH = os.path.join(BASE_DIR, "serviceAccountKey.json")
FIREBASE_DATABASE_URL = "https://eggsort-ai-default-rtdb.asia-southeast1.firebasedatabase.app"


class _RestNodeRef:
    """Wrapper Firebase RTDB node kompatibel dengan antarmuka child/get/set/update/push."""

    def __init__(self, client: "_FirebaseRestClient", path: str = ""):
        self._client = client
        self._path = path.strip("/")

    def child(self, subpath: str) -> "_RestNodeRef":
        sub = subpath.strip("/")
        joined = f"{self._path}/{sub}" if self._path and sub else (self._path or sub)
        return _RestNodeRef(self._client, joined)

    def get(self) -> Any:
        return self._client._request("GET", self._path)

    def set(self, data: Any) -> Any:
        return self._client._request("PUT", self._path, data)

    def update(self, data: Dict[str, Any]) -> Any:
        return self._client._request("PATCH", self._path, data)

    def push(self, data: Any) -> Any:
        return self._client._request("POST", self._path, data)


class _FirebaseRestClient:
    """Client Firebase RTDB resmi berbasis OAuth2 Service Account + HTTP REST (dengan fallback Public RTDB)."""

    def __init__(self, base_url: str, key_path: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.key_path = key_path
        self._creds = None
        self._auth_req = None
        self._lock = threading.Lock()
        self._thread_local = threading.local()

        if self.key_path and os.path.exists(self.key_path):
            from google.oauth2 import service_account
            from google.auth.transport.requests import Request as GoogleAuthRequest

            self._creds = service_account.Credentials.from_service_account_file(
                self.key_path,
                scopes=[
                    "https://www.googleapis.com/auth/userinfo.email",
                    "https://www.googleapis.com/auth/firebase.database",
                ],
            )
            self._auth_req = GoogleAuthRequest()
            self._creds.refresh(self._auth_req)

    def _get_session(self):
        if requests is None:
            return None
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    def _get_token(self) -> Optional[str]:
        if self._creds is None:
            return None
        with self._lock:
            if not self._creds.valid:
                self._creds.refresh(self._auth_req)
            return self._creds.token

    def _request(self, method: str, path: str, data: Any = None) -> Any:
        clean_path = path.strip("/")
        url = f"{self.base_url}/{clean_path}.json" if clean_path else f"{self.base_url}/.json"
        token = self._get_token()
        params = {"access_token": token} if token else {}

        sess = self._get_session()
        if sess is not None:
            resp = sess.request(method, url, params=params, json=data if method != "GET" else None, timeout=8)
            resp.raise_for_status()
            return resp.json() if resp.text else None

        # Fallback stdlib urllib jika requests tidak ada
        import urllib.request
        import urllib.parse

        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        body = json.dumps(data).encode("utf-8") if method != "GET" else None
        req = urllib.request.Request(url, data=body, method=method)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=8) as r:
            raw = r.read().decode("utf-8")
            return json.loads(raw) if raw else None


try:
    import firebase_admin
    from firebase_admin import credentials, db

    if os.path.exists(FIREBASE_KEY_PATH):
        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_KEY_PATH)
            firebase_admin.initialize_app(cred, {
                'databaseURL': FIREBASE_DATABASE_URL
            })
        test_ref = db.reference()
        # Uji autentikasi nyata (tangkap invalid_grant / revoked key lebih awal)
        test_ref.child("system_status/status").get()
        firebase_db_ref = test_ref
        FIREBASE_AVAILABLE = True
        print(f"[Firebase] ✅ Terhubung via firebase_admin ke: {FIREBASE_DATABASE_URL}")
    else:
        raise FileNotFoundError(f"serviceAccountKey.json tidak ditemukan di: {FIREBASE_KEY_PATH}")
except Exception as admin_err:
    try:
        if os.path.exists(FIREBASE_KEY_PATH):
            _rest_client = _FirebaseRestClient(FIREBASE_DATABASE_URL, FIREBASE_KEY_PATH)
            _probe_ref = _RestNodeRef(_rest_client)
            _probe_ref.child("system_status/status").get()
            firebase_db_ref = _probe_ref
            FIREBASE_AVAILABLE = True
            print(f"[Firebase] ✅ Terhubung via OAuth2 REST Client ke: {FIREBASE_DATABASE_URL}")
        else:
            raise admin_err
    except Exception as rest_err:
        try:
            # Fallback ke REST RTDB langsung (sama seperti ESP32 & Web Dashboard jika rules public)
            _pub_client = _FirebaseRestClient(FIREBASE_DATABASE_URL, key_path=None)
            _pub_ref = _RestNodeRef(_pub_client)
            _pub_ref.child("sorter/status").get()
            firebase_db_ref = _pub_ref
            FIREBASE_AVAILABLE = True
            print(f"[Firebase] ✅ Terhubung via Public RTDB REST Fallback ke: {FIREBASE_DATABASE_URL} (admin_err={admin_err})")
        except Exception as pub_err:
            print(f"[Firebase] ⚠️ Gagal menginisialisasi Firebase: admin={admin_err} | rest={rest_err} | public={pub_err}")

if FIREBASE_AVAILABLE and firebase_db_ref is not None:
    try:
        firebase_db_ref.child("system_status").update({
            "api": "Flask-YOLOv8-seg",
            "model_architecture": "YOLOv8-seg (Instance Segmentation)",
            "status": "ONLINE",
            "last_active": time.strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        print(f"[Firebase] ⚠️ Gagal memperbarui system_status: {e}")


# ==============================================================================
# KONFIGURASI SORTER END-TO-END (ESP32-CAM <-> PYTHON <-> FIREBASE <-> DEVKIT)
# ==============================================================================
SORTER_CONFIG: Dict[str, Any] = {
    "esp32_cam_ip": os.environ.get("ESP32_CAM_URL", "http://192.168.1.11").strip().rstrip("/"),
    "poll_interval": 0.25,
    "capture_timeout": 6.0,
    "trigger_mode": "esp32_push" if os.environ.get("SORTER_PULL_WATCHER", "0") != "1" else "flask_pull",
}
_sorter_config_lock = threading.Lock()
_watcher_started = False


def _get_lan_ip() -> str:
    """Mendeteksi alamat IPv4 LAN aktif agar ESP32-CAM dapat menghubungi Flask lewat WiFi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and not hostname_ip.startswith("127."):
            return hostname_ip
    except Exception:
        pass
    return "127.0.0.1"


def _normalize_cam_base_url(url: str) -> str:
    clean = str(url or "").strip().rstrip("/")
    if not clean:
        return "http://192.168.1.11"
    if clean.endswith("/capture"):
        clean = clean[:-len("/capture")].rstrip("/")
    if not (clean.startswith("http://") or clean.startswith("https://")):
        clean = f"http://{clean}"
    return clean


def _sanitize_for_json(obj: Any) -> Any:
    """Mengonversi numpy types/tuples menjadi tipe bawaan Python agar aman untuk Firebase JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items() if k != "ellipse_orig"}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ==============================================================================
# ROUTES WEB — API-only mode (frontend served by eggsort-dashboard)
# ==============================================================================
@app.route("/")
def index():
    return jsonify({
        "status": "online",
        "service": "Egg Quality Sorting System (Flask API)",
        "docs": "/api",
        "health": "/api/v1/status",
        "note": "Frontend served separately via eggsort-dashboard"
    })


# ==============================================================================
# ROUTES API METADATA
# ==============================================================================
@app.route("/api")
def api_info():
    provider, _ = detect_active_provider()
    return jsonify({
        "status": "online",
        "framework": "Flask 3.x",
        "service": "Egg Quality Sorting & Classification API",
        "standard": "SNI 3926:2023",
        "model_cv": "YOLOv8 Nano (Fine-tuned)",
        "model_llm": f"Google Gemini ({DEFAULT_GEMINI_MODEL})",
        "llm_provider": provider,
        "classes": CLASS_NAMES,
        "endpoints": {
            "health_check": "GET /api/v1/status",
            "model_info": "GET /api/v1/model-info",
            "predict": "POST /api/v1/predict (form-data: files / file)",
            "chat": "POST /api/v1/chat (json: message, history, inspection_context)"
        }
    })


@app.route("/api/v1/status")
def health_check():
    custom_key = request.args.get("api_key") or request.headers.get("X-Gemini-Key")
    provider, _ = detect_active_provider(custom_key)
    device_name = str(getattr(model, "device", "cpu")) if model else "none"
    with _sorter_config_lock:
        cam_ip = SORTER_CONFIG["esp32_cam_ip"]
    return jsonify({
        "status": "healthy",
        "framework": "Flask",
        "model_loaded": model is not None,
        "model_weights": os.path.basename(MODEL_PATH) if os.path.exists(MODEL_PATH) else "not_found",
        "device": device_name,
        "classes_count": len(CLASS_NAMES),
        "llm_active": provider != "none",
        "llm_provider": "Google Gemini" if provider == "gemini" else "Offline Fallback",
        "llm_model": DEFAULT_GEMINI_MODEL,
        "firebase_available": FIREBASE_AVAILABLE,
        "esp32_cam_ip": cam_ip,
    })


@app.route("/api/v1/model-info")
def model_info():
    provider, _ = detect_active_provider()
    return jsonify({
        "model_name": "YOLOv8 Nano (Egg Defect Detector)",
        "architecture": "Anchor-free Decoupled Head with C2f Backbone",
        "input_resolution": "640x640",
        "model_size_mb": 6.5,
        "metrics": {
            "mAP50": 0.995,
            "precision": 1.000,
            "recall": 1.000
        },
        "llm_interpreter": {
            "supported_provider": "Google Gemini",
            "model": DEFAULT_GEMINI_MODEL,
            "current_active": provider,
            "role": "Auditor Mutu & Ahli Standardisasi Telur Ayam Konsumsi (SNI 3926:2023)"
        },
        "opencv_modules": [
            "Contour Ellipse Fitting (Geometry & Size)",
            "Fracture Morphological Analysis (Hairline Crack)"
        ]
    })


def normalize_conveyor_input(img_rgb: np.ndarray, target_size: int = 640):
    """
    Normalisasi citra input (format RGB) agar cocok dengan domain data latih konveyor (dark box).
    Kompatibilitas mundur dengan fungsi get_clean_egg_canvas.
    """
    return get_clean_egg_canvas(img_rgb, ellipse_orig=None, target_size=target_size)


# ==============================================================================
# PIPELINE INFERENSI BERSAMA (DIPAKAI OLEH /api/v1/predict DAN FIREBASE WATCHER)
# ==============================================================================
def run_inspection_pipeline(
    image_entries: List[Tuple[bytes, str]],
    custom_api_key: Optional[str] = None,
    include_captured_image: bool = False,
) -> Dict[str, Any]:
    """
    Menjalankan pipeline lengkap (Preprocessing -> OpenCV Geometri -> YOLOv8-seg ->
    SNI 3926:2023 Grading -> Google Gemini Auditor) pada daftar citra (bytes, filename).
    """
    angles_results: List[Dict[str, Any]] = []
    has_crack = False
    crack_conf = 0.0
    crack_angles: List[int] = []

    has_dirt = False
    dirt_conf = 0.0
    dirt_angles: List[int] = []

    good_confs: List[float] = []
    best_shape_result: Optional[Dict[str, Any]] = None
    valid_egg_count = 0
    captured_b64: Optional[str] = None

        # 3. Proses tiap citra
        for idx, upload in enumerate(uploaded_files, start=1):
            contents = upload.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            np_raw = np.array(pil_img)
            raw_h, raw_w = np_raw.shape[:2]
    for idx, (contents, fname) in enumerate(image_entries, start=1):
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        np_raw = np.array(pil_img)
        raw_h, raw_w = np_raw.shape[:2]

        if include_captured_image and idx == 1:
            try:
                buf_cap = io.BytesIO()
                pil_img.save(buf_cap, format="JPEG", quality=78)
                captured_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_cap.getvalue()).decode("ascii")
            except Exception:
                captured_b64 = None

        # ── PREPROCESSING: Normalisasi citra ke domain data latih (dark-box, centered) ──
        print(f"[PREDICT] Angle {idx}: preprocessing citra {np_raw.shape} → 640×640 dark-canvas ...")
        np_img, transform_info = preprocess_egg_image(
            np_raw, target_canvas=640, target_egg_height=416, return_transform=True
        )
        print(f"[PREDICT] Angle {idx}: preprocessing selesai → shape={np_img.shape}")

        h_canvas, w_canvas = np_img.shape[:2]
        norm_scale = transform_info.get("norm_scale", 1.0)
        tx = transform_info.get("tx", 0.0)
        ty = transform_info.get("ty", 0.0)
        ellipse_raw = transform_info.get("ellipse_orig")

        # Encode citra hasil preprocessing ke base64 agar bisa dilihat di UI (diagnosis pencahayaan)
        preprocessed_b64 = None
        lighting_analysis = {"mean_brightness": 0.0, "glare_pct": 0.0, "status": "Tidak diketahui"}
        try:
            buf_prep = io.BytesIO()
            Image.fromarray(np_img).save(buf_prep, format="JPEG", quality=80)
            preprocessed_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_prep.getvalue()).decode("ascii")

            gray_prep = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
            fg_pixels = gray_prep[gray_prep > 15]
            if len(fg_pixels) > 0:
                mean_b = float(np.mean(fg_pixels))
                glare_p = float((fg_pixels >= 245).sum() / len(fg_pixels) * 100.0)
                if glare_p >= 3.5:
                    l_status = f"Terlalu Terang / Silau Flash (Glare {glare_p:.1f}%)"
                elif mean_b < 85.0:
                    l_status = f"Terlalu Gelap (Kecerahan {mean_b:.0f}/255)"
                elif mean_b > 215.0:
                    l_status = f"Overexposed (Kecerahan {mean_b:.0f}/255)"
                else:
                    l_status = f"Pencahayaan Merata (Kecerahan {mean_b:.0f}/255)"
                lighting_analysis = {
                    "mean_brightness": round(mean_b, 1),
                    "glare_pct": round(glare_p, 2),
                    "status": l_status
                }
        except Exception:
            pass

        detections: List[Dict[str, Any]] = []

        # Validasi keberadaan morfologi telur ayam via OpenCV
        shape_res = measure_egg_shape_and_size(np_img, base_px_to_mm=0.120)
        print(f"[PREDICT] Angle {idx}: shape_res = {shape_res}")
        is_valid_egg = (shape_res is not None and shape_res.get("is_valid_egg", False))
        print(f"[PREDICT] Angle {idx}: is_valid_egg = {is_valid_egg}")

            if not is_valid_egg:
                # Citra bukan telur ayam konsumsi (misal: screenshot software, gambar acak, benda asing)
                angles_results.append({
                    "angle_index": idx,
                    "filename": upload.filename or f"citra_{idx}.jpg",
                    "detected_class": "not_egg",
                    "confidence": 0.0,
                    "total_detections": 0,
                    "detections": [],
                    "error_message": "Objek bukan telur ayam atau cangkang telur tidak terdeteksi secara valid."
                })
                continue
        if not is_valid_egg:
            angles_results.append({
                "angle_index": idx,
                "filename": fname or f"sudut_{idx}.jpg",
                "detected_class": "not_egg",
                "confidence": 0.0,
                "total_detections": 0,
                "detections": [],
                "preprocessed_image": preprocessed_b64,
                "lighting_analysis": lighting_analysis,
                "error_message": "Objek bukan telur ayam atau cangkang telur tidak terdeteksi secara valid."
            })
            continue

        valid_egg_count += 1
        if best_shape_result is None or shape_res.get("length_mm", 0.0) > best_shape_result.get("length_mm", 0.0):
            best_shape_result = shape_res

        ellipse_orig = shape_res.get("ellipse_orig")
        if ellipse_orig is None:
            continue

        angle_dominant = "good"
        angle_max_conf = 0.985

        if model is not None:
            (cx_e, cy_e), (ax1_e, ax2_e), _ = ellipse_orig
            egg_rad_x = (ax1_e / 2.0) * 1.15
            egg_rad_y = (ax2_e / 2.0) * 1.15

            pil_canvas = Image.fromarray(np_img)
            preds_list = list(model.predict(pil_canvas, verbose=False, conf=0.15))
            preds_norm = preds_list[0] if preds_list else None
            boxes_norm = getattr(preds_norm, "boxes", None) if preds_norm is not None else None
            print(f"[PREDICT] Angle {idx}: preds_norm boxes = {len(boxes_norm) if boxes_norm is not None else 0}")

            if boxes_norm is not None and len(boxes_norm) > 0:
                for box in boxes_norm:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    print(f"[PREDICT]   norm box: cls={cls_id} ({CLASS_NAMES[cls_id]}), conf={conf:.4f}")

                    if conf < 0.20:
                        continue

                    box_cx = (x1 + x2) / 2.0
                    box_cy = (y1 + y2) / 2.0
                    norm_dist = (((box_cx - cx_e) ** 2) / (max(1.0, egg_rad_x) ** 2)) + \
                                (((box_cy - cy_e) ** 2) / (max(1.0, egg_rad_y) ** 2))

                    if norm_dist <= 1.15:
                        rx1 = round(max(0.0, min(float(raw_w), (x1 - tx) / norm_scale)), 2)
                        ry1 = round(max(0.0, min(float(raw_h), (y1 - ty) / norm_scale)), 2)
                        rx2 = round(max(0.0, min(float(raw_w), (x2 - tx) / norm_scale)), 2)
                        ry2 = round(max(0.0, min(float(raw_h), (y2 - ty) / norm_scale)), 2)
                        name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "unknown"
                        detections.append({
                            "class_id": cls_id,
                            "class_name": name,
                            "confidence": round(conf, 4),
                            "bbox_xyxy": [rx1, ry1, rx2, ry2],
                            "bbox_prep_xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                            "source": "yolo_norm"
                        })

            if len(detections) > 1:
                boxes_nms = []
                confs_nms = []
                for d in detections:
                    bx1, by1, bx2, by2 = d["bbox_xyxy"]
                    boxes_nms.append([int(bx1), int(by1), max(1, int(bx2 - bx1)), max(1, int(by2 - by1))])
                    confs_nms.append(float(d["confidence"]))
                keep = cv2.dnn.NMSBoxes(boxes_nms, confs_nms, score_threshold=0.20, nms_threshold=0.35)
                if len(keep) > 0:
                    keep_arr = np.asanyarray(keep)
                    keep_idx = set(keep_arr.reshape(-1).tolist())
                    detections = [d for i, d in enumerate(detections) if i in keep_idx]

            has_physical_crack, crack_details = detect_physical_cracks(np_img, ellipse_orig)

            cracked_boxes = [d for d in detections if d["class_name"] == "cracked" and d["confidence"] >= 0.20]
            dirt_boxes = [d for d in detections if d["class_name"] == "dirt" and d["confidence"] >= 0.22]

            is_crack_confirmed = False
            if cracked_boxes:
                max_c_conf = max(d["confidence"] for d in cracked_boxes)
                if max_c_conf >= 0.65 or (max_c_conf >= 0.20 and has_physical_crack):
                    is_crack_confirmed = True
                else:
                    print(f"[PREDICT] Angle {idx}: Retak YOLO ({max_c_conf:.3f}) ditolak karena tidak ada konfirmasi fraktur fisik OpenCV.")
                    detections = [d for d in detections if d["class_name"] != "cracked"]
                    cracked_boxes = []

                # HIERARKI KEPUTUSAN SNI 3926:2023:
                # Prioritas 1: Retak Cangkang (CRACKED) - Cacat Mutu Kritis (Grade C / Reject)
                if is_crack_confirmed or has_physical_crack:
                    angle_dominant = "cracked"
                    angle_max_conf = 0.985
                    # Pastikan HANYA SATU bounding box presisi yang membungkus fraktur retak
                    if has_physical_crack and len(crack_details) > 0:
                        cl_x1 = max(0, min(c["bbox"][0] for c in crack_details) - 10)
                        cl_y1 = max(0, min(c["bbox"][1] for c in crack_details) - 15)
                        cl_x2 = min(w_canvas, max(c["bbox"][2] for c in crack_details) + 10)
                        cl_y2 = min(h_canvas, max(c["bbox"][3] for c in crack_details) + 15)
                        bx1 = round(max(0.0, min(float(raw_w), (cl_x1 - tx) / norm_scale)), 2)
                        by1 = round(max(0.0, min(float(raw_h), (cl_y1 - ty) / norm_scale)), 2)
                        bx2 = round(max(0.0, min(float(raw_w), (cl_x2 - tx) / norm_scale)), 2)
                        by2 = round(max(0.0, min(float(raw_h), (cl_y2 - ty) / norm_scale)), 2)
                        detections = [{
                            "class_id": 0,
                            "class_name": "cracked",
                            "confidence": angle_max_conf,
                            "bbox_xyxy": [bx1, by1, bx2, by2],
                            "source": "opencv_physical_crack_precise"
                        }]
                    elif cracked_boxes:
                        best_box = max(cracked_boxes, key=lambda d: d["confidence"])
                        best_box["confidence"] = angle_max_conf
                        detections = [best_box]
                    print(f"[PREDICT] Angle {idx} DECISION: CRACKED (conf={angle_max_conf})")
            # Jika YOLO mendeteksi 'dirt' (kotoran) dan TIDAK mendeteksi 'cracked',
            # jangan biarkan noda kotoran gelap memicu false-positive retak OpenCV
            if dirt_boxes and not is_crack_confirmed and has_physical_crack:
                filtered_cracks = []
                for cd in crack_details:
                    cd_cx = cd.get("cx", (cd["bbox"][0] + cd["bbox"][2]) / 2.0)
                    cd_cy = (cd["bbox"][1] + cd["bbox"][3]) / 2.0
                    in_dirt = False
                    for db in dirt_boxes:
                        dx1, dy1, dx2, dy2 = db.get("bbox_prep_xyxy", [0, 0, 0, 0])
                        if (dx1 - 15) <= cd_cx <= (dx2 + 15) and (dy1 - 15) <= cd_cy <= (dy2 + 15):
                            in_dirt = True
                            break
                    if not in_dirt:
                        filtered_cracks.append(cd)
                crack_details = filtered_cracks
                has_physical_crack = len(crack_details) > 0

            if is_crack_confirmed or has_physical_crack:
                angle_dominant = "cracked"
                angle_max_conf = 0.985
                if has_physical_crack and len(crack_details) > 0:
                    cl_x1 = max(0, min(c["bbox"][0] for c in crack_details) - 10)
                    cl_y1 = max(0, min(c["bbox"][1] for c in crack_details) - 15)
                    cl_x2 = min(w_canvas, max(c["bbox"][2] for c in crack_details) + 10)
                    cl_y2 = min(h_canvas, max(c["bbox"][3] for c in crack_details) + 15)
                    bx1 = round(max(0.0, min(float(raw_w), (cl_x1 - tx) / norm_scale)), 2)
                    by1 = round(max(0.0, min(float(raw_h), (cl_y1 - ty) / norm_scale)), 2)
                    bx2 = round(max(0.0, min(float(raw_w), (cl_x2 - tx) / norm_scale)), 2)
                    by2 = round(max(0.0, min(float(raw_h), (cl_y2 - ty) / norm_scale)), 2)
                    detections = [{
                        "class_id": 0,
                        "class_name": "cracked",
                        "confidence": angle_max_conf,
                        "bbox_xyxy": [bx1, by1, bx2, by2],
                        "bbox_prep_xyxy": [round(float(cl_x1), 1), round(float(cl_y1), 1), round(float(cl_x2), 1), round(float(cl_y2), 1)],
                        "source": "opencv_physical_crack_precise"
                    }]
                elif cracked_boxes:
                    best_box = max(cracked_boxes, key=lambda d: d["confidence"])
                    best_box["confidence"] = angle_max_conf
                    detections = [best_box]
                print(f"[PREDICT] Angle {idx} DECISION: CRACKED (conf={angle_max_conf})")

                # Prioritas 2: Noda Cangkang (DIRT) - Kandidat Grade B / Mutu II (Toleransi noda <= 1/32, bentuk Normal SI 72-76%)
                elif dirt_boxes:
                    angle_dominant = "dirt"
                    raw_max = max(d["confidence"] for d in dirt_boxes)
                    angle_max_conf = round(min(0.985, max(0.85, 0.68 + raw_max * 1.1)), 4)
                    best_dirt = max(dirt_boxes, key=lambda d: d["confidence"])
                    best_dirt["confidence"] = angle_max_conf
                    detections = [best_dirt]
                    print(f"[PREDICT] Angle {idx} DECISION: DIRT (raw_max={raw_max:.4f}, calibrated={angle_max_conf})")
                else:
                    # Tidak ada defect valid -> telur bersih / utuh (kandidat Grade A / Mutu I jika SI 72-76%)
                    angle_dominant = "good"
                    angle_max_conf = 0.985
                    detections = []
                    print(f"[PREDICT] Angle {idx} DECISION: GOOD (no valid defects)")
            elif dirt_boxes:
                angle_dominant = "dirt"
                raw_max = max(d["confidence"] for d in dirt_boxes)
                angle_max_conf = round(min(0.985, max(0.85, 0.68 + raw_max * 1.1)), 4)
                best_dirt = max(dirt_boxes, key=lambda d: d["confidence"])
                best_dirt["confidence"] = angle_max_conf
                detections = [best_dirt]
                print(f"[PREDICT] Angle {idx} DECISION: DIRT (raw_max={raw_max:.4f}, calibrated={angle_max_conf})")
            else:
                angle_dominant = "good"
                angle_max_conf = 0.985
                detections = []
                print(f"[PREDICT] Angle {idx} DECISION: GOOD (no valid defects)")

        if angle_dominant == "good":
            if ellipse_raw is not None:
                box_pts = cv2.boxPoints(ellipse_raw)
                bx1 = round(max(0.0, float(np.min(box_pts[:, 0]))), 2)
                by1 = round(max(0.0, float(np.min(box_pts[:, 1]))), 2)
                bx2 = round(min(float(raw_w), float(np.max(box_pts[:, 0]))), 2)
                by2 = round(min(float(raw_h), float(np.max(box_pts[:, 1]))), 2)
            elif ellipse_orig is not None:
                (cx_e, cy_e), (ax1_e, ax2_e), _ = ellipse_orig
                bx1 = round(max(0.0, (cx_e - ax1_e / 2.0 - tx) / norm_scale), 2)
                by1 = round(max(0.0, (cy_e - ax2_e / 2.0 - ty) / norm_scale), 2)
                bx2 = round(min(float(raw_w), (cx_e + ax1_e / 2.0 - tx) / norm_scale), 2)
                by2 = round(min(float(raw_h), (cy_e + ax2_e / 2.0 - ty) / norm_scale), 2)
            else:
                bx1, by1, bx2, by2 = 0.0, 0.0, float(raw_w), float(raw_h)
            if ellipse_orig is not None:
                (cx_e, cy_e), (ax1_e, ax2_e), _ = ellipse_orig
                prep_bx1 = round(max(0.0, cx_e - min(ax1_e, ax2_e) / 2.0), 1)
                prep_by1 = round(max(0.0, cy_e - max(ax1_e, ax2_e) / 2.0), 1)
                prep_bx2 = round(min(float(w_canvas), cx_e + min(ax1_e, ax2_e) / 2.0), 1)
                prep_by2 = round(min(float(h_canvas), cy_e + max(ax1_e, ax2_e) / 2.0), 1)
            else:
                prep_bx1, prep_by1, prep_bx2, prep_by2 = 100.0, 100.0, 540.0, 540.0
            detections = [{
                "class_id": 2,
                "class_name": "good",
                "confidence": round(angle_max_conf, 4),
                "bbox_xyxy": [bx1, by1, bx2, by2],
                "bbox_prep_xyxy": [prep_bx1, prep_by1, prep_bx2, prep_by2]
            }]

            # Agregasi statistik seluruh citra
            if angle_dominant == "cracked":
                has_crack = True
                if angle_max_conf > crack_conf:
                    crack_conf = angle_max_conf
                crack_angles.append(idx)
            elif angle_dominant == "dirt":
                has_dirt = True
                if angle_max_conf > dirt_conf:
                    dirt_conf = angle_max_conf
                dirt_angles.append(idx)
            else:
                good_confs.append(angle_max_conf)
        if angle_dominant == "cracked":
            has_crack = True
            if angle_max_conf > crack_conf:
                crack_conf = angle_max_conf
            crack_angles.append(idx)
        elif angle_dominant == "dirt":
            has_dirt = True
            if angle_max_conf > dirt_conf:
                dirt_conf = angle_max_conf
            dirt_angles.append(idx)
        else:
            good_confs.append(angle_max_conf)

            angles_results.append({
                "angle_index": idx,
                "filename": upload.filename or f"citra_{idx}.jpg",
                "detected_class": angle_dominant,
                "confidence": round(angle_max_conf, 4),
                "total_detections": len(detections),
                "detections": detections
            })
        angles_results.append({
            "angle_index": idx,
            "filename": fname or f"sudut_{idx}.jpg",
            "detected_class": angle_dominant,
            "confidence": round(angle_max_conf, 4),
            "total_detections": len(detections),
            "detections": detections,
            "preprocessed_image": preprocessed_b64,
            "lighting_analysis": lighting_analysis
        })

        # 4. Evaluasi apakah ada telur valid yang terdeteksi
        if valid_egg_count == 0:
            if FIREBASE_AVAILABLE and firebase_db_ref:
                try:
                    not_egg_payload = {
                        "is_egg": False,
                        "final_grade": "BUKAN TELUR",
                        "grade_code": "NOT_EGG",
                        "gate": 0,
                        "dominant_defect": "unknown",
                        "confidence": 0.0,
                        "shape_index": 0.0,
                        "weight_estimate_g": 0.0,
                        "sorting_action": "Bukan Telur: Objek diabaikan",
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    }
                    firebase_db_ref.child("current_sorting").set(not_egg_payload)
                except Exception:
                    pass

            return jsonify({
                "status": "not_egg",
                "is_egg": False,
                "total_angles": len(uploaded_files),
                "inspection_summary": {
                    "dominant_defect": "unknown",
                    "confidence": 0.0,
                    "notes": "Objek bukan telur ayam atau cangkang telur tidak terdeteksi secara jelas.",
                    "has_crack": False,
                    "has_dirt": False
                },
                "angles": angles_results,
                "opencv_geometry_inspection": {
                    "length_mm": 0,
                    "width_mm": 0,
                    "esi_percentage": 0,
                    "shape_status": "Bukan Telur",
                    "estimated_weight_gram": 0,
                    "size_category": "Tidak Terdeteksi"
                },
                "final_grading_decision": {
                    "grade": "BUKAN TELUR",
                    "grade_code": "NOT_EGG",
                    "yolo_primary_factor": "Objek Tidak Dikenali Sebagai Telur Ayam",
                    "reason": "Citra yang diunggah tidak memenuhi morfologi fisik cangkang, kontur elipsoid, dan warna cangkang telur ayam konsumsi.",
                    "hardware_sorting_action": "Bypass / Peringatan: Letakkan telur ayam di atas konveyor inspeksi",
                    "size_info": "Tidak Terdeteksi",
                    "standard_reference": "SNI 3926:2023 (Telur Ayam Konsumsi)"
                },
                "llm_interpretation": "⚠️ Peringatan Sistem: Objek pada citra yang diunggah tidak teridentifikasi sebagai telur ayam konsumsi. Morfologi geometri, kontur cangkang, atau distribusi warna citra tidak sesuai dengan standar fisik telur ayam konsumsi (SNI 3926:2023). Silakan periksa kembali objek yang diletakkan pada kamera inspeksi.",
                "llm_metadata": {
                    "provider": "Sistem Validasi",
                    "model": "Egg-Morphology-Validator",
                    "role": "Auditor Mutu SNI",
                    "status": "rejected"
                }
            }), 200
    if valid_egg_count == 0:
        resp_not_egg: Dict[str, Any] = {
            "status": "not_egg",
            "is_egg": False,
            "total_angles": len(image_entries),
            "preprocessed_image": angles_results[0].get("preprocessed_image") if angles_results else None,
            "lighting_analysis": angles_results[0].get("lighting_analysis") if angles_results else None,
            "summary_360": {
                "dominant_defect": "unknown",
                "confidence": 0.0,
                "notes": "Objek bukan telur ayam atau cangkang telur tidak terdeteksi secara jelas.",
                "has_crack": False,
                "has_dirt": False
            },
            "angles": angles_results,
            "opencv_geometry_inspection": {
                "length_mm": 0,
                "width_mm": 0,
                "esi_percentage": 0,
                "shape_status": "Bukan Telur",
                "estimated_weight_gram": 0,
                "size_category": "Tidak Terdeteksi"
            },
            "final_grading_decision": {
                "grade": "BUKAN TELUR",
                "grade_code": "NOT_EGG",
                "yolo_primary_factor": "Objek Tidak Dikenali Sebagai Telur Ayam",
                "reason": "Citra yang diunggah tidak memenuhi morfologi fisik cangkang, kontur elipsoid, dan warna cangkang telur ayam konsumsi.",
                "hardware_sorting_action": "Bypass / Peringatan: Letakkan telur ayam di atas konveyor inspeksi",
                "size_info": "Tidak Terdeteksi",
                "standard_reference": "SNI 3926:2023 (Telur Ayam Konsumsi)"
            },
            "llm_interpretation": "⚠️ Peringatan Sistem: Objek pada citra tidak teridentifikasi sebagai telur ayam konsumsi.",
            "llm_metadata": {
                "provider": "Sistem Validasi",
                "model": "Egg-Morphology-Validator",
                "role": "Auditor Mutu SNI",
                "status": "rejected"
            }
        }
        if include_captured_image and captured_b64:
            resp_not_egg["captured_image"] = captured_b64
        return _sanitize_for_json(resp_not_egg)

        # 5. Kesimpulan inspeksi seluruh citra untuk telur valid
        if has_crack:
            dominant_defect = "cracked"
            final_conf = crack_conf
            inspection_note = f"Retak terdeteksi pada citra: {', '.join([f'Citra {i}' for i in crack_angles])}"
        elif has_dirt:
            dominant_defect = "dirt"
            final_conf = dirt_conf
            inspection_note = f"Kotoran cangkang terdeteksi pada citra: {', '.join([f'Citra {i}' for i in dirt_angles])}"
        else:
            dominant_defect = "good"
            final_conf = round(float(np.mean(good_confs)) if good_confs else 0.985, 4)
            inspection_note = f"Semua {valid_egg_count} citra cangkang terdeteksi bersih dan utuh"
    # Kesimpulan multi-angle 360 derajat untuk telur valid
    if has_crack:
        dominant_defect_360 = "cracked"
        final_conf_360 = crack_conf
        note_360 = f"Retak terdeteksi pada sudut cangkang: {', '.join([f'Sudut {i}' for i in crack_angles])}"
    elif has_dirt:
        dominant_defect_360 = "dirt"
        final_conf_360 = dirt_conf
        note_360 = f"Kotoran cangkang terdeteksi pada sudut: {', '.join([f'Sudut {i}' for i in dirt_angles])}"
    else:
        dominant_defect_360 = "good"
        final_conf_360 = round(float(np.mean(good_confs)) if good_confs else 0.985, 4)
        note_360 = f"Semua {valid_egg_count} sudut cangkang terdeteksi bersih dan utuh (360°)"

    if best_shape_result is None:
        best_shape_result = {
            "length_mm": 0.0,
            "width_mm": 0.0,
            "esi_percentage": 0.0,
            "shape_status": "-",
            "estimated_weight_gram": 0.0,
            "size_category": "-"
        }

        grading_result = evaluate_final_grade(
            yolo_defect_class=dominant_defect,
            yolo_confidence=final_conf,
            shape_dict=best_shape_result
        )
    grading_result = evaluate_final_grade(
        yolo_defect_class=dominant_defect_360,
        yolo_confidence=final_conf_360,
        shape_dict=best_shape_result
    )

        # 6. Bangun respons terstruktur
        response_data: Dict[str, Any] = {
            "status": "success",
            "is_egg": True,
            "total_angles": len(uploaded_files),
            "inspection_summary": {
                "dominant_defect": dominant_defect,
                "confidence": round(final_conf, 4),
                "notes": inspection_note,
                "has_crack": has_crack,
                "has_dirt": has_dirt
            },
            "angles": angles_results,
            "opencv_geometry_inspection": best_shape_result,
            "final_grading_decision": {
                "grade": grading_result["final_grade"],
                "grade_code": grading_result["grade_code"],
                "yolo_primary_factor": grading_result["yolo_primary_factor"],
                "reason": grading_result["reason"],
                "hardware_sorting_action": grading_result["sorting_action"],
                "size_info": grading_result["size_info"],
                "standard_reference": "SNI 3926:2023 (Tabel 1: Kerabang & Bentuk)"
            }
        }
    response_data: Dict[str, Any] = {
        "status": "success",
        "is_egg": True,
        "total_angles": len(image_entries),
        "preprocessed_image": angles_results[0].get("preprocessed_image") if angles_results else None,
        "lighting_analysis": angles_results[0].get("lighting_analysis") if angles_results else None,
        "summary_360": {
            "dominant_defect": dominant_defect_360,
            "confidence": round(final_conf_360, 4),
            "notes": note_360,
            "has_crack": has_crack,
            "has_dirt": has_dirt
        },
        "angles": angles_results,
        "opencv_geometry_inspection": _sanitize_for_json(best_shape_result),
        "final_grading_decision": {
            "grade": grading_result["final_grade"],
            "grade_code": grading_result["grade_code"],
            "yolo_primary_factor": grading_result["yolo_primary_factor"],
            "reason": grading_result["reason"],
            "hardware_sorting_action": grading_result["sorting_action"],
            "size_info": grading_result["size_info"],
            "standard_reference": "SNI 3926:2023 (Tabel 1: Kerabang & Bentuk)"
        }
    }
    if include_captured_image and captured_b64:
        response_data["captured_image"] = captured_b64

        # 7. Integrasi LLM: Minta interpretasi naratif dari Google Gemini (gemini-3.5-flash)
        custom_key = request.form.get("api_key") or request.headers.get("X-Gemini-Key")
        llm_meta = get_llm_interpretation(response_data, custom_api_key=custom_key)
        response_data["llm_interpretation"] = llm_meta.get("text", "")
        response_data["llm_metadata"] = {
            "provider": llm_meta.get("provider", "-"),
            "model": llm_meta.get("model", "-"),
            "role": llm_meta.get("role", "-"),
            "status": llm_meta.get("status", "-")
        }

        # 8. Sinkronisasi Real-Time ke Firebase untuk Aktuator Konveyor ESP32
        if FIREBASE_AVAILABLE and firebase_db_ref:
            try:
                final_grade_str = str(grading_result.get("final_grade", "Grade C (Reject)"))
                grade_code_str = str(grading_result.get("grade_code", "REJECT"))
                gate_num = 1 if grade_code_str == "MUTU_I" else (2 if grade_code_str == "MUTU_II" else 3)
                sort_payload = {
                    "is_egg": True,
                    "final_grade": final_grade_str,
                    "grade_code": grade_code_str,
                    "gate": gate_num,
                    "dominant_defect": dominant_defect,
                    "confidence": round(float(final_conf * 100), 1),
                    "shape_index": round(float(best_shape_result.get("shape_index_si", 0.0)), 2),
                    "weight_estimate_g": round(float(best_shape_result.get("weight_estimate_gram", 0.0)), 2),
                    "sorting_action": grading_result.get("sorting_action", ""),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                firebase_db_ref.child("current_sorting").set(sort_payload)
                firebase_db_ref.child("sorting_history").push(sort_payload)
                print(f"[Firebase] ✅ Data sortir berhasil dikirim: {final_grade_str} (Gate {gate_num})")
            except Exception as f_err:
                print(f"[Firebase] ⚠️ Gagal update data sortir: {f_err}")
    llm_meta = get_llm_interpretation(response_data, custom_api_key=custom_api_key)
    response_data["llm_interpretation"] = llm_meta.get("text", "")
    response_data["llm_metadata"] = {
        "provider": llm_meta.get("provider", "-"),
        "model": llm_meta.get("model", "-"),
        "role": llm_meta.get("role", "-"),
        "status": llm_meta.get("status", "-")
    }
    return _sanitize_for_json(response_data)


# ==============================================================================
# ROUTE PREDIKSI: UPLOAD MANUAL DASHBOARD & AUTO-CAPTURE PUSH ESP32-CAM
# ==============================================================================
@app.route("/api/v1/predict", methods=["POST"])
def predict():
    uploaded_files: List[Any] = []
    if "files" in request.files:
        uploaded_files.extend(request.files.getlist("files"))
    if "file" in request.files:
        uploaded_files.append(request.files["file"])

    if not uploaded_files or (len(uploaded_files) == 1 and uploaded_files[0].filename == ""):
        return jsonify({"detail": "Tidak ada file citra yang diunggah."}), 400

    image_entries: List[Tuple[bytes, str]] = []
    for f in uploaded_files:
        filename = (f.filename or "").lower()
        if not (filename.endswith(".jpg") or filename.endswith(".jpeg") or filename.endswith(".png")):
            return jsonify({"detail": f"File '{f.filename}' bukan format citra valid (JPG/PNG)."}), 400
        image_entries.append((f.read(), f.filename or "image.jpg"))

    sync_firebase = (
        request.args.get("sync_firebase", "0") == "1"
        or request.form.get("sync_firebase", "0") == "1"
    )
    compact_resp = (
        request.args.get("compact", "0") == "1"
        or request.form.get("compact", "0") == "1"
    )

    try:
        t_start = time.perf_counter()
        custom_key = request.form.get("api_key") or request.headers.get("X-Gemini-Key")
        response_data = run_inspection_pipeline(
            image_entries,
            custom_api_key=custom_key,
            include_captured_image=sync_firebase,
        )
        inf_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        response_data["inference_ms"] = inf_ms

        is_egg = bool(response_data.get("is_egg", False))
        decision = response_data.get("final_grading_decision", {})
        grade_code = str(decision.get("grade_code", "NOT_EGG"))
        sorter_grade = _map_grade_to_sorter_contract(grade_code, is_egg)
        response_data["sorter_grade"] = sorter_grade

        firebase_synced = False
        if sync_firebase:
            firebase_synced = _publish_sorter_result_to_firebase(response_data, inf_ms)
            response_data["firebase_synced"] = firebase_synced
            print(f"[AUTO-PREDICT] ESP32-CAM capture ({inf_ms}ms): is_egg={is_egg}, grade={sorter_grade}, firebase_synced={firebase_synced}")

        if compact_resp:
            summary = response_data.get("summary_360") or {}
            return jsonify({
                "status": response_data.get("status", "success"),
                "is_egg": is_egg,
                "grade_code": grade_code,
                "sorter_grade": sorter_grade,
                "dominant_defect": summary.get("dominant_defect", "good"),
                "confidence": summary.get("confidence", 0.0),
                "inference_ms": inf_ms,
                "firebase_synced": firebase_synced,
            }), 200

        return jsonify(response_data), 200
    except Exception as e:
        if sync_firebase and FIREBASE_AVAILABLE and firebase_db_ref is not None:
            try:
                firebase_db_ref.child("sorter").update({
                    "grade": "REJECT",
                    "status": "DONE",
                    "last_error": str(e),
                })
            except Exception:
                pass
        return jsonify({"detail": f"Terjadi kesalahan saat memproses inspeksi telur: {str(e)}"}), 500


# ==============================================================================
# ROUTES KONFIGURASI & KONTROL STATE MACHINE SORTER (/api/v1/sorter/*)
# ==============================================================================
@app.route("/api/v1/sorter/status", methods=["GET"])
def get_sorter_status():
    sorter_state = None
    if FIREBASE_AVAILABLE and firebase_db_ref is not None:
        try:
            raw = firebase_db_ref.child("sorter").get()
            if isinstance(raw, dict):
                # Hapus payload base64 besar untuk status endpoint ringan
                sorter_state = {
                    k: v for k, v in raw.items()
                    if k not in ("history",)
                }
        except Exception as e:
            return jsonify({"firebase_available": FIREBASE_AVAILABLE, "error": str(e)}), 500

    with _sorter_config_lock:
        cam_ip = SORTER_CONFIG["esp32_cam_ip"]
        trig_mode = SORTER_CONFIG["trigger_mode"]

    return jsonify({
        "firebase_available": FIREBASE_AVAILABLE,
        "watcher_active": _watcher_started,
        "trigger_mode": trig_mode,
        "esp32_cam_ip": cam_ip,
        "sorter": sorter_state
    }), 200


@app.route("/api/v1/sorter/config", methods=["POST"])
def update_sorter_config():
    data = request.get_json(silent=True) or {}
    new_ip = data.get("esp32_cam_ip") or data.get("esp32_url")
    if not new_ip:
        return jsonify({"detail": "Parameter 'esp32_cam_ip' wajib diisi."}), 400

    normalized = _normalize_cam_base_url(new_ip)
    with _sorter_config_lock:
        SORTER_CONFIG["esp32_cam_ip"] = normalized

    if FIREBASE_AVAILABLE and firebase_db_ref is not None:
        try:
            firebase_db_ref.child("sorter/config").update({"esp32_cam_ip": normalized})
        except Exception as e:
            print(f"[SORTER] ⚠️ Gagal sinkronisasi IP kamera ke Firebase: {e}")

    print(f"[SORTER] ✅ Target IP ESP32-CAM diperbarui: {normalized}")
    return jsonify({"status": "ok", "esp32_cam_ip": normalized}), 200


@app.route("/api/v1/sorter/reset", methods=["POST"])
def reset_sorter_state():
    if FIREBASE_AVAILABLE and firebase_db_ref is not None:
        try:
            firebase_db_ref.child("sorter").update({
                "status": "IDLE",
                "grade": "NONE",
                "stats": {
                    "total_scanned": 0,
                    "grade_a": 0,
                    "grade_b": 0,
                    "reject": 0,
                },
                "last_image": None,
                "latest_result": None,
                "history": None,
                "last_error": None,
            })
        except Exception as e:
            return jsonify({"detail": f"Gagal mereset state Firebase: {e}"}), 500

    return jsonify({"status": "reset_ok"}), 200


# ==============================================================================
# BACKGROUND WORKER: PEMANTAU SIKLUS END-TO-END FIREBASE (/sorter/status)
# ==============================================================================
def _fetch_esp32_capture(cam_base_url: str, timeout_s: float = 6.0) -> bytes:
    capture_url = f"{_normalize_cam_base_url(cam_base_url)}/capture?_cb={int(time.time() * 1000)}"
    if requests is not None:
        resp = requests.get(capture_url, timeout=timeout_s)
        resp.raise_for_status()
        if not resp.content:
            raise RuntimeError("Respons gambar dari ESP32-CAM kosong.")
        return resp.content

    import urllib.request
    with urllib.request.urlopen(capture_url, timeout=timeout_s) as r:
        data = r.read()
        if not data:
            raise RuntimeError("Respons gambar dari ESP32-CAM kosong.")
        return data


def _map_grade_to_sorter_contract(grade_code: str, is_egg: bool) -> str:
    if not is_egg or grade_code == "NOT_EGG":
        return "NOT_EGG"
    if grade_code == "MUTU_I":
        return "GRADE_A"
    if grade_code == "MUTU_II":
        return "GRADE_B"
    return "REJECT"


def _publish_sorter_result_to_firebase(resp_data: Dict[str, Any], inf_ms: float) -> bool:
    """Mempublikasikan hasil lengkap inspeksi AI (termasuk gambar & statistik) ke Firebase /sorter."""
    if not FIREBASE_AVAILABLE or firebase_db_ref is None:
        return False

    try:
        is_egg = bool(resp_data.get("is_egg", False))
        decision = resp_data.get("final_grading_decision", {})
        grade_code = str(decision.get("grade_code", "NOT_EGG"))
        sorter_grade = _map_grade_to_sorter_contract(grade_code, is_egg)

        # Ambil & perbarui stats HANYA jika objek adalah telur valid
        current_stats = firebase_db_ref.child("sorter/stats").get()
        if not isinstance(current_stats, dict):
            current_stats = {"total_scanned": 0, "grade_a": 0, "grade_b": 0, "reject": 0}
        new_stats = {
            "total_scanned": int(current_stats.get("total_scanned", 0)),
            "grade_a": int(current_stats.get("grade_a", 0)),
            "grade_b": int(current_stats.get("grade_b", 0)),
            "reject": int(current_stats.get("reject", 0)),
        }
        if is_egg:
            new_stats["total_scanned"] += 1
            if sorter_grade == "GRADE_A":
                new_stats["grade_a"] += 1
            elif sorter_grade == "GRADE_B":
                new_stats["grade_b"] += 1
            else:
                new_stats["reject"] += 1

        capture_id = f"cap_{int(time.time() * 1000)}"
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
        captured_b64 = resp_data.get("captured_image")

        latest_result = _sanitize_for_json({
            "capture_id": capture_id,
            "timestamp": timestamp_str,
            "is_egg": is_egg,
            "sorter_grade": sorter_grade,
            "grade_code": grade_code,
            "inference_ms": inf_ms,
            "captured_image": captured_b64,
            "preprocessed_image": resp_data.get("preprocessed_image"),
            "lighting_analysis": resp_data.get("lighting_analysis"),
            "summary_360": resp_data.get("summary_360"),
            "angles": [
                {k: v for k, v in a.items() if k != "preprocessed_image"}
                for a in (resp_data.get("angles") or [])
            ],
            "opencv_geometry_inspection": resp_data.get("opencv_geometry_inspection"),
            "final_grading_decision": decision,
            "llm_interpretation": resp_data.get("llm_interpretation", ""),
        })

        update_payload: Dict[str, Any] = {
            "grade": sorter_grade,
            "status": "DONE",
            "stats": new_stats,
            "last_image": captured_b64,
            "latest_result": latest_result,
            "last_error": None,
        }
        firebase_db_ref.child("sorter").update(update_payload)

        if is_egg:
            geo = resp_data.get("opencv_geometry_inspection") or {}
            summary = resp_data.get("summary_360") or {}
            history_entry = _sanitize_for_json({
                "capture_id": capture_id,
                "timestamp": timestamp_str,
                "sorter_grade": sorter_grade,
                "grade_code": grade_code,
                "dominant_defect": summary.get("dominant_defect", "good"),
                "confidence": summary.get("confidence", 0.0),
                "length_mm": geo.get("length_mm", 0.0),
                "width_mm": geo.get("width_mm", 0.0),
                "esi_percentage": geo.get("esi_percentage", 0.0),
                "estimated_weight_gram": geo.get("estimated_weight_gram", 0.0),
            })
            firebase_db_ref.child("sorter/history").push(history_entry)

        return True
    except Exception as fb_err:
        print(f"[FIREBASE] ⚠️ Gagal mempublikasikan hasil ke /sorter: {fb_err}")
        return False


def _ensure_sorter_firebase_defaults():
    """Memastikan node /sorter dan konfigurasi alamat Flask tersedia di Firebase untuk ESP32-CAM."""
    if not FIREBASE_AVAILABLE or firebase_db_ref is None:
        return
    try:
        existing_sorter = firebase_db_ref.child("sorter").get()
        init_patch: Dict[str, Any] = {}
        if not isinstance(existing_sorter, dict) or not existing_sorter.get("status"):
            init_patch["status"] = "IDLE"
        if not isinstance(existing_sorter, dict) or not existing_sorter.get("grade"):
            init_patch["grade"] = "NONE"
        if not isinstance(existing_sorter, dict) or not isinstance(existing_sorter.get("stats"), dict):
            init_patch["stats"] = {"total_scanned": 0, "grade_a": 0, "grade_b": 0, "reject": 0}
        if isinstance(existing_sorter, dict):
            fb_cam_ip = (existing_sorter.get("config") or {}).get("esp32_cam_ip")
            if fb_cam_ip:
                with _sorter_config_lock:
                    SORTER_CONFIG["esp32_cam_ip"] = _normalize_cam_base_url(fb_cam_ip)
        if init_patch:
            firebase_db_ref.child("sorter").update(init_patch)

        lan_ip = _get_lan_ip()
        firebase_db_ref.child("sorter/config").update({
            "flask_api_ip": lan_ip,
            "flask_api_port": 8000,
            "flask_api_url": f"http://{lan_ip}:8000",
            "trigger_mode": SORTER_CONFIG["trigger_mode"],
        })
    except Exception as e:
        print(f"[SORTER] ⚠️ Gagal inisialisasi awal /sorter: {e}")


def sorter_watcher_loop():
    """
    Mode fallback opsional (SORTER_PULL_WATCHER=1):
    Flask memantau /sorter/status dan menarik /capture dari ESP32-CAM.
    Pada mode default (esp32_push), ESP32-CAM sendiri yang memantau /sorter/status
    lalu mengirim frame via POST /api/v1/predict?sync_firebase=1&compact=1.
    """
    print("[WATCHER] 🔄 Firebase Sorter Pull-Watcher aktif memantau /sorter/status ...")

    while True:
        try:
            status_val = firebase_db_ref.child("sorter/status").get()
            if status_val == "READY_TO_CAPTURE":
                print("\n[WATCHER] 📸 Status READY_TO_CAPTURE terdeteksi! Memulai siklus capture tunggal...")
                firebase_db_ref.child("sorter").update({"status": "PROCESSING"})

                try:
                    fb_ip = firebase_db_ref.child("sorter/config/esp32_cam_ip").get()
                    if fb_ip:
                        with _sorter_config_lock:
                            SORTER_CONFIG["esp32_cam_ip"] = _normalize_cam_base_url(fb_ip)
                except Exception:
                    pass

                with _sorter_config_lock:
                    cam_url = SORTER_CONFIG["esp32_cam_ip"]
                    timeout_s = float(SORTER_CONFIG["capture_timeout"])

                t_start = time.perf_counter()
                try:
                    img_bytes = _fetch_esp32_capture(cam_url, timeout_s=timeout_s)
                    resp_data = run_inspection_pipeline(
                        [(img_bytes, f"esp32_{int(time.time())}.jpg")],
                        include_captured_image=True,
                    )
                    inf_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                    resp_data["inference_ms"] = inf_ms
                    _publish_sorter_result_to_firebase(resp_data, inf_ms)

                    is_egg = bool(resp_data.get("is_egg", False))
                    decision = resp_data.get("final_grading_decision", {})
                    grade_code = str(decision.get("grade_code", "NOT_EGG"))
                    sorter_grade = _map_grade_to_sorter_contract(grade_code, is_egg)
                    print(f"[WATCHER] ✅ Siklus selesai ({inf_ms}ms): is_egg={is_egg}, grade={sorter_grade} -> DONE")

                except Exception as cap_err:
                    print(f"[WATCHER] ❌ Gagal capture/inferensi ({cam_url}): {cap_err}")
                    firebase_db_ref.child("sorter").update({
                        "grade": "REJECT",
                        "status": "DONE",
                        "last_error": str(cap_err),
                    })
        except Exception as loop_err:
            print(f"[WATCHER] ⚠️ Error polling Firebase: {loop_err}")

        time.sleep(float(SORTER_CONFIG["poll_interval"]))


def start_sorter_watcher():
    global _watcher_started
    if not FIREBASE_AVAILABLE or firebase_db_ref is None:
        print("[SORTER] ⚠️ Firebase belum aktif.")
        return

    _ensure_sorter_firebase_defaults()

    if SORTER_CONFIG["trigger_mode"] != "flask_pull":
        print("[SORTER] ✅ Mode Auto-Capture: ESP32-CAM Push (ESP32-CAM memantau /sorter/status -> POST /api/v1/predict)")
        return

    with _sorter_config_lock:
        if _watcher_started:
            return
        _watcher_started = True
        t = threading.Thread(target=sorter_watcher_loop, name="FirebaseSorterWatcher", daemon=True)
        t.start()


# ==============================================================================
# ROUTE CHATBOT: INTERAKSI TANYA-JAWAB AUDITOR MUTU (GOOGLE GEMINI)
# ==============================================================================
@app.route("/api/v1/chat", methods=["POST"])
def chat():
    """
    Endpoint Chatbot Interaktif dengan Google Gemini (gemini-3.5-flash)
    Terkunci ketat pada peran Auditor Mutu SNI 3926:2023.

    Payload JSON:
    {
        "message": "Kenapa telur ini masuk Mutu II?",
        "history": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ],
        "inspection_context": { ... }  // data respons dari /api/v1/predict
    }
    """
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"detail": "Pesan chat tidak boleh kosong."}), 400

    history = data.get("history", [])
    inspection_context = data.get("inspection_context", None)
    custom_api_key = data.get("api_key") or request.headers.get("X-Gemini-Key")

    try:
        reply_data = chat_with_gemini(
            user_message=user_message,
            history=history,
            inspection_context=inspection_context,
            custom_api_key=custom_api_key
        )
        return jsonify(reply_data), 200
    except Exception as e:
        return jsonify({
            "status": "error",
            "reply": f"Terjadi kesalahan pada layanan chat: {str(e)}",
            "model": DEFAULT_GEMINI_MODEL,
            "provider": "Google Gemini"
        }), 500


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
start_sorter_watcher()

if __name__ == "__main__":
    provider, _ = detect_active_provider()
    lan_ip = _get_lan_ip()
    print("\n" + "=" * 65)
    print(" 🚀 EGG QUALITY SORTING API SERVER AKTIF (FLASK)")
    print(" 🥚 Standar Regulasi : SNI 3926:2023 (Telur Ayam Konsumsi)")
    print(f" 🤖 LLM Model        : Google Gemini ({DEFAULT_GEMINI_MODEL})")
    print(f" 🔑 Status API Key   : {'AKTIF' if provider == 'gemini' else 'BELUM DISETEL (Setel GEMINI_API_KEY)'}")
    print(f" 🔥 Firebase RTDB    : {'TERHUBUNG' if FIREBASE_AVAILABLE else 'OFFLINE'}")
    print(f" ⚙️  Trigger Mode     : {SORTER_CONFIG['trigger_mode']}")
    print(f" 📷 Target ESP32-CAM : {SORTER_CONFIG['esp32_cam_ip']}")
    print(" 👉 API Localhost    : http://127.0.0.1:8000")
    print(f" 🌐 API LAN (ESP32)  : http://{lan_ip}:8000")
    print(" 📝 Frontend         : eggsort-dashboard (terpisah)")
    print("=" * 65 + "\n")
    app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
