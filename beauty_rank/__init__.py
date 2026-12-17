"""Optional per-face ranking. Uses the same alignment as the offline sample."""
from functools import lru_cache
import json
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
_LOCK = threading.Lock()
_TARGET = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                    [56.0252, 71.7366], [41.5493, 92.3655],
                    [70.7299, 92.2041]], dtype=np.float64) * 2


# Historical crops came from JPEG-10 photos. Match that compression on a
# fixed-size portrait so an 8px JPEG block never covers more of a small face.
HISTORY_JPEG_QUALITY = 10
PORTRAIT_SIZE = 352


def live_crop(aligned):
    portrait = cv2.resize(aligned, (PORTRAIT_SIZE, PORTRAIT_SIZE))
    ok, encoded = cv2.imencode(".jpg", portrait, [cv2.IMWRITE_JPEG_QUALITY, HISTORY_JPEG_QUALITY])
    if not ok:
        raise ValueError("portrait encoding failed")
    return cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (224, 224))


def align(image, points):
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    x, y = points.T
    a = np.column_stack([x, -y, np.ones(5), np.zeros(5)])
    b = np.column_stack([y, x, np.zeros(5), np.ones(5)])
    (u, v, tx, ty), _, rank, _ = np.linalg.lstsq(
        np.vstack((a, b)), _TARGET.T.ravel(), rcond=None)
    if rank < 4 or u*u + v*v < 1e-10:
        return None
    mat = np.array([[u, -v, tx], [v, u, ty]])
    return cv2.warpAffine(image, mat, (224, 224), borderValue=(127, 127, 127))


def percentile(hist, bucket):
    # Include ties and the query itself, so that even the highest score
    # receives a non-zero "top X%" value.
    total = sum(count for _, count in hist)
    above = sum(count for value, count in hist if value >= bucket)
    return {"reference": "all", "sample_count": total,
            "top_percent": round(100 * (above + 1) / (total + 1), 3)}


def model_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def resources():
    try:
        tables = json.loads((ROOT / "all_faces.json").read_text(encoding="utf-8"))
        return model_session(ROOT / "beauty-int8.onnx"), tables
    except Exception as exc:
        LOGGER.warning("Could not load ranking model (%s)", type(exc).__name__)
        return None


def normalize_detail(crop):
    """Equalize spatial detail after alignment, shared by live and offline scores."""
    small = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(small, (0, 0), 1.1)
    return cv2.resize(smooth, (224, 224), interpolation=cv2.INTER_LINEAR)


def model_score(session, crop):
    crop = normalize_detail(crop)
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (224, 224), (127.5,) * 3, swapRB=True)
    attractive, other = session.run(None, {"image": blob})[0][0]
    # Log-odds preserve softmax ordering without losing precision near 0 and 1.
    return float(attractive - other)


@lru_cache(maxsize=16)
def _warn_once(kind):
    LOGGER.warning("Optional fan ranking unavailable (%s)", kind)


def has_detail(crop):
    # Measure edges on the original aligned face, before JPEG blocking can
    # create false edges. Avoid hair and most of the background.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)[19:54, 12:52]
    edges = cv2.Laplacian(roi, cv2.CV_32F)[1:-1, 1:-1]
    return edges.std() >= 0.22 * max(12.0, roi.std())


def rank_face(image, face):
    if os.getenv("BEAUTY_RANK_ENABLED", "1") == "0":
        return None
    try:
        # The smallest face in the screened reference has a 52 px short side.
        x1, y1, x2, y2 = face.bbox
        width = min(x2, image.shape[1]) - max(x1, 0)
        height = min(y2, image.shape[0]) - max(y1, 0)
        if min(width, height) < 52 or face.det_score < 0.55:
            return {"status": "low_quality"}
        points = np.asarray(face.kps)
        source = align(image, points)
        if source is None or not has_detail(source):
            return {"status": "low_quality"}
        crop = live_crop(source)
        # Serialize cold start and CPU inference, including concurrent sync requests.
        with _LOCK:
            loaded = resources()
            if loaded is None:
                return None
            session, tables = loaded
            bucket = round(100 * model_score(session, crop))
        return percentile(tables["all"], bucket)
    except Exception as exc:
        _warn_once(type(exc).__name__)
        return None
