"""Optional per-face ranking. Uses the same alignment as the offline sample."""
from functools import lru_cache
import json
import logging
import math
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


def reference_group(image, box, session):
    x1, y1, x2, y2 = map(float, box)
    scale = 96 / (1.5 * max(x2 - x1, y2 - y1))
    mat = np.array([[scale, 0., 48 - (x1+x2)*0.5*scale],
                    [0., scale, 48 - (y1+y2)*0.5*scale]])
    square = cv2.warpAffine(image, mat, (96, 96))
    blob = cv2.dnn.blobFromImage(square, swapRB=True)
    f, m = session.run(None, {"data": blob})[0][0, :2]
    delta = float(m - f)
    limit = math.log(0.7 / 0.3)
    return "male" if delta >= limit else "female" if delta <= -limit else "all"


def percentile(hist, bucket, group):
    # Include ties and the query itself, so that even the highest score
    # receives a non-zero "top X%" value.
    total = sum(count for _, count in hist)
    above = sum(count for value, count in hist if value >= bucket)
    return {"reference": group, "sample_count": total,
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
        tables = json.loads((ROOT / "bangdream.json").read_text(encoding="utf-8"))
        return model_session(ROOT / "beauty-int8.onnx"), tables
    except Exception as exc:
        LOGGER.warning("Could not load ranking model (%s)", type(exc).__name__)
        return None


def model_score(session, crop):
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (224, 224), (127.5,) * 3, swapRB=True)
    attractive, other = session.run(None, {"image": blob})[0][0]
    # Log-odds preserve softmax ordering without losing precision near 0 and 1.
    return float(attractive - other)


@lru_cache(maxsize=16)
def _warn_once(kind):
    LOGGER.warning("Optional fan ranking unavailable (%s)", kind)


def rank_face(image, face, app):
    if os.getenv("BEAUTY_RANK_ENABLED", "1") == "0":
        return None
    try:
        crop = align(image, np.asarray(face.kps))
        if crop is None:
            return None
        group = reference_group(image, face.bbox, app.models["genderage"].session)
        # Serialize cold start and CPU inference, including concurrent sync requests.
        with _LOCK:
            loaded = resources()
            if loaded is None:
                return None
            session, tables = loaded
            bucket = round(100 * model_score(session, crop))
        return percentile(tables[group], bucket, group)
    except Exception as exc:
        _warn_once(type(exc).__name__)
        return None
