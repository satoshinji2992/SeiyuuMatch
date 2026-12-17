"""Rebuild the anonymized reference histogram from a local, screened snapshot."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2

from . import ROOT, SCORE_SCALE, model_score, model_session


def aggregate(scores):
    hist = Counter(round(SCORE_SCALE * value) for value in scores)
    if not hist:
        raise ValueError("empty reference group")
    return {"all": sorted(hist.items())}


def score_rows(rows, crops, session):
    seen = set()
    for row in rows:
        face_id = row["编号"]
        if face_id in seen:
            continue
        seen.add(face_id)
        path = crops / (face_id + ".png")
        crop = cv2.imread(str(path))
        if crop is None or crop.shape != (224, 224, 3):
            raise ValueError("missing or invalid aligned crop")
        yield model_score(session, crop)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("csv", type=Path)
    cli.add_argument("crops", type=Path)
    args = cli.parse_args()
    session = model_session(ROOT / "fpem.onnx")
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        data = aggregate(score_rows(csv.DictReader(stream), args.crops, session))
    (ROOT / "all_faces.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
