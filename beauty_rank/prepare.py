"""Rebuild the anonymized reference histogram from a local, screened snapshot."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2

from . import ROOT, model_score, model_session


def aggregate(scores):
    groups = {"male": Counter(), "female": Counter(), "all": Counter()}
    for label, value in scores:
        group = {"男": "male", "女": "female", "待定": None}[label]
        bucket = round(100 * value)
        groups["all"][bucket] += 1
        if group:
            groups[group][bucket] += 1
    if not all(groups.values()):
        raise ValueError("empty reference group")
    return {name: sorted(hist.items()) for name, hist in groups.items()}


def score_rows(rows, crops, session):
    for row in rows:
        if row["作品"] not in {"B", "BL"}:
            continue
        path = crops / (row["编号"] + ".png")
        crop = cv2.imread(str(path))
        if crop is None or crop.shape != (224, 224, 3):
            raise ValueError("missing or invalid aligned crop")
        yield row["外观"], model_score(session, crop)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("csv", type=Path)
    cli.add_argument("crops", type=Path)
    args = cli.parse_args()
    session = model_session(ROOT / "beauty-int8.onnx")
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        data = aggregate(score_rows(csv.DictReader(stream), args.crops, session))
    (ROOT / "bangdream.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
