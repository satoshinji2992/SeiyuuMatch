import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import server
from . import ROOT, _TARGET, align, percentile, rank_face, live_crop, normalize_detail
from .prepare import aggregate, score_rows


class RankTests(unittest.TestCase):
    def test_reference(self):
        data = json.loads((ROOT / "all_faces.json").read_text())
        self.assertEqual({k: sum(n for _, n in v) for k, v in data.items()},
                         {"all": 3413})
        hist = [(10, 2), (20, 1)]
        self.assertEqual([percentile(hist, score)["top_percent"]
                          for score in (0, 10, 20, 30)], [100, 100, 50, 25])
        self.assertEqual(aggregate([2, 1, 1])["all"],
                         [(100, 2), (200, 1)])

    def test_cross_project(self):
        rows = [{"编号": "one", "作品": "B"}, {"编号": "two", "作品": "L"},
                {"编号": "three", "作品": "BL"}, {"编号": "three", "作品": "BL"}]
        with patch("beauty_rank.prepare.cv2.imread", return_value=np.zeros((224, 224, 3))), \
                patch("beauty_rank.prepare.model_score", return_value=1.0):
            self.assertEqual(list(score_rows(rows, ROOT, None)), [1., 1., 1.])

    def test_inference(self):
        im = np.random.default_rng(11).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        face = SimpleNamespace(kps=_TARGET, det_score=0.9, bbox=[24, 32, 200, 218])
        self.assertTrue(np.array_equal(align(im, _TARGET), im))
        self.assertIsNone(align(im, np.zeros((5, 2))))
        fake = SimpleNamespace(run=lambda *_: [np.array([[1., 0.]])])
        with patch("beauty_rank.resources", return_value=(fake, {"all": [(100, 2)]})):
            self.assertEqual(rank_face(im, face)["reference"], "all")
        with patch("beauty_rank.resources", return_value=None):
            self.assertIsNone(rank_face(im, face))
        with patch.dict(os.environ, BEAUTY_RANK_ENABLED="0"):
            self.assertIsNone(rank_face(im, face))

    def test_quality_gate(self):
        im = np.random.default_rng(7).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        face = SimpleNamespace(kps=_TARGET, det_score=0.9, bbox=[24, 32, 200, 218])
        with patch("beauty_rank.resources") as model:
            blurred = cv2.GaussianBlur(im, (0, 0), 12.0)
            self.assertEqual(rank_face(blurred, face), {"status": "low_quality"})
            face.bbox = [20, 20, 71, 90]
            self.assertEqual(rank_face(im, face), {"status": "low_quality"})
            face.bbox = [20, 20, 140, 170]
            face.det_score = 0.4
            self.assertEqual(rank_face(im, face), {"status": "low_quality"})
            model.assert_not_called()

    def test_portrait_normalization(self):
        crop = np.random.default_rng(21).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        original = crop.copy()
        expected = cv2.resize(crop, (352, 352))
        jpeg = cv2.imencode(".jpg", expected, [cv2.IMWRITE_JPEG_QUALITY, 10])[1]
        expected = cv2.resize(cv2.imdecode(jpeg, 1), (224, 224))
        np.testing.assert_array_equal(live_crop(crop), expected)
        normalized = normalize_detail(expected)
        self.assertEqual(normalized.shape, (224, 224, 3))
        np.testing.assert_array_equal(crop, original)

    def test_group_photo(self):
        image = np.random.default_rng(33).integers(0, 256, (251, 466, 3), dtype=np.uint8)
        faces = [SimpleNamespace(normed_embedding=np.array([1., 0.]),
                                 bbox=np.array([x, 10, x + w, 189]), det_score=0.9,
                                 kps=_TARGET + [x, 0]) for x, w in ((0, 40), (224, 180))]
        fake = SimpleNamespace(run=lambda *_: [np.array([[1., 0.]])])
        with patch.object(server, "detect_faces_insightface", return_value=(image, faces)), \
                patch("beauty_rank.resources", return_value=(fake, {"all": [(100, 2)]})) as load:
            results = server.recognize_insightface(
                None, ["test"], ["bangdream"], ["mygo"], np.array([[1., 0.]]),
                np.array([1.]), b"", .5, {"bangdream:mygo"})
        self.assertEqual(len(results), 2)
        load.assert_called_once()
        self.assertEqual(results[0]["beauty_rank"], {"status": "low_quality"})
        self.assertEqual(results[1]["beauty_rank"]["reference"], "all")
        self.assertTrue(all(r["similarity"] == 1.0 for r in results))

    def test_history(self):
        record = {"name": "test", "beauty_rank": {"reference": "all"}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "HISTORY_DIR", tmp), \
                patch.object(server, "HISTORY_LOCK_FILE", str(Path(tmp) / "lock")):
            server.append_history({"faces": [record]}, "sync")
            server.append_history({"faces": ["test"], "details": [record]}, "queue")
            for day in ("sync", "queue"):
                text = Path(server.daily_history_file(day)).read_text()
                self.assertNotIn("beauty_rank", text)
                self.assertIn("test", text)
        self.assertIn("beauty_rank", record)
