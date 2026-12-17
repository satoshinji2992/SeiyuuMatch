import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import server
from . import ROOT, _TARGET, align, percentile, rank_face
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
        im = np.full((224, 224, 3), 127, dtype=np.uint8)
        face = SimpleNamespace(kps=_TARGET, bbox=[24, 32, 200, 218])
        self.assertTrue(np.array_equal(align(im, _TARGET), im))
        self.assertIsNone(align(im, np.zeros((5, 2))))
        fake = SimpleNamespace(run=lambda *_: [np.array([[1., 0.]])])
        with patch("beauty_rank.resources", return_value=(fake, {"all": [(100, 2)]})):
            self.assertEqual(rank_face(im, face)["reference"], "all")
        with patch("beauty_rank.resources", return_value=None):
            self.assertIsNone(rank_face(im, face))
        with patch.dict(os.environ, BEAUTY_RANK_ENABLED="0"):
            self.assertIsNone(rank_face(im, face))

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
