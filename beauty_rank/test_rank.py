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
        data = json.loads((ROOT / "bangdream.json").read_text())
        self.assertEqual({k: sum(n for _, n in v) for k, v in data.items()},
                         {"male": 1882, "female": 750, "all": 2922})
        hist = [(10, 2), (20, 1)]
        self.assertEqual([percentile(hist, score, "all")["top_percent"]
                          for score in (0, 10, 20, 30)], [100, 100, 50, 25])
        self.assertEqual(aggregate([("女", 2), ("男", 1), ("待定", 1)])["all"],
                         [(100, 2), (200, 1)])
        self.assertEqual(list(score_rows([{"作品": "L"}], None, None)), [])

    def test_inference(self):
        im = np.full((224, 224, 3), 127, dtype=np.uint8)
        face = SimpleNamespace(kps=_TARGET, bbox=[24, 32, 200, 218])
        self.assertTrue(np.array_equal(align(im, _TARGET), im))
        self.assertIsNone(align(im, np.zeros((5, 2))))
        group = SimpleNamespace(session=SimpleNamespace(run=lambda *_: [np.array([[0, 1]])]))
        app = SimpleNamespace(models={"genderage": group})
        fake = SimpleNamespace(run=lambda *_: [np.array([[1., 0.]])])
        with patch("beauty_rank.resources", return_value=(fake, {"male": [(100, 2)]})):
            self.assertEqual(rank_face(im, face, app)["reference"], "male")
        with patch("beauty_rank.resources", return_value=None):
            self.assertIsNone(rank_face(im, face, app))
        with patch.dict(os.environ, BEAUTY_RANK_ENABLED="0"):
            self.assertIsNone(rank_face(im, face, app))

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
