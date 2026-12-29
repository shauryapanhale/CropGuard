import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, "src")
import api
from features import feats


class TripTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        db = patch.object(api, "DB", str(Path(folder.name) / "test.db"))
        db.start()
        self.addCleanup(db.stop)
        self.client = TestClient(api.app)

    def upload(self, data):
        return self.client.post("/analyze", files={"file": ("trip.csv", data)})

    def test_invalid(self):
        header = "t,ax,ay,az,gx,gy,gz,temp\n"
        for step, temp in [(0, "27"), (.02, "27"), (.01, "nan"), (.01, "bad")]:
            body = "".join(f"{i*step},0,0,1,0,0,0,{temp}\n" for i in range(200))
            self.assertEqual(self.upload(header + body).status_code, 422)
        for data in ["", "t\n1", header + "0,0,0,1,0,0,0,25\n"]:
            self.assertEqual(self.upload(data).status_code, 422)
        self.assertEqual(self.client.get("/trips").json(), [])

    def test_stationary(self):
        self.assertTrue(np.isfinite(list(feats(np.tile([0.,0.,1.], (200,1)), np.zeros((200,3))).values())).all())

    def test_samples(self):
        self.assertEqual(self.client.get("/ui/").status_code, 200)
        for f in sorted(Path("data/trips").glob("trip_real*.csv")):
            result = self.upload(f.read_bytes())
            self.assertEqual(result.status_code, 200, result.text)
            r = result.json()
            print(f.name, r["risk_score"], r["window_counts"])
            self.assertEqual(r["sample_rate_hz"], 100)
            if "heat" in f.name:
                self.assertEqual(r["temperature"]["seconds_above_35c"], 42.8)
            self.assertEqual(self.client.get("/trips/" + str(r["trip_id"])).json(), r)
        self.assertEqual(len(self.client.get("/trips").json()), 2)
