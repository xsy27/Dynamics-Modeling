"""Safety checks without matches. The original measurement and model files stay read only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from check import LIVE, ROOT, lanes
from match import dev_starts
from scorecard import trial
from verify import signature, traces

sys.path.insert(0, str(ROOT))
from brain.open_value import OpeningValue, SAMPLES


class Measurement(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name) / "trial.json"
        self.report = json.loads((ROOT / "qualification.json").read_text())
        self.rows = self.report["lanes"]["palm-north"]["rows"]

    def allowed(self):
        self.file.write_text(json.dumps(self.report))
        return {l.name for l in lanes(self.file)}

    def test_release(self):
        self.assertEqual(self.allowed(), LIVE)

    def test_duplicate(self):
        self.rows[2]["seed"] = self.rows[0]["seed"]
        self.assertNotIn("palm-north", self.allowed())

    def test_missing_contact(self):
        self.rows[0]["timed_support"] = False
        self.assertNotIn("palm-north", self.allowed())

    def test_small_sample(self):
        del self.rows[127:]
        self.assertNotIn("palm-north", self.allowed())

    def test_fall(self):
        self.rows[-1]["result"] = "fell"
        self.assertNotIn("palm-north", self.allowed())

    def test_different_expert(self):
        self.report["experts"]["palm"] = "other"
        with self.assertRaises(ValueError):
            self.allowed()

    def test_changed_control(self):
        self.report["source_files"]["parkour_skills.py"] = "other"
        with self.assertRaises(ValueError):
            self.allowed()


class Decisions(unittest.TestCase):
    def test_local_starts_only(self):
        for seed in (0, 3999, 100000):
            with self.assertRaises(ValueError):
                dev_starts(seed, 1)

    def test_history(self):
        value = OpeningValue()
        xy = [(k, np.array([-0.8 + 0.01 * k, 4.8])) for k in SAMPLES]
        self.assertTrue(np.isfinite(value.gain(xy)))
        self.assertEqual(value.gain(xy[:-1]), -np.inf)
        self.assertEqual(value.gain(xy), value.gain(xy + [(49, np.array([-4.0, 0.0]))]))

    def test_slow_start(self):
        value = OpeningValue()
        self.assertEqual(value.gain([(0, np.array([1.0, 1.0]))]), -np.inf)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            start, copy = directory / "a.npz", directory / "b.npz"
            np.savez(start, qpos=np.arange(5), command=np.arange(7))
            np.savez_compressed(copy, command=np.arange(7), qpos=np.arange(5))
            self.assertEqual(signature(start), signature(copy))
            np.savez(copy, command=np.arange(7), qpos=np.arange(5) + 1)
            self.assertNotEqual(signature(start), signature(copy))
            with self.assertRaises(ValueError):
                traces(directory, [start])

    def test_missing_hand_support(self):
        t = dict(
            start=42,
            lane="palm-north",
            kind="palm",
            over=True,
            under=True,
            passage={"timed_support": False},
            release={"stable": True},
        )
        a = dict(start=42, lane=t["lane"], arrival=135)
        self.assertEqual(trial(t, a, 240)["physical_check"], 0)
        t["passage"]["timed_support"] = True
        self.assertEqual(trial(t, a, 240)["physical_check"], 1)

    def test_interrupted(self):
        t = dict(
            start=5,
            lane="bench-south",
            kind="duck",
            under=True,
            over=False,
            release=None,
            contacts=[],
            headroom=0.12,
        )
        a = dict(start=5, lane=t["lane"], arrival=70)
        self.assertEqual(trial(t, a, 100)["recovery"], "end_before_check")
        self.assertEqual(trial(t, a, 160)["recovery"], "missing")
        t["release"] = {"stable": False}
        self.assertEqual(trial(t, a, 160)["recovery"], "unstable")


if __name__ == "__main__":
    unittest.main()
