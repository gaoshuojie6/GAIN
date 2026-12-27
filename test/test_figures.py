"""CPU checks for the published data and plotting interface."""
import ast
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from reproduce_figures import TASKS, FIGURES, ROOT


def records(path):
    with (FIGURES / path).open(newline="") as f:
        return list(csv.DictReader(f))


class FigureTests(unittest.TestCase):
    def test_sources(self):
        for key, (script, output) in TASKS.items():
            with self.subTest(key=key):
                directory = FIGURES / key
                self.assertTrue((directory / script).is_file())
                self.assertTrue((directory / ("reference" + Path(output).suffix)).is_file())
        for path in [*ROOT.glob("*.py"), *FIGURES.rglob("*.py"), *(ROOT/"code").rglob("*.py")]:
            ast.parse(path.read_bytes(), filename=str(path))

    def test_hour_six(self):
        rows = records("fig06/tables/all_hours.csv")
        row, = [r for r in rows if (r["variable"], r["metric"], r["hour"]) == ("z500", "rmse", "6")]
        self.assertEqual(int(row["n_starts"]), 24)
        np.testing.assert_allclose([float(row[k]) for k in ("obs_only", "uniform", "flow")],
                                   [10.466, 9.579, 9.406], atol=.0005, rtol=0)

    def test_two_noise_levels(self):
        for key, noise in [("fig04", 0.0), ("rev04", 0.03)]:
            rows = records("rev04/A0_figure4_paired_metrics.csv")
            with np.load(FIGURES / key / "fields.npz", allow_pickle=False) as z:
                self.assertNotIn("source", z.files)
                for i, var in enumerate(("Z500", "T850", "u850")):
                    case, = [r for r in rows if r["sample"] == "global" and
                             float(r["noise_fraction"]) == noise and r["field"] == var]
                    a = z["ensemble"][i].astype(float)
                    y = z["truth"][i].astype(float)
                    keep = z["support"][i] & np.isfinite(a).all(0) & np.isfinite(y)
                    keep &= np.abs(z["lat"][:, None]) < 90
                    self.assertEqual(keep.sum(), int(case["points"]))
                    weights = np.broadcast_to(np.cos(np.deg2rad(z["lat"]))[:, None], y.shape)
                    rmse = np.sqrt(np.average((a.mean(0)[keep] - y[keep])**2, weights=weights[keep]))
                    self.assertAlmostEqual(rmse, float(case["rmse"]), places=6)

    def test_limits(self):
        self.assertEqual({int(r["cases"]) for r in records("cold10/Figure9.csv")}, {10})
        scores = records("gfs/scores.csv")
        self.assertEqual({r["valid_utc"] for r in scores}, {f"20240514{h:02}" for h in range(6)})
        series = json.loads((FIGURES / "fig07/scores.json").read_text())
        self.assertEqual(len(series), 241)
        rows = records("fig07/hourly.csv")
        self.assertEqual(len(rows), 241*5)
        for row in rows:
            r = series[int(row["hour"])]
            self.assertEqual(float(row["ensemble_mean_rmse"]), r["mean"][row["field"]])

    def test_index_links(self):
        import re
        for doc in (ROOT / "README.md", ROOT / "docs/README.md", ROOT / "docs/zh.md", ROOT / "LICENSES.md"):
            text = doc.read_text()
            for link in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"', text):
                target = "".join(link).split("#")[0]
                if target and not target.startswith("https://"):
                    self.assertTrue((doc.parent / target).exists(), f"{doc.name} missing {target}")
        readme = (ROOT / "README.md").read_text()
        for key in TASKS:
            self.assertIn(f"`{key}`", readme)
