"""CPU checks for the archive. No network, images or original checkpoints needed."""
import ast
import csv
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


class ArchiveTests(unittest.TestCase):
    def test_profiles(self):
        with (ROOT / "experiments/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(len(rows), 88)
        self.assertEqual(sum(int(r["completion_marker"]) for r in rows), 84)
        names = {r["campaign"] for r in rows}
        self.assertEqual(len(names), 17)
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "cfg"}
        for name in sorted(names):
            with self.subTest(name=name), patch.dict(os.environ, {"HC_PROFILE": name}):
                cfg = runpy.run_path(str(ROOT / "config.py"))
                self.assertEqual(set(cfg["PROFILES"]), names)
                self.assertFalse(attrs.difference(cfg))
                self.assertIn(cfg["DATASET"], ("inaturalist19_h", "inat21"))
                self.assertEqual(cfg["SEEDS"], [42])
                self.assertEqual(cfg["EXPERIMENT_NAME"], name)
                self.assertIn(cfg["HAF_MONITOR"], ("val_loss", "val_ce"))
                self.assertEqual(len(set(cfg["EXPERIMENTS"])), len(cfg["EXPERIMENTS"]))
                expected = {r["run_directory"] for r in rows if r["campaign"] == name}
                paths = set()
                for variant, param in cfg["EXPERIMENTS"]:
                    if variant == "soft_cousin":
                        label = f"soft_cousin_b{param[0]:g}_g{param[1]:g}"
                    else:
                        label = variant if param is None else f"{variant}_{param}"
                    paths.add(f"runs/{label.replace('.', 'p')}_seed42/{cfg['STAGES'][0]}")
                self.assertEqual(paths, expected)
                for spec in cfg["STAGE_SETTINGS"].values():
                    for field in ("max_epochs", "learning_rate", "patience"):
                        self.assertGreater(spec[field], 0)

    def test_haf_diagnostics(self):
        import torch
        from common.training import epoch_pass

        class Probe(torch.nn.Module):
            def forward(self, logits, targets):
                self.last_diagnostics = {"pairs": (len(targets), 1), "empty": (0, 0)}
                return torch.nn.functional.cross_entropy(logits, targets)

        x, y = torch.tensor([[2., 1.], [1., 2.]]), torch.tensor([0, 1])
        result = epoch_pass(torch.nn.Identity(), [(x, y), (x[:1], y[:1])],
                            Probe(), torch.device("cpu"))
        self.assertEqual(result["pairs"], 1.5)
        self.assertEqual(result["empty"], 0.)
        self.assertEqual(result["accuracy"], 1.)

    def test_soft_cousin(self):
        import numpy as np
        from methods.mbm import build_soft_label_matrix
        from methods.soft_cousin import build_soft_cousin_matrix

        ranks = np.array([[0, 1, 2, 2], [1, 0, 2, 2], [2, 2, 0, 1], [2, 2, 1, 0]])
        distances = ranks / 2.
        mbm = build_soft_label_matrix(distances, 5)
        for gamma in (0, .5, 1):
            targets = build_soft_cousin_matrix(ranks, distances, 5, gamma)
            np.testing.assert_allclose(targets.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(targets.diagonal(), mbm.diagonal())
            if gamma == 0:
                np.testing.assert_array_equal(targets, mbm)


if __name__ == "__main__":
    unittest.main()
