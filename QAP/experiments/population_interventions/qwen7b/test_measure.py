"""A small CPU BF16 integration test for the intervention, projection and scoring paths."""
import json
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

if __package__:
    from . import scores, measure
else:
    import scores
    import measure


class Fixture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.sa = SimpleNamespace(D=torch.randn(4, 8), center=torch.randn(8), scale=torch.tensor(2.7))
        self.sw = SimpleNamespace(D=torch.randn(4, 8))
        self.A = torch.tensor([[1., 0., 0., 0.], [-2., 0., 0., 0.],
                               [0., .3, 0., 0.], [3., 0., 0., 0.]], dtype=torch.float64)
        self.bias = torch.randn(8, dtype=torch.float64)
        # Unscored write 3 is deliberately correlated with both scored writes.
        self.sw.D[3] = self.sw.D[0] + .4 * self.sw.D[1]
        self.z = torch.randn(22500, 8).bfloat16().float()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.SiLU(),
                                      torch.nn.Linear(12, 8)).bfloat16().eval().requires_grad_(False)
        self.u = torch.cat([measure.branch(self.mlp, x) for x in self.z.split(512)])
        self.codes = np.zeros((22500, 4), np.float32)
        self.codes[:303, 0] = .67
        self.codes[9350:9701, 1] = 1.5
        self.expanded = pd.DataFrame(dict(read=[0, 0, 1], write=[0, 1, 2], weight=[1., -2., .3],
                                          helpful=[True, False, True], block=3, fit=6,
                                          source_support=[303, 303, 351]))
        self.edits, self.ptr = measure.index_edits(self.codes, self.expanded)

    def test_end_to_end(self):
        V, E, F = measure.basis(self.sw.D.double(), self.A)
        self.assertFalse(torch.allclose(E[:, 0], F[:, 0]))
        pilot = measure.pilot(self.expanded, self.z, self.sa, self.sw, self.codes,
                              self.A, self.bias, V, E, F)
        diag = {}
        delta = measure.replay(self.mlp, self.z, self.u, self.sa, self.edits, diag)
        self.assertEqual(len(delta), 654)
        self.assertEqual(diag["paired"]["final_valid_rows"], 142)
        self.assertEqual(diag["all_positions"]["final_valid_rows"], 484)
        self.assertTrue(diag["passed"])
        obs = measure.project(3, self.expanded, self.edits, self.ptr, delta, V, E, F)
        measure.confirm_pilot(pilot, self.edits, obs, delta, V)
        self.assertTrue(pilot["passed"])
        json.dumps([pilot, diag], allow_nan=False)
        matched = self.expanded.assign(source_support=[303, 303, 250])
        edges, counts = scores.score_block(3, self.expanded, matched, self.edits, obs, np.arange(9600))
        self.assertEqual(counts[scores.EXPANDED]["projections"], 957)
        self.assertEqual(counts[scores.MATCHED]["unique_edits"], 553)
        self.assertEqual(edges.n_positions.tolist(), [303, 303, 250, 303, 303, 351])
        for row in edges.itertuples():
            valid = self.codes[:, row.read] > 0
            if row.sample == scores.MATCHED:
                valid[9600:] = False
            t = np.flatnonzero(valid)
            a = torch.tensor(self.codes[t, row.read])
            changed = self.z[t] - (a[:, None] * self.sa.D[row.read]) * self.sa.scale
            actual = (measure.branch(self.mlp, changed) - self.u[t]).double() @ V[row.write]
            full = -(self.A[:, row.read] @ self.sw.D.double() @ V[row.write]) * a.double()
            self.assertAlmostEqual(row.abs_y_sum, float(actual.abs().sum()))
            self.assertAlmostEqual(row.full_abs_error_sum, float((full - actual).abs().sum()))

    def test_fail_closed(self):
        self.u[-1, 0] += .5  # last valid row, outside the fixture's edits
        diag = {}
        with self.assertRaises(ArithmeticError):
            measure.replay(self.mlp, self.z, self.u, self.sa, self.edits, diag)
        self.assertFalse(diag["passed"])
        self.assertEqual(diag["mismatches"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
