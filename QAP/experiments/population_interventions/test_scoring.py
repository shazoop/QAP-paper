"""CPU-only scoring checks. Run directly with Python from any directory."""
import unittest

import numpy as np
import pandas as pd

import scoring


def toy():
    # Three outgoing edges for one read and one for the other. Edges share positions.
    ref = pd.DataFrame(dict(block=[0]*4, read=[0, 0, 0, 1], write=[0, 1, 2, 0],
                            source_support=[2, 2, 2, 1], weight=[1, -1, 1, 1], D=[1., 0., -1., 2.]))
    obs = pd.DataFrame(dict(
        block=[0]*7, read=[0]*6 + [1], write=[0, 0, 1, 1, 2, 2, 0], row=[0, 1]*3 + [1],
        weight=[1, 1, -1, -1, 1, 1, 1], y=[2., 0, -1, -2, 1, 2, 3],
        full=[2., 1, -1, -2, 0, -1, 3], edge=[1., 0, 1, 2, 1, 2, -3],
        clean_code=[1., 0, 0, 0, 0, 1, 0], edited_code=[1., 0, 0, 0, 1, 0, 0],
    )).sample(frac=1, random_state=3)
    return {k: v.to_numpy(copy=True) for k, v in obs.items()}, ref


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.edges = scoring.score_edges(*toy())
        cls.blocks, cls.totals, _ = scoring.aggregate(cls.edges, blocks=[0])

    def edge(self, subset, read, write):
        e = self.edges.set_index(["subset", "read", "write"])
        return e.loc[(subset, read, write)]

    def test_zero_and_ratio_of_sums(self):
        e = self.edge("all", 0, 0)
        self.assertEqual(e.observations, 2)
        self.assertEqual(e.full_sign, 50)
        self.assertEqual(e.edge_sign, 50)
        self.assertEqual(e.full_error, .5)
        self.assertEqual(e.edge_error, .5)
        self.assertAlmostEqual(self.edge("all", 0, 2).full_error, 4/3)

    def test_inactive_target_only_and_zero_denominator(self):
        e = self.edge("inactive", 0, 0)
        self.assertEqual(e.observations, 1)
        self.assertEqual(e.full_sign, 0)
        self.assertEqual(e.edge_sign, 0)
        self.assertEqual(e.full_numerator, 1)
        self.assertTrue(np.isnan(e[["full_error", "edge_error", "error_gain"]].to_numpy(float)).all())
        self.assertEqual(self.edge("inactive", 0, 1).observations, 2)
        empty = self.edge("inactive", 0, 2)
        self.assertEqual(empty.observations, 0)
        self.assertTrue(np.isnan(empty[list(scoring.SCORES)].to_numpy(float)).all())
        row = self.totals.set_index("subset").loc["inactive"]
        self.assertEqual((row.reads, row.edges, row.observations), (2, 3, 4))
        self.assertEqual((row.error_reads, row.error_edges, row.error_observations), (2, 2, 3))
        self.assertAlmostEqual(row.full_sign, 200/3)
        self.assertAlmostEqual(row.full_sign_se, 100/3)
        self.assertEqual(row.error_gain, 2)
        self.assertEqual(row.error_gain_se, 0)
        self.assertEqual(row.zero_denominators, 1)

    def test_tiny_positive_denominator(self):
        obs, ref = toy()
        obs["y"][obs["read"] == 1] = 1.e-15
        scores = scoring.score_edges(obs, ref)
        self.assertAlmostEqual(scores.query("read == 1").iloc[0].full_error * 1.e-15, 3.)

    def test_paired_edge_weighting(self):
        # The first read has three outgoing edges and the second has one.
        expected = {
            "full_sign": [50, 100, 0, 100],
            "edge_sign": [50, 0, 100, 0],
            "sign_gain": [0, 100, -100, 100],
            "full_error": [.5, 0, 4/3, 0],
            "edge_error": [.5, 2, 0, 2],
            "error_gain": [0, 2, -4/3, 2],
        }
        for frame in (self.blocks, self.totals):
            row = frame.set_index("subset").loc["all"]
            self.assertEqual((row.reads, row.edges, row.observations), (2, 4, 7))
            for metric, values in expected.items():
                se = np.std(values, ddof=1) / 2
                self.assertAlmostEqual(row[metric], np.mean(values))
                self.assertAlmostEqual(row[metric + "_se"], se)
                self.assertAlmostEqual(row[metric + "_ci95"], 1.96 * se)
                for q, suffix in zip([25, 50, 75], ["_q1", "_median", "_q3"]):
                    self.assertAlmostEqual(row[metric + suffix], np.percentile(values, q))
        neg = self.totals.set_index("subset").loc["negative"]
        self.assertEqual(neg.full_sign, 100)
        self.assertTrue(np.isnan(neg.full_sign_se))
        self.assertEqual(self.totals.set_index("subset").loc["nonhelpful"].edges, 2)

    def test_six_blocks_and_missing_groups(self):
        # Three blocks have an extra perfect edge. Pool all 27 edges.
        copies = [self.edges.assign(block=b) for b in scoring.BLOCKS]
        plus = [self.edges.query("read == 1").assign(block=b, read=2) for b in scoring.BLOCKS[3:]]
        full = pd.concat(copies + plus, ignore_index=True)
        _, totals, _ = scoring.aggregate(full)
        row = totals.set_index("subset").loc["all"]
        values = [50, 100, 0, 100] * 6 + [100] * 3
        self.assertEqual((row.reads, row.edges), (15, 27))
        self.assertAlmostEqual(row.full_sign, np.mean(values))
        self.assertAlmostEqual(row.full_sign_se, np.std(values, ddof=1) / np.sqrt(27))
        self.assertEqual(row.full_sign_median, 100)
        # Each block contains one negative edge. Its block SE is undefined,
        # but the pooled SE across six identical edge scores is zero.
        self.assertEqual(totals.set_index("subset").loc["negative"].full_sign_se, 0)
        # Block 0 no longer contains a negative edge or any inactive positions.
        full.loc[full.block == 0, "weight"] = 1
        full = full[~((full.block == 0) & (full.subset == "inactive"))]
        blocks, totals, _ = scoring.aggregate(full)
        for subset in ["negative", "inactive"]:
            row = totals.set_index("subset").loc[subset]
            self.assertEqual(row.missing_blocks, "0")
            self.assertEqual(row.missing_error_blocks, "0")
            self.assertTrue(np.isfinite(row.full_sign))
            self.assertTrue(np.isfinite(row.edge_error))
            empty = blocks.set_index(["subset", "block"]).loc[(subset, 0)]
            self.assertEqual(empty.edges, 0)
            self.assertTrue(np.isnan(empty.full_sign))

    def test_no_inactive_observations(self):
        obs, ref = toy()
        obs["clean_code"][:] = 1.
        _, totals, _ = scoring.aggregate(scoring.score_edges(obs, ref), blocks=[0])
        row = totals.set_index("subset").loc["inactive"]
        self.assertEqual(row.reads, 0)
        self.assertTrue(np.isnan(row.full_sign))


if __name__ == "__main__":
    unittest.main(verbosity=2)
