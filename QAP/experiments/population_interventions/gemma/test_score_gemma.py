"""CPU tests of Gemma scoring, CSV validation and the archived Qwen control."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

if __package__:
    from . import score_gemma as scoring
else:
    import score_gemma as scoring


def toy():
    # Three writes share 48 edits. A fourth has its own 96 edits.
    ref = pd.DataFrame(dict(block=0, fit=5, read=[1, 1, 1, 2], write=[0, 1, 2, 0],
                            weight=[1., -2., .5, -1.], source_support=[48, 48, 48, 96]))
    edits = dict(read=np.repeat([1, 2], [48, 96]), row=np.r_[0:48, 0:96],
                 dose=np.ones(144, dtype=np.float32))
    ids = np.r_[0:48, 0:48, 0:48, 48:144]
    obs = {k: v[ids] for k, v in edits.items()}
    for key in ("block", "write", "weight"):
        obs[key] = np.repeat(ref[key].to_numpy(), ref.source_support)
    obs.update(edit_index=ids, edge=-obs["weight"], full=obs["weight"].copy(),
               y=np.repeat([-3., 0., 1., 0., 1.], [24, 24, 48, 48, 96]))
    return ref, edits, obs


def score(*args):
    return scoring.score_block(scoring.SAMPLE, *(args or toy()))


class ScoringTests(unittest.TestCase):
    def test_direct_sign_ratio_of_sums_and_zeros(self):
        edges = score()
        np.testing.assert_array_equal(edges.sign_hits, [24, 48, 0, 96])
        np.testing.assert_array_equal(edges.sign_pct, [50, 100, 0, 100])
        np.testing.assert_array_equal(edges.abs_y_sum, [72, 48, 0, 96])
        np.testing.assert_array_equal(edges.edge_abs_error_sum, [72, 48, 24, 0])
        np.testing.assert_array_equal(edges.full_abs_error_sum, [120, 144, 24, 192])
        np.testing.assert_array_equal(edges.edge_rae, [1, 1, np.nan, 0])
        np.testing.assert_array_equal(edges.full_rae, [5/3, 3, np.nan, 2])
        self.assertEqual(scoring.coverage(edges),
                         dict(reads=2, unique_edits=144, projections=240, positive_edges=2,
                              negative_edges=2, zero_denominators=1))
        pool = scoring.summarize(edges).iloc[-1]
        self.assertEqual((pool.n_edges, pool.n_rae, pool.n_edge_wins), (4, 3, 1))
        self.assertAlmostEqual(pool.edge_win_pct, 100/3)

    def test_tiny_denom_product_underflow_and_zero_prediction(self):
        ref, edits, obs = toy()
        obs["y"][-96:] = 1.e-300
        obs["edge"][-96:] = 1.e-300
        obs["edge"][-1] = 0.
        obs["full"][-96:] = 0.
        last = score(ref, edits, obs).iloc[-1]
        self.assertEqual(last.sign_hits, 95)
        self.assertAlmostEqual(last.edge_rae, 1/96)
        self.assertEqual(last.full_rae, 1)
        self.assertGreater(last.abs_y_sum, 0)

    def test_strict_unrounded_win_and_all_undefined_block(self):
        ref, edits, obs = toy()
        obs["edge"][48:96] = 1.999999999
        edges = score(ref, edits, obs)
        self.assertEqual(round(edges.edge_rae.iloc[1], 3), 1)
        self.assertEqual(scoring.summarize(edges).iloc[-1].n_edge_wins, 2)
        obs["y"][:] = 0
        edges = score(ref, edits, obs)
        rows = scoring.summarize(edges)
        self.assertEqual(rows.iloc[-1].sign_mean_pct, 0)
        self.assertTrue(rows[scoring.SUMMARY_FIELDS[7:]].isna().all().all())
        scoring.verify_export(edges, rows, scoring.SAMPLE)

    def test_equal_edge_pool_population_sd_and_csv_roundtrip(self):
        edges = score()
        edges = pd.concat([edges, edges.tail(1).assign(block=3)], ignore_index=True)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = scoring.export(edges, folder, {})
            audit = json.loads((folder / "scoring.json").read_text())
            self.assertEqual(audit["blocks"]["all"]["unique_edits"], 240)
            saved = pd.read_csv(folder / "gemma_edges.csv.gz", float_precision="round_trip")
            pd.testing.assert_frame_equal(saved, edges, check_exact=True)
            with patch.dict(scoring.TARGET, {0: (5, 4, 0), 3: (5, 1, 0)}, clear=True):
                pd.testing.assert_frame_equal(scoring.check_compact(folder), summary, check_exact=True)
            (folder / "gemma_summary.csv").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                scoring.check_compact(folder)
        pool = summary.iloc[-1]
        self.assertEqual(pool.sign_mean_pct, 70)
        self.assertEqual(pool.sign_sd_pp, 40)
        self.assertEqual(pool.edge_rae_mean, .5)
        self.assertEqual(pool.edge_rae_sd, .5)
        self.assertEqual(pool.edge_win_pct, 50)
        self.assertAlmostEqual(pool.full_rae_mean, 13/6)

    def test_order_duplicates_support_and_edit_coverage(self):
        ref, edits, obs = toy()
        reverse = {k: v[::-1] for k, v in obs.items()}
        pd.testing.assert_frame_equal(score(ref.iloc[::-1], edits, reverse), score())
        # An edge reuses a valid edit twice, omitting a different valid edit.
        for key in ("row", "edit_index"):
            obs[key][49] = obs[key][48]
        with self.assertRaisesRegex(ValueError, "duplicate position"):
            score(ref, edits, obs)
        ref.loc[1, "source_support"] = 49
        with self.assertRaisesRegex(ValueError, "inconsistent read support"):
            score(ref, edits, obs)
        ref.loc[1, "source_support"] = 47
        with self.assertRaisesRegex(ValueError, "support"):
            score(ref, edits, obs)

    def test_reject_bad_observations(self):
        for key, value in (("weight", -1.), ("edge", 1.), ("y", np.nan), ("full", np.inf),
                           ("row", 9600), ("dose", 0.), ("edit_index", -1), ("block", 3)):
            ref, edits, obs = toy()
            obs[key][0] = value
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                score(ref, edits, obs)

    def test_reject_corrupt_exports(self):
        edges = score()
        rows = scoring.summarize(edges)
        for bad in [edges.assign(sample="other"), edges.assign(edge_abs_error_sum=1.),
                    pd.concat([edges, edges.iloc[[0]]])]:
            with self.assertRaises((ValueError, AssertionError)):
                scoring.verify_export(bad, rows, scoring.SAMPLE)
        with self.assertRaises(AssertionError):
            scoring.verify_export(edges, rows.assign(sign_sd_pp=0.), scoring.SAMPLE)

    @unittest.skipUnless((scoring.HERE.parent / "results/edges.csv.gz").exists(),
                         "original Qwen2.5-1.5B archived edges unavailable")
    def test_qwen_reference(self):
        reference = scoring.qwen_check({})
        pool = reference["pooled"]
        self.assertEqual(pool["n_edge_wins"], 20968)
        self.assertAlmostEqual(pool["sign_mean_pct"], 92.26501413866241, places=12)
        self.assertAlmostEqual(pool["edge_rae_mean"], .7683639633312567, places=12)
        self.assertAlmostEqual(pool["full_rae_mean"], .6306983328830762, places=12)
        self.assertAlmostEqual(pool["edge_win_pct"], 94.84349556721548, places=12)
        if len(reference["rescored_blocks"]) == 6:
            self.assertEqual(reference["rescored_edges"], 22108)


if __name__ == "__main__":
    unittest.main(verbosity=2)
