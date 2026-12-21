"""CPU checks for nested scoring and the archived Qwen2.5-1.5B control."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

if __package__:
    from . import scores
else:
    import scores


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "results/edges.csv.gz"
RUN = HERE.parents[2] / "runs/population_interventions"


def fixture():
    # Two writes share 48 matched positions and 24 additional positions.
    # The other read has 47 matched positions and qualifies only on expansion.
    expanded = pd.DataFrame(dict(block=0, fit=5, read=[4700, 4700, 4799], write=[1, 2, 4799],
                                 weight=[1., -2., 1.], source_support=[72, 72, 48], helpful=[0, 1, 1]))
    matched = expanded.iloc[:2].assign(source_support=48)
    mapping = np.arange(22499, 12899, -1)
    edits = dict(read=np.repeat([4700, 4799], [72, 48]).astype(np.int16),
                 row=np.r_[mapping[:48], 0:24, mapping[:47], 0].astype(np.int16),
                 dose=np.ones(120, dtype=np.float32))
    ids = np.r_[0:72, 0:72, 72:120]
    obs = {key: val[ids] for key, val in edits.items()}
    for key in ("block", "weight", "write"):
        obs[key] = np.repeat(expanded[key].to_numpy(), expanded.source_support)
    obs.update(edit_index=ids, edge=-obs["weight"], full=obs["weight"].copy(),
               y=np.repeat([-3., 0., 1., 0., 2., -1.], [24, 24, 24, 48, 24, 48]))
    return expanded, matched, edits, obs, mapping


def score(*args):
    return scores.score_block(0, *(args or fixture()))


class ScoreTests(unittest.TestCase):
    def test_nested_scores(self):
        edges, audit = score()
        self.assertEqual(audit[scores.MATCHED], dict(reads=1, unique_edits=48, projections=96,
                         positive_edges=1, negative_edges=1, zero_denominators=1))
        self.assertEqual(audit[scores.EXPANDED], dict(reads=2, unique_edits=120, projections=192,
                         positive_edges=2, negative_edges=1, zero_denominators=0))
        np.testing.assert_array_equal(edges.sign_hits, [24, 0, 24, 24, 48])
        np.testing.assert_array_equal(edges.abs_y_sum, [72, 0, 96, 48, 48])
        np.testing.assert_array_equal(edges.edge_abs_error_sum, [72, 96, 120, 96, 0])
        np.testing.assert_array_equal(edges.edge_rae, [1, np.nan, 1.25, 2, 0])
        np.testing.assert_array_equal(edges.full_rae, [5/3, np.nan, 1.25, 4, 2])
        rows = scores.summarize(edges)
        small = rows.iloc[1]
        self.assertEqual((small.n_edges, small.n_rae, small.n_edge_wins), (2, 1, 0))
        self.assertEqual((small.sign_mean_pct, small.sign_sd_pp, small.edge_win_pct), (25, 25, 0))
        self.assertAlmostEqual(rows.iloc[-1].edge_win_pct, 100/3)
        ref, matched, edits, obs, mapping = fixture()
        reverse = {key: val[::-1] for key, val in obs.items()}
        shuffled, _ = score(ref.iloc[::-1], matched.iloc[::-1], edits, reverse, mapping)
        pd.testing.assert_frame_equal(shuffled, edges, check_exact=True)

    @patch.dict(scores.TARGET, {0: (5, 2, 3)}, clear=True)
    def test_tiny_positive_denom_strict_win_and_zero_response(self):
        args = fixture()
        obs = args[3]
        obs["y"][:48] = obs["edge"][:48] = -1e-300
        obs["edge"][0] = 0.
        obs["full"][:48] = 0.
        obs["edge"][72:144] = 1.999999999
        edges, _ = score(*args)
        self.assertEqual(edges.sign_hits.iat[0], 47)
        self.assertAlmostEqual(edges.edge_rae.iat[0], 1/48)
        self.assertGreater(edges.abs_y_sum.iat[0], 0)
        obs["y"][72:120] = 1.
        edges, _ = score(*args)
        self.assertEqual(round(edges.edge_rae.iat[1], 3), 1)
        self.assertEqual(scores.summarize(edges).iloc[1].n_edge_wins, 2)
        obs["y"][:] = 0.
        edges, _ = score(*args)
        rows = scores.summarize(edges)
        self.assertTrue(rows.sign_mean_pct.eq(0).all() and rows.n_rae.eq(0).all())
        self.assertTrue(rows[scores.SUMMARY_FIELDS[7:]].isna().all().all())
        scores.verify_export(edges, rows)

    def test_reject_bad_inputs(self):
        for field, bad in (("weight", -1.), ("edge", 1.), ("y", np.nan), ("full", np.inf),
                           ("row", 22500), ("dose", 0.), ("edit_index", -1), ("block", 3)):
            args = fixture()
            args[3][field][0] = bad
            with self.subTest(field=field), self.assertRaises((ValueError, AssertionError)):
                score(*args)
        for case in ("mapping", "edit", "position", "weight", "support", "missing_write"):
            ref, matched, edits, obs, mapping = fixture()
            if case == "mapping":
                mapping[0] = mapping[1]
            elif case == "edit":
                edits["row"][0] = edits["row"][1]
            elif case == "position":
                for field in ("row", "edit_index"):
                    obs[field][0] = obs[field][1]
            elif case == "weight":
                matched.loc[0, "weight"] = 2.
            elif case == "support":
                matched["source_support"] = 49
            else:
                matched = matched.iloc[:1]
            with self.subTest(case=case), self.assertRaises((ValueError, AssertionError)):
                score(ref, matched, edits, obs, mapping)

    @patch.dict(scores.TARGET, {0: (5, 2, 3), 3: (6, 1, 1)}, clear=True)
    def test_export_and_equal_edge_pool(self):
        edges, _ = score()
        edges = pd.concat([edges, edges.iloc[[0, 2]].assign(block=3, fit=6)], ignore_index=True)
        rows = scores.summarize(edges)
        self.assertEqual(rows.iloc[2].sign_mean_pct, 100/3)
        self.assertEqual(rows.iloc[-1].edge_win_pct, 25.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            edges.to_csv(path / "edges.csv.gz", index=False)
            rows.to_csv(path / "summary.csv", index=False)
            scores.verify_export(pd.read_csv(path / "edges.csv.gz", float_precision="round_trip"),
                                 pd.read_csv(path / "summary.csv", float_precision="round_trip"))
        for bad in (edges.assign(weight=0.), edges.assign(sign_hits=0), edges.assign(edge_rae=0.),
                    edges.iloc[1:], pd.concat([edges, edges[:1]])):
            with self.assertRaises((AssertionError, ValueError)):
                scores.verify_export(bad, rows)
        with self.assertRaises(AssertionError):
            scores.verify_export(edges, rows.assign(sign_sd_pp=0.))

    @unittest.skipUnless(ARCHIVE.exists(), "Qwen2.5-1.5B control is local to the experiment checkout")
    def test_archived_qwen(self):
        archive = pd.read_csv(ARCHIVE, float_precision="round_trip")
        archive = archive[archive.subset == "all"].rename(columns={
            "router": "fit", "observations": "n_positions", "edge_hits": "sign_hits",
            "denominator": "abs_y_sum", "edge_numerator": "edge_abs_error_sum",
            "full_numerator": "full_abs_error_sum", "edge_sign": "sign_pct",
            "edge_error": "edge_rae", "full_error": "full_rae",
        }).sort_values(["block", "read", "write"])
        parts, targets = [], {}
        for b, ref in archive.groupby("block"):
            targets[b] = (int(ref.fit.iat[0]), len(ref), len(ref))
            expected = pd.concat([ref.assign(sample=s)[scores.EDGE_FIELDS] for s in scores.SIZES],
                                 ignore_index=True)
            # Use identical positions in both paths for the single-sample control.
            folder = RUN / f"block_{b}"
            if (folder / "observations.npz").exists():
                edits = scores.gemma.shard(folder / "edits.npz", scores.gemma.EDIT_FIELDS, {})
                obs = scores.gemma.shard(folder / "observations.npz", scores.gemma.OBS_FIELDS, {})
                actual, _ = scores.score_block(b, ref, ref, edits, obs, np.arange(9600))
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            parts.append(expected)
        edges = pd.concat(parts, ignore_index=True)
        rows = scores.summarize(edges)
        with patch.dict(scores.TARGET, targets, clear=True):
            scores.verify_export(edges, rows)
        for row in rows[rows.block == "all"].itertuples():
            self.assertEqual((row.n_edges, row.n_rae, row.n_edge_wins), (22108, 22108, 20968))
            np.testing.assert_allclose([row.sign_mean_pct, row.edge_rae_mean, row.full_rae_mean,
                                        row.edge_win_pct], [92.26501413866241, .7683639633312567,
                                        .6306983328830762, 94.84349556721548], atol=1e-13, rtol=1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
