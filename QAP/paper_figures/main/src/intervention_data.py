"""Recover the five intervention exhibits from per-edge observations and shuffle errors.

The two edge subsets have their own absolute-error sums, target sums and hit
counts. No inference, refitting, re-encoding or resampling is performed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BLOCKS = (0, 3, 9, 15, 21, 27)
READ = ["block", "read"]
EDGE = [*READ, "write"]
METRICS = ["direct_sign", "direct_error", "full_sign", "full_error"]
QUARTILES = ["q1", "median", "q3"]


def _load(path, keys):
    return (pd.read_csv(path, float_precision="round_trip")
            .set_index(keys, verify_integrity=True).sort_index())


def _quartiles(values, prefix=""):
    q = np.quantile(values, [.25, .50, .75], method="linear")
    return {prefix + k: float(v) for k, v in zip(QUARTILES, q)}


def _close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def verify_positions(base: Path, runs: Path) -> None:
    """Optional independent check using the saved projected changes and edit IDs."""
    if not __debug__:
        raise RuntimeError("Position validation requires Python assertions enabled.")
    archive = _load(base / "results/edges.csv.gz", ["subset", *EDGE])
    reads = edits = projections = inactive = 0
    for block in BLOCKS:
        folder = runs / f"block_{block}"
        with np.load(folder / "edits.npz") as e, np.load(folder / "observations.npz") as obs:
            ids = obs["edit_index"]
            read, write, row = obs["read"], obs["write"], obs["row"]
            assert (obs["block"] == block).all() and (e["dose"] > 0).all()
            assert ((0 <= e["row"]) & (e["row"] < 9600)).all()
            assert (np.diff(e["read"].astype(int) * 9600 + e["row"]) > 0).all()
            np.testing.assert_array_equal(np.unique(ids), np.arange(len(e["read"])))
            for key, v in [("read", read), ("row", row), ("dose", obs["dose"])]:
                np.testing.assert_array_equal(e[key][ids], v)
            reads += len(np.unique(e["read"]))
            edits += len(e["read"])
            projections += len(ids)
            clean, edited = obs["clean_code"], obs["edited_code"]
            y, direct, full = obs["y"], obs["edge"], obs["full"]
            assert all(np.isfinite(v).all() for v in (clean, edited, y, direct, full))
            assert (clean >= 0).all() and (edited >= 0).all()
            assert (direct * obs["weight"] < 0).all()
            off = (clean == 0) & (edited == 0)
            inactive += int(off.sum())
            # Observations are ordered by edge, then by test position. Locate
            # their boundaries afresh after filtering the target write alone.
            for subset, take in [("all", slice(None)), ("inactive", off)]:
                ref = archive.loc[(subset, block), :].reset_index()
                r, w, target = read[take], write[take], y[take]
                same = (r[1:] == r[:-1]) & (w[1:] == w[:-1])
                assert (np.diff(row[take])[same] > 0).all()
                starts = np.r_[0, 1 + np.flatnonzero(~same)]
                n = np.diff(np.r_[starts, len(target)])
                np.testing.assert_array_equal(r[starts], ref.read)
                np.testing.assert_array_equal(w[starts], ref.write)
                np.testing.assert_array_equal(n, ref.observations)
                np.testing.assert_array_equal(obs["weight"][take], np.repeat(ref.weight.to_numpy(), n))
                sums = {"zero_y": target == 0, "denominator": abs(target)}
                for method, pred in [("edge", direct[take]), ("full", full[take])]:
                    sums[method + "_hits"] = pred * target > 0
                    sums[method + "_numerator"] = abs(pred - target)
                for field, values in sums.items():
                    np.testing.assert_array_equal(np.add.reduceat(values, starts), ref[field])
    assert (reads, edits, projections, inactive) == (5091, 526244, 5113450, 4550523)


def _edge_scores(base):
    keys = ["subset", *EDGE]
    data = _load(base / "results/edges.csv.gz", keys)
    eligible = _load(base / "results/eligible_edges.csv", EDGE)
    assert eligible.source_support.between(48, 9600).all() and eligible.weight.ne(0).all()
    assert data.observations.between(1, data.source_support).all()
    assert (data.denominator > 0).all()
    for source, method in [("edge", "direct"), ("full", "full")]:
        hits = data[source + "_hits"]
        assert hits.between(0, data.observations - data.zero_y).all()
        # Keep zero responses in the sign denominator. Each row already
        # restricts BOTH absolute sums to the specified set of positions.
        data[method + "_sign"] = 100 * hits / data.observations
        data[method + "_error"] = data[source + "_numerator"] / data.denominator
    assert np.isfinite(data[METRICS]).all().all()
    saved = _load(base / "followups/edge_scores.csv.gz", keys)
    fields = ["weight", "observations", "denominator", *METRICS]
    pd.testing.assert_frame_equal(data[fields], saved[fields], check_exact=True)
    for subset in ("all", "inactive"):
        pd.testing.assert_frame_equal(data.loc[subset, eligible.columns], eligible, check_exact=True)
    edges, inactive = data.loc["all"], data.loc["inactive"]
    assert edges.observations.eq(edges.source_support).all()
    return edges, inactive


def _verify_cohorts(base, cohorts):
    """Check each block and the pooled edges. Read IDs serve only as counts."""
    estimates = _load(base / "followups/estimates.csv", ["subset", "block", "metric"])
    coverage = _load(base / "followups/coverage.csv", ["subset", "block"])
    for name, edges in cohorts.items():
        for block in (*BLOCKS, "overall"):
            e = edges if block == "overall" else edges.loc[block]
            row = coverage.loc[name, str(block)]
            assert (row.reads, row.edges, row.observations, row.all_observations) == (
                e.index.droplevel("write").nunique(), len(e), e.observations.sum(), e.source_support.sum())
            _close(row.coverage, 100 * e.observations.sum() / e.source_support.sum())
            _close(row.full_lt1_pct, 100 * e.full_error.lt(1).mean())
            for metric in METRICS:
                ref = estimates.loc[name, str(block), metric]
                assert ref.n == ref.quartile_edges == len(e)
                _close(ref[QUARTILES], list(_quartiles(e[metric]).values()))
                _close(ref["mean"], e[metric].mean())


def _shuffle(base, edges):
    """Mean of per-edge errors in each replicate, paired by edge for the plot."""
    src = base / "followups"
    reps = _load(src / "shuffle_replicates.csv.gz", ["replicate"])
    summary = _load(src / "shuffle_summary.csv", ["block"])
    by_edge = _load(src / "shuffle_edges.csv.gz", EDGE)
    pd.testing.assert_index_equal(by_edge.index, edges.index)
    np.testing.assert_array_equal(reps.index, np.arange(1, 1001))
    counts = edges.groupby(level="block").size().loc[list(BLOCKS)]
    _close(reps.overall, np.average(reps[list(map(str, BLOCKS))], axis=1, weights=counts))
    _close(by_edge.learned, edges.direct_error)
    difference = by_edge.learned - by_edge.shuffled
    _close(difference, -by_edge.gain)  # The follow-up reports shuffled minus learned.
    for block in (*BLOCKS, "overall"):
        frame = by_edge if block == "overall" else by_edge.loc[block]
        ref, samples = summary.loc[str(block)], reps[str(block)]
        assert (ref.edges, ref.replicates) == (len(frame), len(samples))
        for field in ("learned", "shuffled", "gain"):
            q = _quartiles(frame[field], field + "_")
            _close(ref[list(q)], list(q.values()))
            _close(ref[field], frame[field].mean())
        _close(ref.shuffled, samples.mean())
        _close([ref.perm_p025,ref.perm_p975], np.percentile(samples,[2.5,97.5]))
        assert (samples <= frame.learned.mean()).sum() == ref.at_or_below == 0
    return by_edge.shuffled, difference, len(reps)


def _summary(values, name):
    """Each eligible edge has mass 1/n, independent of its number of observations."""
    x = np.asarray(values, dtype=np.float64)
    assert x.ndim == 1 and len(x) and np.isfinite(x).all()
    return {name: float(x.mean()), name + "_sd": float(x.std(ddof=0))}


def _performance(edges, sign="direct"):
    return {
        **_summary(edges[sign + "_sign"], sign + "_sign_pct"),
        **_summary(edges.direct_error, "direct_rae"),
        **_summary(edges.full_error, "full_rae"),
    }


def extract(base: Path):
    """Return unrounded edge-level distributions and a JSON-safe verification record."""
    if not __debug__:
        raise RuntimeError("Archive validation requires Python assertions enabled.")
    edges, inactive = _edge_scores(Path(base))
    pos, neg = edges[edges.weight > 0], edges[edges.weight < 0]
    cohorts = dict(all=edges, positive=pos, negative=neg, inactive=inactive)
    _verify_cohorts(Path(base), cohorts)
    read_ids = {k: group.index.droplevel("write").unique() for k,group in cohorts.items()}
    reads, negative = read_ids["all"], read_ids["negative"]
    shuffled, difference, n = _shuffle(Path(base), edges)
    support = edges.groupby(level=READ).source_support
    assert support.nunique().eq(1).all()
    assert (len(reads), len(read_ids["positive"]), len(negative)) == (5091, 5032, 900)
    positive_ids, negative_ids = read_ids["positive"], negative
    pd.testing.assert_index_equal(positive_ids.union(negative_ids), reads)
    both = len(positive_ids.intersection(negative_ids))
    assert both == 841
    assert (len(edges), len(pos), len(neg)) == (22108, 19205, 2903)
    assert support.first().sum() == 526244 and edges.observations.sum() == 5113450
    assert inactive.observations.sum() == 4550523 and edges.direct_error.lt(1).sum() == 20968

    signs, means = [], []
    for label, group in [("Positive", "positive"), ("Negative", "negative"), ("All edges", "all")]:
        e = cohorts[group]
        # Pair the two errors on each (block, read, write) before pooling edges.
        delta = e.full_error - e.direct_error
        _close(delta, -e.error_gain)
        scores = dict(coefficient=label, edges=len(e), **_performance(e),
                      **_summary(delta, "full_minus_edge_rae"))
        signs.append(dict(**scores, reads=len(read_ids[group])))
        means.append(scores)
    blocks, inactive_rows, magnitude = [], [], []
    for b in BLOCKS:
        nr, sub = neg.loc[b], inactive.loc[b]
        blocks.append(dict(block=b, **_performance(edges.loc[b]), negative_edges=len(nr),
                           **_summary(nr.direct_sign, "negative_direct_sign_pct")))
        inactive_rows.append(dict(block=b, coverage_pct=100 * sub.observations.sum() / edges.loc[b].observations.sum(),
                                  **_performance(sub, "full"),
                                  edges_full_rae_lt_1_pct=100 * sub.full_error.lt(1).mean()))
        magnitude.append(dict(block=b, **_quartiles(difference.loc[b], "learned_minus_shuffled_")))
    progression = [
        dict(predictor=label, **_summary(values, "rae"))
        for label, values in [("Zero change", np.ones(len(edges))), ("Shuffled magnitudes", shuffled),
                              ("Learned magnitudes", edges.direct_error), ("Full column", edges.full_error)]
    ]
    tables = dict(intervention_sign=signs, intervention_sign_mean=means,
                  intervention_magnitude=magnitude, intervention_blocks=blocks,
                  intervention_inactive=inactive_rows, intervention_progression=progression)
    checks = dict(
        reads=len(reads), positive_reads=len(read_ids["positive"]), negative_reads=len(negative),
        both_sign_reads=both, positive_only_reads=len(positive_ids) - both,
        negative_only_reads=len(negative_ids) - both,
        negative_edges_9_15_27=sum(len(neg.loc[b]) for b in (9, 15, 27)),
        edges=len(edges), positive_edges=len(pos), negative_edges=len(neg),
        read_deletions=int(support.first().sum()), projections=int(edges.observations.sum()),
        direct_lt1_edges=int(edges.direct_error.lt(1).sum()),
        inactive_projections=int(inactive.observations.sum()),
        inactive_coverage_pct=float(100 * inactive.observations.sum() / edges.observations.sum()),
        inactive_full_lt1_edges=int(inactive.full_error.lt(1).sum()),
        inactive_full_lt1_pct=float(100 * inactive.full_error.lt(1).mean()),
        inactive_full_edge_mean_by_block={str(b): float(inactive.loc[b].full_error.mean()) for b in BLOCKS},
        shuffles=n, edge_mean_learned_beats_every_shuffle=True,
        median_direct_minus_full=float((edges.direct_error - edges.full_error).median()),
        difference_of_medians=float(edges.direct_error.median() - edges.full_error.median()),
    )
    return {key: pd.DataFrame(rows) for key, rows in tables.items()}, checks
