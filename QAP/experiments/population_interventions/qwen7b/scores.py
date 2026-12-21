"""Score nested Qwen2.5-7B intervention samples from one expanded measurement."""
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ and "." in __package__:
    from ..gemma import score_gemma as gemma
else:  # Direct execution of the runner or tests.
    sys.path.append(str(Path(__file__).resolve().parents[1] / "gemma"))
    try:
        import score_gemma as gemma
    finally:
        sys.path.pop()

MATCHED, EXPANDED = "qwen7b_9600", "qwen7b_22500"
SIZES = {MATCHED: 9600, EXPANDED: 22500}
# Frozen fit ID, matched edges, expanded edges. Helpfulness never filters a score.
TARGET = {0: (5, 6744, 13536), 3: (6, 1363, 2719), 9: (5, 5729, 11049),
          15: (4, 6294, 12866), 21: (4, 7058, 13840), 27: (4, 3625, 4716)}
EDGE_FIELDS, SUMMARY_FIELDS = gemma.EDGE_FIELDS, gemma.SUMMARY_FIELDS
coverage, require = gemma.coverage, gemma.require
KEY = ["read", "write"]


def _reference(b, ref, size):
    require(ref.block.eq(b).all() and ref.fit.nunique() == 1 and not ref.duplicated(KEY).any(),
            f"block {b} duplicate edge or mixed blocks/fits")
    for field, low, high in (("read", 0, 4799), ("write", 0, 4799),
                             ("source_support", 48, size)):
        require(ref[field].dtype.kind in "iu" and ref[field].between(low, high).all(),
                f"invalid {field}")
    require(ref.groupby("read").source_support.nunique().eq(1).all(), "inconsistent read support")
    require(np.isfinite(ref.weight).all() and ref.weight.ne(0).all(), "invalid signed weight")
    return ref.sort_values(KEY).reset_index(drop=True)


def _validate_measurements(b, ref, edits, obs):
    """Enforce unique edits, exact supports, and a valid pointer on each projection."""
    reads = ref.drop_duplicates("read")
    n = int(reads.source_support.sum())
    gemma.validate_shard(edits, gemma.EDIT_FIELDS, n)
    gemma.validate_shard(obs, gemma.OBS_FIELDS, int(ref.source_support.sum()))
    size = SIZES[EXPANDED]
    require((edits["dose"] > 0).all() and (edits["row"] < size).all()
            and (edits["row"] >= 0).all(), "inactive dose or invalid expanded position")
    ids, counts = np.unique(edits["read"], return_counts=True)
    np.testing.assert_array_equal(ids, reads.read, err_msg="edit population")
    np.testing.assert_array_equal(counts, reads.source_support, err_msg="edit supports")
    require(np.unique(edits["read"].astype(np.int64) * size + edits["row"]).size == n,
            "duplicate edit")
    pointers = obs["edit_index"]
    require((pointers >= 0).all() and (pointers < n).all(), "invalid edit index")
    for key in gemma.EDIT_FIELDS:
        np.testing.assert_array_equal(obs[key], edits[key][pointers], err_msg=f"edit {key}")
    require((obs["block"] == b).all(), "unexpected observation block")
    d = obs["edge"]
    require(((d == 0) | (np.sign(d) == -np.sign(obs["weight"]))).all(),
            "direct prediction has the wrong orientation")


def _aggregate(sample, ref, obs, indices, rows):
    """Each edge must cover every active row once, in the sample's own row order."""
    order = np.lexsort((rows, obs["write"][indices], obs["read"][indices]))
    sorted_rows = rows[order].astype(np.int64)
    source = indices[order]
    support = ref.source_support.to_numpy(dtype=np.int64)
    for key in ("read", "write", "weight"):
        np.testing.assert_array_equal(obs[key][source], np.repeat(ref[key].to_numpy(), support),
                                      err_msg=f"{sample} observation {key} or support")
    starts = np.cumsum(support) - support
    increasing = np.diff(sorted_rows) > 0
    increasing[starts[1:] - 1] = True
    require(increasing.all(), f"{sample} duplicate position on an edge")

    y, d, c = (obs[key][source] for key in ("y", "edge", "full"))
    # Comparing signs separately preserves tiny nonzero responses and excludes zeros.
    hits = np.add.reduceat(((d > 0) & (y > 0)) | ((d < 0) & (y < 0)), starts)
    denom = np.add.reduceat(np.abs(y), starts)
    scores = ref.assign(sample=sample, n_positions=support, sign_hits=hits,
                        abs_y_sum=denom, sign_pct=100. * hits / support)
    for name, pred in (("edge", d), ("full", c)):
        error = np.add.reduceat(np.abs(pred - y), starts)
        scores[name + "_abs_error_sum"] = error
        scores[name + "_rae"] = np.divide(error, denom, where=denom > 0,
                                          out=np.full(len(ref), np.nan))
        require(np.isfinite(error).all() and np.isfinite(denom).all() and
                np.isfinite(scores.loc[denom > 0, name + "_rae"]).all(), "non-finite result")
    return scores[EDGE_FIELDS]


def score_block(b, expanded_ref, matched_ref, edits, obs, matched_indices):
    """Project once upstream, then recompute both sets of edge sums from observations."""
    expanded = _reference(b, expanded_ref, SIZES[EXPANDED])
    matched = _reference(b, matched_ref, SIZES[MATCHED])
    _validate_measurements(b, expanded, edits, obs)
    require(matched_indices.dtype.kind in "iu" and matched_indices.shape == (SIZES[MATCHED],)
            and np.unique(matched_indices).size == SIZES[MATCHED]
            and (matched_indices >= 0).all() and (matched_indices < SIZES[EXPANDED]).all(),
            "invalid matched row mapping")
    ordinal = np.full(SIZES[EXPANDED], -1, dtype=np.int32)
    ordinal[matched_indices] = np.arange(SIZES[MATCHED])

    # Every possible matched edge is expanded-eligible. Count shared edits per
    # read, independently recovering the complete matched set and its support.
    shared = ordinal[edits["row"]] >= 0
    counts = np.bincount(edits["read"][shared].astype(np.int64), minlength=4800)
    expected = expanded.assign(source_support=counts[expanded.read])
    expected = expected[expected.source_support >= 48].reset_index(drop=True)
    fields = ["block", "fit", *KEY, "weight", "source_support"]
    pd.testing.assert_frame_equal(matched[fields], expected[fields], check_dtype=False,
                                  check_exact=True, obj="matched population")
    all_indices = np.arange(len(obs["row"]))
    large = _aggregate(EXPANDED, expanded, obs, all_indices, obs["row"])
    keep = shared & (counts[edits["read"]] >= 48)
    subset = np.flatnonzero(keep[obs["edit_index"]])
    small = _aggregate(MATCHED, matched, obs, subset, ordinal[obs["row"][subset]])
    audit = {MATCHED: coverage(small), EXPANDED: coverage(large)}
    require(audit[MATCHED]["unique_edits"] == int(keep.sum()) and
            audit[MATCHED]["projections"] == len(subset), "matched edit or projection count")
    return pd.concat([small, large], ignore_index=True), audit


def summarize(edges):
    """Give each edge one vote within its block and in its sample's pooled row."""
    require(set(edges["sample"]) == set(SIZES), "unexpected samples")
    return pd.concat([gemma.summarize(edges[edges["sample"] == sample]) for sample in SIZES],
                     ignore_index=True)


def _verify_sample(edges, rows, size, blocks):
    require(set(edges.block) == set(blocks) and set(rows.block) == {*map(str, blocks), "all"},
            "missing or unexpected block")
    require(edges.n_positions.between(48, size).all() and
            edges.sign_hits.between(0, edges.n_positions).all(), "invalid support or sign counts")
    require(edges.groupby(["block", "read"]).n_positions.nunique().eq(1).all(),
            "inconsistent read support")
    sums = edges[["abs_y_sum", "edge_abs_error_sum", "full_abs_error_sum"]].to_numpy()
    require(np.isfinite(sums).all() and (sums >= 0).all(), "invalid absolute sums")
    require(edges.loc[edges.abs_y_sum == 0, "sign_hits"].eq(0).all(), "hits on zero response")

    # Recompute from the serialized sufficient statistics independently of summarize().
    scores = []
    for e in edges.itertuples():
        scores.append((100 * e.sign_hits / e.n_positions,
                       e.edge_abs_error_sum / e.abs_y_sum if e.abs_y_sum else math.nan,
                       e.full_abs_error_sum / e.abs_y_sum if e.abs_y_sum else math.nan))
    values = np.array(scores)
    require(not np.isinf(values).any(), "non-finite score")
    np.testing.assert_array_equal(values, edges[["sign_pct", "edge_rae", "full_rae"]])

    def moments(x):
        if not len(x):
            return math.nan, math.nan
        mean = math.fsum(x) / len(x)
        return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in x) / len(x))

    for row in rows.itertuples():
        x = values if row.block == "all" else values[edges.block == int(row.block)]
        valid = x[np.isfinite(x[:, 1])]
        wins = int(sum(v < 1 for v in valid[:, 1]))
        require((row.n_edges, row.n_rae, row.n_edge_wins) == (len(x), len(valid), wins),
                f"{row.sample} block {row.block} summary counts")
        expected = [*moments(x[:, 0]), *moments(valid[:, 1]), *moments(valid[:, 2]),
                    100 * wins / len(valid) if len(valid) else math.nan]
        actual = [getattr(row, field) for field in SUMMARY_FIELDS[5:]]
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)

    parts = rows[rows.block != "all"]
    pool = rows[rows.block == "all"].iloc[0]
    for field in ("n_edges", "n_rae", "n_edge_wins"):
        require(parts[field].sum() == pool[field], f"pooled {field}")
    for metric in ("sign_mean_pct", "edge_rae_mean", "full_rae_mean", "edge_win_pct"):
        count = "n_edges" if metric == "sign_mean_pct" else "n_rae"
        valid = parts[parts[count] > 0]
        if len(valid):
            weighted = math.fsum(valid[count] * valid[metric]) / pool[count]
            np.testing.assert_allclose(pool[metric], weighted, rtol=1e-13, atol=1e-13)


def verify_export(edges, summary, block=None):
    """Check both six-block exports, or one completed block and its two local pools."""
    blocks = list(TARGET) if block is None else [block]
    require(list(edges) == EDGE_FIELDS and list(summary) == SUMMARY_FIELDS, "export columns")
    for frame, key in ((edges, ["sample", "block", *KEY]), (summary, ["sample", "block"])):
        require(set(frame["sample"]) == set(SIZES) and not frame.duplicated(key).any(),
                "wrong sample or duplicate export key")
    for field in ("block", "fit", *KEY, "n_positions", "sign_hits"):
        require(edges[field].dtype.kind in "iu", f"non-integer {field}")
    require(np.isfinite(edges.weight).all() and edges.weight.ne(0).all(), "invalid weight")
    require(edges.read.between(0, 4799).all() and edges.write.between(0, 4799).all(), "feature ID")
    for i, (sample, size) in enumerate(SIZES.items(), start=1):
        part = edges[edges["sample"] == sample]
        _verify_sample(part, summary[summary["sample"] == sample], size, blocks)
        for b in blocks:
            group = part[part.block == b]
            require(len(group) == TARGET[b][i] and group.fit.eq(TARGET[b][0]).all(),
                    f"{sample} block {b} frozen fit or edge count")

    # All outgoing writes from a matched read must occur with the same weights.
    small = edges[edges["sample"] == MATCHED]
    large = edges[edges["sample"] == EXPANDED]
    shared = large.merge(small[["block", "read"]].drop_duplicates(), on=["block", "read"])
    keys = ["block", *KEY]
    small = small.set_index(keys).sort_index()
    shared = shared.set_index(keys).sort_index()
    pd.testing.assert_series_equal(small.weight, shared.weight, check_exact=True)
    for field in ("n_positions", "sign_hits"):
        require((small[field] <= shared[field]).all(), f"matched {field} exceeds expanded")
    require(((small.n_positions - small.sign_hits) <= (shared.n_positions - shared.sign_hits)).all(),
            "matched misses exceed expanded")
    for field in ("abs_y_sum", "edge_abs_error_sum", "full_abs_error_sum"):
        require((small[field] <= shared[field] * (1 + 1e-13)).all(), f"matched {field} exceeds expanded")
