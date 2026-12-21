"""Score paired population interventions from frozen observations. No model calls."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs" / "population_interventions"
OUT = HERE / "results"
BLOCKS = (0, 3, 9, 15, 21, 27)
SUBSETS = {
    "all": "All eligible edges",
    "positive": "Positive routing weights",
    "negative": "Negative routing weights",
    "inactive": "Measured write inactive before and after the edit",
    "helpful": "Exploratory comparison for D > 0",
    "nonhelpful": "Exploratory comparison for D ≤ 0",
}
PREDICTORS = ("full", "edge")
SIGNS = ("full_sign", "edge_sign", "sign_gain")
ERRORS = ("full_error", "edge_error", "error_gain")
SCORES = SIGNS + ERRORS


def score_edges(obs, ref):
    """One block. Reuse the same ordered observations and masks in both estimators."""
    if ref.block.nunique() != 1 or ref.duplicated(["read", "write"]).any():
        raise ValueError("Expected unique edges within one block")
    ref = ref.sort_values(["read", "write"]).reset_index(drop=True)
    read, write = obs["read"], obs["write"]
    if not np.all(obs["block"] == ref.block.iloc[0]):
        raise ValueError("Unexpected block ID")
    keys = pd.MultiIndex.from_frame(ref[["read", "write"]])
    ids = keys.get_indexer(pd.MultiIndex.from_arrays([read, write]))
    if (ids < 0).any() or not np.array_equal(np.bincount(ids), ref.source_support):
        raise ValueError("Observation keys or supports disagree with eligible population")
    if not np.array_equal(obs["weight"], ref.weight.to_numpy()[ids]):
        raise ValueError("Weights disagree with checkpoint reference")

    y = obs["y"].astype(np.float64, copy=False)
    pred = {k: obs[k].astype(np.float64, copy=False) for k in PREDICTORS}
    clean, edited = obs["clean_code"], obs["edited_code"]
    for v in (y, *pred.values(), clean, edited):
        if v.shape != ids.shape or not np.isfinite(v).all():
            raise ValueError("Invalid observation column")
    if (clean < 0).any() or (edited < 0).any():
        raise ValueError("Negative post-TopK code")
    off = (clean == 0) & (edited == 0)
    parts = []
    for subset in ("all", "inactive"):
        # Keep the zero-support rows as an audit trail. Exclude them at aggregation.
        idx = np.arange(len(ids)) if subset == "all" else np.flatnonzero(off)
        idx = idx[np.argsort(ids[idx], kind="stable")]
        n = np.bincount(ids[idx], minlength=len(ref))
        available = n > 0
        starts = np.cumsum(n)[available] - n[available]

        def by_edge(v):
            total = np.zeros(len(ref), dtype=np.float64 if v.dtype.kind == 'f' else np.int64)
            if len(starts):
                total[available] = np.add.reduceat(v, starts, dtype=total.dtype)
            return total

        e = ref.copy()
        e["subset"] = subset
        e["observations"] = n
        measured = y[idx]
        e["zero_y"] = by_edge(measured == 0)
        denom = by_edge(np.abs(measured))
        e["denominator"] = denom
        for name, values in pred.items():
            p = values[idx]
            # Equivalent to p * measured > 0, avoiding underflow for tiny values.
            agree = ((p > 0) & (measured > 0)) | ((p < 0) & (measured < 0))
            hits = by_edge(agree)
            numer = by_edge(np.abs(p - measured))
            e[name + "_hits"] = hits
            e[name + "_numerator"] = numer
            e[name + "_sign"] = np.divide(100. * hits, n, where=available,
                                            out=np.full(len(n), np.nan))
            e[name + "_error"] = np.divide(numer, denom, where=denom > 0,
                                             out=np.full(len(n), np.nan))
        e["sign_gain"] = e.full_sign - e.edge_sign
        e["error_gain"] = e.edge_error - e.full_error
        for columns, valid in [(SIGNS, available), (ERRORS, denom > 0)]:
            if not (np.isfinite(e[list(columns)]).to_numpy() == valid[:, None]).all():
                raise ValueError("Unexpected non-finite or unpaired scores")
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


def selected(edges):
    complete = edges[edges.subset == "all"]
    return {
        "all": complete,
        "positive": complete[complete.weight > 0],
        "negative": complete[complete.weight < 0],
        "inactive": edges[(edges.subset == "inactive") & (edges.observations > 0)],
        "helpful": complete[complete.D > 0],
        "nonhelpful": complete[complete.D <= 0],
    }


def summary(subset, edges, block=None, block_stats=None):
    """Summarize one score per eligible edge. Read counts describe coverage only."""
    result = {"subset": subset}
    if block is not None:
        result["block"] = block
    error_edges = edges[edges.denominator > 0]
    result["observations"] = int(edges.observations.sum())
    result["edges"] = len(edges)
    result["error_edges"] = len(error_edges)
    result["error_observations"] = int(error_edges.observations.sum())
    result["reads"] = len(edges.drop_duplicates(["block", "read"]))
    result["error_reads"] = len(error_edges.drop_duplicates(["block", "read"]))
    result["zero_denominators"] = len(edges) - len(error_edges)
    if block is None:
        for name, key in [("missing_blocks", "edges"), ("missing_error_blocks", "error_edges")]:
            result[name] = ",".join(str(row["block"]) for row in block_stats if not row[key])
    for col in SCORES:
        values = edges[col].dropna().to_numpy()
        n = len(values)
        result[col] = values.mean() if n else np.nan
        se = values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        result[col + "_se"] = se
        result[col + "_ci95"] = 1.96 * se
        quartiles = np.quantile(values, [.25, .5, .75]) if n else [np.nan] * 3
        for suffix, value in zip(("_q1", "_median", "_q3"), quartiles):
            result[col + suffix] = value
    return result


def diagnostics(subset, block, edges):
    """Thresholds below only count tails. No observations or edges are trimmed."""
    denom = edges.denominator
    nonzero = denom[denom > 0]
    row = dict(subset=subset, block=block, edges=len(edges),
               measured_zeros=int(edges.zero_y.sum()),
               zero_denominators=int((denom == 0).sum()),
               positive_denom_le_1e_8=int((nonzero <= 1e-8).sum()),
               positive_denom_le_1e_4=int((nonzero <= 1e-4).sum()),
               min_positive=nonzero.min(), p01_positive=nonzero.quantile(.01),
               median_positive=nonzero.median())
    for name in PREDICTORS:
        error = edges[name + "_error"].dropna()
        row[name + "_error_gt_10"] = int((error > 10).sum())
        row[name + "_error_p99"] = error.quantile(.99)
        row[name + "_error_max"] = error.max()
        if len(error):
            largest = edges.loc[error.idxmax()]
            row[name + "_worst_edge"] = f"{largest.block}/{largest['read']}/{largest.write}"
            row[name + "_worst_denom"] = largest.denominator
    return row


def aggregate(edges, blocks=BLOCKS):
    block_rows, totals, tails = [], [], []
    for subset, group in selected(edges[edges.block.isin(blocks)]).items():
        stats = []
        for block in blocks:
            part = group[group.block == block]
            stats.append(summary(subset, part, block))
            tails.append(diagnostics(subset, block, part))
        block_rows.extend(stats)
        totals.append(summary(subset, group, block_stats=stats))
        tails.append(diagnostics(subset, "all", group))
    return pd.DataFrame(block_rows), pd.DataFrame(totals), pd.DataFrame(tails)


def main():
    ref = pd.read_csv(OUT / "eligible_edges.csv", float_precision="round_trip")
    if set(ref.block) != set(BLOCKS) or not np.isfinite(ref[["D", "weight"]]).all().all():
        raise ValueError("Invalid eligible edge reference")
    parts, overlaps = [], []
    for block in BLOCKS:
        with np.load(RUN / f"block_{block}" / "observations.npz", allow_pickle=False) as obs:
            data = {k: obs[k] for k in obs.files}
            part = score_edges(data, ref[ref.block == block])
            parts.append(part)
            # Both predictions are a fixed signed scalar times the positive dose.
            # Count sign reversals once per edge, outside the primary averaging.
            flip = data["full"] * data["edge"] < 0
            zero = (data["full"] == 0) | (data["edge"] == 0)
            flag = pd.DataFrame(dict(read=data["read"], write=data["write"],
                                     flip=flip, zero=zero))
            grouped = flag.groupby(["read","write"])
            assert grouped[["flip","zero"]].nunique().max().max() == 1
            flags = grouped.first().reset_index()
            base = part[part.subset == "all"].merge(flags, on=["read","write"], validate="one_to_one")
            for group, g in [("all",base),("positive",base[base.weight>0]),("negative",base[base.weight<0])]:
                overlaps.append(dict(block=block, group=group, edges=len(g), reversed_edges=int(g.flip.sum()),
                                     reversed_observations=int(g.loc[g.flip,"observations"].sum()),
                                     zero_prediction_edges=int(g.zero.sum()),
                                     full_beats_zero_edges=int((g.full_error<1).sum()),
                                     direct_beats_zero_edges=int((g.edge_error<1).sum())))
    pd.DataFrame(overlaps).to_csv(OUT / "overlap.csv", index=False)
    edges = pd.concat(parts, ignore_index=True)
    blocks, totals, tails = aggregate(edges)
    edges.to_csv(OUT / "edges.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    blocks.to_csv(OUT / "blocks.csv", index=False)
    totals.to_csv(OUT / "overall.csv", index=False)
    tails.to_csv(OUT / "diagnostics.csv", index=False)
    print(totals[["subset", "reads", "edges", "observations", "zero_denominators", *SCORES]].to_string(index=False))


if __name__ == "__main__":
    main()
