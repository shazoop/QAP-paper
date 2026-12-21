"""Score the frozen Gemma interventions on CPU and audit the exported edge sums."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "runs" / "population_interventions"
OUT = HERE / "results"
PHASE5 = ROOT / "experiments" / "generalization" / "results" / "gemma"
SAMPLE = "gemma_9600"
# Block -> frozen fit, eligible edges, previously helpful (audit only).
TARGET = {0: (5, 2415, 2348), 3: (4, 4174, 4173), 8: (3, 2437, 2430),
          14: (4, 5043, 5012), 19: (5, 4289, 4190), 25: (4, 3654, 3610)}
EDGE_FIELDS = ("sample block fit read write weight n_positions sign_hits abs_y_sum "
               "edge_abs_error_sum full_abs_error_sum sign_pct edge_rae full_rae").split()
SUMMARY_FIELDS = ("sample block n_edges n_rae n_edge_wins sign_mean_pct sign_sd_pp "
                  "edge_rae_mean edge_rae_sd full_rae_mean full_rae_sd edge_win_pct").split()
EDIT_FIELDS = ["read", "row", "dose"]
OBS_FIELDS = [*EDIT_FIELDS, "block", "write", "edit_index", "weight", "y", "edge", "full"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def record(path, hashes):
    with path.open("rb") as fp:
        hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(fp, "sha256").hexdigest()
    return path


def shard(path, fields, hashes):
    with np.load(record(path, hashes), allow_pickle=False) as f:
        return {name: f[name] for name in fields}


def validate_shard(data, fields, n):
    for name in fields:
        v = data[name]
        require(v.shape == (n,) and np.isfinite(v).all(), f"invalid {name} column")
        if name in ("read", "write", "block", "row", "edit_index"):
            require(v.dtype.kind in "iu", f"non-integer {name}")
        elif name != "dose":
            require(v.dtype == np.float64, f"{name} must be float64")


def score_block(sample, ref, edits, obs):
    """Prove a bijection between each edge's rows and its read's unique edits."""
    ref = ref.sort_values(["read", "write"]).reset_index(drop=True)
    require(ref.block.nunique() == ref.fit.nunique() == 1 and
            not ref.duplicated(["read", "write"]).any(), "duplicate edges or mixed blocks/fits")
    require(np.isfinite(ref.weight).all() and ref.weight.ne(0).all(), "invalid signed weight")
    for key in ("read", "write"):
        require(ref[key].dtype.kind in "iu" and ref[key].between(0, 2047).all(), key)
    support = ref.source_support.to_numpy()
    require(support.dtype.kind in "iu" and ref.source_support.between(48, 9600).all(), "support")
    require(ref.groupby("read").source_support.nunique().eq(1).all(), "inconsistent read support")
    reads = ref.drop_duplicates("read")
    n_edits = int(reads.source_support.sum())
    validate_shard(edits, EDIT_FIELDS, n_edits)
    validate_shard(obs, OBS_FIELDS, int(support.sum()))
    require((edits["dose"] > 0).all() and (edits["row"] >= 0).all() and
            (edits["row"] < 9600).all(), "inactive dose or invalid position")
    require(np.unique(edits["read"].astype(np.int64) * 9600 + edits["row"]).size == n_edits,
            "duplicate edit")
    read_ids, counts = np.unique(edits["read"], return_counts=True)
    np.testing.assert_array_equal(read_ids, reads.read, err_msg="edit population")
    np.testing.assert_array_equal(counts, reads.source_support, err_msg="edit support")
    pointers = obs["edit_index"]
    require((pointers >= 0).all() and (pointers < n_edits).all(), "invalid edit index")
    for key in EDIT_FIELDS:
        np.testing.assert_array_equal(obs[key], edits[key][pointers], err_msg=f"edit {key}")
    require((obs["block"] == ref.block.iat[0]).all(), "unexpected block")
    order = np.lexsort((obs["row"], obs["write"], obs["read"]))
    for key in ("read", "write", "weight"):
        np.testing.assert_array_equal(obs[key][order], np.repeat(ref[key].to_numpy(), support),
                                      err_msg=f"observation {key} or support")
    starts = np.cumsum(support) - support
    increasing = np.diff(obs["row"][order].astype(np.int64)) > 0
    increasing[starts[1:] - 1] = True
    require(increasing.all(), "duplicate position on an edge")

    y, d, c = (obs[key][order] for key in ("y", "edge", "full"))
    require(((d == 0) | (np.sign(d) == -np.sign(obs["weight"][order]))).all(),
            "direct prediction has the wrong orientation")
    # Direct sign comparison avoids products underflowing. Exact zeros are misses.
    hits = np.add.reduceat(((d > 0) & (y > 0)) | ((d < 0) & (y < 0)), starts)
    denom = np.add.reduceat(np.abs(y), starts)
    scores = ref.assign(sample=sample, n_positions=support, sign_hits=hits,
                        abs_y_sum=denom, sign_pct=100. * hits / support)
    for name, p in (("edge", d), ("full", c)):
        numer = np.add.reduceat(np.abs(p - y), starts)
        scores[name + "_abs_error_sum"] = numer
        scores[name + "_rae"] = np.divide(numer, denom, where=denom > 0,
                                         out=np.full(len(ref), np.nan))
    return scores[EDGE_FIELDS]


def summarize(edges):
    """Pool the individual edges, with independent sign and error denominators."""
    rows = []
    for block, part in [*edges.groupby("block"), ("all", edges)]:
        valid = part[part.abs_y_sum > 0]
        wins = int((valid.edge_rae < 1).sum())
        row = dict(sample=part["sample"].iat[0], block=str(block), n_edges=len(part),
                   n_rae=len(valid), n_edge_wins=wins,
                   edge_win_pct=100. * wins / len(valid) if len(valid) else np.nan)
        for key, values in (("sign", part.sign_pct), ("edge_rae", valid.edge_rae),
                            ("full_rae", valid.full_rae)):
            x = values.to_numpy()
            row["sign_mean_pct" if key == "sign" else key + "_mean"] = x.mean() if len(x) else np.nan
            row["sign_sd_pp" if key == "sign" else key + "_sd"] = x.std(ddof=0) if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_FIELDS)


def verify_export(edges, summary, sample):
    """Independently rebuild every value from integer hits and absolute sums."""
    require(list(edges) == EDGE_FIELDS and list(summary) == SUMMARY_FIELDS, "export columns")
    for frame, keys in ((edges, ["block", "read", "write"]), (summary, ["block"])):
        require(frame["sample"].eq(sample).all() and not frame.duplicated(keys).any(),
                "wrong sample or duplicate export key")
    blocks = sorted(edges.block.unique())
    require(list(summary.block) == [*map(str, blocks), "all"], "summary blocks")
    for key in ("block", "fit", "read", "write", "n_positions", "sign_hits"):
        require(edges[key].dtype.kind in "iu", f"non-integer {key}")
    require(np.isfinite(edges.weight).all() and edges.weight.ne(0).all(), "invalid edge weights")
    require(edges.groupby(["block", "read"]).n_positions.nunique().eq(1).all(),
            "inconsistent read support")
    require(edges.sign_hits.between(0, edges.n_positions).all() and
            edges.n_positions.between(48, 9600).all(), "invalid sign counts")
    sums = edges[["abs_y_sum", "edge_abs_error_sum", "full_abs_error_sum"]]
    require(np.isfinite(sums).all().all() and (sums >= 0).all().all(), "invalid absolute sums")
    require(edges.loc[edges.abs_y_sum == 0, "sign_hits"].eq(0).all(), "hits on zero response")
    reconstructed = []
    for row in edges.itertuples():
        sign = 100 * row.sign_hits / row.n_positions
        direct = row.edge_abs_error_sum / row.abs_y_sum if row.abs_y_sum else math.nan
        full = row.full_abs_error_sum / row.abs_y_sum if row.abs_y_sum else math.nan
        reconstructed.append((sign, direct, full))
    values = np.array(reconstructed)
    require(not np.isinf(values).any(), "non-finite score")
    np.testing.assert_array_equal(values, edges[["sign_pct", "edge_rae", "full_rae"]])

    def moments(x):
        if not len(x):
            return [math.nan, math.nan]
        mean = math.fsum(x) / len(x)
        return [mean, math.sqrt(math.fsum((v - mean)**2 for v in x) / len(x))]

    for row in summary.itertuples():
        subset = values if row.block == "all" else values[edges.block == int(row.block)]
        defined = subset[np.isfinite(subset[:, 1])]
        wins = sum(v < 1 for v in defined[:, 1])
        require((row.n_edges, row.n_rae, row.n_edge_wins) == (len(subset), len(defined), wins),
                f"counts for block {row.block}")
        expected = [*moments(subset[:, 0]), *moments(defined[:, 1]), *moments(defined[:, 2]),
                    100 * wins / len(defined) if len(defined) else math.nan]
        actual = [getattr(row, field) for field in SUMMARY_FIELDS[5:]]
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)

    parts, total = summary.iloc[:-1], summary.iloc[-1]
    for count in ("n_edges", "n_rae", "n_edge_wins"):
        require(parts[count].sum() == total[count], f"pooled {count}")
    for metric in ("sign_mean_pct", "edge_rae_mean", "full_rae_mean", "edge_win_pct"):
        n = "n_edges" if metric == "sign_mean_pct" else "n_rae"
        valid = parts[parts[n] > 0]
        if len(valid):
            weighted = math.fsum(valid[n] * valid[metric]) / total[n]
            np.testing.assert_allclose(total[metric], weighted, rtol=1e-13, atol=1e-13)


def qwen_check(hashes):
    """Use the original Qwen2.5-1.5B all-position edge rows as a fixed control."""
    source = HERE.parent / "results"
    archive = pd.read_csv(record(source / "edges.csv.gz", hashes), float_precision="round_trip")
    archive = archive[archive.subset == "all"].sort_values(["block", "read", "write"])
    label = "qwen1_9600"
    expected = archive.rename(columns={
        "router": "fit", "observations": "n_positions", "edge_hits": "sign_hits",
        "denominator": "abs_y_sum", "edge_numerator": "edge_abs_error_sum",
        "full_numerator": "full_abs_error_sum", "edge_sign": "sign_pct",
        "edge_error": "edge_rae", "full_error": "full_rae",
    }).assign(sample=label)[EDGE_FIELDS].reset_index(drop=True)
    blocks = (0, 3, 9, 15, 21, 27)
    parts = []
    for block in blocks:
        folder = RUN / f"block_{block}"
        if not (folder / "observations.npz").exists():
            continue  # The compact Qwen archive contains the edge sums alone.
        ref = archive[archive.block == block].rename(columns={"router": "fit"})
        edits = shard(folder / "edits.npz", EDIT_FIELDS, hashes)
        obs = shard(folder / "observations.npz", OBS_FIELDS, hashes)
        part = score_block(label, ref, edits, obs)
        pd.testing.assert_frame_equal(part, expected[expected.block == block].reset_index(drop=True),
                                      check_exact=True)
        parts.append(block)
    summary = summarize(expected)
    verify_export(expected, summary, label)
    pool = summary.iloc[-1]
    require((pool.n_edges, pool.n_rae, pool.n_edge_wins) == (22108, 22108, 20968) and
            (round(pool.sign_mean_pct, 2), round(pool.edge_rae_mean, 4),
             round(pool.full_rae_mean, 4), round(pool.edge_win_pct, 1)) ==
            (92.27, 0.7684, 0.6307, 94.8), "frozen Qwen2.5-1.5B reference")
    return dict(rescored_blocks=parts, rescored_edges=int(expected.block.isin(parts).sum()),
                pooled=pool.to_dict())


def verify_population(block, ref, edits, training, folder, hashes):
    """Reconstruct the signed population independently from Phase 5 and all read codes."""
    fit, n_edges, helpful = TARGET[block]
    require(len(ref) == n_edges and ref.fit.eq(fit).all() and ref.helpful.isin([0, 1]).all()
            and ref.helpful.sum() == helpful, f"historical counts for block {block}")
    data = shard(folder / "codes.npz", ["read_codes", "read_counts"], hashes)
    codes = data["read_codes"]
    require(codes.shape == (9600, 2048) and codes.dtype == np.float32 and
            np.isfinite(codes).all() and (codes >= 0).all(), "test read codes")
    counts = np.count_nonzero(codes > 0, axis=0)
    np.testing.assert_array_equal(counts, data["read_counts"])
    # score_block established unique, positive edits and exact support per read.
    np.testing.assert_array_equal(codes[edits["row"], edits["read"]], edits["dose"])
    train = training[training.block == block].pivot(index="feature", columns="side", values="train_count")
    np.testing.assert_array_equal(train.index, np.arange(2048))
    require(np.isfinite(train).all().all() and (train >= 0).all().all(), "training counts")
    path = ROOT / "runs" / "phase5" / "gemma" / f"A_{block}_{fit}.npz"
    router = shard(path, ["src", "out", "weight"], hashes)
    read, write, weight = router["src"], router["out"], router["weight"]
    mask = ((weight != 0) & (train.z.to_numpy()[read] > 0) &
            (train.u.to_numpy()[write] > 0) & (counts[read] >= 48))
    expected = pd.DataFrame(dict(read=read[mask], write=write[mask], weight=weight[mask],
                                 source_support=counts[read[mask]]))
    keys = ["read", "write"]
    pd.testing.assert_frame_equal(ref[list(expected)].sort_values(keys).reset_index(drop=True),
                                  expected.sort_values(keys).reset_index(drop=True),
                                  check_exact=True, check_dtype=False)


def coverage(edges):
    reads = edges.drop_duplicates(["block", "read"])
    return dict(reads=len(reads), unique_edits=int(reads.n_positions.sum()),
                projections=int(edges.n_positions.sum()), positive_edges=int((edges.weight > 0).sum()),
                negative_edges=int((edges.weight < 0).sum()),
                zero_denominators=int((edges.abs_y_sum == 0).sum()))


def block_coverage(edges):
    blocks = {str(b): coverage(g) for b, g in edges.groupby("block")}
    return {**blocks, "all": coverage(edges)}


def check_compact(out):
    """Verify an unpacked result directory without the model or observation shards."""
    audit = json.loads((out / "scoring.json").read_text())
    require(audit["status"] == "PASS", "incomplete scoring audit")
    edge_file, summary_file = out / "gemma_edges.csv.gz", out / "gemma_summary.csv"
    for path in (edge_file, summary_file):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == audit["output_sha256"][path.name],
                f"hash mismatch for {path.name}")
    edges = pd.read_csv(edge_file, float_precision="round_trip")
    summary = pd.read_csv(summary_file, float_precision="round_trip", dtype={"block": str})
    verify_export(edges, summary, SAMPLE)
    require(set(edges.block) == set(TARGET), "unexpected blocks")
    for block, part in edges.groupby("block"):
        fit, count, _ = TARGET[block]
        require(part.fit.eq(fit).all() and len(part) == count, f"population for block {block}")
    require(block_coverage(edges) == audit["blocks"], "support or edge sign counts")
    return summary


def export(edges, out, audit):
    """Round-trip the compact outputs at full precision before publishing them."""
    summary = summarize(edges)
    with TemporaryDirectory(dir=out) as tmp:
        edge_file = Path(tmp) / "gemma_edges.csv.gz"
        summary_file = Path(tmp) / "gemma_summary.csv"
        edges.to_csv(edge_file, index=False, compression={"method": "gzip", "mtime": 0})
        summary.to_csv(summary_file, index=False)
        saved = pd.read_csv(edge_file, float_precision="round_trip")
        rows = pd.read_csv(summary_file, float_precision="round_trip", dtype={"block": str})
        pd.testing.assert_frame_equal(saved, edges, check_exact=True, check_dtype=False)
        pd.testing.assert_frame_equal(rows, summary, check_exact=True)
        verify_export(saved, rows, SAMPLE)
        audit["blocks"] = block_coverage(saved)
        audit["output_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (edge_file, summary_file)}
        report = Path(tmp) / "scoring.json"
        report.write_text(json.dumps(dict(status="PASS", **audit), indent=2, allow_nan=False) + "\n")
        for path in (edge_file, summary_file, report):
            path.replace(out / path.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-csv", nargs="?", const=OUT, type=Path, metavar="DIR",
                        help="Verify compact results only, defaulting to the adjacent results directory")
    args = parser.parse_args()
    if args.verify_csv is not None:
        print(check_compact(args.verify_csv).to_string(index=False))
        return
    hashes = {}
    audit = dict(input_sha256=hashes, qwen_reference=qwen_check(hashes),
                 aggregation="equal edges", ddof=0, verification_rtol=1e-13, verification_atol=1e-13)
    eligible = pd.read_csv(record(OUT / "eligible_edges.csv", hashes), float_precision="round_trip")
    require(set(eligible.block) == set(TARGET), "unexpected blocks")
    training = pd.read_csv(record(PHASE5 / "training_counts.csv.gz", hashes))
    parts = []
    for block in TARGET:
        ref = eligible[eligible.block == block]
        folder = RUN / "gemma" / f"block_{block}"
        edits = shard(folder / "edits.npz", EDIT_FIELDS, hashes)
        obs = shard(folder / "observations.npz", OBS_FIELDS, hashes)
        part = score_block(SAMPLE, ref, edits, obs)
        verify_population(block, ref, edits, training, folder, hashes)
        parts.append(part)
        print(f"Block {block}", coverage(part), flush=True)
    summary = export(pd.concat(parts, ignore_index=True), OUT, audit)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
