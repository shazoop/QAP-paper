"""Follow-up C. Permute direct-edge magnitudes within block and sign, using CPU only.

One magnitude per eligible edge applies to all active positions of its read. The
random stream advances by replicate, then increasing block, then signed group.
For each edge the full batch of permutations is evaluated by prefix sums.
Every edge counts once in its block and once in the pooled population, both
for the paired estimates and for each individual permutation score.
"""
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ORIGINAL = OUT.parent / "results"
RUNS = OUT.parents[2] / "runs"
BLOCKS = (0, 3, 9, 15, 21, 27)
SEED = 20261218
N = 1000
MAGNITUDE_SHA256 = "5fbdb26e9b42cbaf13ab16377d0c62c5fc6e64162abfedf32a6303f3a62b99bd"
QUANTILES = {"perm_p025": .025, "perm_q1": .25, "perm_median": .50,
             "perm_q3": .75, "perm_p975": .975}
KEY = ["block", "read", "write"]
ATOL, RTOL = 1e-10, 1e-11


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def close(x, y):
    np.testing.assert_allclose(x, y, atol=ATOL, rtol=RTOL, equal_nan=False)
    return float(np.max(np.abs(np.asarray(x) - y)))


def ordered_population():
    assert json.loads((OUT / "reproduction.json").read_text())["passed"]
    edges = csv(ORIGINAL / "eligible_edges.csv").sort_values(KEY).reset_index(drop=True)
    archive = csv(ORIGINAL / "edges.csv.gz").query("subset == 'all'").sort_values(KEY)
    assert len(edges) == len(archive) == 22108
    assert not edges.duplicated(KEY).any()
    assert sorted(edges.block.unique()) == list(BLOCKS)
    assert (edges.weight != 0).all() and np.isfinite(edges.weight).all()
    assert len(edges[edges.weight > 0]) == 19205
    assert edges.source_support.sum() == 5113450
    pd.testing.assert_frame_equal(edges, archive[edges.columns].reset_index(drop=True),
                                  check_exact=True)
    metadata = csv(OUT/"metadata.csv.gz").sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(edges, metadata[edges.columns], check_exact=True)
    edges["decoder_norm"] = metadata.norm
    return edges.join(archive[["edge_error", "edge_hits", "denominator"]].reset_index(drop=True))


def shuffled_magnitudes(edges, checks):
    mag = np.abs(edges.weight.to_numpy())
    signs = np.sign(edges.weight.to_numpy())
    strata = [(b, s, np.flatnonzero((edges.block.to_numpy() == b) & (signs == s)))
              for b in BLOCKS for s in (-1, 1)]
    rng = np.random.default_rng(SEED)
    assigned = np.empty((N, len(edges)), np.float64)
    for replicate in range(N):
        for _, _, ids in strata:
            assigned[replicate, ids] = rng.permutation(mag[ids])
    assert np.isfinite(assigned).all() and (assigned > 0).all()
    checks["bit_generator"] = type(rng.bit_generator).__name__
    checks["magnitude_sha256"] = hashlib.sha256(assigned.view("u1")).hexdigest()
    assert checks["magnitude_sha256"] == MAGNITUDE_SHA256
    checks["strata"] = []
    for b, sign, ids in strata:
        expected = np.sort(mag[ids])
        for start in range(0, N, 100):
            sorted_batch = np.sort(assigned[start:start+100, ids], axis=1)
            assert (sorted_batch == expected[None, :]).all()
        checks["strata"].append(dict(block=b, sign=sign, edges=len(ids),
                                    verified_multisets=N))
    return assigned


def error_batch(d, y, ratios, denominator):
    # For positive ratio s, |s*d - y| = |d| * |s - y/d|. Sort positions by y/d.
    # Before the insertion index contribute s*|d| - sign(d)*y. After, reverse
    # the subtraction. This computes the same ratio of sums for all s at once.
    knot = y / d
    order = np.argsort(knot)
    k = np.searchsorted(knot[order], ratios)
    w = np.r_[0., np.cumsum(np.abs(d[order]))]
    wy = np.r_[0., np.cumsum(np.sign(d[order]) * y[order])]
    return (ratios * (2 * w[k] - w[-1]) + wy[-1] - 2 * wy[k]) / denominator


def score_block(block, edges, assignments):
    part = edges[edges.block == block]
    with np.load(RUNS / "population_interventions" / f"block_{block}" / "observations.npz",
                 allow_pickle=False) as data:
        d, y, a = (data[name].astype(float, copy=False) for name in ("edge", "y", "dose"))
        assert (data["block"] == block).all()
        counts = part.source_support.to_numpy()
        for key in ["read", "write", "weight"]:
            np.testing.assert_array_equal(data[key], np.repeat(part[key].to_numpy(), counts))
    assert np.isfinite(d).all() and np.isfinite(y).all() and (a > 0).all() and (d != 0).all()
    decoder = torch.load(RUNS / "phase1" / f"sae_{block}_u.pt", map_location="cpu",
                         weights_only=True)["D"].numpy().astype(float)
    norm = np.linalg.norm(decoder, axis=1)[part.write.to_numpy()]
    close(norm,part.decoder_norm.to_numpy())
    weight = part.weight.to_numpy()
    sign = np.sign(weight)
    np.testing.assert_array_equal(np.sign(d), np.repeat(-sign, counts))
    explicit_d = -a * np.repeat(norm * weight, counts)
    direct_diff = close(d, explicit_d)
    bounds = np.r_[0, np.cumsum(counts)]
    denominator = np.add.reduceat(abs(y), bounds[:-1])
    assert (denominator > 0).all(), "Original direct errors had no zero denominators"
    close(denominator, part.denominator.to_numpy())
    hits = np.add.reduceat((d * y > 0).astype(np.int64), bounds[:-1])
    np.testing.assert_array_equal(hits, part.edge_hits.to_numpy())
    # Per-edge positivity of every scale factor plus bounds on the smallest and
    # largest scaled absolute direct prediction prove invariant sign on all rows.
    factors = assignments[:, part.index].T / abs(weight)[:, None]
    lo = np.minimum.reduceat(abs(d), bounds[:-1]) * factors.min(axis=1)
    hi = np.maximum.reduceat(abs(d), bounds[:-1]) * factors.max(axis=1)
    assert (lo > 0).all() and np.isfinite(hi).all()
    # Add the identity as the leading batch element. No random draw is used.
    errors = np.empty((len(part), N+1), dtype=np.float64)
    for k, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
        errors[k] = error_batch(d[start:stop], y[start:stop],
                                np.r_[1., factors[k]], denominator[k])
    assert np.isfinite(errors).all() and (errors >= 0).all()
    identity_diff = close(errors[:, 0], part.edge_error.to_numpy())
    # Explicitly check all positions for first, middle and last edge of each sign
    # at five replicates (plus all learned predictions above).
    samples = []
    for s in (-1, 1):
        idx = np.flatnonzero(sign == s)
        for k in idx[[0, len(idx)//2, -1]]:
            sl = slice(bounds[k], bounds[k+1])
            reps = np.array([0, 249, 499, 749, 999])
            assigned = assignments[reps, part.index[k]]
            explicit = -a[sl][None, :] * norm[k] * s * assigned[:, None]
            np.testing.assert_array_equal((explicit * y[sl] > 0).sum(axis=1),
                                          np.full(len(reps), hits[k]))
            e = np.abs(explicit-y[sl]).sum(axis=1) / np.abs(y[sl]).sum()
            samples.append(dict(read=int(part.iloc[k]["read"]),write=int(part.iloc[k]["write"]),
                                sign=s,positions=int(counts[k]),replicates=(reps+1).tolist(),
                                max_abs_error_difference=close(errors[k, reps+1], e)))
    check = dict(block=block, identity=float(errors[:, 0].mean()),
                 direct_max_abs_difference=direct_diff, identity_edge_max_abs_difference=identity_diff,
                 samples=samples, zero_denominators=int((denominator==0).sum()),
                 smallest_abs_shuffled=float(lo.min()), largest_abs_shuffled=float(hi.max()),
                 invariant_sign=True, observations=len(d))
    edge = part[KEY].copy()
    edge["learned"] = part.edge_error
    edge["shuffled"] = errors[:, 1:].mean(axis=1)
    edge["gain"] = edge.shuffled - edge.learned
    return edge, errors[:, 1:].sum(axis=0), check


def summarize(reps, edges):
    rows = []
    for block in [*map(str, BLOCKS), "overall"]:
        edge = edges if block == "overall" else edges[edges.block == int(block)]
        v = reps[block].to_numpy()
        r = dict(block=block, reads=len(edge[["block", "read"]].drop_duplicates()),
                 edges=len(edge), replicates=len(v))
        for key in ("learned", "shuffled", "gain"):
            x = edge[key].to_numpy()
            r[key] = x.mean()
            r[key+"_se"] = x.std(ddof=1) / np.sqrt(len(x))
            r[key+"_ci95"] = 1.96 * r[key+"_se"]
            for q, value in zip(["q1","median","q3"], np.quantile(x, [.25,.5,.75])):
                r[key+"_"+q] = value
        r["at_or_below"] = int(np.count_nonzero(v <= r["learned"]))
        r.update(zip(QUANTILES, np.quantile(v, list(QUANTILES.values()))))
        rows.append(r)
    return pd.DataFrame(rows)


def verify_outputs():
    """Recompute paired edge statistics and permutation ranges from the saved tables."""
    summary = csv(OUT/"shuffle_summary.csv")
    reps = csv(OUT/"shuffle_replicates.csv.gz")
    edges = csv(OUT/"shuffle_edges.csv.gz")
    recorded = csv(OUT/"edge_scores.csv.gz").query("subset == 'all'").sort_values(KEY)
    assert len(edges) == 22108 and not edges.duplicated(KEY).any()
    pd.testing.assert_frame_equal(edges[KEY],recorded[KEY].reset_index(drop=True))
    np.testing.assert_array_equal(edges.learned, recorded.direct_error)
    close(edges.shuffled-edges.learned, edges.gain)
    cols = list(map(str, BLOCKS))
    assert list(summary.block) == cols + ["overall"]
    assert len(reps)==N
    np.testing.assert_array_equal(reps.replicate, np.arange(1,N+1))
    counts = edges.groupby("block").size().loc[list(BLOCKS)]
    close(np.average(reps[cols], axis=1, weights=counts), reps.overall)
    for row in summary.to_dict("records"):
        key = row["block"]
        dist = reps[key]
        assert row["replicates"] == len(dist)
        close(row["shuffled"], dist.mean())
        close(row["gain"], (dist - row["learned"]).mean())
        assert int((dist<=row["learned"]).sum()) == row["at_or_below"]
        for name,q in QUANTILES.items():
            close(row[name],dist.quantile(q))
        subset = edges if key=="overall" else edges[edges.block==int(key)]
        assert len(subset)==row["edges"]
        assert subset.groupby(["block", "read"]).ngroups == row["reads"]
        for m in ("learned","shuffled","gain"):
            se = subset[m].sem(ddof=1)
            close(row[m], subset[m].mean())
            close(row[m+"_se"], se)
            close(row[m+"_ci95"], 1.96*se)
            close([row[m+"_"+q] for q in ("q1","median","q3")], subset[m].quantile([.25,.50,.75]).to_numpy())
    learned = summary.iloc[-1].learned
    close(learned,csv(ORIGINAL/"overall.csv").query("subset == 'all'").iloc[0].edge_error)
    return dict(identity=learned, summary_from_saved_replicates_and_edges=True,
                statistic_unit="edge", quartile_unit="edge", edge_count=len(edges))


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions enabled.")
    edges = ordered_population()
    checks = dict(seed=SEED,replicates=N, python=platform.python_version(),
                  numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,
                  order="Replicate 1..1000, block 0/3/9/15/21/27, sign -1 then +1, read then write numerically",
                  assignment="default_rng(seed).permutation of each group's sorted-key absolute weights, fixed points allowed",
                  evaluation="Float64 dose-scaled direct error via sorted y/d breakpoints, all positions per assigned edge",
                  quantile_method="linear", atolerance=ATOL,rtolerance=RTOL,blocks=[])
    assigned = shuffled_magnitudes(edges, checks)
    edge_tables = []
    reps = pd.DataFrame(dict(replicate=np.arange(1,N+1)))
    pooled = np.zeros(N, dtype=np.float64)
    for b in BLOCKS:
        edge, totals, check = score_block(b, edges, assigned)
        edge_tables.append(edge)
        reps[str(b)] = totals / len(edge)
        pooled += totals
        checks["blocks"].append(check)
    reps["overall"] = pooled / len(edges)
    by_edge = pd.concat(edge_tables,ignore_index=True)
    summary = summarize(reps, by_edge)
    checks["identity_edge_max_abs_difference"] = max(
        b["identity_edge_max_abs_difference"] for b in checks["blocks"])
    # Replaying the original assignments must preserve all archived edge scores.
    archive = OUT/"shuffle_edges.csv.gz"
    compression = dict(method="gzip",mtime=0)
    if archive.exists():
        pd.testing.assert_frame_equal(csv(archive), by_edge, check_exact=True)
    else:
        by_edge.to_csv(archive, index=False, compression=compression)
    reps.to_csv(OUT/"shuffle_replicates.csv.gz",index=False,compression=compression)
    summary.to_csv(OUT/"shuffle_summary.csv",index=False)
    checks.update(verify_outputs())
    checks["passed"] = True
    (OUT/"shuffle_checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")
    print(summary[["block","learned","shuffled","gain","at_or_below","perm_p025","perm_p975"]].to_string(index=False))


if __name__=="__main__":
    main()
