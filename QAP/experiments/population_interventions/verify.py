"""Independent CPU audit of the saved population shards and all three score tables.

Run after scoring. This module deliberately does not import inference or scoring code.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RUN = HERE.parents[1] / "runs" / "population_interventions"
sys.path.insert(0, str(HERE.parent / "case_studies"))
import shared

# CPU sparse products and direct dot products can differ slightly from CUDA dense
# products. Apply these tolerances only to projections, never to eligibility or signs.
ATOL, RTOL = 1e-9, 1e-10
METRICS = ["full_sign", "edge_sign", "sign_gain", "full_error", "edge_error", "error_gain"]


def check(ok, context):
    if not ok:
        raise ValueError(context)


def equal(got, expected, what):
    np.testing.assert_array_equal(got, expected, err_msg=what)


def close(got, expected, what, atol=ATOL, rtol=RTOL):
    np.testing.assert_allclose(got, expected, err_msg=what, atol=atol, rtol=rtol, equal_nan=True)
    return float(np.max(np.abs(got - expected), initial=0., where=np.isfinite(expected)))


def shard(path, columns):
    with np.load(path, allow_pickle=False) as arrays:
        data = {k: arrays[k] for k in columns.split()}
    n = len(data["read"])
    for name, a in data.items():
        check(a.shape == (n,) and np.isfinite(a).all(), (path.name, name))
        if name in ("block", "read", "write", "row", "edit_index"):
            check(a.dtype.kind in "iu", (path.name, name, a.dtype))
    return data


def check_rows(b, ref, obs, edits):
    """Expand the frozen read columns, proving exact row identity and multiplicity."""
    h = shared.codes("test", b, "z").tocsc()
    h.sort_indices()
    check(h.has_canonical_format and (h.data > 0).all(), "Phase 2 read codes")
    columns = ref["read"].to_numpy()
    reads = np.unique(columns)
    active = h[:, reads]
    support = np.diff(h.indptr).astype(np.int64)
    equal(edits["read"], np.repeat(reads, support[reads]), "edit reads")
    equal(edits["row"], active.indices, "edit rows")
    equal(edits["dose"], active.data, "edit doses")
    equal(ref.source_support.to_numpy(), support[columns], "edge supports")
    # Each write for a given read must visit the same contiguous run of edits.
    counts = support[columns]
    starts = counts.cumsum() - counts
    base = active.indptr[np.searchsorted(reads, columns)]
    edit_index = np.arange(counts.sum()) + np.repeat(base - starts, counts)
    equal(obs["edit_index"], edit_index, "edit pointers")
    equal(obs["block"], b, "block")
    for c in ("read", "row", "dose"):
        equal(obs[c], edits[c][edit_index], c)
    for c in ("write", "weight"):
        equal(obs[c], np.repeat(ref[c].to_numpy(), counts), c)
    codes = shared.codes("test", b, "u")
    equal(obs["clean_code"], np.asarray(codes[obs["row"], obs["write"]]).ravel(),
          "Phase 2 write codes")
    check((obs["clean_code"] >= 0).all() and (obs["edited_code"] >= 0).all(), "negative code")
    check((obs["dose"] > 0).all(), "dose")
    return starts, counts


def check_projections(b, path, ref, obs, starts, counts, n_edits):
    """Recompute both predictions and all native projections in bounded CPU chunks."""
    delta = np.load(path / "delta.npy", mmap_mode="r", allow_pickle=False)
    d = shared.state(b, "u")["D"].numpy().astype(np.float64)
    check(delta.dtype == np.float32 and delta.shape == (n_edits, d.shape[1]), "delta shape/dtype")
    for k in range(0, len(delta), 2048):
        check(np.isfinite(delta[k:k+2048]).all(), "nonfinite cached delta")
    router, _ = shared.fit(b, 4)
    i, j = ref.write.to_numpy(), ref["read"].to_numpy()
    equal(ref.weight.to_numpy(), np.asarray(router[i, j]).ravel(), "signed checkpoint weights")
    norm = np.linalg.norm(d, axis=1)
    v = d / norm[:, None]
    # Use scipy sparse multiplication of the complete router for an independent
    # calculation, retaining every write regardless of the scoring population.
    effective = router.T @ d
    full = np.einsum("ij,ij->i", effective[j], v[i])
    direct = norm[i] * ref.weight.to_numpy()
    maxima = {}
    for name, unit in (("full", full), ("edge", direct)):
        maxima[name] = close(obs[name], -obs["dose"] * np.repeat(unit, counts), name)
    maxima["overlap"] = close(obs["overlap"], obs["full"] - obs["edge"], "overlap")
    maxima["native"] = 0.
    for k in range(0, len(obs["y"]), 1024):
        positions = slice(k,k+1024)
        changes = delta[obs["edit_index"][positions]]
        y = np.einsum("ij,ij->i", changes, v[obs["write"][positions]], dtype=np.float64)
        maxima["native"] = max(maxima["native"], close(obs["y"][positions], y, "delta projection"))
    return len(obs["y"]), maxima


def recompute_edges(ref, obs, starts, counts):
    """Recompute each edge by direct slicing, including empty inactive subsets."""
    result = []
    for start, n in zip(starts, counts):
        span = slice(start, start + n)
        y = obs["y"][span]
        off = (obs["clean_code"][span] == 0) & (obs["edited_code"][span] == 0)
        for subset, mask in (("all", slice(None)), ("inactive", off)):
            native = y[mask]
            denom = np.abs(native).sum(dtype=np.float64)
            m = len(native)
            r = dict(subset=subset, observations=m, denominator=denom, zero_y=int((native == 0).sum()))
            for key in ("full", "edge"):
                p = obs[key][span][mask]
                hits = int(np.count_nonzero(p * native > 0))
                numer = np.abs(p - native).sum(dtype=np.float64)
                r[key + "_numerator"] = numer
                r[key + "_hits"] = hits
                r[key + "_sign"] = 100 * hits / m if m else np.nan
                r[key + "_error"] = numer / denom if denom else np.nan
            r["sign_gain"] = r["full_sign"] - r["edge_sign"]
            r["error_gain"] = r["edge_error"] - r["full_error"]
            result.append(r)
    return pd.concat([ref.loc[ref.index.repeat(2)].reset_index(drop=True),
                      pd.DataFrame(result)], axis=1)


def verify_block(b, ref, audit):
    folder = RUN / f"block_{b}"
    obs = shard(folder / "observations.npz",
                "block read write row edit_index dose weight y full edge overlap clean_code edited_code")
    edits = shard(folder / "edits.npz", "read row dose")
    starts, counts = check_rows(b, ref, obs, edits)
    samples, diff = check_projections(b, folder, ref, obs, starts, counts, len(edits["row"]))
    frame = recompute_edges(ref, obs, starts, counts)
    per_edge = obs["weight"][starts]
    row = dict(reads=len(np.unique(obs["read"])), positive=int((per_edge > 0).sum()),
               negative=int((per_edge < 0).sum()), edges=len(starts), deletions=len(edits["row"]),
               observations=len(obs["row"]), inactive=int(frame.loc[frame.subset == "inactive",
                                                                      "observations"].sum()),
               verified_native_projections=samples, max_abs_difference=diff)
    audit["blocks"][b] = row
    print("Verified block", b, row, flush=True)
    return frame


def rollup(edges):
    """Independently select contributing edges and pool their scores."""
    e = edges[edges.observations > 0]
    base = e[e.subset == "all"]
    groups = [base, e[e.subset == "inactive"],
              base.assign(subset=np.where(base.weight > 0, "positive", "negative")),
              base.assign(subset=np.where(base.D > 0, "helpful", "nonhelpful"))]
    data = pd.concat(groups, ignore_index=True)
    data["edges"] = 1
    data["error_edges"] = (data.denominator > 0).astype(int)
    data["error_observations"] = data.observations * data.error_edges
    counters = ["observations", "edges", "error_edges", "error_observations"]
    def summary(group, block=None):
        result = group[counters].sum().to_dict()
        result["zero_denominators"] = result["edges"] - result["error_edges"]
        result["reads"] = group.groupby(["block", "read"]).ngroups
        defined = group[group.full_error.notna()]
        result["error_reads"] = defined.groupby(["block", "read"]).ngroups
        if block is not None:
            result["block"] = block
        result.update(group[METRICS].mean())
        for k in METRICS:
            result[k + "_se"] = group[k].sem()
            result[k + "_ci95"] = 1.96 * result[k + "_se"]
            result[k + "_q1"] = group[k].quantile(.25)
            result[k + "_median"] = group[k].median()
            result[k + "_q3"] = group[k].quantile(.75)
        return result

    by_block, overall = [], []
    for subset, group in data.groupby("subset"):
        by_block.extend(dict(subset=subset, **summary(group[group.block == b], b))
                        for b in shared.LAYERS)
        overall.append(dict(subset=subset, **summary(group)))
    return pd.DataFrame(by_block), pd.DataFrame(overall)


def verify_scores(edges, audit):
    blocks, overall = rollup(edges)
    tables = [
        ("edges.csv.gz", edges, ["block", "read", "write", "subset"]),
        ("blocks.csv", blocks, ["block", "subset"]),
        ("overall.csv", overall, ["subset"]),
    ]
    for name, expected, keys in tables:
        ref = expected.set_index(keys).sort_index()
        saved = pd.read_csv(OUT / name, float_precision="round_trip").set_index(keys).sort_index()
        check(ref.index.is_unique and saved.index.is_unique, f"Duplicate keys in {name}")
        pd.testing.assert_index_equal(saved.index, ref.index)
        errors = {}
        for k in ref.columns:
            a, b = saved[k].to_numpy(), ref[k].to_numpy()
            if k in ("weight", "D") or b.dtype.kind in "iu":
                equal(a, b, f"{name} {k}")
            else:
                errors[k] = close(a, b, f"{name} {k}", atol=1e-10, rtol=1e-10)
        audit["tables"][name] = dict(rows=len(ref), max_abs_difference=errors)


@torch.inference_mode()
def main(audit):
    population = json.loads((OUT / "population.json").read_text())
    check(population["status"] == "PASS", "population validation required")
    inference = json.loads((OUT / "inference.json").read_text())
    check(inference["passed"] and [r["block"] for r in inference["blocks"]] == list(shared.LAYERS),
          "Incomplete intervention run")
    for row in inference["blocks"]:
        for name, digest in row["sha256"].items():
            with (RUN / f"block_{row['block']}" / name).open('rb') as stream:
                check(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, name)
    audit['shard_hashes_verified'] = True
    for name in ("eligible_edges.csv", "positions.csv.gz"):
        path = OUT / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(digest == population["sha256"][str(path.relative_to(shared.ROOT))],
              f"input changed since population verification: {name}")
    edges = pd.read_csv(OUT / "eligible_edges.csv", float_precision="round_trip")
    check(set(edges.block) == set(shared.LAYERS) and
          not edges.duplicated(["block", "read", "write"]).any(), "eligible edge keys")
    recomputed = []
    for b in shared.LAYERS:
        ref = edges[edges.block == b].sort_values(["read", "write"]).reset_index(drop=True)
        recomputed.append(verify_block(b, ref, audit))
        target = population["blocks"][str(b)]["expected"]
        for key in ("reads", "positive", "negative", "edges", "deletions", "observations"):
            equal(audit["blocks"][b][key], target[key], f"block {b} {key}")
    audit["total"] = {k: sum(v[k] for v in audit["blocks"].values()) for k in
                      ("reads", "edges", "deletions", "observations", "inactive",
                       "verified_native_projections")}
    verify_scores(pd.concat(recomputed, ignore_index=True), audit)
    audit.update(status="PASS", passed=True)
    print("All saved scores, supports and intervals verified.", audit["total"])


if __name__ == "__main__":
    report = dict(status="FAIL", passed=False, projection_atol=ATOL, projection_rtol=RTOL,
                  score_atol=1e-10, score_rtol=1e-10,
                  predictions="All observations, sparse CPU recomputation",
                  native="Every projection from cached delta using CPU float64",
                  scores="Per-edge means, standard errors, intervals and quartiles for all scores and paired gains, pooled within blocks and overall",
                  blocks={}, tables={})
    try:
        main(report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        (OUT / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
