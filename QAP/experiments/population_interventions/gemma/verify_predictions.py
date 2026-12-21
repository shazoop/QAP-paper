"""Audit every Gemma edit and projection on CPU, independently of inference and scoring."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "runs/phase5/gemma"
CACHE = ROOT / "runs/population_interventions/gemma"
OUT = HERE / "results"
TRAINING = ROOT / "experiments/generalization/results/gemma/training_counts.csv.gz"
FITS = {0: 5, 3: 4, 8: 3, 14: 4, 19: 5, 25: 4}
WIDTH, HIDDEN, POSITIONS = 2048, 1152, 9600
ATOL, RTOL = 1e-9, 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, digest):
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Hash mismatch: {path}")
    return path


def compare(actual, expected, name):
    require(actual.shape == expected.shape and np.isfinite(expected).all(), name)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=False, err_msg=name)
    return float(np.max(np.abs(actual - expected)))


def check_indices(b, router, train, codes, edits, obs):
    """Enumerate the read-major edits and edge-major observations from scratch."""
    require(codes.shape == (POSITIONS, WIDTH) and codes.dtype == np.float32 and
            np.isfinite(codes).all() and (codes >= 0).all(), "Invalid clean codes")
    np.testing.assert_array_equal(train.index, np.arange(WIDTH))
    j, i = router.nonzero()  # CSR stores the transpose, sorted by read then write.
    support = np.count_nonzero(codes, axis=0)
    eligible = (train.z.to_numpy()[j] > 0) & (train.u.to_numpy()[i] > 0) & (support[j] >= 48)
    j, i = j[eligible], i[eligible]
    weights = np.asarray(router[j, i]).ravel()
    active = np.zeros(WIDTH, dtype=bool)
    active[j] = True
    reads, rows = np.nonzero(codes.T)
    keep = active[reads]
    reads, rows = reads[keep], rows[keep]
    doses = codes[rows, reads]
    for name, expected in (("read", reads), ("row", rows), ("dose", doses)):
        np.testing.assert_array_equal(edits[name], expected, err_msg=f"Edit {name}")

    # Translate each edge's start in the observation array back to the first
    # deletion for its read. Every edge must reuse the entire run of deletions.
    counts = support[j]
    first = np.cumsum(active * support) - active * support
    starts = np.cumsum(counts) - counts
    pointers = np.arange(counts.sum()) + np.repeat(first[j] - starts, counts)
    require(obs["edit_index"].dtype.kind in "iu", "Non-integer edit indices")
    np.testing.assert_array_equal(obs["edit_index"], pointers, err_msg="Edit indices")
    for name in ("read", "row", "dose"):
        np.testing.assert_array_equal(obs[name], edits[name][pointers], err_msg=f"Observation {name}")
    np.testing.assert_array_equal(obs["block"], np.full(len(pointers), b))
    np.testing.assert_array_equal(obs["write"], np.repeat(i, counts))
    np.testing.assert_array_equal(obs["weight"], np.repeat(weights, counts))
    return j, i, weights, counts


def projections(router, q, delta, obs, j, i, weights, counts):
    """Use native write decoder rows without a second output scale."""
    norms = np.linalg.norm(q, axis=1)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid decoder rows")
    v = q / norms[:, None]
    # Multiply before any selection. Include even columns with no eligible edges.
    columns = router @ q
    errors = dict(dense_vs_sparse=0., y=0.)
    for start in range(0, len(columns), 256):
        sl = slice(start, start + 256)
        dense = router[sl].toarray() @ q
        error = compare(columns[sl], dense, "Unfiltered signed columns")
        errors["dense_vs_sparse"] = max(errors["dense_vs_sparse"], error)

    full = np.empty(len(i), dtype=np.float64)
    for start in range(0, len(i), 512):
        sl = slice(start, start + 512)
        full[sl] = np.einsum("ij,ij->i", v[i[sl]], columns[j[sl]])
    dose = obs["dose"].astype(np.float64)
    for name, coef in (("edge", norms[i] * weights), ("full", full)):
        errors[name] = compare(obs[name], -dose * np.repeat(coef, counts), name)
    for start in range(0, len(dose), 512):
        sl = slice(start, start + 512)
        change = delta[obs["edit_index"][sl]]
        y = np.einsum("ij,ij->i", change, v[obs["write"][sl]], dtype=np.float64)
        errors["y"] = max(errors["y"], compare(obs["y"][sl], y, "Native projection"))
    return errors


def verify_block(b, train, hashes, population, inference):
    folder = CACHE / f"block_{b}"
    fit = FITS[b]
    require(fit == population["fit"] == inference["fit"], f"Block {b} fit")
    for name in ("edits.npz", "observations.npz", "delta.npy"):
        checked(folder / name, inference["sha256"][name])
    sae, fit_path = RAW / f"sae_{b}_u.pt", RAW / f"A_{b}_{fit}.npz"
    for path in (sae, fit_path):
        checked(path, hashes[str(path.relative_to(ROOT))])
    q = torch.load(sae, map_location="cpu", weights_only=True)["D"].double().numpy()
    require(q.shape == (WIDTH, HIDDEN), "Write decoder shape")
    with np.load(fit_path) as a:
        router = csr_matrix((a["weight"], (a["src"], a["out"])), shape=(WIDTH, WIDTH))
        require(router.nnz == len(a["weight"]) == population["nnz"] and
                np.isfinite(router.data).all() and (router.data != 0).all(), "Signed fit")
    with np.load(folder / "edits.npz") as data:
        edits = dict(data)
    with np.load(folder / "observations.npz") as data:
        obs = dict(data)
    for name in ("weight", "edge", "full", "y"):
        require(obs[name].dtype == np.float64, f"Expected float64 {name}")
    with np.load(checked(folder / "codes.npz", population["codes_sha256"])) as data:
        j, i, weights, counts = check_indices(b, router, train, data["read_codes"], edits, obs)
    delta = np.load(folder / "delta.npy", mmap_mode="r")
    require(delta.dtype == np.float32 and delta.shape == (len(edits["read"]), HIDDEN), "Invalid delta")
    require(len(i) == population["edges"] == inference["edges"] and
            len(delta) == inference["unique_edits"] and counts.sum() == inference["projections"],
            f"Block {b} coverage")
    errors = projections(router, q, delta, obs, j, i, weights, counts)
    return dict(block=b, fit=fit, signed_terms=router.nnz, edges=len(i), unique_edits=len(delta),
                projections=int(counts.sum()), max_abs=errors)


def main():
    population = json.loads((OUT / "population.json").read_text())
    inference = json.loads((OUT / "inference.json").read_text())
    require(population["passed"] and inference["passed"], "Incomplete measurements")
    inputs = checked(OUT / "input_hashes.json", population["sha256"]["input_hashes.json"])
    hashes = json.loads(inputs.read_text())
    counts = pd.read_csv(checked(TRAINING, hashes[str(TRAINING.relative_to(ROOT))]))
    training = counts.pivot(index=["block", "feature"], columns="side", values="train_count")
    refs, runs = [{r["block"]: r for r in meta["blocks"]} for meta in (population, inference)]
    require(set(refs) == set(runs) == set(FITS), "Unexpected blocks")
    blocks = []
    for b in FITS:
        result = verify_block(b, training.loc[b], hashes, refs[b], runs[b])
        print(result, flush=True)
        blocks.append(result)
    totals = {key: sum(r[key] for r in blocks) for key in
              ("signed_terms", "edges", "unique_edits", "projections")}
    require(totals["edges"] == 22012, "Incomplete eligible edge coverage")
    maxima = {key: max(r["max_abs"][key] for r in blocks) for key in blocks[0]["max_abs"]}
    report = dict(passed=True, device="cpu", atol=ATOL, rtol=RTOL, edit_indices_exact=True,
                  shard_hashes_verified=True, blocks=blocks, total=totals, max_abs=maxima)
    (OUT / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified all Gemma predictions and measured projections.", totals, maxima)


if __name__ == "__main__":
    main()
