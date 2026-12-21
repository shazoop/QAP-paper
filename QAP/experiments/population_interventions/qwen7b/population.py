"""Recreate both 7B edge sets from the local scaling run."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scaling"))
from common import BATCH, FIT, HIDDEN, OUT, RAW, WIDTH, digest, load_sae
from metrics import deletion_table


def require(ok, error):
    if not ok:
        raise ValueError(error)


def router(block):
    root = OUT / str(block)
    lock = json.loads((root / "selection_lock.json").read_bytes())
    for name in ("routers.csv", "training_counts.csv.gz"):
        require(digest(root / name) == lock[name], f"Block {block} selection lock mismatch for {name}")
    with (root / "routers.csv").open() as stream:
        (row,) = (r for r in csv.DictReader(stream) if int(r["budget"]) == 4)
    require(int(row["block"]) == block and float(row["degree"]) <= 4, f"Block {block} router")
    return row


@torch.inference_mode()
def load(b):
    """Load all terms in A[write, read], including terms outside the scored population."""
    root = OUT / str(b)
    selected = router(b)
    fit = int(selected["router"])
    path = FIT / f"A_{b}_{fit}.npz"
    require(digest(path) == selected["sha256"], f"Block {b} router hash")
    with np.load(path, allow_pickle=False) as data:
        i, j, weight, bias = (data[k] for k in ("out", "src", "weight", "bias"))
    require(len(weight) == int(selected["nonzero"]) and np.count_nonzero(weight > 0) == int(selected["positive"])
            and np.isfinite(weight).all() and np.isfinite(bias).all(), f"Block {b} weights")
    A = torch.zeros((WIDTH, WIDTH), dtype=torch.float64, device="cuda")
    A[i, j] = torch.as_tensor(weight, device="cuda")
    require(int(A.count_nonzero()) == len(weight), f"Block {b} duplicate or zero entries")
    tensors, saes = [], []
    for side in ("z", "u"):
        meta = json.loads((root / f"sae_{b}_{side}.json").read_bytes())
        require(meta["sha256"] == digest(FIT / f"sae_{b}_{side}.pt"), f"Block {b} {side} SAE hash")
        saes.append(load_sae(b, side, FIT))
        x = np.load(RAW / f"test_{b}_{side}.npy", mmap_mode="c", allow_pickle=False)
        require(x.shape == (22500, HIDDEN) and x.dtype == np.float32, f"Block {b} {side} capture")
        tensors.append(torch.from_numpy(x).cuda())
    return *tensors, *saes, A, torch.as_tensor(bias, device="cuda")


def training_masks(root, b):
    counts = pd.read_csv(root / "training_counts.csv.gz")
    require(counts.block.eq(b).all() and len(counts) == 2 * WIDTH and counts.train_count.between(0, 28800).all(),
            f"Block {b} training counts")
    masks = {}
    for s in ("z", "u"):
        side = counts[counts.side == s].sort_values("feature")
        np.testing.assert_array_equal(side.feature.to_numpy(), np.arange(WIDTH))
        masks[s] = side.train_count.to_numpy() > 0
    return masks


def reference(b, fit, name, row, codes, target, decoder, A, bias, masks):
    """Use the original signed deletion as a check. Helpfulness never selects edges."""
    freq = (codes > 0).sum(0).cpu().numpy()
    keep = masks["z"] & (freq >= 48)
    tag = f"Block {b} {name}"
    expected = dict(block=b, router=fit, positions=len(codes), cutoff=48, fanout_train_alive=masks["z"].sum(),
                    reuse_train_alive=masks["u"].sum())
    require(all(int(row[k]) == value for k, value in expected.items()), f"{tag} metadata mismatch")
    edges, _ = deletion_table(codes.double(), target.double(), decoder, A, bias, keep, masks["u"])
    helpful = edges.D.to_numpy() > 0
    checks = dict(edges=len(edges), helpful=int(helpful.sum()), fanout_active_events=freq.sum(),
                  fanout_eligible=keep.sum(), fanout_eligible_events=freq[keep].sum(),
                  fanout_test_observed=(masks["z"] & (freq > 0)).sum())
    errors = [f"{key} {value} (Phase 6 {int(row[key])})" for key, value in checks.items() if value != int(row[key])]
    require(not errors, f"{tag} replay mismatch, {', '.join(errors)}")

    # Independently enumerate supported pairs from the original unfiltered fit.
    i, j = (a.cpu().numpy() for a in torch.where(A != 0))
    selected = masks["u"][i] & keep[j]
    np.testing.assert_array_equal(edges.read, j[selected])
    np.testing.assert_array_equal(edges.write, i[selected])
    np.testing.assert_array_equal(edges.source_support, freq[j[selected]])
    np.testing.assert_array_equal(edges.weight, A[i[selected], j[selected]].cpu().numpy())
    result = edges[["read", "write", "weight", "source_support"]].assign(helpful=helpful, block=b, fit=fit)
    return result.sort_values(["read", "write"]).reset_index(drop=True)


@torch.inference_mode()
def prepare(b, matched):
    """Encode expanded reads once, then count support independently on each sample."""
    torch.set_float32_matmul_precision("highest")
    root = OUT / str(b)
    samples = json.loads((OUT / "test_samples.json").read_bytes())
    matched = np.asarray(matched)
    require(matched.dtype.kind in "iu" and matched.shape == (9600,) and np.unique(matched).size == 9600
            and np.array_equal(matched, samples["matched_rows"]), "Incorrect matched sample or row order")
    fit = int(router(b)["router"])
    masks = training_masks(root, b)
    structure = pd.read_csv(root / "structure.csv").set_index("sample", verify_integrity=True)
    z, u, sa, sw, A, bias = load(b)
    codes = torch.cat([sa.codes(chunk) for chunk in z.split(BATCH)])
    require(codes.dtype == torch.float32 and torch.isfinite(codes).all(), f"Block {b} codes")
    decoder = sw.D.double()
    expanded_ref = reference(b, fit, "expanded", structure.loc["expanded"], codes, u, decoder, A, bias, masks)
    matched_ref = reference(b, fit, "matched", structure.loc["matched"], codes[matched], u[matched],
                            decoder, A, bias, masks)
    key = ["read", "write"]
    larger = expanded_ref.set_index(key, verify_integrity=True)
    smaller = matched_ref.set_index(key, verify_integrity=True)
    check = larger.loc[smaller.index]
    np.testing.assert_array_equal(check.weight, smaller.weight)
    require((check.source_support >= smaller.source_support).all(), f"Block {b} matched supports")
    return expanded_ref, matched_ref, codes.cpu().numpy()
