"""Replay the frozen Gemma input edits with the Phase 3 intended-code prediction.

Only the saved clean read amplitudes, decoder directions and input scale are used.
No encoder runs on either branch. Original confirmation files remain unchanged.
"""
import json

import pandas as pd
import torch
from torch.nn.functional import normalize

# Import the follow-up aggregator before case adds the Phase 1 modules to sys.path.
from report import aggregate
from case import BLOCK, OUT, RAW, ROUTER, SNAP, capture, load_fit, model, pilot, read


def locked_inputs():
    lock = read(OUT / "case_lock.json")
    assert pilot.digest(OUT / "case_lock.json") == (OUT / "case_lock.sha256").read_text().strip()
    assert (lock["block"], lock["router"], lock["revision"]) == (BLOCK, ROUTER, SNAP.name)
    assert pilot.digest(OUT / "prompts.json") == lock["prompts_sha256"]
    assert pilot.digest(SNAP / "model.safetensors") == lock["weights_sha256"]
    for filename, expected in lock["files"].items():
        assert pilot.digest(RAW / filename) == expected

    # The original lock predates the clean activations. Pin the archived clean run.
    clean = OUT / "attempts.csv"
    assert pilot.digest(clean) == "d312dd62ed3c83aba2172f1213bfdec77da9f019faf209acc7c860d78eb01bf1"
    attempts = pd.read_csv(clean, float_precision="round_trip")
    prompts = pd.DataFrame(read(OUT / "prompts.json"))
    cases = prompts.merge(attempts, on=["family", "context", "token"], validate="1:1")
    assert len(cases) == len(prompts) == len(attempts) == 48
    assert cases.groupby("family").context.nunique().eq(2).all()
    return lock, cases


@torch.inference_mode()
def replay(lock, cases):
    torch.set_float32_matmul_precision("highest")
    body = model()
    mlp = body.layers[BLOCK].mlp
    # Load tensors directly, without constructing an SAE or invoking its encoder.
    z_state = torch.load(RAW / f"sae_{BLOCK}_z.pt", map_location="cpu", weights_only=True)
    u_state = torch.load(RAW / f"sae_{BLOCK}_u.pt", map_location="cpu", weights_only=True)
    D, scale = z_state["D"].cuda(), z_state["scale"].cuda()
    U = u_state["D"].cuda().double()
    A, _ = load_fit(BLOCK, ROUTER, RAW)
    writes = lock["write_ids"]
    axes = sorted(set(writes) | {x["id"] for panel in lock["write_controls"].values() for x in panel})
    directions = normalize(U[axes])
    # Every signed outgoing edge contributes to a projection. The affine bias cancels.
    projected = (A.T @ U) @ directions.T
    rows, checks = [], []
    for p in cases.itertuples():
        assert p.position == len(p.ids) - 1 and p.ids[-1] == p.token_id
        side = {"A": 0, "B": 1}[p.context]
        j = lock["read_ids"][side]
        amplitudes = (p.h_R, p.h_S)
        eligible = amplitudes[side] > 0 and amplitudes[1-side] == 0
        assert eligible == p.eligible
        if not eligible:
            continue
        values, _ = capture(body, torch.tensor([p.ids], device="cuda"), [BLOCK])
        z, u = [x[0, p.position].float() for x in values[BLOCK]]
        h = torch.tensor(amplitudes[side], device="cuda", dtype=torch.float32)
        refs = [j] + [x["id"] for x in lock["read_controls"][str(j)]]
        ratio = D[j].norm() / D[refs].norm(dim=1)
        dose = -h * ratio
        # Keep the original FP32 edit order and the BF16 clean/zero/control batch.
        edits = -h * scale * D[refs] * ratio[:, None]
        norms = edits.norm(dim=1)
        torch.testing.assert_close(norms, norms[0].expand_as(norms), rtol=1e-5, atol=1e-6)
        inputs = torch.cat([z[None], z[None], z + edits]).bfloat16()
        outputs = mlp(inputs).float()
        assert torch.equal(outputs[0], outputs[1])
        checks.append(float((outputs[0] - u).abs().max()))
        native = (outputs[2:] - outputs[:1]).double() @ directions.T
        intended = dose.double()[:, None] * projected[refs]
        for k, edited in enumerate(refs):
            realized = float((inputs[k+2].float() - z).norm())
            for i in (axes if edited == j else writes):
                m = axes.index(i)
                rows.append(dict(family=p.family, context=p.context, token=p.token, read=j,
                                 edit_id=edited, write=i, pre_norm=float(norms[k]),
                                 realized_norm=realized, intended_read_delta=float(dose[k]),
                                 intended=float(intended[k,m]), native=float(native[k,m])))
    return pd.DataFrame(rows), checks


def main():
    lock, cases = locked_inputs()
    effects, checks = replay(lock, cases)
    summary, paired = aggregate(lock, cases, effects.rename(columns={"intended": "pred"}))
    # Compare measurements only after the independent model pass and aggregation.
    keys = ["family", "context", "token", "read", "edit_id", "write"]
    cols = keys + ["native", "pre_norm", "realized_norm"]
    original = pd.read_csv(OUT / "effects.csv.gz", usecols=cols, float_precision="round_trip")
    assert not effects.duplicated(keys).any()
    pd.testing.assert_frame_equal(effects[cols], original[cols], check_exact=True)
    assert len(checks) == 48 and len(effects) == 6240
    assert summary.eligible.eq(24).all() and summary.n_read.eq(32).all() and summary.n_write.eq(32).all()
    target = effects[effects.edit_id.eq(effects["read"]) & effects.write.isin(lock["write_ids"])]
    assert len(target) == 96
    out = OUT / "intended"
    out.mkdir(exist_ok=True)
    effects.to_csv(out / "effects.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    target.to_csv(out / "targets.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv")
    audit = dict(case_lock_sha256=pilot.digest(OUT / "case_lock.json"),
                 attempts_sha256=pilot.digest(OUT / "attempts.csv"),
                 original_effects_sha256=pilot.digest(OUT / "effects.csv.gz"),
                 gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 prediction="intended", sae_encoder_calls=0, zero_edit_checks=len(checks),
                 max_full_sequence_vs_batched_clean=max(checks),
                 exact_native_and_norm_matches=len(effects), target_measurements=len(target))
    (out / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
