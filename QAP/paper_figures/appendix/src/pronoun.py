"""Shared Block 3 confirmation positions for E.2, G.1 and G.2."""
import hashlib
import json

import numpy as np
import pandas as pd


EXCLUDED = {("confirmation-1-3", "pronoun"), ("confirmation-4-3", "pronoun")}
KEYS = ["study", "block", "family", "variant"]


def confirmation(source):
    """Return the eligible positions and the original case and control selections."""
    lock = (source / "case_lock.json").read_bytes()
    verification = json.loads((source / "verification.json").read_text())
    matched = verification["study_A_matched_controls"]
    digest = hashlib.sha256(lock).hexdigest()
    assert digest == (source / "case_lock.sha256").read_text().strip() == matched["case_lock_sha256"]
    case = json.loads(lock)["cases"]["A"]
    assert case["block"] == 3 and case["reads"] == [826, 1208]
    assert case["writes"] == [247, 1580, 519]
    controls = {int(k): [c["id"] for c in panel["controls"]] for k, panel in matched["sets"].items()}

    clean = pd.read_csv(source / "confirmation_clean.csv", float_precision="round_trip")
    clean = clean.loc[(clean.study == "A") & (clean.block == 3)].copy()
    assert not clean.duplicated(KEYS).any()
    assert clean.family.nunique() == verification["confirmation_families"]["A"] == 24
    assert set(clean.variant) == set(case["variants"]) and len(clean) == 96
    codes = clean[["h826", "h1208"]].to_numpy()
    assert np.isfinite(codes).all() and (codes >= 0).all()
    clean["context"] = np.select(
        [(clean.h826 > 0) & (clean.h1208 > 0), clean.h826 > 0, clean.h1208 > 0],
        ["Both", "P only", "S only"], default="Neither")

    # Exclude just the two misfiring lowercase variants, never their . He siblings.
    keys = pd.MultiIndex.from_frame(clean[["family", "variant"]])
    assert set(keys[(clean.variant == "pronoun") & (clean.context == "Both")]) == EXCLUDED
    keep = clean.loc[~keys.isin(EXCLUDED)]
    assert keep.context.value_counts().to_dict() == {
        "P only": 22, "S only": 24, "Both": 24, "Neither": 24}
    both = keep[keep.context == "Both"]
    assert both.variant.eq("both").all() and both.family.nunique() == 24
    assert keep.family.nunique() == 24 and len(keep) == 94
    return keep, case, controls


def interventions(source, clean, *, matched=False, float_precision="round_trip"):
    """Restrict both the ordinary edits and every replay direction before pooling."""
    raw = pd.read_csv(source / "interventions.csv.gz", float_precision=float_precision)
    selected = raw.matched_panel.notna() if matched else raw.matched_panel.isna() & ~raw.control
    rows = raw.loc[selected & (raw.study == "A") & (raw.block == 3)
                   & raw.kind.isin(["remove", "introduce"])]
    return rows.merge(clean[KEYS + ["context", "h826", "h1208"]], on=KEYS,
                      how="inner", validate="many_to_one")
