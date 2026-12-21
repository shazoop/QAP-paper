"""G.1–4. Extraction adapted from experiments/phase3/write_activity.py."""
import numpy as np
import pandas as pd

from feature_names import read_name, write_name
import pronoun

WRITES = {'A': [247, 1580, 519], 'B': [1397, 1506]}
# Within each context, list the edited reads in display order.
READS = {
    'P only': [826, 1208], 'S only': [1208, 826],
    'Both': [826, 1208], 'Neither': [826, 1208],
    'A': [1984, 15], 'B': [1984, 1421],
}


def check_values(frame, columns, nonnegative=False):
    for name in columns:
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (nonnegative and (values < 0).any()):
            raise ValueError(f'Missing or invalid {name}')


def case_a(source):
    clean, case, _ = pronoun.confirmation(source)
    edits = pronoun.interventions(source, clean)
    assert case["writes"] == WRITES["A"]
    frame = edits.loc[edits.write.isin(WRITES['A'])].copy()
    assert frame.context.notna().all() and frame.read.isin([826, 1208]).all()
    check_values(frame, ['relative_edit_norm'])
    assert frame.relative_edit_norm.gt(0).all()
    active = np.where(frame.read == 826, frame.h826, frame.h1208) > 0
    assert np.array_equal(active, frame.kind == 'remove')
    return frame.rename(columns={'clean_code': 'before', 'edited_code': 'after',
                                 'native_delta': 'measured'}), ['family', 'variant', 'kind', 'read']


def case_b(source):
    raw = pd.read_csv(source / 'study_B_retry/confirmation_edits.csv.gz', float_precision='round_trip')
    frame = raw.loc[(raw.l == 9) & (raw.r == 1984) & (raw.panel == 'target')
                    & (raw.ref == raw.edited_read) & (raw.target == raw.write)
                    & raw.write.isin(WRITES['B'])].copy()
    check_values(frame, ['norm', 'family', 'n'])
    assert frame.norm.gt(0).all() and frame.context.isin(['a', 'b']).all()
    frame['context'] = frame.context.str.upper()
    positions = frame[['family', 'context', 'n']].drop_duplicates()
    assert len(positions) == positions.n.nunique() == 46
    assert positions.family.nunique() == 23
    assert positions.groupby('family').context.nunique().eq(2).all()
    frame['kind'] = 'remove'
    frame = frame.rename(columns={'code_before': 'before', 'code_after': 'after',
                                  'edited_read': 'read', 'native': 'measured'})
    return frame, ['family', 'context', 'n', 'read']


def summarize(case, frame, keys):
    writes = WRITES[case]
    check_values(frame, ['before', 'after'], nonnegative=True)
    check_values(frame, ['intended', 'measured'])
    assert frame[keys].notna().all().all()
    assert not frame.duplicated(keys+['write']).any()
    edits = frame.groupby(keys, sort=False)
    assert edits.size().eq(len(writes)).all() and edits.context.nunique().eq(1).all()
    assert set(frame.write) == set(writes)
    position_keys = [key for key in keys if key not in ('kind', 'read')]
    assert frame.groupby(position_keys).read.nunique().eq(2).all()
    assert frame.groupby(position_keys).size().eq(2 * len(writes)).all()
    assert (edits.ngroups, len(frame)) == {'A': (188, 564), 'B': (92, 184)}[case]
    frame['same_status'] = (frame.before > 0) == (frame.after > 0)
    frame['unchanged'] = edits.same_status.transform('all')
    frame['inactive'] = (frame.before == 0) & (frame.after == 0)
    status, audit = [], []
    groups = frame.groupby(['context', 'read'])
    contexts = ['P only', 'S only', 'Both', 'Neither'] if case == 'A' else ['A', 'B']
    for context in contexts:
        for read in READS[context]:
            rows = groups.get_group((context, read))
            assert rows.kind.nunique() == 1
            action = 'Remove' if rows.kind.iloc[0] == 'remove' else 'Add'
            name = {826: 'P', 1208: 'S'}.get(read, f'R{read}')
            unique = rows.drop_duplicates(keys)
            total = len(unique)
            assert total > 0 and not unique.duplicated(position_keys).any()
            common = dict(case=case, context=context, intervention=f'{action} {name}',
                          read=read, eligible=total)
            status.append(dict(**common, unchanged=int(unique.unchanged.sum())))
            for write in writes:
                part = rows[rows.write == write]
                assert len(part) == total
                # This subset is specific to one write, independent of the other writes' status.
                off = part[part.inactive]
                pred, obs = off.intended, off.measured
                count = len(off)
                if case == 'B':
                    reason = 'All Case B combinations'
                elif count == total:
                    reason = 'Inactive for every eligible edit'
                else:
                    reason = 'Write active before or after at least one edit'
                audit.append(dict(
                    **common, write=write, inactive=count,
                    median_qap=pred.median() if count else None,
                    median_mlp=obs.median() if count else None,
                    correct_sign=int((pred * obs > 0).sum()) if count else None,
                    beats_zero=int(((pred-obs).abs() < obs.abs()).sum()) if count else None,
                    zero_qap=int((pred == 0).sum()), zero_mlp=int((obs == 0).sum()),
                    either_zero=int(((pred == 0) | (obs == 0)).sum()),
                    singleton=count == 1, displayed=case == 'B' or count == total,
                    display_reason=reason))
    assert sum(r['eligible'] for r in status) == edits.ngroups
    return status, audit


STEMS = {
    "A": ("tab_G1_pronoun_status", "tab_G2_pronoun_inactive"),
    "B": ("tab_G3_article_status", "tab_G4_article_inactive"),
}


def extract(experiment_root, data, *, cases=("A", "B")):
    source = experiment_root / "experiments/case_studies/results"
    for case in cases:
        loader = {"A": case_a, "B": case_b}[case]
        status, audit = summarize(case, *loader(source))
        unchanged = pd.DataFrame(status)
        off = pd.DataFrame(audit).astype({"correct_sign": "Int64", "beats_zero": "Int64"})
        visible = off[off.displayed]
        assert len(visible) == 8
        if case == "A":
            assert unchanged.unchanged.tolist() == [2, 20, 24, 6, 11, 13, 0, 11]
            assert unchanged.eligible.tolist() == [22, 22, 24, 24, 24, 24, 24, 24]
            checks = {1: (-1.56, -2.20, 24), 3: (2.45, 1., 24)}
        else:
            assert unchanged.unchanged.tolist() == [17, 14, 23, 22]
            assert unchanged.eligible.eq(23).all()
            assert visible.inactive.tolist() == [10, 20, 10, 20, 22, 1, 22, 1]
            checks = {1: (-.27, -.37, 20), 4: (-.43, -.48, 22)}
        for idx, anchor in checks.items():
            r = visible.iloc[idx]
            assert (round(r.median_qap, 2), round(r.median_mlp, 2), r.correct_sign) == anchor
        for stem, rows in zip(STEMS[case], (unchanged, off)):
            rows.to_csv(data / f"{stem}.csv", index=False)


def render(data, out, *, cases=("A", "B")):
    label = {"P only": read_name(826) + " only", "S only": read_name(1208) + " only"}
    for case in cases:
        stems = STEMS[case]
        stem = stems[1]
        df = pd.read_csv(data / f"{stem}.csv", float_precision="round_trip")
        df = df[df.displayed]
        left = "Read" if case == "A" else ""
        right = "configuration" if case == "A" else "Context"
        header = [
            left + r" & Read & Measured & \multirow{2.6}{*}{Inactive throughout} & \multicolumn{2}{c}{Median $\Delta$} & \multirow{2.6}{*}{Sign matches} \\",
            r"\cmidrule(lr){5-6}",
            right + r" & intervention & write & & QAP Prediction & MLP & \\",
        ]
        lines = [
            r"\begingroup\footnotesize",
            r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.15}%",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllcccc@{}}",
            r"\toprule", *header, r"\midrule",
        ]
        previous = None
        for r in df.itertuples():
            if previous and previous != r.context:
                lines.append(r"\addlinespace[3pt]")
            previous = r.context
            action = {"Remove": "Delete", "Add": "Add"}[r.intervention.split()[0]]
            cells = [label.get(r.context, r.context), f"{action} {read_name(r.read)}"]
            cells += [write_name(r.write), str(r.inactive), "$%+.2f$" % r.median_qap,
                      "$%+.2f$" % r.median_mlp, f"{int(r.correct_sign)}/{r.inactive}"]
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular*}\endgroup%"]
        (out / f"{stem}.tex").write_text("\n".join(lines) + "\n")
