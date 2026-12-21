"""Verify frozen Phase 1/2 inputs and reconstruct the population before intervention."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'routing_structure'))
from data import (CACHE, LAYERS, N, OUT as PHASE2, PHASE1, RAW, SIDES, SIZES, WIDTH,
                  choose_gate, codes_path, diagnostics, pilot, read, threshold, write)

OUT = HERE / 'results'
MASK = 'e7482fe1bfaa33cebaacc715b1105eb60ba6d06f6a165192c4a513aae06f4583'
# The handoff gives counts for the original signed checkpoints before filtering.
# Block -> fit ID, nonzero, reads, positive, negative, eligible, deletes, observations.
TARGET = {
    0: (4, 3005, 752, 2671, 94, 2765, 73355, 571413),
    3: (6, 4389, 725, 3268, 555, 3823, 91771, 1827118),
    9: (4, 6437, 1376, 5113, 489, 5602, 122516, 668433),
    15: (4, 5900, 1174, 4399, 849, 5248, 109311, 825644),
    21: (3, 2419, 756, 2112, 29, 2141, 79724, 326857),
    27: (4, 2845, 308, 1642, 887, 2529, 49567, 893985)
}
FIELDS = ['router', 'nonzero', 'reads', 'positive', 'negative', 'edges', 'deletions', 'observations']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def eligible(read_id, write_id, weight, train_read, train_write, test_read):
    """All signed routes with a training-live target and eligible source."""
    return ((weight != 0) & (train_read[read_id] > 0) & (train_write[write_id] > 0)
            & (test_read[read_id] >= 48))


def test_eligibility():
    # Writes 0 and 1 never fire on test. Only 0 fired during training.
    train_read = np.array([1, 1, 0])
    train_write = np.array([1, 0])
    test_read = np.array([47, 48, 49])
    got = eligible(np.array([0, 1, 2, 1, 1, 1]), np.array([0, 0, 0, 1, 0, 0]),
                   np.array([1., -.5, 1., 1., 0., 1e-20]),
                   train_read, train_write, test_read)
    np.testing.assert_array_equal(got, [False, True, False, False, False, True])


def check_file(audit, path, expected=None):
    key = str(path.relative_to(ROOT))
    digest = pilot.digest(path)
    audit['sha256'][key] = digest
    if expected is not None:
        require(digest == expected, f'{key} SHA-256 {digest}, expected {expected}')
    return digest


def verify_locks(audit):
    m = read(PHASE2/'manifest.json')
    p = read(PHASE1/'manifest.json')
    frozen = read(PHASE1/'frozen_path.json')
    require(m['model'] == p['model'] == pilot.QWEN and
            m['model']['id'] == 'Qwen/Qwen2.5-1.5B' and
            m['model']['revision'] == '8faed761d45a263340a0528343f099c05c9a4323', 'model identity')
    require(m['blocks'] == p['layers'] == list(LAYERS) == list(TARGET), 'blocks')
    require(m['split_sizes'] == SIZES == dict(train=28800, discovery=9600, test=9600), 'splits')
    require(m['hooks'] == p['hook'] == 'model.layers[L].mlp argument 0 and return', 'hooks')
    require(m['primary_budget'] == 4 and p['width'] == WIDTH == 2048 and p['topk'] == 16, 'design')
    require(m['saes'] == frozen['saes'], 'SAE lock')
    require(m['seeds'] == [p['seed'], p['test_seed']], 'sampling seeds')
    require(m['mask_sha256']['test'] == MASK, 'test mask')
    audit.update(model=m['model'], hooks=m['hooks'],
                 phase2_packages=m['packages'], phase2_gpu=m['gpu'])
    check_file(audit, PHASE2/'manifest.json')
    check_file(audit, PHASE1/'manifest.json', m['phase1_manifest_sha256'])
    require(m['phase1_manifest_sha256'] == frozen['split_sha256'], 'Phase 1 split lock')
    check_file(audit, PHASE1/'frozen_path.json', m['phase1_lock_sha256'])
    check_file(audit, pilot.BROWN, p['source_sha256'])
    check_file(audit, PHASE2/'analysis_lock.json')
    analysis = read(PHASE2/'analysis_lock.json')
    selection = check_file(audit, PHASE2/'selection_lock.json', m['selection_lock_sha256'])
    require(analysis['selection_lock_sha256'] == selection, 'selection lock')
    for name, digest in read(PHASE2/'selection_lock.json').items():
        check_file(audit, PHASE2/name, digest)
    gate = read(PHASE2/'gate.json')
    require(gate['decision'] == 'go' and gate['primary_bp'] == analysis['primary_bp'] == 50
            and threshold(50) == 48, 'gate')
    for name in ('data.py', 'metrics.py'):
        check_file(audit, PHASE2.parent/name)
    return m, p, frozen


def verify_rows(audit, m, p):
    check_file(audit, RAW/'windows.json', m['windows_sha256'])
    require(m['windows_sha256'] == p['windows_sha256'], 'window digest')
    windows = read(RAW/'windows.json')
    with gzip.open(PHASE1/'windows.json.gz', 'rt') as inp:
        require(json.load(inp) == windows, 'window backup')
    path = PHASE2/'positions.csv.gz'
    check_file(audit, path)
    positions = pd.read_csv(path)
    require(len(positions) == sum(SIZES.values()), 'position count')
    used = set()
    audit['positions'] = {}
    for split, size in SIZES.items():
        docs = windows[split]
        names = [w['doc'] for w in docs]
        expected = p['splits']['confirmation' if split == 'test' else split]
        require(names == expected and len(set(names)) == len(names) and used.isdisjoint(names), split)
        used.update(names)
        rows = []
        for window in docs:
            pos = window['positions']
            require(len(pos) == len(set(pos)) == 96 and len(window['ids']) == 512
                    and min(pos) >= 0 and max(pos) < 512, window['doc'])
            for index in pos:
                rows.append((split, len(rows), window['doc'], index, window['ids'][index]))
        subset = positions.loc[positions.split == split].reset_index(drop=True)
        require(len(rows) == len(subset) == size, f'{split} size')
        pd.testing.assert_frame_equal(pd.DataFrame(rows, columns=['split', 'row', 'doc', 'position',
                                                                   'token_id']), subset)
        mask = hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
        require(mask == m['mask_sha256'][split], f'{split} mask')
        audit['positions'][split] = dict(documents=len(docs), positions=len(rows), mask_sha256=mask)
        if split == 'test':
            subset.to_csv(OUT/'positions.csv.gz', index=False, compression=dict(method='gzip', mtime=0))


def verify_features(audit, m, p, layer, side, training, gates):
    from data import BATCH, load_sae, torch
    key = f'{layer}_{side}'
    sha = check_file(audit, RAW/f'sae_{key}.pt', m['saes'][key])
    require(sha == read(PHASE1/f'sae_{key}.json')['sha256'], key)
    require(p['batch'] == BATCH == 256, 'Phase 1 batch size')
    sae = load_sae(layer, side)
    require(sae.D.shape == (WIDTH, 1536) and sae.W.dtype == torch.float32, key)
    archive = training[(training.block == layer) & (training.side == side)].sort_values('feature')
    np.testing.assert_array_equal(archive.feature, np.arange(WIDTH))
    for col, value in [('checkpoint_sha256', sha), ('train_mask_sha256', m['mask_sha256']['train']),
                       ('train_split_sha256', m['windows_sha256']), ('train_positions', SIZES['train'])]:
        require(archive[col].eq(value).all(), f'{key} {col}')
    info = audit['feature_checks'][key] = {}
    counts = {}
    for split, n in SIZES.items():
        src = RAW/f'{split}_{key}.npy'
        check_file(audit, src, m['native_file_sha256'][src.name])
        x = np.load(src, mmap_mode='c')
        require(x.shape == (n, 1536) and x.dtype == np.float32, str(src))
        cached = None
        if split != 'train':
            path = codes_path(split, layer, side)
            check_file(audit, path)
            cached = sparse.load_npz(path)
            require(cached.shape == (n, WIDTH) and cached.has_canonical_format
                    and np.isfinite(cached.data).all() and (cached.data > 0).all(), str(path))
        total = torch.zeros(WIDTH, dtype=torch.int64, device='cuda')
        max_diff = 0.
        for start in range(0, n, BATCH):
            batch = torch.from_numpy(x[start:start+BATCH]).cuda().float()
            code = sae.codes(batch)
            require(torch.isfinite(code).all() and (code >= 0).all()
                    and ((code > 0).sum(dim=1) <= 16).all(), f'non-TopK values {src} {start}')
            total += (code > 0).sum(dim=0)
            if cached is not None:
                expected = cached[start:start+BATCH].toarray()
                got = code.cpu().numpy()
                max_diff = max(max_diff, float(np.abs(expected - got).max()))
                if not np.array_equal(expected, got):
                    failures = np.argwhere(expected != got)
                    keys = [(start + int(r), int(f)) for r, f in failures[:15]]
                    raise ValueError(f'{split} {key} replay mismatches at (row, feature) {keys}')
        counts[split] = total.cpu().numpy()
        if split in ('train', 'test'):
            saved = archive[split+'_count'].to_numpy()
            mismatch = np.flatnonzero(saved != counts[split])
            require(not len(mismatch), f'{split} {key} count mismatches at {mismatch.tolist()}')
        info[split] = dict(events=int(total.sum()), features_checked=WIDTH,
                           counts_match_archive=True if split != 'discovery' else None,
                           max_cached_code_abs_diff=max_diff if cached is not None else None,
                           active_row_mismatches=0 if cached is not None else None)
    tr, te = counts['train'], counts['test']
    np.testing.assert_array_equal(archive.training_dead, tr == 0)
    gates.extend(dict(block=layer, side=side, **diagnostics(tr, te, bp)) for bp in (100, 50, 25))
    return tr, te


def checkpoint_edges(audit, layer, router, frozen, train_z, train_u, test_z):
    index = int(router.router)
    fit, = (r for r in frozen['fits'] if r['layer'] == layer and r['index'] == index)
    path = RAW/f'A_{layer}_{index}.npz'
    check_file(audit, path, fit['sha256'])
    require(router.sha256 == fit['sha256'] and router.penalty == fit['lambda'], str(path))
    with np.load(path, allow_pickle=False) as table:
        src, dst, w = (table[name] for name in ('src', 'out', 'weight'))
        require(w.dtype == np.float64 and np.isfinite(w).all() and (w != 0).all(), str(path))
        require(src.shape == dst.shape == w.shape and np.isfinite(table['bias']).all(), str(path))
        require(min(src.min(), dst.min()) >= 0 and max(src.max(), dst.max()) < WIDTH, str(path))
        require(len(np.unique(src*WIDTH + dst)) == len(src), f'duplicate raw edges {path}')
        require(len(w) == router.nonzero and router.degree == len(w)/WIDTH <= 4
                and router.positive == (w > 0).sum(), f'router statistics {path}')
        mask = eligible(src, dst, w, train_z, train_u, test_z)
        subset = pd.DataFrame(dict(block=layer, read=src[mask], write=dst[mask], weight=w[mask],
                                   source_support=test_z[src[mask]], router=index))
    unique = subset.drop_duplicates('read')
    actual = (index, len(w), len(unique), int((subset.weight > 0).sum()),
              int((subset.weight < 0).sum()), len(subset), int(unique.source_support.sum()),
              int(subset.source_support.sum()))
    expected = TARGET[layer]
    audit['blocks'][str(layer)] = dict(expected=dict(zip(FIELDS, expected)), observed=dict(zip(FIELDS, actual)))
    return subset


def match_reference(audit, rebuilt):
    path = PHASE2/'deletion.csv.gz'
    check_file(audit, path)
    ref = pd.read_csv(path, float_precision='round_trip')
    ref = ref[(ref.budget == 4) & (ref.bp == 50)]
    keys = ['block', 'read', 'write']
    for name, data in [('rebuilt', rebuilt), ('Phase 2', ref)]:
        duplicates = data[data.duplicated(keys, keep=False)]
        require(duplicates.empty, f'{name} duplicate keys {duplicates[keys].to_dict("records")}')
    checked = rebuilt.merge(ref, on=keys, how='outer', validate='one_to_one',
                            indicator=True, suffixes=('', '_ref'))
    same = checked._merge == 'both'
    failures = dict(extra=checked._merge == 'left_only', missing=checked._merge == 'right_only',
                    sign=same & (np.sign(checked.weight) != np.sign(checked.weight_ref)))
    for col in ('router', 'weight', 'source_support'):
        failures[col] = same & (checked[col] != checked[col+'_ref'])
    detail = {k: checked.loc[bad, keys].to_dict('records') for k, bad in failures.items()}
    helpful = int((ref.D > 0).sum())
    other = int((ref.D <= 0).sum())
    audit['join'] = dict(reference=str(path.relative_to(ROOT)), filters=dict(budget=4, bp=50),
                         rebuilt=len(rebuilt), reference_rows=len(ref), both=int(same.sum()),
                         mismatches={k: len(v) for k, v in detail.items()}, affected_keys=detail,
                         helpful=helpful, nonpositive_D=other,
                         max_abs_weight_difference=float((checked.weight-checked.weight_ref).abs().max()))
    require(not any(detail.values()), f'Phase 2 mismatch, see {OUT}/population.json')
    require((helpful, other) == (21684, 424) and np.isfinite(ref.D).all(), 'Phase 2 D')
    require(all(r['expected'] == r['observed'] for r in audit['blocks'].values()), 'block counts')
    out = checked[list(rebuilt.columns) + ['D']].sort_values(keys).reset_index(drop=True)
    dest = OUT/'eligible_edges.csv'
    out.to_csv(dest, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dest, float_precision='round_trip'), out,
                                  check_dtype=False, check_exact=True)
    run = subprocess.run([sys.executable, str(HERE/'check_population.py'), dest.name], cwd=OUT,
                         text=True, capture_output=True, check=True)
    audit['appendix_a'] = run.stdout.splitlines()
    print(run.stdout, end='')


def main(audit):
    from data import torch
    test_eligibility()
    audit['synthetic_eligibility'] = 'PASS'
    m, p, frozen = verify_locks(audit)
    verify_rows(audit, m, p)
    training = pd.read_csv(PHASE2/'training_counts.csv.gz')
    require(len(training) == 12*WIDTH, 'feature counts')
    choices = pd.read_csv(PHASE2/'routers.csv', float_precision='round_trip')
    cap = choices[choices.budget == 4].set_index('block')
    require(cap.index.is_unique and set(cap.index) == set(LAYERS) and cap.feasible.all(), 'cap-4 selection')
    frames, gates = [], []
    torch.set_float32_matmul_precision('highest')
    audit.update(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                 replay='Phase 2 FP32 SAE codes, 256 rows per batch, exact equality')
    with torch.inference_mode():
        for layer in LAYERS:
            z, u = [verify_features(audit, m, p, layer, s, training, gates) for s in SIDES]
            frames.append(checkpoint_edges(audit, layer, cap.loc[layer], frozen, z[0], u[0], z[1]))
            print('Verified SAE replays and checkpoint for block', layer, flush=True)
    require(choose_gate(gates) == 50, 'recomputed Phase 2 gate')
    require({str(bp): [f"{r['block']}_{r['side']}" for r in gates
                       if r['bp'] == bp and not r['passed']] for bp in (100,50,25)}
            == read(PHASE2/'gate.json')['failing_saes'], 'gate failures')
    match_reference(audit, pd.concat(frames, ignore_index=True))
    for f in ('eligible_edges.csv', 'positions.csv.gz'):
        check_file(audit, OUT/f)
    audit.update(status='PASS', passed=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    audit = dict(status='FAIL', passed=False, blocks={}, feature_checks={}, sha256={})
    try:
        main(audit)
    except Exception as e:
        audit['error'] = str(e)
        raise
    finally:
        write(OUT/'population.json', audit)
