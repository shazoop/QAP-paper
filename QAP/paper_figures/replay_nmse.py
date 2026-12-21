"""Measure 7B NMSE on both test samples from the local scaling fits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'experiments/scaling'))
from common import FIT, RAW, BATCH, LAYERS, HIDDEN, load_sae, digest, read
from router import load_fit
from score import measurements

results = root/'experiments/scaling/results'
raw = FIT


@torch.inference_mode()
def confirm_block(block, matched):
    folder = results/'blocks'/str(block)
    for name, expected in read(folder/'selection_lock.json').items():
        assert digest(folder/name) == expected
    choice, = pd.read_csv(folder/'routers.csv').query('budget == 4').itertuples()
    assert digest(raw/f'A_{block}_{choice.router}.npz') == choice.sha256
    for side in ('z', 'u'):
        stem = f'sae_{block}_{side}'
        assert digest(raw/(stem+'.pt')) == read(folder/(stem+'.json'))['sha256']
    encoder = load_sae(block, 'z', raw)
    decoder = load_sae(block, 'u', raw).D.double()
    router, bias = load_fit(block, choice.router, raw)
    x = torch.from_numpy(np.load(RAW/f'test_{block}_z.npy')).cuda()
    y = torch.from_numpy(np.load(RAW/f'test_{block}_u.npy')).cuda()
    assert x.shape == y.shape == (22500, HIDDEN)
    codes = torch.cat([encoder.codes(batch) for batch in x.split(BATCH)])
    reference, = pd.read_csv(folder/'quality.csv').query("cap == 4 and sample == 'matched'").itertuples()
    rows = []
    for sample, indices in [('matched', matched), ('expanded', slice(None))]:
        prediction = bias + (codes[indices].double() @ router.T) @ decoder
        scores = measurements(y[indices].double(), prediction)
        assert np.isfinite(scores['nmse']) and scores['test_variance'] > 0
        if sample == 'matched':
            for field in ('mse', 'test_variance', 'nmse'):
                np.testing.assert_allclose(scores[field], getattr(reference, field), rtol=1e-5, atol=0)
        rows.append(dict(block=block, sample=sample, cap=4, router=choice.router,
                         degree=choice.degree, **scores))
    return rows


if __name__ == '__main__':
    torch.set_float32_matmul_precision('highest')
    masks = read(results/'test_samples.json')
    matched = np.asarray(masks['matched_rows'], dtype=np.int64)
    assert masks['expanded_count'] == 22500
    assert len(matched) == len(np.unique(matched)) == 9600
    assert matched.min() >= 0 and matched.max() < 22500
    scores = pd.DataFrame([row for block in LAYERS for row in confirm_block(block, matched)])
    path = root/'runs/paper_figures/7b_nmse_replay.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path, index=False)
    print(scores.groupby('sample').nmse.mean(), digest(path))
