"""Select frozen routers by discovery MSE under mean out-degree ceilings."""
import csv

import numpy as np
import torch

from common import BATCH, LAYERS, OUT, RAW, WIDTH, load_sae, native, pilot, read
from router import load_fit

BUDGETS = (1, 4, 10)


@torch.inference_mode()
def sweep():
    torch.set_float32_matmul_precision('highest')
    lock = read(OUT / 'frozen_path.json')
    assert lock['split_sha256'] == pilot.digest(OUT / 'manifest.json')
    selected = []
    for layer in LAYERS:
        for side in ('z', 'u'):
            key = f'{layer}_{side}'
            assert lock['saes'][key] == pilot.digest(RAW / f'sae_{key}.pt')
        encoder = load_sae(layer, 'z')
        decoder = load_sae(layer, 'u').D.double()
        z = native('discovery', layer, 'z')
        h = torch.cat([encoder.codes(chunk) for chunk in z.split(BATCH)]).double()
        y = native('discovery', layer, 'u').double()
        candidates = []
        supports = {}
        for fit in (f for f in lock['fits'] if f['layer'] == layer):
            index = fit['index']
            path = RAW / f'A_{layer}_{index}.npz'
            assert pilot.digest(path) == fit['sha256']
            with np.load(path) as data:
                edges = len(data['weight'])
                if edges > max(BUDGETS) * WIDTH:
                    continue
                ids = data['out'].astype(np.int64) * WIDTH + data['src']
                supports[index] = (ids, data['weight'])
            A, bias = load_fit(layer, index)
            prediction = bias + (h @ A.T) @ decoder
            mse = float((y - prediction).square().mean())
            candidates.append(dict(layer=layer, fit_index=index, penalty=fit['lambda'],
                                   edges=edges, degree=edges / WIDTH, discovery_mse=mse))
        previous = None
        for budget in BUDGETS:
            eligible = [c for c in candidates if c['degree'] <= budget]
            best = min(eligible, key=lambda c: (c['discovery_mse'], c['edges']))
            row = dict(budget=budget, **best)
            row.update(edges_added='', edges_removed='', prior_edges_retained='', weight_cosine='')
            ids, weights = supports[best['fit_index']]
            if previous is not None:
                prev_ids, prev_weights = previous
                shared, old, new = np.intersect1d(prev_ids, ids, assume_unique=True, return_indices=True)
                norm = np.linalg.norm(prev_weights) * np.linalg.norm(weights)
                row.update(edges_added=len(ids)-len(shared), edges_removed=len(prev_ids)-len(shared),
                           prior_edges_retained=len(shared)/len(prev_ids) if len(prev_ids) else '',
                           weight_cosine=float(prev_weights[old] @ weights[new] / norm) if norm else '')
            previous = ids, weights
            selected.append(row)

    # Join the previously published test measurements after discovery selection.
    with (OUT / 'curves.csv').open() as stream:
        test = {(int(r['layer']), float(r['penalty'])): r for r in csv.DictReader(stream)}
    for row in selected:
        measured = test[row['layer'], row['penalty']]
        assert float(measured['average_out_degree']) == row['degree']
        row['test_mse'] = float(measured['test_mse'])
    with (OUT / 'budget_sweep.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=selected[0])
        writer.writeheader()
        writer.writerows(selected)


if __name__ == '__main__':
    sweep()
