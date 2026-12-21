"""Train matched single-layer transcoders on the Phase 1 native caches."""
from pathlib import Path
import sys

import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reconstruction'))
from common import BATCH, DICT_EPOCHS, K, LAYERS, RAW, SEED, WIDTH, Dictionary, native, pilot, read, save, unit, write

RESULTS = HERE / 'results'
WEIGHTS = RAW.parent / 'phase4'


class Transcoder(Dictionary):
    def __init__(self, x, y):
        super().__init__(x, 'sae')
        self.register_buffer('output_center', y.mean(0))
        self.register_buffer('output_scale', (y - self.output_center).square().mean().sqrt())
        rows = torch.randperm(len(y), device=y.device)[:WIDTH]
        self.D = nn.Parameter(unit(unit(y[rows] - self.output_center) + .5 * unit(torch.randn_like(self.D))))
        self.bias = nn.Parameter(torch.zeros_like(self.output_center))


@torch.no_grad()
def measure(model, x, y):
    total = torch.zeros((), device=x.device, dtype=torch.float64)
    active = torch.zeros((), device=x.device, dtype=torch.int64)
    for xb, yb in zip(x.split(BATCH), y.split(BATCH)):
        h = model.codes(xb)
        pred = model.output_center + model.output_scale * (h @ model.D + model.bias)
        total += (pred - yb).double().square().sum()
        active += torch.count_nonzero(h)
    return float(total / y.numel()), float(active / len(y))


def train(block, manifest):
    final = WEIGHTS / f'tc_{block}_18.pt'
    best = WEIGHTS / f'tc_{block}_best.pt'
    log = RESULTS / f'tc_{block}.json'
    if log.exists() and final.exists() and best.exists():
        record = read(log)
        assert pilot.digest(final) == record['final_sha256'] and pilot.digest(best) == record['best_sha256']
        return record
    for side in ('z','u'):
        for split in ('train','discovery','test'):
            name = f'{split}_{block}_{side}.npy'
            assert pilot.digest(RAW / name) == manifest['native_file_sha256'][name]
        assert pilot.digest(RAW / f'sae_{block}_{side}.pt') == manifest['saes'][f'{block}_{side}']
    x, y = (native('train', block, side) for side in ('z','u'))
    xv, yv = (native('discovery', block, side) for side in ('z','u'))
    assert x.shape==y.shape==(28800,1536) and xv.shape==yv.shape==(9600,1536)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model = Transcoder(x, y)
    opt = torch.optim.Adam(model.parameters(), lr=.0007)
    target = (y - model.output_center) / model.output_scale
    rows = []
    best_loss = float('inf')
    for epoch in range(1, DICT_EPOCHS + 1):
        torch.set_float32_matmul_precision('high')
        for idx in torch.randperm(len(x), device=x.device).split(BATCH):
            h = model.codes(x[idx])
            loss = (h @ model.D + model.bias - target[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.set_float32_matmul_precision('highest')
        train_mse, train_active = measure(model, x, y)
        val_mse, val_active = measure(model, xv, yv)
        rows.append(dict(block=block,epoch=epoch,train_mse=train_mse,validation_mse=val_mse,
                         train_active=train_active,validation_active=val_active))
        pd.DataFrame(rows).to_csv(RESULTS / f'epochs_{block}.csv',index=False)
        if val_mse < best_loss:
            best_loss = val_mse
            save(best, model.state_dict())
        print(block, epoch, train_mse, val_mse, flush=True)
    save(final, model.state_dict())
    model.load_state_dict(torch.load(final,weights_only=True))
    test_mse, test_active = measure(model, native('test', block, 'z'), native('test', block, 'u'))
    record = dict(block=block, final_epoch=DICT_EPOCHS, best_epoch=min(rows,key=lambda r:r['validation_mse'])['epoch'],
                  final_sha256=pilot.digest(final),best_sha256=pilot.digest(best),seed=SEED,width=WIDTH,k=K,
                  train_positions=len(x),validation_positions=len(xv),epochs=rows,test_mse=test_mse,test_active=test_active,
                  parameters=sum(v.numel() for v in model.parameters()))
    write(log,record)
    return record


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    manifest = read(HERE.parent / 'routing_structure/results/manifest.json')
    assert pilot.digest(RAW / 'windows.json') == manifest['windows_sha256']
    records = [train(block,manifest) for block in LAYERS]
    pd.DataFrame([{k:v for k,v in r.items() if k!='epochs'} for r in records]).to_csv(RESULTS/'transcoders.csv',index=False)
