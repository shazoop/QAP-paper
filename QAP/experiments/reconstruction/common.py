"""Shared, fixed Phase I settings."""
import os
from pathlib import Path
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
import runtime as pilot
from sae import Dictionary, WIDTH, K, unit

SEED, BATCH, DICT_EPOCHS = 16491, 256, 18

OUT = HERE / 'results'
RAW = pilot.ROOT / 'runs/phase1'
RAW.mkdir(parents=True, exist_ok=True)
LAYERS = (0,3,9,15,21,27)
SIDES = ('z','u')
read = pilot.read_json
write = pilot.write_json


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def native(split,layer,side,raw=RAW):
    path=raw/f'{split}_{layer}_{side}.npy'
    return torch.from_numpy(np.load(path,mmap_mode='c')).cuda().float()


def load_sae(layer,side,raw=RAW):
    state=torch.load(raw/f'sae_{layer}_{side}.pt',weights_only=True)
    m=Dictionary(torch.randn(WIDTH,len(state['center']),device='cuda'),'sae')
    m.load_state_dict(state)
    return m.eval().requires_grad_(False)
