"""Phase 6 constants and the Phase 1 independent Top-K SAE in native coordinates."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/'runs/phase6'
RAW = WORK/'native'
OUT = WORK/'results'
FIT = WORK/'fits'
REF = WORK/'reference'
if not REF.is_dir():
    REF = ROOT/'experiments/generalization/results/qwen'
WIDTH, HIDDEN, K = 4800, 3584, 16
BATCH, DICT_EPOCHS, SEED = 256, 18, 16491
LAYERS = (0,3,9,15,21,27)
SIDES = ('z','u')
SPLITS = ('train','discovery','test')
TEST_EXPANSION_SEED = 16992
MATCHED_PER_DOC, EXPANDED_PER_DOC = 96, 225
FOCAL_MINIMUM = 48
MODEL = 'Qwen/Qwen2.5-7B'
REV = 'd149729398750b98c0af14eb82c78cfe92750796'

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)

def native(split,layer,side,unused=None):
    return torch.from_numpy(np.load(RAW/f'{split}_{layer}_{side}.npy',mmap_mode='c')).cuda()

def unit(x):
    return normalize(x,dim=1)

class Dictionary(nn.Module):
    def __init__(self,x,method='sae',width=None):
        super().__init__()
        width=WIDTH if width is None else width
        self.register_buffer('center',x.mean(0))
        self.register_buffer('scale',(x-self.center).square().mean().sqrt())
        sample=(x[torch.randperm(len(x),device=x.device)[:width]]-self.center)/self.scale
        atoms=unit(unit(sample)+.5*unit(torch.randn_like(sample)))
        self.D=nn.Parameter(atoms)
        self.W=nn.Parameter(atoms.clone())
        self.c=nn.Parameter(x.new_zeros(width))

    def encode_norm(self,x):
        scores=x@self.W.T+self.c
        values,indices=scores.topk(K,dim=1)
        return torch.zeros_like(scores).scatter_(1,indices,values.clamp_min(0))

    def codes(self,x):
        return self.encode_norm((x-self.center)/self.scale)

def load_sae(layer,side,raw=FIT):
    state=torch.load(raw/f'sae_{layer}_{side}.pt',weights_only=True)
    net=Dictionary(torch.randn(WIDTH,len(state['center']),device='cuda'))
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
