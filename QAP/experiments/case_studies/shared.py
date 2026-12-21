from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE/'results'
RAW = ROOT/'runs/phase1'
P2 = BASE.parent/'routing_structure/results'
LAYERS = (0,3,9,15,21,27)
REV = '8faed761d45a263340a0528343f099c05c9a4323'
SNAP = ROOT/'runs/data/model-hub/models--Qwen--Qwen2.5-1.5B/snapshots'/REV
ROUTERS = pd.read_csv(P2/'routers.csv').set_index(['block','budget'])
# Loading the tokenizer on first use lets saved-table analyses run offline.
from functools import cached_property

class CaseTokenizer:
    @cached_property
    def tokenizer(self):
        return Tokenizer.from_file(str(SNAP/'tokenizer.json'))

    def encode(self, text):
        return self.tokenizer.encode(text)

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)

TOK = CaseTokenizer()
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n')
def read(name):
    return json.loads((OUT/name).read_text())
def fit(l,b=4):
    i=int(ROUTERS.loc[(l,b),'router'])
    p=RAW/f'A_{l}_{i}.npz'
    assert digest(p)==ROUTERS.loc[(l,b),'sha256']
    f=np.load(p)
    return sparse.csr_matrix((f['weight'].astype(float),(f['out'],f['src'])),shape=(2048,2048)),f['bias'].astype(float)
def codes(s,l,k):
    return sparse.load_npz(ROOT/f'runs/phase2/{s}_{l}_{k}.npz').tocsr()
def state(l,k):
    return torch.load(RAW/f'sae_{l}_{k}.pt',map_location='cpu',weights_only=True)
def native(s,l,k):
    return np.load(RAW/f'{s}_{l}_{k}.npy',mmap_mode='r')
def vec(h,j):
    return h[:,j].toarray().ravel()
def frame(name,rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False)
def graph(l,s,b):
    h=codes(s,l,'z').astype(float)
    a,bias=fit(l,b)
    d=state(l,'u')['D'].numpy().astype(float)
    pred=(h@a.T)@d+bias
    return h,a,d,pred,native(s,l,'u')-pred
