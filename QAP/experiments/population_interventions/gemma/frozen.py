"""Read-only verification of the Phase 5 snapshot, examples, and frozen fits."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P5 = ROOT/'experiments/generalization'
sys.path.insert(0, str(P5))
from settings import (BATCH, GEMMA, K, MODEL, RAW, RESULTS, WIDTH, WORK, load_sae,
                      native, pilot, read, write)
from router import load_fit
from passages import native_positions
from extract import capture
from metrics import deletion_table

OUT = HERE/'results'
CACHE = ROOT/'runs/population_interventions/gemma'
REF = RESULTS/'gemma'
REV = 'fcf18a2a879aab110ca39f8bffbccd5d49d8eb29'
SNAP = WORK/'hub/models--google--gemma-3-1b-pt/snapshots'/REV
POS_HASH = 'a42705a895bd84ecd4220575dd3b1e5b19f3abbfee57f6b2979b1affbddc5528'
# Frozen fit, nnz, eligible, previously helpful (sanity check only).
LOCKED = {0:(5,2867,2415,2348), 3:(4,4818,4174,4173), 8:(3,2629,2437,2430),
          14:(4,5403,5043,5012), 19:(5,5022,4289,4190), 25:(4,3799,3654,3610)}
ORDER = (14, 0, 3, 8, 19, 25)


def setup():
    if not __debug__:
        raise RuntimeError('Run without -O to retain all validation checks.')
    assert MODEL == 'google/gemma-3-1b-pt' and tuple(LOCKED) == GEMMA
    assert (BATCH, K, WIDTH) == (256,16,2048)
    assert transformers_version == '5.5.3'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(4)
    for folder in OUT, CACHE:
        folder.mkdir(exist_ok=True, parents=True)


def sha(path):
    return pilot.digest(path)


def verify_inputs():
    hashes = {}
    def check(path, expected=None):
        actual=sha(path)
        if expected is not None and actual!=expected:
            raise ValueError(f'Hash mismatch: {path} {actual} expected {expected}')
        hashes[str(path.relative_to(ROOT))]=actual

    for path in (RESULTS/'gemma_inputs.json', RESULTS/'passages.json',
                 REF/'checks.json', REF/'quality.csv', REF/'structure.csv'):
        check(path)
    config=read(RESULTS/'gemma_inputs.json')
    assert config['revision']==config['tokenizer_revision']==REV and config['model']==MODEL
    assert config['transformers']==transformers_version and config['positions_sha256']==POS_HASH
    for name, expected in config['files'].items():
        check(SNAP/name,expected)
    check(RAW/'positions.json',POS_HASH)
    check(WORK/'passages.json',config['passages_sha256'])
    check(pilot.BROWN,read(RESULTS/'passages.json')['brown_sha256'])
    test=read(RAW/'test_native.json')
    checks=read(REF/'checks.json')
    assert test==checks['native_test_fingerprints']
    check(RAW/'test_native.json')
    check(RAW/'train_native.json')
    train=read(RAW/'train_native.json')
    check(REF/'selection_lock.json',checks['selection_lock_sha256'])
    for name,digest in read(REF/'selection_lock.json').items():
        check(REF/name,digest)
    choices=pd.read_csv(REF/'routers.csv').query('budget==4').set_index('block')
    structure=pd.read_csv(REF/'structure.csv').set_index('block')
    assert tuple(choices.index)==tuple(structure.index)==GEMMA
    for b,(fit,nnz,n,helpful) in LOCKED.items():
        r,s=choices.loc[b],structure.loc[b]
        assert (r.router,r.nonzero,r.degree)==(fit,nnz,nnz/WIDTH)
        assert (s.router,s.positions,s.cutoff,s.edges,s.helpful)==(fit,9600,48,n,helpful)
        check(RAW/f'A_{b}_{fit}.npz',r.sha256)
        for side in ('z','u'):
            name=f'sae_{b}_{side}'
            meta=read(REF/(name+'.json'))
            assert (meta['layer'],meta['side'],len(meta['epoch_train_standardized_mse']),meta['exact_reload'])==(b,side,18,True)
            check(RAW/(name+'.pt'),meta['sha256'])
            for split,manifest in [('test',test),('train',train)]:
                key=f'{split}_{b}_{side}.npy'
                check(RAW/key,manifest[key])
    write(OUT/'input_hashes.json',hashes)
    return choices,structure


def verify_positions():
    docs=read(RAW/'positions.json')
    passages=read(WORK/'passages.json')
    assert len(docs)==len(set(r['doc'] for r in docs))==500
    tok=AutoTokenizer.from_pretrained(SNAP,local_files_only=True,use_fast=True)
    # Reproduce the original RNG stream across fixed splits without running a model on them.
    assert native_positions(passages,tok)==docs
    serialized=(json.dumps(docs,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    assert hashlib.sha256(serialized).hexdigest()==POS_HASH
    test=[r for r in docs if r['split']=='test']
    assert len(test)==100
    rows=[]
    for doc_index,r in enumerate(test):
        assert len(r['positions'])==len(set(r['positions']))==96
        for pos in r['positions']:
            assert r['mask'][pos] and not r['special_mask'][pos]
            a,b=r['offsets'][pos]
            rows.append(dict(row=len(rows),doc_index=doc_index,doc=r['doc'],position=pos,
                             token_id=r['ids'][pos],char_start=r['start']+a,char_end=r['start']+b))
    pd.DataFrame(rows).to_csv(OUT/'positions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return test


def decoder():
    # Load the pinned base checkpoint, call only the decoder. Never request logits.
    model=AutoModelForCausalLM.from_pretrained(SNAP,dtype=torch.bfloat16,local_files_only=True,
                                               attn_implementation='sdpa').eval().requires_grad_(False).cuda().model
    assert len(model.layers)==26 and model.config.hidden_size==1152 and not model.training
    assert all(not p.requires_grad for p in model.parameters())
    return model


def replay(model,docs):
    cached={(b,s):np.load(RAW/f'test_{b}_{s}.npy',mmap_mode='c') for b in GEMMA for s in ('z','u')}
    err={key:torch.zeros((),device='cuda') for key in cached}
    for k,row in enumerate(docs):
        states,_=capture(model,torch.tensor([row['ids']],device='cuda'),GEMMA)
        for (b,side),array in cached.items():
            x=states[b][int(side=='u')]
            assert x.dtype==torch.bfloat16 and x.shape==(1,len(row['ids']),1152)
            delta=x[0,row['positions']].float()-torch.as_tensor(array[96*k:96*(k+1)],device='cuda')
            err[b,side]=torch.maximum(err[b,side],delta.abs().max())
        del states
    maximum={f'{b}_{s}':v.item() for (b,s),v in err.items()}
    write(OUT/'native_replay.json',dict(hook='model.layers[b].mlp input 0 and raw output',
            passages=len(docs),positions=96*len(docs),atol=0,rtol=0,max_abs=maximum,passed=max(maximum.values())==0))
    assert all(x==0 for x in maximum.values()),maximum
    print('Pinned BF16 replay matches all 12 native tensors exactly.',flush=True)


def encode(sae,x):
    return torch.cat([sae.codes(batch) for batch in x.split(BATCH)])


def block_inputs(b):
    z,u=[native('test',b,s,RAW) for s in ('z','u')]
    sa,sw=[load_sae(b,s,RAW) for s in ('z','u')]
    A,bias=load_fit(b,LOCKED[b][0],RAW)
    assert z.shape==u.shape==(9600,1152) and A.shape==(WIDTH,WIDTH)
    assert z.dtype==u.dtype==torch.float32 and A.dtype==bias.dtype==torch.float64
    assert torch.isfinite(A).all() and torch.isfinite(bias).all()
    return z,u,sa,sw,A,bias


def population(b,choices,structure):
    fit,nnz,n,helped=LOCKED[b]
    z,u,sa,sw,A,bias=block_inputs(b)
    assert int(A.count_nonzero())==nnz and int((A>0).sum())==choices.loc[b,'positive']
    with np.load(RAW/f'A_{b}_{fit}.npz') as raw:
        np.testing.assert_array_equal(A.cpu().numpy()[raw['out'],raw['src']],raw['weight'])
    counts=pd.read_csv(REF/'training_counts.csv.gz')
    quality=pd.read_csv(REF/'quality.csv').query('block==@b')
    masks={}
    audit={}
    for side,sae,x,prefix in [('z',sa,z,'fanout'),('u',sw,u,'reuse')]:
        assert sae.D.shape==(WIDTH,1152) and sae.scale>0 and not sae.training
        train=native('train',b,side,RAW)
        observed=sum((sae.codes(v)>0).sum(0) for v in train.split(BATCH)).cpu().numpy()
        expected=counts.query('block==@b and side==@side').sort_values('feature')
        np.testing.assert_array_equal(expected.feature,np.arange(WIDTH))
        np.testing.assert_array_equal(expected.train_count,observed)
        masks[side]=observed>0
        code=encode(sae,x)
        assert torch.isfinite(code).all() and code.min()>=0 and int((code>0).sum(1).max())<=K
        freq=(code>0).sum(0).cpu().numpy()
        valid=masks[side] & (freq>=48)
        assert tuple(structure.loc[b,prefix+'_'+m] for m in ('train_alive','test_observed','eligible'))==(
            masks[side].sum(),(masks[side] & (freq>0)).sum(),valid.sum())
        mse=float((sae.center.double()+sae.scale.double()*(code.double()@sae.D.double())-x.double()).square().mean())
        method='read_sae' if side=='z' else 'write_sae'
        np.testing.assert_allclose(mse,quality.query('method==@method').mse.item(),atol=1e-10,rtol=1e-9)
        audit[side]=dict(train_counts_exact=True,scale=float(sae.scale),mse=mse,train_alive=int(masks[side].sum()))
        if side=='z':
            h,read_counts,source_mask=code,freq,valid
    # Replay the archived deletion metric only as an independent cross-check.
    edges,mse=deletion_table(h.double(),u.double(),sw.D.double(),A,bias,source_mask,masks['u'])
    np.testing.assert_allclose(mse,quality.query('cap==4').mse.item(),atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(edges.D.mean(),structure.loc[b,'mean_deletion'],atol=1e-10,rtol=1e-9)
    assert (len(edges),int((edges.D>0).sum()))==(n,helped)
    edges=edges.assign(block=b,fit=fit,helpful=edges.D>0).sort_values(['read','write'])
    folder=CACHE/f'block_{b}'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'codes.npz',read_codes=h.cpu().numpy(),read_counts=read_counts)
    print(f'Block {b} frozen: {len(edges)} edges, {helped} historically helpful, all included.',flush=True)
    return edges[['block','fit','read','write','weight','source_support','helpful']],dict(
        block=b,fit=fit,nnz=nnz,edges=n,helpful=helped,saes=audit,qap_mse=mse,
        codes_sha256=sha(folder/'codes.npz'))


@torch.inference_mode()
def main():
    setup()
    choices,structure=verify_inputs()
    docs=verify_positions()
    print('Verified snapshot, exact serialized positions, selection lock, and frozen inputs.',flush=True)
    replay(decoder(),docs)
    frames,checks=zip(*(population(b,choices,structure) for b in ORDER))
    e=pd.concat(frames).sort_values(['block','read','write'])
    assert not e.duplicated(['block','read','write']).any() and len(e)==22012
    e.to_csv(OUT/'eligible_edges.csv',index=False)
    write(OUT/'population.json',dict(passed=True,blocks=checks,sha256={s:sha(OUT/s) for s in
          ('eligible_edges.csv','positions.csv.gz','native_replay.json','input_hashes.json')}))


if __name__=='__main__':
    main()
