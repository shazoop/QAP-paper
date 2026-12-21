"""Frozen Phase 1 inputs, activation caches and the common support gate."""
import gzip
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'reconstruction'))
from common import BATCH, LAYERS, OUT as PHASE1, RAW, SIDES, WIDTH, load_sae, pilot, read, torch, write

OUT = HERE/'results'
CACHE = RAW.parent/'phase2'
SIZES = dict(train=28800, discovery=9600, test=9600)
RATES = (100, 50, 25)  # basis points
BUDGETS = (1, 4, 16)
N = SIZES['test']


def threshold(bp, n=N):
    return (bp*n+9999)//10000


def diagnostics(train, test, bp, n=N):
    observed = (train > 0) & (test > 0)
    keep = observed & (test >= threshold(bp,n))
    denom, events = int(observed.sum()), int(test[observed].sum())
    k, e = int(keep.sum()), int(test[keep].sum())
    reasons = []
    if k < 100: reasons.append('fewer than 100 features')
    if not denom or 10*k < denom: reasons.append('below 10% of observed nondead features')
    if not events or 2*e < events: reasons.append('below 50% of observed nondead events')
    return dict(bp=bp, minimum=threshold(bp,n), observed=denom, eligible=k, observed_events=events,
                kept_events=e, feature_fraction=k/denom if denom else None,
                event_fraction=e/events if events else None, passed=not reasons, reasons='; '.join(reasons))


def choose_gate(rows):
    for bp in RATES:
        part = [r for r in rows if r['bp']==bp]
        assert len(part)==12 and len({(r['block'],r['side']) for r in part})==12
        if all(r['passed'] for r in part): return bp
    return None


def presence(train, test):
    return {f'train_{a}_test_{b}': int((((train>0)==av) & ((test>0)==bv)).sum())
            for a,av in [('zero',False),('positive',True)] for b,bv in [('zero',False),('positive',True)]}


def codes_path(split, block, side):
    return CACHE/f'{split}_{block}_{side}.npz'


def positions(manifest):
    assert pilot.digest(RAW/'windows.json')==manifest['windows_sha256']
    windows=read(RAW/'windows.json')
    with gzip.open(PHASE1/'windows.json.gz','rt') as fp: assert json.load(fp)==windows
    rows=[]
    docs=set()
    masks={}
    for split, total in SIZES.items():
        ws=windows[split]
        names=[w['doc'] for w in ws]
        assert names==manifest['splits']['confirmation' if split=='test' else split]
        assert len(set(names))==len(names) and docs.isdisjoint(names)
        docs.update(names)
        subset=[]
        for w in ws:
            pos=w['positions']
            assert len(pos)==len(set(pos))==96 and len(w['ids'])==512
            for p in pos:
                assert 0<=p<len(w['ids'])
                subset.append((split,len(subset),w['doc'],p,w['ids'][p]))
        assert len(subset)==total
        masks[split]=hashlib.sha256(json.dumps(subset,separators=(',',':')).encode()).hexdigest()
        rows.extend(subset)
    pd.DataFrame(rows,columns=['split','row','doc','position','token_id']).to_csv(OUT/'positions.csv.gz',index=False)
    return windows,masks


@torch.inference_mode()
def verify_native(windows):
    """Replay all scored positions in the first document of each split, all hooks."""
    from contextlib import ExitStack
    with pilot.frozen_qwen() as lm:
        assert len(lm.layers)==28
        for split in SIZES:
            w=windows[split][0]
            with ExitStack() as stack:
                for layer in LAYERS:
                    def hook(mod,args,out,layer=layer):
                        for side,values in zip(SIDES,(args[0],out)):
                            expected=np.load(RAW/f'{split}_{layer}_{side}.npy',mmap_mode='r')
                            assert expected.shape==(SIZES[split],lm.model.config.hidden_size)
                            np.testing.assert_array_equal(values[0,w['positions']].float().cpu().numpy(),expected[:96])
                    mod=lm.model.get_submodule(f'model.layers.{layer}.mlp')
                    assert lm.layers[layer].mlp is mod
                    stack.enter_context(mod.register_forward_hook(hook))
                lm.model.model(input_ids=torch.tensor([w['ids']],device='cuda'),use_cache=False)


@torch.inference_mode()
def gate():
    from importlib.metadata import version
    start=monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision('highest')
    manifest=read(PHASE1/'manifest.json')
    lock=read(PHASE1/'frozen_path.json')
    assert tuple(manifest['layers'])==LAYERS==(0,3,9,15,21,27)
    assert pilot.digest(PHASE1/'manifest.json')==lock['split_sha256']
    windows,masks=positions(manifest)
    verify_native(windows)
    records=[]; count_frames=[]; pres=[]; native_hashes={}
    for layer in LAYERS:
        for side in SIDES:
            key=f'{layer}_{side}'
            identity=pilot.digest(RAW/f'sae_{key}.pt')
            assert identity==lock['saes'][key]==read(PHASE1/f'sae_{key}.json')['sha256']
            sae=load_sae(layer,side)
            counts={}
            for split,n in SIZES.items():
                src=RAW/f'{split}_{key}.npy'
                native_hashes[src.name]=pilot.digest(src)
                x=np.load(src,mmap_mode='c')
                assert x.shape==(n,len(sae.center))
                total=torch.zeros(WIDTH,dtype=torch.int64,device='cuda')
                chunks=[]
                events=0
                for chunk in torch.from_numpy(x).split(BATCH):
                    h=sae.codes(chunk.cuda().float())
                    assert torch.isfinite(h).all() and (h>=0).all()
                    positive=h>0
                    total+=positive.sum(0)
                    events+=int(torch.count_nonzero(h))
                    if split!='train': chunks.append(sparse.csr_matrix(h.cpu().numpy()))
                counts[split]=total.cpu().numpy()
                assert counts[split].sum()==events
                if chunks:
                    csr=sparse.vstack(chunks,format='csr')
                    np.testing.assert_array_equal(csr.getnnz(axis=0),counts[split])
                    sparse.save_npz(codes_path(split,layer,side),csr)
                sample=sae.codes(torch.from_numpy(x[:BATCH]).cuda()).cpu().numpy()
                np.testing.assert_array_equal((sample>0).sum(0),(sparse.csr_matrix(sample)).getnnz(axis=0))
            tr,te=counts['train'],counts['test']
            count_frames.append(pd.DataFrame(dict(block=layer,side=side,feature=np.arange(WIDTH),
                checkpoint_sha256=identity,train_mask_sha256=masks['train'],train_split_sha256=manifest['windows_sha256'],
                train_positions=SIZES['train'],train_count=tr,training_dead=tr==0,test_count=te)))
            pres.append(dict(block=layer,side=side,**presence(tr,te)))
            records.extend(dict(block=layer,side=side,**diagnostics(tr,te,bp)) for bp in RATES)
        print('Verified encoders and counted block',layer,flush=True)
    counts=pd.concat(count_frames,ignore_index=True)
    counts.to_csv(OUT/'training_counts.csv.gz',index=False)
    hist=counts.melt(id_vars=['block','side'],value_vars=['train_count','test_count'],var_name='split',value_name='firings')
    hist.groupby(['block','side','split','firings']).size().rename('features').to_csv(OUT/'activation_histograms.csv')
    pd.DataFrame(pres).to_csv(OUT/'presence.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'filtering.csv',index=False)
    decision=choose_gate(records)
    write(OUT/'manifest.json',dict(model=manifest['model'],seeds=[manifest['seed'],manifest['test_seed']],
        blocks=LAYERS,budgets=BUDGETS,primary_budget=4,mask_sha256=masks,split_sizes=SIZES,
        phase1_manifest_sha256=lock['split_sha256'],phase1_lock_sha256=pilot.digest(PHASE1/'frozen_path.json'),
        native_file_sha256=native_hashes,windows_sha256=manifest['windows_sha256'],saes=lock['saes'],
        python=sys.version,platform=platform.platform(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        packages={k:version(k) for k in ('numpy','scipy','pandas','torch','matplotlib','transformers')},
        hooks=manifest['hook'],gate_seconds=monotonic()-start))
    write(OUT/'gate.json',dict(decision='go' if decision else 'no-go',primary_bp=decision,
        failing_saes={str(bp):[f"{r['block']}_{r['side']}" for r in records if r['bp']==bp and not r['passed']] for bp in RATES}))
    return decision
