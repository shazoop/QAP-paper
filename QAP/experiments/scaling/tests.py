"""Offline scientific fixtures; --cuda also exercises a miniature synthetic pipeline."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import pandas as pd
import torch
from scipy import sparse
import common
from common import ROOT, REF, LAYERS, WIDTH, read, write, digest
import metrics
import router
import selection
import score
import train
from polish import polish
from publish import reference
from bundle import safe, BASELINE, REFS, INPUTS
from extract import positions, test_samples

def cpu():
    reference()
    quality=pd.read_csv(REF/'quality.csv')
    tbl=pd.read_csv(REF/'structure.csv')
    assert round(quality.query('cap==4').nmse.mean(),4)==.7225
    assert (tbl.helpful.sum(),tbl.edges.sum())==(21684,22108)
    assert round(tbl.fanout.mean(),4)==.2597 and round(tbl.reuse.mean(),4)==.2186
    assert WIDTH==4800 and score.FOCAL_MINIMUM==48 and metrics.PAIR_MINIMUM==10
    assert metrics.pair_metrics(24,12,10,4,10)[0]==.6
    assert np.isnan(metrics.pair_metrics(24,12,9,4,10)[0])
    choices=[dict(router=2,degree=4.,validation_mse=.4),dict(router=1,degree=4.,validation_mse=.4),
             dict(router=3,degree=4.5,validation_mse=.1)]
    assert metrics.choose(choices,4)['router']==1
    def weights(*_):
        return np.array([35,37,3]),np.array([4799,4799,1]),np.array([1.,.1,-1.])
    graph=metrics.positive_graph(0,0,np.ones(WIDTH,bool),'out',weights)
    assert graph.shape==(4800,4800) and list(graph.getrow(4799).indices)==[35,37]
    neighbors=sparse.csr_matrix([[0,2,0,2],[0,0,0,0]])
    _,t,_=metrics.tails(neighbors,np.array([[0,1,0,1],[1,1,0,0]]),np.arange(2),np.array([2,0]))
    assert t.corrected.iloc[1]==1 and t.raw.iloc[1]==.5 and t.excess.iloc[1]==.25
    if (ROOT/BASELINE).exists():
        for name in REFS+INPUTS:assert digest(safe(ROOT,name))==read(ROOT/BASELINE)[name]

def device():
    # This uses generated arrays, a 32-coordinate target and small dictionaries.
    # It never loads a checkpoint or a Brown activation.
    from transformers import Qwen2Config,Qwen2Model
    from extract import capture
    torch.manual_seed(42)
    model=Qwen2Model(Qwen2Config(hidden_size=32,intermediate_size=64,num_attention_heads=4,
        num_key_value_heads=2,num_hidden_layers=2,vocab_size=64)).to(device='cuda',dtype=torch.bfloat16).eval()
    ids=torch.tensor([[2,5,9,16]],device='cuda')
    _,errs=capture(model,ids,(0,1),True)
    assert len(errs)==2
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        d=Path(temp)
        for module in (common,router,metrics,selection,score):
            if hasattr(module,'WIDTH'):stack.enter_context(patch.object(module,'WIDTH',24))
            if hasattr(module,'FIT'):stack.enter_context(patch.object(module,'FIT',d))
        stack.enter_context(patch.object(common,'RAW',d))
        stack.enter_context(patch.object(score,'OUT',d))
        stack.enter_context(patch.object(score,'HIDDEN',32))
        stack.enter_context(patch.object(train,'DICT_EPOCHS',2))
        # Score uses default checkpoint locations; redirect these to the isolated fixture.
        stack.enter_context(patch.object(score,'load_sae',lambda b,s:common.load_sae(b,s,d)))
        stack.enter_context(patch.object(score,'load_fit',lambda b,i:router.load_fit(b,i,d)))
        rng=np.random.default_rng(882)
        transform=rng.normal(size=(32,32)).astype('f')
        for split,n in [('train',384),('discovery',96),('test',225)]:
            x=rng.normal(size=(n,32)).astype('f')
            np.save(d/f'{split}_0_z.npy',x)
            np.save(d/f'{split}_0_u.npy',x@transform)
        for s in common.SIDES:train.train(0,s,d,d)
        torch.set_float32_matmul_precision('highest')
        router.fit(0,d,polish)
        selection.freeze(0,d)
        ix=np.sort(rng.choice(225,96,replace=False))
        write(d/'test_samples.json',dict(matched_rows=ix.tolist(),expanded_count=225))
        score.score(0,d)
        q=pd.read_csv(d/'quality.csv')
        assert len(q)==5 and q.nmse.notna().all() and (q.positions==96).all()
        with torch.inference_mode():
            u=common.native('test',0,'u')[ix]
            z=common.native('test',0,'z')[ix]
            h=common.load_sae(0,'z',d).codes(z).double()
            dec=common.load_sae(0,'u',d).D.double()
            for row in pd.read_csv(d/'routers.csv').itertuples():
                A,b=router.load_fit(0,row.router,d)
                expected=(b+(h@A.T)@dec-u.double()).square().mean().item()
                np.testing.assert_allclose(q.loc[q.cap==row.budget,'mse'].item(),expected,rtol=1e-6)
        graph=pd.read_csv(d/'structure.csv').set_index('sample')
        assert graph.positions.to_dict()=={'matched':96,'expanded':225} and (graph.cutoff==48).all()
        for k in ('edges','fanout_eligible','reuse_eligible','fanout_supported','reuse_supported'):
            assert graph.loc['expanded',k]>=graph.loc['matched',k]
        act=pd.read_csv(d/'activity.csv').set_index(['side','sample'])
        for side,tag in [('z','fanout'),('u','reuse')]:
            x=common.native('test',0,side)
            freq=(common.load_sae(0,side,d).codes(x)>0).cpu().numpy()
            for sample,subset in [('expanded',freq),('matched',freq[ix])]:
                counts=subset.sum(0)
                training=pd.read_csv(d/'training_counts.csv.gz').query('side==@side').sort_values('feature')
                keep=(counts>=48)&(training.train_count.to_numpy()>0)
                r=act.loc[side,sample]
                assert r.test_unobserved==(counts==0).sum() and r.eligible==keep.sum()
                assert r.train_dead==(training.train_count==0).sum()
                np.testing.assert_allclose(r.active_event_coverage,counts[keep].sum()/counts.sum())
        assert len(pd.read_csv(d/'candidates.csv'))==7
        assert len(pd.read_csv(d/'routers.csv'))==3
        # Independent signed deletion test even when the tiny cap-4 graph has only one sign.
        h=torch.rand(30,4,device='cuda',dtype=torch.float64)
        y=torch.randn(30,3,device='cuda',dtype=torch.float64)
        dec=torch.randn(4,3,device='cuda',dtype=torch.float64)
        A=torch.diag(h.new_tensor([1.,-2.,.3,-.1]))
        e,_=metrics.deletion_table(h,y,dec,A,h.new_zeros(3),np.ones(4,bool),np.ones(4,bool))
        assert len(e)==4
    print('Synthetic CUDA hooks, SAE reload, seven-fit path, selection lock, test scoring and signed deletions passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--tokenizer')
    args=p.parse_args()
    cpu()
    if args.tokenizer:
        from transformers import AutoTokenizer
        docs,meta=positions(AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True))
        assert len(docs)==500
        sample=test_samples(docs)
        assert meta['positions']==dict(train=28800,discovery=9600,test=22500)
        assert meta['split_fingerprints']['test']==read(REF/'checks.json')['split_fingerprints']['test']
        assert all(len(p['expanded'])==len(set(p['expanded']))==225 and
                   len(set(p['matched']))==96 and set(p['matched'])<=set(p['expanded']) for p in sample['passages'])
        print(meta['sampling'],meta['positions'],meta['split_fingerprints']['test_expanded'])
    if args.cuda:device()
    print('Offline preflight passed.')
