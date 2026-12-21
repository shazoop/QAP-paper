"""Frozen, paired read deletions and two predictions on an identical observation set."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from replay import (HERE, ROOT, RESULTS, CACHE, SNAP, MODEL_HASH, LAYERS, pilot, load_sae,
                    native, codes, fit, setup, BATCH)

# As in the original capture, evaluate 512 tokens through the MLP. SAE batches use 256.
TOKENS = 512
PROJECTIONS = 8192
ATOL = 1e-9
RTOL = 1e-10


def basis(D, A):
    """D has one unscaled decoder row per write. Never restrict the columns of A."""
    assert D.dtype == A.dtype == torch.float64
    norm = D.norm(dim=1, keepdim=True)
    assert torch.isfinite(norm).all() and (norm > 0).all()
    V = D / norm
    return V, V @ (A.T @ D).T, norm * A


def test_basis():
    # Two orthogonal, nonunit writes and signed edges. Dose is positive.
    D = torch.tensor([[2.,0.],[0.,3.]],dtype=torch.float64)
    A = torch.tensor([[1.],[-2.]],dtype=torch.float64)
    _,full,edge = basis(D,A)
    assert torch.equal(full,edge)
    assert (-2*edge[:,0]).tolist() == [-4.,12.]
    # Unscored second write contributes through the first direction. The sign reverses.
    D[1,0] = 2.
    _,full,edge = basis(D,A)
    assert -2*full[0,0] == 4. and -2*edge[0,0] == -4.


def checked_population():
    locked=pilot.read_json(RESULTS/'population.json')['sha256']
    for name in ('eligible_edges.csv','positions.csv.gz'):
        path=RESULTS/name
        assert pilot.digest(path)==locked[str(path.relative_to(ROOT))]
    for name in ['population','replay']:
        assert pilot.read_json(RESULTS/f'{name}.json')['passed'] is True, name
    assert pilot.digest(SNAP/'model.safetensors') == MODEL_HASH
    subprocess.run([sys.executable,str(HERE/'check_population.py'),'eligible_edges.csv'],
                   cwd=RESULTS,check=True)
    edges = pd.read_csv(RESULTS/'eligible_edges.csv',float_precision='round_trip')
    return edges.sort_values(['block','read','write']).reset_index(drop=True)


def cuda(values):
    return torch.as_tensor(values, device='cuda')


def array(tensor):
    return tensor.cpu().numpy()


def branch(mlp,z):
    return mlp(z.bfloat16()).float()


def minus_read(z,dose,decoder,scale):
    return z - (dose[:,None]*decoder)*scale


def block_data(b, edges):
    sa, sw = load_sae(b,'z'), load_sae(b,'u')
    z, u = [cuda(np.array(native('test',b,k))) for k in ('z','u')]
    h, g = [cuda(codes('test',b,k).toarray()) for k in ('z','u')]
    A,bias = fit(b)
    A = cuda(A.toarray())
    subset = edges[edges.block==b].reset_index(drop=True)
    np.testing.assert_array_equal(array(A)[subset.write,subset.read], subset.weight)
    assert z.dtype == u.dtype == h.dtype == g.dtype == torch.float32
    return subset, sa, sw, z, u, h, g, A, cuda(bias)


def pilot_checks(lm,edges):
    b=3
    frame,sa,sw,z,u,h,g,A,bias=block_data(b,edges)
    mlp=lm.layers[b].mlp
    V,F,E=basis(sw.D.double(),A)
    # A read with edges of both signs. Use the first 32 active positions.
    signs = frame.groupby('read').weight.agg(['min','max'])
    j = int(signs[(signs['min']<0) & (signs['max']>0)].index[0])
    group=frame[frame.read==j]
    ws=[int(group[group.weight>0].write.iloc[0]), int(group[group.weight<0].write.iloc[0])]
    t = torch.where(h[:,j]>0)[0][:32]
    a=h[t,j]
    assert len(a)==32 and (a>0).all()
    position = pd.read_csv(RESULTS/'positions.csv.gz').set_index('row')
    windows=pilot.read_json(HERE.parent.parent/'runs/phase1/windows.json')['test']
    for row in array(t):
        w=windows[row//96]
        p=w['positions'][row%96]
        assert tuple(position.loc[row,['doc','position','token_id']])==(w['doc'],p,w['ids'][p])

    stats=dict(block=b,read=j,writes=ws,weights=array(A[ws,j]).tolist(),rows=array(t).tolist(),
               sign_check=True,position_identity=True)
    def compare(name,x,y,atol=0.,rtol=0.):
        stats[name]=dict(max_abs=float((x-y).abs().max()),atol=atol,rtol=rtol)
        torch.testing.assert_close(x,y,rtol=rtol,atol=atol)

    # Small, unpadded BF16 GEMMs can use a different reduction path. Keep
    # the original 512-token GEMM shape even for the 32-position pilot.
    def pilot_branch(x):
        return branch(mlp,padded(x))[:len(x)]
    clean=pilot_branch(z[t])
    compare('clean_mlp',clean,u[t])
    # Replay original encoder batch boundaries, including the last partial batch.
    compare('clean_read_codes',torch.cat([sa.codes(x) for x in z.split(BATCH)]),h)
    compare('clean_write_codes',torch.cat([sw.codes(x) for x in u.split(BATCH)]),g)
    h0=h[t]
    h1=h0.clone()
    h1[:,j]=0.
    def decode(r):
        return sa.center + (r @ sa.D)*sa.scale
    edited=minus_read(z[t],a,sa.D[j],sa.scale)
    compare('affine_edit',edited,z[t]+(decode(h1)-decode(h0)),2e-5,3e-4)
    zero=minus_read(z[t],a*0,sa.D[j],sa.scale)
    compare('zero_input',zero,z[t])
    compare('zero_branch',pilot_branch(zero),clean)
    compare('zero_write_code',sw.codes(pilot_branch(zero)),sw.codes(clean))
    assert torch.isfinite(pilot_branch(edited)-clean).all()
    def predict(r,matrix):
        return bias + (r.double() @ matrix.T) @ sw.D.double()
    original=predict(h0,A)
    full=(predict(h1,A)-original)@V[ws].T
    compare('full',-a[:,None].double()*F[ws,j],full,ATOL,RTOL)
    direct=[]
    for i in ws:
        without=A.clone()
        without[i,j]=0.
        direct.append((predict(h0,without)-original)@V[i])
    compare('edge',-a[:,None].double()*E[ws,j],torch.stack(direct,1),ATOL,RTOL)
    stats['largest_overlap']=float((full-torch.stack(direct,1)).abs().max())
    assert stats['largest_overlap']>1e-7
    stats['passed']=True
    pilot.write_json(RESULTS/'pilot.json',stats)
    print('Block 3 pilot PASS',json.dumps(stats),flush=True)


def make_index(h, frame):
    """Build each edit once, then expand eligible edges to the corresponding edit IDs."""
    h=h.tocsc()
    reads, rows, doses, indices = [], [], [], []
    offset=0
    for j,edges in frame.groupby('read',sort=True):
        first,last=h.indptr[j:j+2]
        idx=h.indices[first:last]
        vals=h.data[first:last]
        assert (vals>0).all() and (np.diff(idx)>0).all()
        assert (edges.source_support==len(idx)).all()
        reads.append(np.full(len(idx),j,np.int16))
        rows.append(idx.astype(np.int16))
        doses.append(vals)
        indices.append(np.tile(np.arange(offset,offset+len(idx),dtype=np.int32),len(edges)))
        offset+=len(idx)
    edits=dict(read=np.concatenate(reads),row=np.concatenate(rows),dose=np.concatenate(doses))
    return edits,np.concatenate(indices)


def padded(ids):
    # Keep a full-size, identical GEMM shape on the clean and edited pass, including the tail.
    return torch.cat((ids,ids[:1].expand(TOKENS-len(ids),*ids.shape[1:]))) if len(ids)<TOKENS else ids


def responses(mlp,sa,sw,z,u,g,edits):
    j,t,a=[cuda(edits[k]).long() if k!='dose' else cuda(edits[k]) for k in ('read','row','dose')]
    delta=torch.empty((len(t),z.shape[1]),device='cuda')
    after=torch.empty((len(t),g.shape[1]),device='cuda')
    error=torch.zeros(2,device='cuda')
    for start in range(0,len(t),TOKENS):
        sl=slice(start,start+TOKENS)
        idx=padded(t[sl])
        length=len(t[sl])
        x=z[idx]
        xp=minus_read(x,padded(a[sl]),sa.D[padded(j[sl])],sa.scale)
        clean=branch(mlp,x)
        edited=branch(mlp,xp)
        error[0]=torch.maximum(error[0],(clean-u[idx]).abs().max())
        delta[sl]=(edited-clean)[:length]
        clean_codes=torch.cat([sw.codes(c) for c in clean.split(BATCH)])
        after[sl]=torch.cat([sw.codes(c) for c in edited.split(BATCH)])[:length]
        error[1]=torch.maximum(error[1],(clean_codes-g[idx]).abs().max())
    assert error.max().item()==0, error
    for x in (after,delta):
        for chunk in x.split(8192):
            assert torch.isfinite(chunk).all()
    assert after.min()>=0
    return delta,after,error.tolist()


def observe(b,frame,edits,index,delta,after,g,V,F,E):
    """Return one measurement and both counterfactual predictions per edge-position."""
    w=np.repeat(frame.write.to_numpy(dtype=np.int16),frame.source_support.to_numpy())
    assert len(index)==len(w)
    read,row,dose=[edits[k][index] for k in ('read','row','dose')]
    assert np.array_equal(read,np.repeat(frame.read.to_numpy(),frame.source_support.to_numpy()))
    y=torch.empty(len(w),dtype=torch.float64,device='cuda')
    wr,rd,idx,tr=[cuda(x).long() for x in (w,read,index,row)]
    for start in range(0,len(w),PROJECTIONS):
        sl=slice(start,start+PROJECTIONS)
        y[sl]=(delta[idx[sl]].double()*V[wr[sl]]).sum(1)
    full=-cuda(dose).double()*F[wr,rd]
    edge=-cuda(dose).double()*E[wr,rd]
    obs=dict(block=np.full(len(w),b,dtype=np.int16), read=read, write=w, row=row, dose=dose,
             edit_index=index,weight=np.repeat(frame.weight.to_numpy(),frame.source_support.to_numpy()),
             y=array(y), full=array(full), edge=array(edge), overlap=array(full-edge),
             clean_code=array(g[tr,wr]), edited_code=array(after[idx,wr]))
    assert all(np.isfinite(x).all() for x in obs.values())
    return obs


def run_block(lm,edges,b):
    started=time.monotonic()
    dest=CACHE/f'block_{b}'
    dest.mkdir(exist_ok=True)
    frame,sa,sw,z,u,h,g,A,_=block_data(b,edges)
    V,F,E=basis(sw.D.double(),A)
    edits,index=make_index(codes('test',b,'z'),frame)
    assert torch.equal(cuda(edits['dose']),h[cuda(edits['row']).long(),cuda(edits['read']).long()])
    delta,after,replay_error=responses(lm.layers[b].mlp,sa,sw,z,u,g,edits)
    obs=observe(b,frame,edits,index,delta,after,g,V,F,E)
    assert len(delta)==frame.drop_duplicates('read').source_support.sum()
    assert len(index)==frame.source_support.sum()
    hashes={}
    for name,data in [('edits.npz',edits),('delta.npy',array(delta)),('observations.npz',obs)]:
        tmp=dest/(name+'.part')
        with tmp.open('wb') as stream:
            if name=='delta.npy':
                np.save(stream,data,allow_pickle=False)
            else:
                np.savez_compressed(stream,**data)
        hashes[name]=pilot.digest(tmp)
        tmp.replace(dest/name)
    result=dict(block=b, read_deletions=len(delta), projections=len(index),
                max_clean_branch_error=replay_error[0], max_clean_write_code_error=replay_error[1],
                shape=list(delta.shape),sha256=hashes,seconds=time.monotonic()-started)
    print('Completed',json.dumps(result),flush=True)
    return result


@torch.inference_mode()
def run(pilot_only):
    setup()
    test_basis()
    edges=checked_population()
    with pilot.frozen_qwen() as lm:
        assert lm.model.config.hidden_size==1536 and not lm.model.training
        pilot_checks(lm,edges)
        if pilot_only:
            return
        info=dict(synthetic_basis_checks='PASS',mlp_batch=TOKENS,sae_batch=BATCH,
                  dot_product_batch=PROJECTIONS,blocks=[],passed=False)
        pilot.write_json(RESULTS/'inference.json',info)
        for b in LAYERS:
            info['blocks'].append(run_block(lm,edges,b))
            pilot.write_json(RESULTS/'inference.json',info)
        assert sum(x['read_deletions'] for x in info['blocks'])==526244
        assert sum(x['projections'] for x in info['blocks'])==5113450
        info.update(passed=True,peak_gpu_bytes=torch.cuda.max_memory_allocated())
        pilot.write_json(RESULTS/'inference.json',info)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only',action='store_true')
    run(parser.parse_args().pilot_only)
