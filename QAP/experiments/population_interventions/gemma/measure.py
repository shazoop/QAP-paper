"""Delete each active read once and project its native Gemma MLP response."""
import argparse
import platform
import sys
from importlib.metadata import version
from time import monotonic

import numpy as np
import pandas as pd
import torch

DOT_BATCH = 8192
ATOL, RTOL = 1e-9, 1e-10


def basis(D, A):
    """D stores the write directions as rows in the router's native basis."""
    assert A.dtype == D.dtype == torch.float64
    norms = D.norm(dim=1, keepdim=True)
    assert (norms > 0).all()
    V = D / norms
    columns = A.T @ D  # all writes, including unscored destinations
    return V, norms * A, V @ columns.T


def remove(z, dose, directions, scale):
    # As in the Qwen experiment, multiply FP32 code by D first, then scale.
    return z - (dose[:, None] * directions) * scale


def branch(mlp, x, lengths):
    """Use the original GEMM shape for each unpadded Gemma passage length.

    The MLP is row-local. Grouping by native sequence length preserves the
    BF16 kernels. Extra rows in the last batch are padding only.
    """
    assert len(lengths)==len(x)
    result = torch.empty_like(x)
    for length in np.unique(lengths):
        ids = torch.as_tensor(np.flatnonzero(lengths==length),device=x.device)
        for ix in ids.split(int(length)):
            rows = x[ix]
            if len(ix)<length:
                rows = torch.cat((rows, rows[:1].expand(int(length)-len(ix),-1)))
            y = mlp(rows.unsqueeze(0).bfloat16())
            assert y.dtype==torch.bfloat16
            result[ix] = y[0,:len(ix)].float()
    return result


def pilot(mlp, frame, z, u, sa, sw, h, A, bias, V, E, F, lengths):
    """Test signed predictions against explicit affine decoder evaluations."""
    from frozen import OUT, write
    signs = frame.groupby('read').weight.agg(['min', 'max'])
    j = int(signs[(signs['min'] < 0) & (signs['max'] > 0)].index[0])
    group = frame[frame.read == j]
    writes = [int(group[group.weight > 0].write.iloc[0]), int(group[group.weight < 0].write.iloc[0])]
    t = torch.where(h[:, j] > 0)[0][:32]
    a = h[t, j]
    assert len(a) == 32 and (a > 0).all()
    stats = dict(block=14, read=j, writes=writes, out_degree=len(group), rows=t.tolist(),
                 weights=A[writes,j].tolist(), tolerances={})

    def compare(name, actual, expected, atol=0., rtol=0.):
        stats['tolerances'][name] = dict(max_abs=(actual-expected).abs().max().item(),
                                         atol=atol, rtol=rtol)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    h0 = h[t]
    h1 = h0.clone()
    h1[:, j] = 0.
    sizes = lengths[t.cpu().numpy()]
    # Diagnostic only. Qwen's fixed 512-row recipe can change Gemma BF16 rounding.
    fixed = branch(mlp,z[t],np.full(len(t),512))
    stats['fixed_512_check'] = dict(max_abs=(fixed-u[t]).abs().max().item(),
                                    different_coordinates=int((fixed!=u[t]).sum()),used_for_scoring=False)
    clean = branch(mlp,z[t],sizes)
    compare('clean', clean, u[t])
    xp = remove(z[t],a,sa.D[j],sa.scale)
    def decode(r):
        return sa.center + (r @ sa.D) * sa.scale
    compare('affine_input', xp, z[t] + (decode(h1)-decode(h0)), 2e-5, 3e-4)
    # In double precision this equality also checks that the residual is kept.
    def decode64(r):
        return sa.center.double() + (r.double() @ sa.D.double()) * sa.scale.double()
    compare('residual64', z[t].double()-a[:,None].double()*sa.D[j].double()*sa.scale.double(),
            z[t].double() - decode64(h0) + decode64(h1), ATOL, RTOL)
    zero = remove(z[t],torch.zeros_like(a),sa.D[j],sa.scale)
    compare('zero_input',zero,z[t])
    compare('zero_response',branch(mlp,zero,sizes),clean)
    measured = branch(mlp,xp,sizes)-clean
    assert torch.isfinite(measured).all() and measured.abs().max()>0
    def predict(r, matrix):
        return bias + (r.double() @ matrix.T) @ sw.D.double()
    base = predict(h0,A)
    full = (predict(h1,A)-base) @ V[writes].T
    compare('full',-a[:,None].double()*F[writes,j],full,ATOL,RTOL)
    explicit = []
    for i in writes:
        altered = A.clone()
        altered[i,j] = 0.
        explicit.append((predict(h0,altered)-base) @ V[i])
    direct = -a[:,None].double()*E[writes,j]
    compare('direct',direct,torch.stack(explicit,1),ATOL,RTOL)
    assert (direct[:,0]<0).all() and (direct[:,1]>0).all()
    compare('dense_unfiltered', F[:,j], V @ (sw.D.double().T @ A[:,j]), ATOL, RTOL)
    stats.update(passed=True,sign_orientation=True,max_abs_full_minus_direct=(full-direct).abs().max().item())
    write(OUT/'pilot.json',stats)
    print('Block 14 pilot passed:',j,writes,stats['tolerances'],flush=True)


def index_edits(codes, edges):
    """Group all active rows by read. Repeat the same edit IDs for each outgoing edge."""
    reads, rows, indices = [], [], []
    offset = 0
    for j, group in edges.groupby('read',sort=True):
        active = np.flatnonzero(codes[:,j]>0).astype(np.int16)
        assert (group.source_support == len(active)).all()
        rows.append(active)
        reads.append(np.full(len(active),j,dtype=np.int16))
        indices.append(np.tile(np.arange(offset,offset+len(active),dtype=np.int32),len(group)))
        offset += len(active)
    j, t = np.concatenate(reads), np.concatenate(rows)
    return dict(read=j,row=t,dose=codes[t,j]), np.concatenate(indices)


def measure(mlp, sa, z, u, edits, lengths):
    j, t = [torch.as_tensor(edits[k],device='cuda',dtype=torch.long) for k in ('read','row')]
    a = torch.as_tensor(edits['dose'],device='cuda')
    assert a.dtype == z.dtype == sa.D.dtype == torch.float32
    delta = torch.empty((len(t), z.shape[1]),device='cuda',dtype=torch.float32)
    error = torch.zeros((),device='cuda')
    for start in range(0,len(t),16384):
        sl = slice(start,start+16384)
        sizes = lengths[edits['row'][sl]]
        x = z[t[sl]]
        xp = remove(x,a[sl],sa.D[j[sl]],sa.scale)
        clean = branch(mlp,x,sizes)
        changed = branch(mlp,xp,sizes)
        error = torch.maximum(error,(clean-u[t[sl]]).abs().max())
        delta[sl] = changed-clean
    assert error.item()==0, f'Batched clean replay changed by {float(error)}'
    assert torch.isfinite(delta).all()
    return delta, error.item()


def project(b,frame,edits,index,delta,V,E,F):
    support = frame.source_support.to_numpy()
    w = np.repeat(frame.write.to_numpy(dtype=np.int16),support)
    obs = {key:val[index] for key,val in edits.items()}
    np.testing.assert_array_equal(obs['read'],np.repeat(frame.read.to_numpy(),support))
    obs.update(block=np.full(len(w),b,dtype=np.int16), write=w, edit_index=index,
               weight=np.repeat(frame.weight.to_numpy(),support))
    i,j,idx = [torch.as_tensor(x,device='cuda',dtype=torch.long) for x in (w,obs['read'],index)]
    a = torch.as_tensor(obs['dose'],device='cuda').double()
    y = torch.empty(len(w),dtype=torch.float64,device='cuda')
    for start in range(0,len(w),DOT_BATCH):
        sl = slice(start,start+DOT_BATCH)
        y[sl] = (delta[idx[sl]].double()*V[i[sl]]).sum(1)
    obs.update(y=y.cpu().numpy(), edge=(-a*E[i,j]).cpu().numpy(), full=(-a*F[i,j]).cpu().numpy())
    assert all(np.isfinite(v).all() for v in obs.values())
    assert (obs['edge']*obs['weight']<0).all()
    return obs


def run_block(model,frame,b,pilot_only,lengths):
    from frozen import CACHE, LOCKED, block_inputs, encode, sha
    start = monotonic()
    folder = CACHE/f'block_{b}'
    z,u,sa,sw,A,bias = block_inputs(b)
    mlp = model.layers[b].mlp
    with np.load(folder/'codes.npz') as f:
        codes = f['read_codes']
    h = encode(sa,z)
    np.testing.assert_array_equal(codes,h.cpu().numpy())
    np.testing.assert_array_equal(A.cpu().numpy()[frame.write,frame.read],frame.weight)
    V,E,F = basis(sw.D.double(),A)
    if b == 14:
        pilot(mlp,frame,z,u,sa,sw,h,A,bias,V,E,F,lengths)
        if pilot_only:
            return
    edits,index = index_edits(codes,frame)
    delta,error = measure(mlp,sa,z,u,edits,lengths)
    obs = project(b,frame,edits,index,delta,V,E,F)
    assert len(delta)==frame.drop_duplicates('read').source_support.sum()
    assert len(index)==frame.source_support.sum()
    hashes = {}
    for name,values in [('delta.npy',delta.cpu().numpy()),('edits.npz',edits),('observations.npz',obs)]:
        temp = folder/(name+'.part')
        with temp.open('wb') as stream:
            if name.endswith('.npy'):
                np.save(stream,values,allow_pickle=False)
            else:
                np.savez_compressed(stream,**values)
        temp.replace(folder/name)
        hashes[name] = sha(folder/name)
    item = dict(block=b,fit=LOCKED[b][0],edges=len(frame),unique_edits=len(delta),projections=len(index),
                max_abs_clean_error=error,atol=0,rtol=0,sha256=hashes,seconds=monotonic()-start)
    print('Block',b,'edits',len(delta),'projections',len(index),'clean error',error,flush=True)
    return item


@torch.inference_mode()
def main(pilot_only=False):
    from frozen import CACHE, ORDER, OUT, RAW, ROOT, decoder, read, setup, sha, write
    setup()
    meta = read(OUT/'population.json')
    assert meta['passed']
    for name,digest in meta['sha256'].items():
        assert sha(OUT/name)==digest, name
    for name,digest in read(OUT/'input_hashes.json').items():
        assert sha(ROOT/name)==digest, name
    assert read(OUT/'native_replay.json')['passed']
    for info in meta['blocks']:
        assert sha(CACHE/f"block_{info['block']}/codes.npz")==info['codes_sha256']
    edges = pd.read_csv(OUT/'eligible_edges.csv',float_precision='round_trip')
    model = decoder()
    lengths = np.repeat([len(w['ids']) for w in read(RAW/'positions.json') if w['split']=='test'],96)
    assert len(lengths)==9600
    run = dict(mlp_batch='original sequence length',native_lengths=np.unique(lengths).tolist(),
               projection_batch=DOT_BATCH,blocks=[],passed=False,
               platform=platform.platform(),python=sys.version,device=torch.cuda.get_device_name(),
               cuda=torch.version.cuda,packages={k:version(k) for k in
               ('torch','transformers','numpy','pandas','scipy','tokenizers','huggingface-hub','safetensors')})
    for b in ORDER:
        frame = edges[edges.block==b].sort_values(['read','write']).reset_index(drop=True)
        result = run_block(model,frame,b,pilot_only,lengths)
        if pilot_only:
            return
        run['blocks'].append(result)
        write(OUT/'inference.json',run)
    run.update(passed=True,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write(OUT/'inference.json',run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only',action='store_true')
    main(parser.parse_args().pilot_only)
