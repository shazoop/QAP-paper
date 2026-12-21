"""Frozen Qwen interventions. The algebra and edit index follow gemma/measure.py."""
import numpy as np
import torch

SHAPE = 512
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


def project(b,frame,edits,index,delta,V,E,F):
    support = frame.source_support.to_numpy()
    w = np.repeat(frame.write.to_numpy(dtype=np.int16),support)
    obs = {key:val[index] for key,val in edits.items()}
    np.testing.assert_array_equal(obs['read'],np.repeat(frame.read.to_numpy(),support))
    obs.update(block=np.full(len(w),b,dtype=np.int16), write=w, edit_index=index,
               weight=np.repeat(frame.weight.to_numpy(),support))
    i,j,idx = [torch.as_tensor(x,device=delta.device,dtype=torch.long) for x in (w,obs['read'],index)]
    a = torch.as_tensor(obs['dose'],device=delta.device).double()
    y = torch.empty(len(w),dtype=torch.float64,device=delta.device)
    for start in range(0,len(w),DOT_BATCH):
        sl = slice(start,start+DOT_BATCH)
        y[sl] = (delta[idx[sl]].double()*V[i[sl]]).sum(1)
    obs.update(y=y.cpu().numpy(), edge=(-a*E[i,j]).cpu().numpy(), full=(-a*F[i,j]).cpu().numpy())
    assert all(np.isfinite(v).all() for v in obs.values())
    assert (obs['edge']*obs['weight']<0).all()
    return obs


def branch(mlp, x):
    """Call the original BF16 MLP at the native shape, excluding all padding."""
    assert 0 < len(x) <= SHAPE and x.dtype == torch.float32
    compact = x
    if len(x) < SHAPE:
        compact = torch.cat((x, x.new_zeros(SHAPE - len(x), x.shape[1])))
    y = mlp(compact.unsqueeze(0).bfloat16())
    assert y.dtype == torch.bfloat16 and y.shape == (1, SHAPE, x.shape[1])
    return y[0, :len(x)].float()


def replay(mlp, z, u, sa, edits, diagnostics):
    """Check every native test row, then each paired clean and zero-dose call.

    One physical edit per active expanded read-position. The zero-dose
    diagnostic uses the same read, placement and padding as the scored call.
    """
    j, t = [torch.as_tensor(edits[k], device=z.device, dtype=torch.long) for k in ('read', 'row')]
    a = torch.as_tensor(edits['dose'], device=z.device)
    assert a.dtype == z.dtype == u.dtype == sa.D.dtype == torch.float32
    diagnostics.update(replay_shape=[1, SHAPE, z.shape[1]], padding='zero, excluded',
                       passed=False, atol=0, rtol=0, mismatches=0, max_abs=0.0)
    delta = torch.empty((len(t), z.shape[1]), device=z.device, dtype=torch.float32)
    for title, total in [('all_positions', len(z)), ('paired', len(t))]:
        counters = torch.zeros(3, device=z.device, dtype=torch.long)
        maxima = torch.zeros(3, device=z.device)
        for start in range(0, total, SHAPE):
            sl = slice(start, start + SHAPE)
            if title == 'paired':
                x, target, directions, dose = z[t[sl]], u[t[sl]], sa.D[j[sl]], a[sl]
            else:
                x, target = z[sl], u[sl]
                directions, dose = sa.D[0], x.new_zeros(len(x))
            zero = remove(x, torch.zeros_like(dose), directions, sa.scale)
            clean = branch(mlp, x)
            check = branch(mlp, zero)
            for k, diff in enumerate((clean - target, zero - x, check - clean)):
                counters[k] += diff.count_nonzero()
                maxima[k] = torch.maximum(maxima[k], diff.abs().max())
            if title == 'paired':
                changed = branch(mlp, remove(x, dose, directions, sa.scale))
                delta[sl] = changed - clean
        diagnostics[title] = dict(
            rows=total, final_valid_rows=(total - 1) % SHAPE + 1,
            calls=(total + SHAPE - 1) // SHAPE,
            checks={key: dict(mismatches=int(m), max_abs=float(err))
                    for key, m, err in zip(('clean', 'zero_input', 'zero_output'),
                                           counters.tolist(), maxima.tolist())})
        diagnostics['mismatches'] += int(counters.sum())
        diagnostics['max_abs'] = max(diagnostics['max_abs'], float(maxima.max()))
        if diagnostics['mismatches']:
            raise ArithmeticError(f"Clean or zero-dose mismatch: {diagnostics}")
    assert torch.isfinite(delta).all()
    diagnostics['passed'] = True
    return delta


def pilot(frame, z, sa, sw, codes, A, bias, V, E, F):
    """Check the edit algebra independently, using the original dense signed matrix."""
    signs = frame.groupby('read').weight.agg(['min', 'max'])
    both = signs[(signs['min'] < 0) & (signs['max'] > 0)]
    # A mixed-sign source is preferred. A graph can also segregate signs by read.
    if len(both):
        chosen = [int(both.index[0])]
    else:
        chosen = [int(frame.groupby('read').size().idxmax())]
        for sign in (1, -1):
            candidates = frame[frame.weight * sign > 0]
            if len(candidates) and not candidates.read.isin(chosen).any():
                chosen.append(int(candidates.read.iat[0]))
    pilots = []
    for j in chosen:
        group = frame[frame.read == j]
        writes = list(dict.fromkeys([int(group.weight.idxmin()), int(group.weight.idxmax())]))
        writes = [int(group.loc[ix, 'write']) for ix in writes]
        t = np.flatnonzero(codes[:, j] > 0)[:32]
        h0 = torch.from_numpy(codes[t]).to(z.device)
        h1 = h0.clone()
        h1[:, j] = 0
        a = h0[:, j]
        assert len(t) == 32 and (a > 0).all()
        stats = dict(read=j, writes=writes, out_degree=len(group), rows=t.tolist(),
                     weights=A[writes, j].tolist(), checks={})

        def compare(name, actual, expected, atol=ATOL, rtol=RTOL):
            stats['checks'][name] = dict(max_abs=(actual - expected).abs().max().item(),
                                         atol=atol, rtol=rtol)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

        def decode(r):
            return sa.center.to(r) + (r @ sa.D.to(r)) * sa.scale.to(r)

        edited = remove(z[t], a, sa.D[j], sa.scale)
        compare('affine_input', edited, z[t] + (decode(h1) - decode(h0)), 2e-5, 3e-4)
        compare('residual64', z[t].double() - a[:, None].double() * sa.D[j].double() * sa.scale.double(),
                z[t].double() - decode(h0.double()) + decode(h1.double()))

        def predict(r, matrix):
            return bias + (r.double() @ matrix.T) @ sw.D.double()

        base = predict(h0, A)
        full = (predict(h1, A) - base) @ V[writes].T
        compare('full', -a[:, None].double() * F[writes, j], full)
        explicit = []
        for i in writes:
            altered = A.clone()
            altered[i, j] = 0.
            explicit.append((predict(h0, altered) - base) @ V[i])
        direct = -a[:, None].double() * E[writes, j]
        compare('direct', direct, torch.stack(explicit, 1))
        compare('dense_unfiltered', F[:, j], V @ (sw.D.double().T @ A[:, j]))
        assert (direct * A[writes, j] < 0).all()
        stats.update(sign_orientation=True, max_abs_full_minus_direct=(full - direct).abs().max().item())
        pilots.append(stats)
    assert max(p['out_degree'] for p in pilots) >= 2
    return dict(block=3, probes=pilots, passed=False)


def confirm_pilot(pilot_data, edits, obs, delta, V):
    """Independently check actual pilot projections without repeating any edits."""
    for p in pilot_data['probes']:
        ids = np.flatnonzero(edits['read'] == p['read'])[:len(p['rows'])]
        np.testing.assert_array_equal(edits['row'][ids], p['rows'])
        observed = delta[ids].double() @ V[p['writes']].T
        assert observed.abs().max() > 0
        projections = np.column_stack([
            obs['y'][(obs['read'] == p['read']) & (obs['write'] == i)][:len(ids)]
            for i in p['writes']])
        err = np.abs(observed.cpu().numpy() - projections)
        np.testing.assert_allclose(observed.cpu().numpy(), projections, atol=ATOL, rtol=RTOL)
        p['checks']['measured'] = dict(max_abs=float(err.max()), atol=ATOL, rtol=RTOL)
    pilot_data['passed'] = True
