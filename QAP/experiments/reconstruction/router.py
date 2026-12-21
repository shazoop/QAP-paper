"""Warm-started, intercept-profiled matrix LASSO in native write units."""
import math
import numpy as np
import torch
from common import LAYERS, WIDTH, RAW, OUT, SIDES, native, load_sae, pilot, read, write

RATIOS=np.logspace(0,-3,7)
GAP_TOL=1e-4
KKT_TOL=.01


def prepare(layer,raw=RAW):
    read_sae=load_sae(layer,'z',raw)
    decoder=load_sae(layer,'u',raw).D.double()
    z=native('train',layer,'z',raw)
    codes=torch.cat([read_sae.codes(v) for v in z.split(256)]).double()
    writes=native('train',layer,'u',raw).double()
    hbar=codes.mean(0)
    ubar=writes.mean(0)
    codes-=hbar
    writes-=ubar
    n=len(codes)
    scale=codes.square().mean(0).sqrt()
    scale[scale==0]=1
    # Rescale the optimization variable only; the native-coordinate penalty becomes lambda / scale.
    codes/=scale
    gram=codes.T@codes/n
    qgram=decoder@decoder.T
    cross=decoder@(writes.T@codes/n)
    energy=float(writes.square().sum()/(2*n))
    return gram,qgram,cross,energy,scale,hbar,ubar,decoder


def certificate(v,gq,gh,c,energy,scale,lam):
    gradient=gq@v@gh-c
    raw_grad=gradient*scale
    max_grad=float(raw_grad.abs().max())
    violation=torch.where(v!=0,(raw_grad+lam*v.sign()).abs(),(raw_grad.abs()-lam).clamp_min(0))
    kkt=float(violation.max())/lam
    dot=float((c*v).sum())
    half_r2=energy+.5*(float((gradient*v).sum())-dot)
    primal=half_r2+lam*float((v/scale).abs().sum())
    shrink=min(1.,lam/max(max_grad,1e-30))
    dual=shrink*(2*energy-dot)-shrink**2*half_r2
    return (primal-dual)/primal,kkt,violation


def proximal(x,grad,pen,step):
    trial=x-step*grad
    return trial.sign()*(trial.abs()-step*pen).clamp_min(0)


def solve(start,gq,gh,c,energy,scale,lam,polish=None):
    v=start.clone()
    norm_pen=lam/scale
    iterations=0
    for outer in range(120):
        gap,kkt,violation=certificate(v,gq,gh,c,energy,scale,lam)
        if gap<=GAP_TOL and kkt<=KKT_TOL:
            return v,dict(iterations=iterations,relative_dual_gap=gap,relative_kkt=kkt)
        if polish is not None and outer==24:
            return polish(v,gq,gh,c,energy,scale,lam,iterations)
        threshold=.002 if kkt>.02 else 1e-5
        active=(v!=0)|(violation>lam*threshold)
        # Sparse paths can use the exact restricted Hessian of the vectorized problem.
        small=int(active.sum())<=2800
        dtype=torch.float32 if outer<24 else torch.float64
        if small:
            i,j=torch.where(active)
            mat=(gq[i[:,None],i]*gh[j[:,None],j]).to(dtype)
            apply=lambda x:mat@x
            x=v[i,j].to(dtype)
            rhs=c[i,j].to(dtype)
            penalty=norm_pen[j].to(dtype)
        else:
            q=gq.to(dtype)
            h=gh.to(dtype)
            apply=lambda x:q@x@h
            x=v.to(dtype)
            rhs=c.to(dtype)
            penalty=norm_pen.to(dtype)
        # FISTA with local quadratic backtracking and gradient-scheme restart.
        y=x
        grad=apply(y)-rhs
        theta=1.
        step=1.
        for it in range(160):
            if it%8==0:step=min(1.,step*1.2)
            for _ in range(40):
                proposal=proximal(y,grad,penalty,step)
                diff=proposal-y
                change=apply(diff)
                if float((change*diff).sum())*step <= float(diff.square().sum())*1.001+1e-26:break
                step*=.5
            else:raise RuntimeError('Backtracking failed')
            grad_new=grad+change
            new_theta=(1+math.sqrt(1+4*theta**2))/2
            beta=(theta-1)/new_theta
            direction=proposal-x
            if float(((y-proposal)*direction).sum())>0:
                beta=0.
                new_theta=1.
            y=proposal+beta*direction
            x=proposal
            grad=apply(y)-rhs
            theta=new_theta
            iterations+=1
            if it%20==19:
                station=torch.where(x!=0,(grad_new+penalty*x.sign()).abs(),(grad_new.abs()-penalty).clamp_min(0))
                if float((station/penalty).max())<min(.0005,threshold):break
        if small:v[i,j]=x.double()
        else:v=x.double()
    raise RuntimeError(f'Unconverged fit: relative gap={gap}, relative KKT={kkt}')


def load_fit(layer,index,raw=RAW):
    with np.load(raw/f'A_{layer}_{index}.npz') as f:
        A=torch.zeros((WIDTH,WIDTH),dtype=torch.float64,device='cuda')
        A[f['out'],f['src']]=torch.as_tensor(f['weight'],device='cuda')
        return A,torch.as_tensor(f['bias'],device='cuda')


@torch.inference_mode()
def fit(layer,raw=RAW,polish=None):
    gh,gq,c,en,scale,hbar,ubar,decoder=prepare(layer,raw)
    lam0=float((c*scale).abs().max())
    assert lam0>0
    v=torch.zeros_like(c)
    for index,r in enumerate(RATIOS):
        lam=lam0*r
        path=raw/f'A_{layer}_{index}.npz'
        meta=raw/f'convergence_{layer}_{index}.json'
        if meta.exists():
            record=read(meta)
            assert record['sha256']==pilot.digest(path) and record['lambda']==lam
            A,_=load_fit(layer,index,raw)
            v=A*scale
            continue
        v,diagnostics=solve(v,gq,gh,c,en,scale,lam,polish)
        A=v/scale
        bias=ubar-(A@hbar)@decoder
        i,j=torch.where(A!=0)
        # Store the exact nonzeros and native intercept. Rows are destinations, columns sources.
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream,out=i.cpu().numpy().astype(np.int32),src=j.cpu().numpy().astype(np.int32),
                       weight=A[i,j].cpu().numpy(),bias=bias.cpu().numpy())
        path.with_suffix('.tmp').replace(path)
        write(meta,dict(layer=layer,index=index,ratio=float(r),**{'lambda':lam},sha256=pilot.digest(path),**diagnostics))
        print('fit',layer,index,diagnostics,flush=True)


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    for l in LAYERS:
        for side in SIDES:
            assert (OUT/'catalogs'/f'{l}_{side}.tsv').is_file()
    for l in LAYERS:fit(l)
