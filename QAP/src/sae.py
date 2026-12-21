"""Independent input and output dictionaries used by the Qwen and Gemma fits."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, K = 2048, 16

def positive_top(x):
    v,i=x.topk(K,dim=1)
    return torch.zeros_like(x).scatter_(1,i,v.clamp_min(0))


def unit(x):
    return F.normalize(x,dim=1)


class Dictionary(nn.Module):
    def __init__(self, x, method):
        super().__init__()
        self.method=method
        self.register_buffer('center',x.mean(0))
        self.register_buffer('scale',(x-self.center).square().mean().sqrt())
        sample=(x[torch.randperm(len(x),device=x.device)[:WIDTH]]-self.center)/self.scale
        atoms=unit(unit(sample)+0.5*unit(torch.randn_like(sample)))
        self.D=nn.Parameter(atoms)
        if method=='sae':
            self.W=nn.Parameter(atoms.clone())
            self.c=nn.Parameter(torch.zeros(WIDTH,device=x.device))

    def encode_norm(self,x):
        if self.method=='sae':
            return positive_top(x@self.W.T+self.c)
        # Alternating nonnegative sparse pursuit. Each accepted step reduces
        # reconstruction SSE; exact line scaling handles correlated atoms.
        with torch.no_grad():
            corr=x@self.D.T
            h=positive_top(corr)
            out=h@self.D
            h=h*((x*out).sum(1)/(out.square().sum(1)+1e-9)).clamp_min(0)[:,None]
            residual=x-h@self.D
            for _ in range(3):
                prop=positive_top(h+.25*(residual@self.D.T))
                out=prop@self.D
                alpha=((x*out).sum(1)/(out.square().sum(1)+1e-9)).clamp_min(0)
                err=x-out*alpha[:,None]
                take=err.square().sum(1)<residual.square().sum(1)
                h=torch.where(take[:,None],prop*alpha[:,None],h)
                residual=torch.where(take[:,None],err,residual)
        return h

    def codes(self,x,raw=False):
        v=(x-self.center)/self.scale
        return v@self.D.T if raw else self.encode_norm(v)


