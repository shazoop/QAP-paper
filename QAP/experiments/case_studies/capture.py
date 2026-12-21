from shared import *
import sys
from contextlib import ExitStack
sys.path.insert(0,str(BASE.parent/'reconstruction'))
from common import pilot,load_sae
from design import prompts

@torch.inference_mode()
def capture(lm,rows,layers):
    values={l:[] for l in layers}
    for rec in rows:
        ids=rec['ids']
        with ExitStack() as stack:
            for l in layers:
                def hook(m,args,out,l=l):
                    values[l].append(args[0][0,-1].float().clone())
                stack.enter_context(lm.layers[l].mlp.register_forward_hook(hook))
            lm.model.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
    return {l:torch.stack(x) for l,x in values.items()}

@torch.inference_mode()
def development():
    rows=prompts('development')
    with pilot.frozen_qwen() as lm:
        tensors=capture(lm,rows,[0,3,27])
        specs={'A':(3,[826,1208],[247,1580,519]),'B':(27,[340,362,1900,865],[620,1295]),'fallback':(0,[1980,106,1887],[1876,1647])}
        result=[]
        for case,(l,rs,ws) in specs.items():
            ix=[i for i,p in enumerate(rows) if p['study']==case]
            z=tensors[l][ix]
            h=load_sae(l,'z').codes(z); g=load_sae(l,'u').codes(lm.layers[l].mlp(z.bfloat16()).float())
            for n,idx in enumerate(ix):
                result.append({**rows[idx],**{f'h{j}':float(h[n,j]) for j in rs},**{f'g{i}':float(g[n,i]) for i in ws}})
    frame('development.csv',result)
if __name__=='__main__':development()
