from shared import *
from capture import capture,pilot,load_sae,ExitStack
from lock import verify
import platform
CACHE=ROOT/'runs/phase3'

def t(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float64)
def arr(x):
    return x.detach().cpu().numpy()
@torch.inference_mode()
def replay(lm):
    w=json.loads((RAW/'windows.json').read_text())['discovery'][0];checks={}
    with ExitStack() as stack:
        for l in LAYERS:
            def hook(m,args,out,l=l):
                for side,v in [('z',args[0]),('u',out)]:
                    seen=v[0,w['positions']].float()
                    wanted=np.array(native('discovery',l,side)[:96])
                    diff=float(np.abs(arr(seen)-wanted).max())
                    code=load_sae(l,side).codes(seen)
                    cmax=float(np.abs(arr(code)-codes('discovery',l,side)[:96].toarray()).max())
                    assert diff==0 and cmax<.0002,(l,side,diff,cmax)
                    checks[f'{l}_{side}']=[diff,cmax]
            stack.enter_context(lm.layers[l].mlp.register_forward_hook(hook))
        lm.model.model(input_ids=torch.tensor([w['ids']],device='cuda'),use_cache=False)
    return checks

@torch.inference_mode()
def evaluate():
    plan=verify(); key=digest(OUT/'case_lock.json');CACHE.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[json.loads(s) for s in (OUT/'prompts.jsonl').read_text().splitlines() if json.loads(s)['split']=='confirmation']
    clean=[]; outcomes=[]; contrib=[]; retained=[]; checks={}
    with pilot.frozen_qwen() as lm:
        checks['replay_native_and_codes']=replay(lm)
        for study,sp in plan['cases'].items():
            l=sp['block']; rs=sp['reads'];ws=sp['writes']+[sp['control_write']]
            ps=[p for p in rows if p['study']==study]
            p_cache=CACHE/f'{REV}-{key}-{l}-r{int(ROUTERS.loc[(l,4),"router"])}.pt'
            if p_cache.exists(): z=torch.load(p_cache,map_location='cuda',weights_only=True)
            else:
                z=capture(lm,ps,[l])[l];torch.save(z.cpu(),p_cache)
            mlp=lm.layers[l].mlp
            def branch(x):return mlp(x.bfloat16()).float()
            sa,sw=[load_sae(l,side) for side in ('z','u')]
            u=branch(z);h=sa.codes(z);g=sw.codes(u)
            def prescore(v):return ((v-sw.center)/sw.scale)@sw.W[ws].T+sw.c[ws]
            pre=prescore(u)
            a,bias=fit(l); A=t(a.toarray()); b=t(bias);D=sw.D.double();V=torch.nn.functional.normalize(D[ws])
            coeff=h.double()@A.T; exact=b+coeff@D
            effective=A.T@D; err=float((b+h.double()@effective-exact).abs().max())
            assert err<1e-8;checks[f'collapsed_{l}']=err
            proj=effective@V.T
            partial={}
            for label,features in [('focal',rs[:1]),('named',rs)]:
                partial[label]=(b+h[:,features].double()@effective[features])@V.T
                for j in features:
                    cc=a[:,j].tocoo()
                    retained.extend(dict(study=study,subset=label,read=j,write=i,weight=w) for i,w in zip(cc.row,cc.data))
            obs=u.double()@V.T;full=exact@V.T
            q=sp['quantiles']; ctr=sp['control_reads']
            edits=[]; families=[]
            for n,p in enumerate(ps):
                vals={j:float(h[n,j]) for j in rs}
                base=dict(study=study,block=l,family=p['family'],variant=p['variant'],token=p['token'],position=p['position'])
                clean.append({**base,**{f'h{j}':v for j,v in vals.items()},'focal_quartile':int(np.searchsorted(q[str(rs[0])][:3],vals[rs[0]],side='right')+1) if vals[rs[0]]>0 else 0})
                for k,i in enumerate(ws):
                    weights=A[i]; terms=h[n].double()*weights; mag=float(terms.abs().sum()); named=terms[rs]
                    positive=float(terms.clamp(min=0).sum());negative=float(terms.clamp(max=0).sum())
                    rem=float(terms.sum()-named.sum())
                    assert abs(float(named.sum())+rem-positive-negative)<1e-7
                    c=dict(**base,split='confirmation',write=i,coefficient=float(coeff[n,i]),positive_sum=positive,negative_sum=negative,remainder=rem,named_abs_share=float(named.abs().sum())/mag if mag else np.nan,native_projection=float(obs[n,k]),projection=float(full[n,k]),native_code=float(g[n,i]),focal_projection=float(partial['focal'][n,k]),named_projection=float(partial['named'][n,k]),ablated_together=float(coeff[n,i]-named[1:].sum()),**{f'c{j}':float(terms[j]) for j in rs},**{f'without_{j}':float(coeff[n,i]-terms[j]) for j in rs[1:]})
                    contrib.append(c)
                def add(kind,j,ds,control=False):
                    edits.append((n,base,kind,j,ds,control))
                add('zero',rs[0],{})
                for ri,j in enumerate(rs):
                    if study=='B' and (ri==0 or vals[rs[0]]<=0):continue
                    v=vals[j]
                    qs=q[str(j)]
                    doses={'remove':-v} if v>0 else {'introduce':qs[2]}
                    if study=='B' and v>=qs[1] and 1.5*v<=qs[3]:doses.update(attenuate=-.5*v,amplify=.5*v)
                    for kind,dose in doses.items():
                        add(kind,j,{j:dose})
                        c=ctr[str(j)]
                        matched=dose*float(sa.D[j].norm()/sa.D[c].norm())
                        add(kind,j,{c:matched},True)
                if study=='B' and vals[rs[0]]>0 and vals[rs[1]]==0 and vals[rs[2]]==0:
                    for m1,m2 in [(0,0),(1,0),(0,1),(1,1)]:
                        add(f'factorial_{m1}{m2}',rs[1],{j:float(q[str(j)][2])*m for j,m in zip(rs[1:],[m1,m2])})
            for start in range(0,len(edits),96):
                batch=edits[start:start+96]; ids=[p[0] for p in batch]
                delta=torch.zeros(len(batch),2048,device='cuda')
                for n,(_,_,_,_,ds,_) in enumerate(batch):
                    for j,v in ds.items():delta[n,j]=v
                change=(delta@sa.D)*sa.scale
                # Compare the efficient edit with the direct difference of affine decodes.
                diff=((h[ids]+delta)@sa.D-h[ids]@sa.D)*sa.scale
                assert torch.allclose(change,diff,atol=2e-5,rtol=3e-4)
                zp=(z[ids]+change).bfloat16().float();up=branch(zp); hp=sa.codes(zp);gp=sw.codes(up)
                hp_diff=hp-h[ids];gp_diff=gp-g[ids]
                achieved=hp_diff.clone()
                for k,(_,_,_,j,ds,ctrl) in enumerate(batch):
                    for jj in ds:achieved[k,jj]=0
                intended=delta.double()@proj; reenc=hp_diff.double()@proj
                native_change=(up-u[ids]).double()@V.T;pr=prescore(up)
                relative=(zp-z[ids]).norm(dim=1)/z[ids].norm(dim=1)
                turnover=((hp>0)&(h[ids]==0)).sum(1);write_turnover=((gp>0)&(g[ids]==0)).sum(1)
                for k,(n,base,kind,j,ds,control) in enumerate(batch):
                    for m,i in enumerate(ws):
                        coeff_delta=float(delta[k].double()@A[i])
                        iv=float(intended[k,m]); nv=float(native_change[k,m])
                        if kind=='zero':assert abs(nv)<1e-9 and float(gp_diff[k,i])==0
                        outcomes.append(dict(**base,kind=kind,read=j,actual_edit=json.dumps(ds),control=control,write=i,clean_read=float(h[n,j]),edited_read=float(hp[k,j]),focal=float(h[n,rs[0]]),focal_drift=float(hp_diff[k,rs[0]]),other_read_drift=float(achieved[k].norm()),turnover=int(turnover[k]),write_turnover=int(write_turnover[k]),relative_edit_norm=float(relative[k]),coefficient_delta=coeff_delta,intended=iv,reencoded=float(reenc[k,m]),native_delta=nv,sign_disagreement=np.sign(coeff_delta)!=np.sign(iv),clean_code=float(g[n,i]),edited_code=float(gp[k,i]),clean_pre=float(pre[n,m]),edited_pre=float(pr[k,m]),clean_projection=float(obs[n,m]),edited_projection=float(obs[n,m])+nv,predicted_projection=float(full[n,m])+iv,edited_coefficient=float(coeff[n,i])+coeff_delta,actual_edited_read_delta=json.dumps({str(jj):float(hp_diff[k,jj]) for jj in ds})))
            # Distinguish removal of a single coefficient from full-column removal.
            j=rs[0];i=ws[0]; column_effect=proj[j,0]; edge_effect=A[i,j]*D[i].norm()
            assert abs(float(column_effect-edge_effect))>1e-7
            checks[f'edge_vs_column_{l}']=[float(edge_effect),float(column_effect)]
    frame('confirmation_clean.csv',clean);frame('interventions.csv.gz',outcomes);frame('retained_edges.csv',retained)
    saved=pd.concat([pd.read_csv(OUT/'discovery_contributions.csv.gz'),pd.DataFrame(contrib)],ignore_index=True)
    saved.to_csv(OUT/'contributions.csv.gz',index=False)
    save('native_checks.json',checks)
if __name__=='__main__':evaluate()
