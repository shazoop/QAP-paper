from retry_match import *
from collections import defaultdict
def control_sets(p):
    l=p['l'];rs=[p['r'],*p['c']];ws=p['w'];a,_=fit(l)
    out={}
    for side,refs in [('z',rs),('u',ws)]:
        f=codes('discovery',l,side).getnnz(axis=0)
        d=state(l,side)['D'].numpy();d/=np.linalg.norm(d,axis=1)[:,None]
        cos=d@d[refs].T
        dis=(a[ws,:].getnnz(0)==0) if side=='z' else (a[:,rs].getnnz(1)==0)
        for j in refs:
            ok=dis&(abs(cos).max(1)<.25)&(4*abs(f-f[j])<=f[j]);ok[refs]=False
            ix=sorted(map(int,np.flatnonzero(ok)),key=lambda v:(abs(f[v]-f[j]),v))
            out[f'{side}{j}']=dict(count=int(f[j]),available=len(ix),controls=[dict(id=v,count=int(f[v]),cos=cos[v].tolist()) for v in ix[:32]])
    return out
@torch.inference_mode()
def test_graph(lm,p,split,ws,data,ids,passages,controls):
    from torch.nn.functional import normalize
    l,r,cs=p['l'],p['r'],p['c'];rs=[r,*cs];targets=p['w']
    loc=pd.DataFrame(passages)
    loc=loc[loc.matched].copy()
    if loc.empty:return [],[]
    get_controls=lambda side,j:[z['id'] for z in controls.get(f'{side}{j}',{}).get('controls',[])]
    output_ids=sorted(set(targets+sum((get_controls('u',w) for w in targets),[])))
    a,b=fit(l);A=torch.tensor(a.toarray(),device='cuda');b=torch.tensor(b,device='cuda')
    sr,sw=load_sae(l,'z'),load_sae(l,'u')
    D=sw.D.double();V=normalize(D[output_ids]);eff=A.T@D@V.T
    branch=lm.layers[l].mlp
    tensors={}; clean_codes={}
    needed=sorted(set(loc.window))
    for start in sorted({wid//8*8 for wid in needed}):
        subset=list(range(start,min(start+8,len(ws))))
        def get(m,args,out):
            x=args[0][:,16:].reshape(-1,args[0].shape[-1]).float()
            hh=sr.codes(x)
            for k,wid in enumerate(subset):
                for nn in loc[loc.window==wid].n:
                    tensors[nn]=args[0][k,nn%112+16].float().clone()
                    clean_codes[nn]=hh[k*112+nn%112].clone()
        with branch.register_forward_hook(get):
            lm.model.model(input_ids=torch.tensor([ws[k]['ids'] for k in subset],device='cuda'),use_cache=False)
    z=torch.stack([tensors[n] for n in loc.n])
    def native_branch(x):
        # Keep BF16 GEMM kernel selection identical for clean, zero and edited inputs.
        padded=torch.nn.functional.pad(x,(0,0,0,96-len(x)))
        return branch(padded.bfloat16()).float()[:len(x)]
    u=native_branch(z);h=torch.stack([clean_codes[n] for n in loc.n]);g=sw.codes(u);coef=h.double()@A.T
    full=(b@V.T)+(h.double()@eff)
    partial=[b@V.T+h[:,js].double()@eff[js] for js in ([r],rs)]
    actual=u.double()@V.T
    clean=[];edits=[]
    for n,row in enumerate(loc.itertuples()):
        for j in rs:assert abs(float(h[n,j])-data[f'{l}_z_{j}'][row.n])<.001,(j,n,float(h[n,j]),float(data[f'{l}_z_{j}'][row.n]))
        for w in targets:
            t=output_ids.index(w);terms=h[n].double()*A[w];named=terms[rs]
            clean.append(dict(l=l,r=r,family=row.family,context=row.context,n=row.n,write=w,focal=float(h[n,r]),coefficient=float(coef[n,w]),focal_term=float(named[0]),named_terms=json.dumps({j:float(terms[j]) for j in cs}),remainder=float(terms.sum()-named.sum()),positive=float(terms.clamp(min=0).sum()),negative=float(terms.clamp(max=0).sum()),abs_share=float(named.abs().sum()/terms.abs().sum()) if terms.any() else None,focal_pred=float(partial[0][n,t]),named_pred=float(partial[1][n,t]),full_pred=float(full[n,t]),native=float(actual[n,t]),code=float(g[n,w])))
        edits.append((n,r,r,True))
        for ref in rs:
            if h[n,ref]>0:
                edits.extend((n,ref,c,False) for c in [ref,*get_controls('z',ref)])
    results=[]
    for start in range(0,len(edits),96):
        batch=edits[start:start+96];ix,ref,jj,zero=zip(*batch)
        ix,ref,jj=[torch.tensor(x,device='cuda') for x in (ix,ref,jj)]
        dose=-h[ix,ref];dose[torch.tensor(zero,device='cuda')]=0
        dr=dose*sr.D[ref].norm(dim=1)/sr.D[jj].norm(dim=1)
        step=sr.scale*dr[:,None]*sr.D[jj]
        torch.testing.assert_close(step.norm(dim=1),sr.scale*dose.abs()*sr.D[ref].norm(dim=1),rtol=2e-6,atol=2e-6)
        zp=(z[ix]+step).bfloat16().float();up=native_branch(zp)
        hp=sr.codes(zp);gp=sw.codes(up);dh=hp-h[ix]
        native_d=(up-u[ix]).double()@V.T;fixed=dr[:,None].double()*eff[jj];reenc=dh.double()@eff
        collateral=dh.clone();collateral[torch.arange(len(ix)),jj]=0
        metrics=torch.stack([hp[:,r]-h[ix,r],h[ix,r],hp[torch.arange(len(ix)),jj]-h[ix,jj],collateral.norm(dim=1),((hp>0)&(h[ix]==0)).sum(1),(zp-z[ix]).norm(dim=1)/z[ix].norm(dim=1)],dim=1).cpu().numpy()
        nat,fx,re,g0,g1=[x.cpu().numpy() for x in (native_d,fixed,reenc,g[ix][:,output_ids],gp[:,output_ids])]
        for k,(n,ref,j,zero) in enumerate(batch):
            row=loc.iloc[n];fd,focal,ach,coll,turn,norm=map(float,metrics[k])
            for w in targets:
                comparisons=[('zero' if zero else ('target' if j==ref else 'read_control'),w)]
                if j==ref and not zero:comparisons.extend(('write_control',i) for i in get_controls('u',w))
                for panel,i in comparisons:
                    t=output_ids.index(i)
                    if zero:assert abs(nat[k,t])<1e-7
                    results.append(dict(l=l,r=r,family=int(row.family),context=row.context,n=int(row.n),ref=ref,edited_read=j,target=w,write=i,panel=panel,native=nat[k,t],intended=fx[k,t],reencoded=re[k,t],code_before=g0[k,t],code_after=g1[k,t],focal=focal,focal_drift=fd,engagement=ach,collateral=coll,turnover=turn,norm=norm))
    return clean,results

def contrast(df):
    measure=['native','code','focal','focal_pred','named_pred','full_pred','coefficient','focal_term','remainder']
    wide=df.pivot(index=['family','write'],columns='context',values=measure)
    delta=pd.DataFrame({k:wide[k]['a']-wide[k]['b'] for k in measure}).reset_index()
    for k in ['focal_pred','named_pred','full_pred']:delta['err_'+k]=abs(delta[k]-delta.native)
    return delta

@torch.inference_mode()
def evaluate(split):
    if split=='confirmation':lock=verify_retry();cfg=[lock['graph']]
    else:cfg=[make_config(x) for x in specs()]
    ws,data,ids=corpus(split)
    allobs=[];alledit=[];allpass=[];screen=[]
    with pilot.frozen_qwen() as lm:
        torch.backends.cuda.matmul.allow_tf32=False
        for p in cfg:
            pairs,s=bookpair(split,p,ws,data,ids,24)
            paths=write_rows(split,p,pairs,ws,data,ids);allpass.extend(dict(l=p['l'],r=p['r'],**v) for v in paths)
            rec=dict(l=p['l'],r=p['r'],gap_limit=p['gap'],**s)
            screen.append(rec)
            if split=='confirmation':
                assert len({(ws[v['window']]['book'],ws[v['window']]['start']) for v in paths})==len(paths)
                # Save inputs, failures and membership before branch scoring.
                pd.DataFrame(allpass).to_csv(R/'confirmation_attempts.csv',index=False)
                dump('confirmation_sample.json',dict(flow=s,pairs=pairs))
            if not s['eligible']:continue
            ctrl=lock['controls'] if split=='confirmation' else {}
            obs,edit=test_graph(lm,p,split,ws,data,ids,paths,ctrl)
            allobs.extend(obs);alledit.extend(edit)
            df=pd.DataFrame(obs);delta=contrast(df);ed=pd.DataFrame(edit).query("panel=='target'")
            for k,w in enumerate(p['w']):
                z=delta.query('write==@w');e=ed[(ed.target==w)&(ed.ref==p['r'])&(ed.context=='ab'[k])]
                ctx=ed[(ed.target==w)&(ed.ref==p['c'][k])&(ed.context=='ab'[k])]
                for name in ['native','focal_pred','named_pred','full_pred','err_focal_pred','err_named_pred','err_full_pred']:rec[f'{name}{k+1}']=z[name].median()
                rec[f'focal_edit{k+1}']=e.native.median();rec[f'ctx_edit{k+1}']=ctx.native.median()
                rec[f'ctx_active{k+1}']=len(ctx);rec[f'ctx_drift{k+1}']=(ctx.focal_drift.abs()/ctx.focal).median()
            print(split,p['l'],p['r'],s['eligible'],flush=True)
    for name,rows in [('attempts',allpass),('clean',allobs),('edits',alledit),('flow',screen)]:
        pd.DataFrame(rows).to_csv(R/f'{split}_{name}.csv.gz',index=False)
if __name__=='__main__':evaluate(sys.argv[1])
