from shared import *
from discover import A_CASES,B_CASES

def contributions(h,g,a,d,pred,native_u,rows,read_ids,writes):
    out=[]
    for i in writes:
        idx=a[i].indices
        terms=h[rows][:,idx].toarray()*a[i,idx].toarray()
        names=np.array([j in read_ids for j in idx])
        pos=terms.clip(min=0).sum(1); neg=terms.clip(max=0).sum(1)
        all_s=terms.sum(1); named=terms[:,names].sum(1); mag=np.abs(terms).sum(1)
        direction=d[i]/np.linalg.norm(d[i])
        pp=pred[rows]@direction; obs=native_u[rows]@direction
        gval=vec(g[rows],i)
        for n,r in enumerate(rows):
            lookup=dict(zip(idx,terms[n]))
            c={f'c{j}':float(lookup.get(j,0)) for j in read_ids}
            out.append(dict(row=r,write=i,coefficient=all_s[n],positive_sum=pos[n],negative_sum=neg[n],remainder=all_s[n]-named[n],named_abs_share=np.abs(terms[n,names]).sum()/mag[n] if mag[n] else np.nan,projection=pp[n],native_projection=obs[n],native_code=gval[n],**c))
            assert np.isclose(sum(c.values())+out[-1]['remainder'],pos[n]+neg[n])
    return out

def evidence():
    edges=[];reverse=[];records=[];specs=[]
    for l,i,r,s,*priv in A_CASES:
        if not priv:priv=[1040,1731]
        specs.append(('A',l,[r,s],[i,*priv]))
    for l,r,i,k in B_CASES:
        specs.append(('B',l,[r,*([1900,865,362] if l==27 else [1887,106])],[i,k,*([376,817] if l==27 else [])]))
    for case,l,rs,ws in specs:
        g=codes('test',l,'u')
        for b in (1,4,16):
            h,a,d,pred,err=graph(l,'test',b)
            x=[vec(h,j) for j in rs]; y=[vec(g,i) for i in ws]
            if case=='A':
                cohorts={'A_only':(x[0]>0)&(x[1]==0),'B_only':(x[0]==0)&(x[1]>0),'both':(x[0]>0)&(x[1]>0),'neither':(x[0]==0)&(x[1]==0)}
            else:
                elig=x[0]>0
                cohorts={label:elig&((y[0]>0)==first)&((y[1]>0)==second) for label,first,second in [('first',1,0),('second',0,1),('both',1,1),('neither',0,0)]}
            for i in ws:
                di=d[i]; norm=np.linalg.norm(di); direction=di/norm
                proj_error=err@direction; pp=pred@direction
                for ri,j in enumerate(rs):
                    step=a[i,j]*norm*x[ri]
                    delta=2*proj_error*step+step**2
                    active=x[ri]>0
                    excl=active&(x[1-ri]==0) if case=='A' else active
                    contexts=['A_only','B_only'] if case=='A' else ['first','second']
                    base=cohorts['neither'] if case=='A' else cohorts[contexts[1 if i==ws[0] else 0]]
                    comp=cohorts[contexts[ri if case=='A' else int(i!=ws[0])]]
                    edges.append(dict(study=case,block=l,budget=b,write=i,read=j,present=a[i,j]!=0,weight=a[i,j],n=active.sum(),D=delta[active].mean(),exclusive_n=excl.sum(),exclusive_D=delta[excl].mean() if excl.any() else np.nan,term_in_context=(step[comp]/norm).mean(),projected_context_difference=pp[comp].mean()-pp[base].mean()))
                if b==4:
                    for label,mask in cohorts.items():
                        reverse.append(dict(study=case,block=l,write=i,cohort=label,n=mask.sum(),firing_rate=(vec(g,i)[mask]>0).mean() if mask.any() else np.nan,mean_code=vec(g,i)[mask].mean() if mask.any() else np.nan))
            if b==4 and l==27 and case=='B':
                mask=x[0]>0
                assert tuple([(y[v][mask]>0).sum() for v in (2,3)]+[((y[2][mask]>0)&(y[3][mask]>0)).sum()])==(262,161,160)
        h,a,d,pred,_=graph(l,'discovery',4); g=codes('discovery',l,'u')
        rows=np.flatnonzero((vec(h,rs[0])>0)|((vec(h,rs[1])>0) if case=='A' else False))
        for rec in contributions(h,g,a,d,pred,native('discovery',l,'u'),rows,rs,ws):
            row=rec['row']
            records.append(dict(study=case,block=l,split='discovery',focal_value=float(h[row,rs[0]]),read2_value=float(h[row,rs[1]]),first_write_active=g[row,ws[0]]>0,second_write_active=g[row,ws[1]]>0,**rec))
    frame('cross_budget.csv',edges);frame('cohorts.csv',reverse);frame('discovery_contributions.csv.gz',records)
if __name__=='__main__':evidence()
