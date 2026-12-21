from shared import *
from lock import verify
from collections import Counter

def checks():
    plan=verify()
    saved=read('native_checks.json')
    scores=pd.read_csv(OUT/'edge_scores.csv.gz')
    for l,j,i in [(3,826,247),(3,826,519),(0,1980,1647)]:
        h,a,d,pred,error=graph(l,'test',4);active=vec(h,j)>0;v=d[i]/np.linalg.norm(d[i])
        alt=a.copy();alt[i,j]=0;_,b=fit(l)
        rm=b+(h[active]@alt.T)@d
        u=native('test',l,'u')[active]
        delta=np.mean(((u-rm)@v)**2-(error[active]@v)**2)
        expected=scores.query('block==@l and read==@j and write==@i').D.item()
        assert np.isclose(delta,expected,atol=1e-9)
        saved[f'direct_deletion_{l}_{j}_{i}']=abs(delta-expected)
    old=[]
    for p in (ROOT/'runs/single_mlp_qap').glob('*_excerpts.json'):
        old.extend(TOK.decode(w['ids']).lower() for w in json.loads(p.read_text()).values())
    new=[json.loads(s)['text'].lower() for s in (OUT/'prompts.jsonl').read_text().splitlines()]
    assert not any(text in passage for text in new for passage in old)
    saved['additional_prior_windows_checked']=len(old)
    q=pd.read_csv(OUT/'confirmation_clean.csv')
    c=pd.read_csv(OUT/'contributions.csv.gz',low_memory=False).query("split=='confirmation'")
    effects=pd.read_csv(OUT/'interventions.csv.gz')
    if 'matched_panel' in effects:
        effects=effects[effects.matched_panel.isna()]
    k=['study','family','variant'];assert not q.duplicated(k).any()
    assert (c.groupby(k).size()==c.groupby(k).write.nunique()).all()
    assert len(c)==96*4+120*3
    assert q.groupby('study').size().to_dict()=={'A':96,'B':120}
    assert not effects.duplicated(k+['read','write','kind','control']).any()
    matched=effects[effects.kind.isin(['introduce','remove','amplify','attenuate'])]
    assert matched.groupby(k+['read','write','kind']).control.nunique().eq(2).all()
    ids=effects.query("kind=='remove' and control==False").apply(lambda p:abs(float(json.loads(p.actual_edit)[str(p['read'])])+p.clean_read),axis=1)
    assert ids.max()<1e-6
    saved.update(confirmation_positions=len(q),confirmation_families=q.groupby('study').family.nunique().to_dict(),intervention_readouts=len(effects),max_removal_dose_error=ids.max(),paired_controls=True)
    if (OUT/'verification.json').exists():
        previous=read('verification.json')
        if 'study_A_matched_controls' in previous:
            saved['study_A_matched_controls']=previous['study_A_matched_controls']
    save('verification.json',saved)
    # Full signed context contrasts for all three frozen fits on exactly the same confirmation inputs.
    table=[]
    from torch.nn.functional import linear
    for study,sp in plan['cases'].items():
        l=sp['block']; j=sp['reads'][0]; ws=sp['writes']
        cp=ROOT/'runs/phase3'/f'{REV}-{digest(OUT/"case_lock.json")}-{l}-r{int(ROUTERS.loc[(l,4),"router"])}.pt'
        z=torch.load(cp,map_location='cpu',weights_only=True)
        sae=state(l,'z');raw=linear((z-sae['center'])/sae['scale'],sae['W'],sae['c'])
        val,ix=raw.topk(16);h=torch.zeros_like(raw).scatter_(1,ix,val.clamp(min=0)).numpy().astype(float)
        ix=q[q.study==study].reset_index(drop=True)
        for j in sp['reads']:assert np.max(np.abs(h[:,j]-ix[f'h{j}']))<1e-3
        d=state(l,'u')['D'].numpy().astype(float); v=d[ws]/np.linalg.norm(d[ws],axis=1)[:,None]
        for b in [1,4,16]:
            a,bias=fit(l,b)
            sh=a.dot(h.T).T; pred=(bias+sh@d)@v.T
            for n,p in ix.iterrows():
                for k,i in enumerate(ws):
                    table.append(dict(study=study,budget=b,family=p.family,variant=p.variant,write=i,coefficient=sh[n,i],projection=pred[n,k]))
    frame('confirmation_budget_predictions.csv.gz',table)
    # Surface frequency and position concentration for the block 27 alternate lead.
    h=codes('discovery',27,'z'); pos=pd.read_csv(P2/'positions.csv.gz').query("split=='discovery'")
    rows=[]
    for j in [781,1143,340]:
        eligible=vec(h,j)>0; ss=pos.loc[eligible]
        for token_id,count in Counter(ss.token_id).most_common(8):
            rows.append(dict(read=j,token=TOK.decode([token_id]),token_id=token_id,count=count,active_positions=len(ss),median_position=ss.position.median(),window_start_count=(ss.position==0).sum()))
    frame('block27_token_audit.csv',rows)
if __name__=='__main__':checks()
