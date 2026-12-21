from shared import *
from lock import verify

def summarize():
    plan=verify();clean=pd.read_csv(OUT/'confirmation_clean.csv')
    effects=pd.read_csv(OUT/'interventions.csv.gz').merge(clean.drop(columns=['block','token','position']),on=['study','family','variant'],validate='many_to_one')
    expanded=None
    if 'matched_panel' in effects:
        expanded=effects[effects.matched_panel.notna()]
        effects=effects[effects.matched_panel.isna()].copy()
    data=pd.read_csv(OUT/'contributions.csv.gz',low_memory=False).query("split=='confirmation'").merge(clean[['study','variant','family','focal_quartile']],on=['study','variant','family'],validate='many_to_one')
    assert clean.groupby(['study','variant']).family.nunique().eq(24).all()
    effects['code_delta']=effects.edited_code-effects.clean_code;effects['pre_delta']=effects.edited_pre-effects.clean_pre
    effects['read_delta']=effects.edited_read-effects.clean_read;effects['on']=(effects.edited_code>0)&(effects.clean_code==0);effects['off']=(effects.edited_code==0)&(effects.clean_code>0)
    effects['abs_intended']=(effects.native_delta-effects.intended).abs()
    effects['abs_reencoded']=(effects.native_delta-effects.reencoded).abs();effects['abs_zero']=effects.native_delta.abs()
    result=[]; familyrows=[]
    def score(study,cohort,kind,j,i,sign,mask):
        for control in [False,True]:
            sub=effects[(effects.study==study)&(effects.control==control)&(effects.kind==kind)&(effects['read']==j)&(effects.write==i)&mask]
            fam=sub.groupby('family').mean(numeric_only=True)
            meta=dict(study=study,cohort=cohort,kind=kind,read=j,write=i,sign=sign,control=control)
            for name,r in fam.iterrows():familyrows.append(dict(**meta,family=name,**{k:r[k] for k in ('native_delta','intended','reencoded','code_delta','pre_delta','read_delta')}))
            val=fam.native_delta*sign
            result.append(dict(**meta,attempted_families=24,eligible_families=len(fam),eligible_positions=len(sub),positive=int((val>0).sum()),zero=int((val==0).sum()),negative=int((val<0).sum()),on_positions=int(sub.on.sum()),off_positions=int(sub.off.sum()),**{k:fam[k].median() for k in ['native_delta','intended','reencoded','code_delta','read_delta','pre_delta','abs_intended','abs_reencoded','abs_zero','relative_edit_norm','other_read_drift','turnover','focal_drift']}))
    for study,sp in plan['cases'].items():
        ws=sp['writes']+[sp['control_write']]
        for n,j in enumerate(sp['reads']):
            if study=='B' and n==0:continue
            own=['pronoun','initial'][n] if study=='A' else None
            for m,i in enumerate(ws):
                direction=sp['signs'][n][m] if study=='A' and m<3 else 1
                for kind in (['remove','introduce'] if study=='A' else ['remove','introduce','attenuate','amplify']):
                    sgn=direction*(-1 if kind in ['remove','attenuate'] else 1)
                    score(study,'all eligible',kind,j,i,sgn,effects.index==effects.index)
                    if study=='A':
                        if kind=='remove':
                            mask=(effects.variant==own)&(effects[f'h{sp["reads"][1-n]}']==0)
                            score(study,'own exclusive',kind,j,i,sgn,mask)
                            score(study,'both reads active',kind,j,i,sgn,effects[f'h{sp["reads"][1-n]}']>0)
                        else:
                            mask=(effects.variant==['initial','pronoun'][n])&(effects[f'h{sp["reads"][1-n]}']>0)
                            score(study,'opposite exclusive',kind,j,i,sgn,mask)
                            score(study,'opposite and write active',kind,j,i,sgn,mask&(effects.clean_code>0))
    frame('summary.csv',result);frame('family_effects.csv.gz',familyrows)
    if expanded is not None:
        from matched import aggregate, SECTION
        sets=read('verification.json')[SECTION]['sets']
        ids={int(j):[p['id'] for p in v['controls']] for j,v in sets.items()}
        panel,combined=aggregate(expanded,ids)
        combined.to_csv(OUT/'summary.csv',index=False)
        pd.concat([pd.DataFrame(familyrows),panel],ignore_index=True).to_csv(OUT/'family_effects.csv.gz',index=False)
    b=data.query("study=='B'")
    contrasts=[]
    for first,second,label in [('following','repeat','primary'),('double_following','following','same The'),('first_question','repeat','same spaced ?')]:
        paired=b[b.variant==first].merge(b[b.variant==second],on=['family','write'],suffixes=('_a','_b'),validate='one_to_one')
        for cohort,mask in [('all',np.ones(len(paired),bool)),('both focal active',(paired.focal_quartile_a>0)&(paired.focal_quartile_b>0)),('matched quartile',(paired.focal_quartile_a==paired.focal_quartile_b)&(paired.focal_quartile_a>0))]:
            for p in paired[mask].itertuples():
                contrasts.append(dict(pair=label,cohort=cohort,family=p.family,write=p.write,**{col:getattr(p,col+'_a')-getattr(p,col+'_b') for col in ('native_projection','projection','native_code','coefficient','focal_projection','named_projection','ablated_together','without_1887','without_106','c1980','c1887','c106')},quartile_first=p.focal_quartile_a,quartile_second=p.focal_quartile_b))
    frame('matched_contrasts.csv',contrasts)
    fact=effects[effects.kind.str.startswith('factorial_')].copy()
    vals=['edited_projection','predicted_projection','edited_code','edited_coefficient']
    factrows=[]
    for (fam,var,i),part in fact.groupby(['family','variant','write']):
        df=part.set_index('kind');assert len(df)==4
        row=dict(family=fam,variant=var,write=i)
        for col in vals:
            x=df[col];row.update({f'{col}_{s}':x[f'factorial_{s}'] for s in ['00','10','01','11']})
            row[f'{col}_interaction']=x['factorial_11']-x['factorial_10']-x['factorial_01']+x['factorial_00']
        assert abs(row['predicted_projection_interaction'])<1e-8
        cutoff=plan['cases']['B']['positive_write_medians'].get(str(i))
        if cutoff:row['crossed']=max(row['edited_code_10'],row['edited_code_01'])<cutoff<=row['edited_code_11']
        factrows.append(row)
    frame('factorial.csv',factrows)
    cen=effects[effects.kind.isin(['amplify','attenuate'])].pivot(index=['family','variant','read','write','control'],columns='kind',values=['native_delta','reencoded','intended'])
    assert cen.notna().all().all()
    half=pd.DataFrame({k:(cen[k]['amplify']-cen[k]['attenuate'])/2 for k in ['native_delta','reencoded','intended']})
    half.to_csv(OUT/'centered.csv')
    a=effects.query("kind=='remove' and control==False");assert a.edited_read.notna().all() and a.clean_read.gt(0).all()
    assert effects.query("kind=='introduce' and control==False").clean_read.eq(0).all()
    assert effects.query("kind=='zero'").native_delta.eq(0).all()
    rank=pd.read_csv(OUT/'candidates.csv')
    rank['overlap']=rank.joint/rank[['n1','n2']].min(axis=1)
    rank['priority_rank']=rank.sort_values(['eligible','exclusive_min','overlap','block','focal'],ascending=[False,False,True,True,True]).groupby(['block','direction']).cumcount()+1
    selected={(3,'in',247),(27,'in',1610),(0,'in',170),(0,'out',1980),(27,'out',340)}
    rank['disposition']=['primary' if (p.block,p.direction,p.focal) in {(3,'in',247),(0,'out',1980)} else 'shortlisted alternate' if (p.block,p.direction,p.focal) in selected else 'structural criteria failed' if not p.eligible else 'panel inspected; shortlisted leads had a clearer test' if p.rank_in_block<=3 else 'below per-block panel priority' for p in rank.itertuples()]
    rank.to_csv(OUT/'candidate_dispositions.csv.gz',index=False)
if __name__=='__main__':summarize()
