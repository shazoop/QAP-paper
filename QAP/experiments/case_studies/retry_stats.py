"""Summarize per-family observations and direction-matched control distributions."""
from retry_eval import *
def summarize():
    plan=verify_retry();p=plan['graph'];rs=[p['r'],*p['c']];ws=p['w']
    clean=pd.read_csv(R/'confirmation_clean.csv.gz');edit=pd.read_csv(R/'confirmation_edits.csv.gz')
    pos=pd.read_csv(R/'confirmation_attempts.csv');flow=load('confirmation_sample.json')['flow']
    cs=contrast(clean)
    token_pairs=pos[pos.matched].pivot(index='family',columns='context',values='token_id')
    cs=cs.join((token_pairs.a==token_pairs.b).rename('same_token_id'),on='family')
    for j in p['c']:
        term=clean.assign(value=clean.named_terms.map(lambda s:json.loads(s)[str(j)])).pivot(index=['family','write'],columns='context',values='value')
        cs=cs.join((term.a-term.b).rename(f'term_R{j}'),on=['family','write'])
    np.testing.assert_allclose(cs.coefficient,cs.focal_term+cs.remainder+sum(cs[f'term_R{j}'] for j in p['c']),atol=1e-8)
    cs.to_csv(R/'paired_contrasts.csv',index=False)
    cs.groupby(['same_token_id','write']).agg(families=('family','size'),native=('native','median'),code=('code','median'),focal_only=('focal_pred','median'),named=('named_pred','median'),full=('full_pred','median')).to_csv(R/'lexical_strata.csv')
    target=edit.query("panel=='target'").copy()
    contrast_stats=[]
    for k,w in enumerate(ws):
        z=cs[cs.write==w];sgn=[1,-1][k]
        out=dict(write=w,eligible=len(z),attempted=flow['attempted'],sign=sgn,median_gap=z.focal.abs().median())
        for col in ['native','code','focal_pred','named_pred','full_pred','focal_term','coefficient','remainder']:
            out[col]=z[col].median()
            out[col+'_expected_sign']=int((z[col]*sgn>0).sum())
        for col in ['focal_pred','named_pred','full_pred']:
            out['mae_'+col]=abs(z[col]-z.native).median()
            out['same_native_sign_'+col]=int((np.sign(z[col])==np.sign(z.native)).sum())
        out['mae_zero']=z.native.abs().median()
        values=clean[clean.write==w].copy()
        values['named_sum']=values.named_terms.apply(lambda s:sum(json.loads(s).values()))
        for ctx,v in values.groupby('context'):
            out['firing_'+ctx]=int((v.code>0).sum())
            out['mean_named_abs_share_'+ctx]=v.abs_share.mean()
        contrast_stats.append(out)
    pd.DataFrame(contrast_stats).to_csv(R/'contrast_summary.csv',index=False)
    # Effect on A-minus-B when the companion is removed wherever active. The
    # other arm remains its observed clean output when that read is inactive.
    weakening=[]
    for j in p['c']:
        for k,w in enumerate(ws):
            subset=target[(target.ref==j)&(target.target==w)]
            for f,group in subset.groupby('family'):
                dif=group.set_index('context').native
                diff=dif.get('a',0)-dif.get('b',0)
                before=cs[(cs.family==f)&(cs.write==w)].native.item()
                intended=group.set_index('context').intended
                weakening.append(dict(read=j,write=w,family=f,clean_contrast=before,change=diff,after=before+diff,intended_change=intended.get('a',0)-intended.get('b',0),weaker_expected=diff*[1,-1][k]<0))
    pd.DataFrame(weakening).to_csv(R/'context_removal_contrasts.csv',index=False)
    results=[]
    for ctx in ['a','b']:
        for j in rs:
            for w in ws:
                sub=edit[(edit.context==ctx)&(edit.ref==j)&(edit.target==w)]
                e=sub[sub.panel=='target']
                sign=plan['removal_signs'][str(j)][str(w)]
                row=dict(context=ctx,read=j,write=w,expected_sign=sign,eligible=len(e),attempted=flow['attempted'])
                if len(e):
                    nat=e.native.median()
                    row.update(native=nat,intended=e.intended.median(),reencoded=e.reencoded.median(),code=(e.code_after-e.code_before).median(),
                               on=int(((e.code_after>0)&(e.code_before==0)).sum()),off=int(((e.code_before>0)&(e.code_after==0)).sum()),
                               agrees=int((e.native*sign>0).sum()),zero=int((e.native==0).sum()),mae_intended=(e.native-e.intended).abs().median(),mae_reencoded=(e.native-e.reencoded).abs().median(),mae_zero=e.native.abs().median(),engagement=e.engagement.median(),other_code_drift=e.collateral.median(),turnover=e.turnover.median(),relative_edit_norm=e.norm.median(),focal_relative_drift=(e.focal_drift.abs()/e.focal).median(),focal_preserved=int((e.focal_drift.abs()<=plan['drift_fraction']*e.focal).sum()))
                    for panel,idcol in [('read_control','edited_read'),('write_control','write')]:
                        controls=sub[sub.panel==panel]
                        vals=controls.groupby(idcol).native.median()
                        if len(vals):assert controls.groupby(idcol).family.nunique().eq(len(e)).all()
                        row[panel+'_size']=len(vals)
                        row[panel+'_as_large']=int(((vals*sign>=nat*sign) if panel=='read_control' else (abs(vals)>=abs(nat))).sum())
                        row[panel+'_median']=vals.median() if panel=='read_control' else vals.abs().median()
                results.append(row)
    pd.DataFrame(results).to_csv(R/'intervention_summary.csv',index=False)
    # Include unpaired anchors and inactive read edits explicitly. Measured zero
    # effects on eligible rows stay numeric.
    coverage=[]
    for rec in load('confirmation_sample.json')['pairs']:
        f=rec['family']
        for ctx in ['a','b']:
            for j in rs:
                for w in ws:
                    e=target[(target.family==f)&(target.context==ctx)&(target.ref==j)&(target.target==w)]
                    assert len(e)<=1
                    reason='measured' if len(e) else ('unmatched family' if rec['b'] is None else 'read inactive')
                    coverage.append(dict(family=f,context=ctx,read=j,write=w,status=reason,native_change=e.native.item() if len(e) else np.nan))
    pd.DataFrame(coverage).to_csv(R/'family_coverage.csv',index=False)
    assert edit.query("panel=='zero'").native.abs().max()<1e-7
    assert edit.query("panel=='target'").groupby(['context','ref','target','family']).size().eq(1).all()
    assert set(BOOKS['development']).isdisjoint(BOOKS['confirmation'])
    paired=pos[pos.matched].pivot(index='family',columns='context',values=['window','token_id',f'h{p["r"]}'])
    h=paired[f'h{p["r"]}'];gap=abs(h.a-h.b)
    assert (gap<=p['gap']).all() and (gap<=p['relative_gap']*h.max(axis=1)).all()
    assert (np.searchsorted(p['q'],h.a,side='right')==np.searchsorted(p['q'],h.b,side='right')).all()
    dump('checks.json',dict(original_lock=digest(OUT/'case_lock.json'),retry_lock=digest(R/'case_lock.json'),scored_pairs=len(paired),exact_token_pairs=int((paired.token_id.a==paired.token_id.b).sum()),distinct_windows=len(set(pos.window)),max_abs_gap=float(gap.max()),median_abs_gap=float(gap.median()),max_relative_gap=float((gap/h.max(axis=1)).max()),zero_edit_max=float(edit.query("panel=='zero'").native.abs().max()),intervention_rows=len(edit),selection_used_confirmation_write=False,book_overlap=[],inputs_match_scan_tolerance=.001,torch_version=torch.__version__))
if __name__=='__main__':summarize()
