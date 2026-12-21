"""Aggregate Gemma projection and control outcomes by prompt family."""
import numpy as np
import pandas as pd


def aggregate(lock,attempts,effects):
    """Apply the same family medians and native control ranks to either prediction."""
    focal=effects[effects['read']==effects.edit_id]
    writes=lock['write_ids']
    rows=[]
    for ctx in ('A','B'):
        group=effects[effects.context==ctx]
        clean=attempts[attempts.context==ctx]
        eligible=set(clean[clean.eligible].family)
        assert len(clean)==24 and clean.family.nunique()==24
        for i in writes:
            target=focal[(focal.context==ctx)&(focal.write==i)]
            assert set(target.family)==eligible and len(target)==len(eligible)
            rs=group[(group.write==i)&(group['read']!=group.edit_id)]
            ids=[x['id'] for x in lock['write_controls'][str(i)]]
            ws=focal[(focal.context==ctx)&focal.write.isin(ids)]
            for panel,col in ((rs,'edit_id'),(ws,'write')):
                assert all(set(t.family)==eligible for _,t in panel.groupby(col))
            ctrl_r=rs.groupby('edit_id').native.median()
            ctrl_w=ws.groupby('write').native.median().abs()
            native=target.native.median()
            rows.append(dict(context=ctx,write=i,eligible=len(target),attempted=len(clean),
                  predicted=target.pred.median(),native=native,
                  agreement=(np.sign(target.native)==np.sign(target.pred)).sum(),
                  decreases=(target.native<0).sum(),read_as_large=(ctrl_r<=native).sum(),n_read=len(ctrl_r),
                  write_as_large=(ctrl_w>=abs(native)).sum(),n_write=len(ctrl_w),
                  read_control_median=ctrl_r.median(),write_control_abs_median=ctrl_w.median(),
                  edit_norm=target.realized_norm.median(),pre_norm=target.pre_norm.median()))
            if 'target_after' in target:
                rows[-1].update(edit_read_off=(target.target_after==0).sum(),
                                median_new_reads=target.new_reads.median())
    table=pd.DataFrame(rows)
    both=focal[focal.write==writes[1]].pivot(index='family',columns='context',values=['native','pred','realized_norm'])
    both=both.dropna()
    paired=pd.DataFrame(index=both.index)
    for col in ['native','pred','realized_norm']:
        for ctx in ('A','B'): paired[f'{col}_{ctx}']=both[col,ctx]
    for col in ('native','pred'):
        paired[f'abs_{col}_A_minus_B']=both[col,'A'].abs()-both[col,'B'].abs()
    return table,paired
