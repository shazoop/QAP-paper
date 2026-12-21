"""Regenerate tables of cutoff changes and figures solely from published results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'results'
FIG=OUT/'figures'
COLORS=('#0072B2','#D55E00','#00805F','#975493','#A76F00','#343A5A')


def export(fig,name,folder=FIG):
    fig.savefig(folder/f'{name}.png',dpi=175,bbox_inches='tight')
    plt.close(fig)


def gate_plot(filtering,primary):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,col,minimum,title in zip(axes,['feature_fraction','event_fraction'],[.1,.5],
            ['Observed features retained','Activation events retained']):
        for (block,side),rows in filtering.groupby(['block','side']):
            rows=rows.sort_values('bp')
            ax.plot(rows.bp/100,rows[col],color=COLORS[sorted(filtering.block.unique()).index(block)],
                    linestyle='-' if side=='z' else '--',marker='.',alpha=.85)
        ax.axhline(minimum,color='black',lw=1)
        if primary: ax.axvline(primary/100,color='#555555',lw=1,ls=':')
        ax.set(title=title,xticks=[.25,.5,1],ylim=(0,1.03),xlabel='Minimum test firing rate (%)')
        ax.grid(alpha=.15)
    fig.suptitle('Support gate across 12 SAEs · solid read, dashed write')
    export(fig,'support_gate')


def deletion_plot(frame):
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,col,title in zip(axes,['mean','median','positive'],['Mean change in squared error',
             'Median change in squared error','Fraction of edges helped by inclusion']):
        for (l,g),color in zip(frame.groupby('block'),COLORS):
            g=g.sort_values('budget')
            ax.plot(g.budget,g[col],'-o',label=f'Block {l}',color=color,ms=4)
        if col=='positive':ax.set_ylim(0,1.04)
        elif (frame[col]>0).all():ax.set_yscale('log')
        ax.set_xscale('log',base=4);ax.set_xticks([1,4,16],['1','4','16'])
        ax.set(xlabel='Average out-degree ceiling',title=title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2)
    fig.suptitle('Signed edge deletion on positions where the read feature fires')
    export(fig,'deletion')


def heatmaps(bins,budget=4,folder=FIG):
    for (direction,panel),group in bins.groupby(['direction','panel']):
        fig=plt.figure(figsize=(12,7.4))
        grid=fig.add_gridspec(2,3,left=.08,right=.86,top=.85,bottom=.10,hspace=.54,wspace=.38)
        axlist=[]
        for idx,(layer,sub) in enumerate(group.groupby('block')):
            # At most 16 native features can fire at one position.
            shown=min(16,int(sub['T'].max()))
            sub=sub[sub['T']<=shown]
            g=grid[idx//3,idx%3].subgridspec(2,1,height_ratios=[4,1],hspace=.04)
            ax=fig.add_subplot(g[0]);strip=fig.add_subplot(g[1],sharex=ax)
            table=sub.pivot(index='lower',columns='T',values='fraction')
            ax.set_facecolor('#d4d4d4')
            upper=1;low=-1 if panel=='excess' else 0
            im=ax.imshow(np.ma.masked_invalid(table.to_numpy()),origin='lower',aspect='auto',
                        extent=(.5,shown+.5,low,upper),cmap='viridis',norm=PowerNorm(.5,vmin=0,vmax=1))
            ax.set_xlim(.5,16.5);ax.set_title(f'Block {layer}',loc='left',fontsize=11)
            ax.tick_params(labelbottom=False)
            if idx%3==0:ax.set_ylabel('Excess' if panel=='excess' else 'Probability')
            den=sub.groupby('T').denominator.first()
            strip.bar(den.index,den,color='#56738b',width=.85)
            strip.set_xticks([1,4,8,12,16]);strip.yaxis.set_major_locator(MaxNLocator(2,integer=True))
            strip.tick_params(labelsize=7)
            if idx%3==0:strip.set_ylabel('N',fontsize=8)
            if idx>=3:strip.set_xlabel('Active neighbors ≥ T')
            axlist.extend([ax,strip])
        cax=fig.add_axes([.90,.23,.015,.49])
        fig.colorbar(im,cax=cax,label='Fraction of contributing focal features')
        fig.suptitle(f'{"Fan-out" if direction=="out" else "Reuse"} · {panel} · budget {budget}\n'
                     'Bars show feature counts. Gray denotes unavailable cells. Full threshold range in tables.',fontsize=13)
        export(fig,f'{direction}_{panel}',folder)


def pairs_plot(pairs,budget=4,folder=FIG):
    for direction,cohort in [('in','ordinary'),('out','ordinary'),('out','high')]:
        fig,axes=plt.subplots(2,3,figsize=(10,6.5),sharex=True,sharey=True,layout='constrained')
        for ax,(layer,sub) in zip(axes.flat,pairs.groupby('block')):
            sub=sub[(sub.direction==direction)&(sub.cohort==cohort)&sub.retained]
            if direction=='in':
                if len(sub):
                    ax.hist(sub.E,bins=np.arange(21)/20,weights=np.ones(len(sub))/len(sub),color='#397694')
                    ax.text(.03,.96,f'E = 0: {(sub.E==0).sum()}   E = 1: {(sub.E==1).sum()}',
                            transform=ax.transAxes,va='top',fontsize=8)
                ax.set(xlim=(0,1),ylim=(0,1),xlabel='Exclusivity',ylabel='Fraction of writes')
            else:
                ax.plot([0,1],[0,1],color='gray',lw=.8)
                ax.plot([0,.5,1],[0,0,1],color='gray',lw=.8)
                ax.scatter(sub.x,sub.y,s=13,color='#126985',alpha=.45)
                ax.set(xlim=(0,1),ylim=(0,1),xlabel='Less frequent destination, x',ylabel='Joint frequency, y')
            if not len(sub):ax.text(.5,.55,'No supported pairs',ha='center',transform=ax.transAxes)
            ax.set_title(f'Block {layer} · n = {len(sub)}',loc='left',fontsize=11)
            ax.label_outer()
        title='Incoming read exclusivity' if direction=='in' else 'Outgoing write overlap'
        fig.suptitle(f'{title} · {cohort} focal activity · budget {budget}')
        export(fig,f'pairs_{direction}_{cohort}',folder)


def sensitivity(primary,source=OUT):
    pieces=[]
    for file,ids,measures in [
        ('deletion_summary',[],['edges','sources','mean','median','positive']),
        ('tail_summary',['direction','T'],['eligible','capable','raw','corrected','excess']),
        ('pair_summary',['direction','cohort'],['eligible','capable','selectable','supported','median_E','median_x','median_y'])]:
        g=pd.read_csv(source/f'{file}.csv')
        id_cols=['block','router','budget',*ids]
        if source==OUT:
            g=g[g.budget==4].copy()
        if file=='tail_summary':
            # Include implicit zero tails on a common T grid for cutoff comparisons.
            filled=[]
            for _,sub in g.groupby(['block','budget','direction']):
                maximum=int(sub['T'].max())
                for _,level in sub.groupby('bp'):
                    grid=level.set_index('T').reindex(range(1,maximum+1))
                    for col in ['block','router','budget','realized_degree','bp','direction','eligible']:
                        grid[col]=level[col].iloc[0]
                    grid[['capable','raw','excess']]=grid[['capable','raw','excess']].fillna(0)
                    filled.append(grid.reset_index())
            g=pd.concat(filled)
        long=g.melt(id_vars=id_cols+['bp'],value_vars=measures,var_name='metric')
        ref=long[long.bp==primary][id_cols+['metric','value']].rename(columns={'value':'primary_value'})
        changes=long[long.bp!=primary].merge(ref,on=id_cols+['metric'],how='outer',indicator=True)
        changes=changes[changes.bp.notna()].copy()
        changes['change']=changes.value-changes.primary_value
        changes['analysis']=file
        pieces.append(changes.drop(columns='_merge'))
    result=pd.concat(pieces,ignore_index=True)
    passed=pd.read_csv(OUT/'filtering.csv').groupby('bp').passed.all()
    result['passes_gate']=result.bp.map(passed)
    result.to_csv(source/'sensitivity.csv',index=False)


def render(expanded=False):
    if expanded:
        source=OUT/'all_budgets'
        primary=json.loads((OUT/'gate.json').read_text())['primary_bp']
        if primary is None: return
        bins=pd.read_csv(source/'heatmap_bins.csv.gz')
        pairs=pd.read_csv(source/'pairs.csv.gz')
        for budget,sub in bins.groupby('budget'):
            folder=source/'figures'/f'budget_{budget}'
            folder.mkdir(parents=True,exist_ok=True)
            heatmaps(sub,budget,folder)
            pairs_plot(pairs[(pairs.bp==primary)&(pairs.budget==budget)],budget,folder)
        sensitivity(primary,source)
        return
    FIG.mkdir(exist_ok=True)
    primary=json.loads((OUT/'gate.json').read_text())['primary_bp']
    gate_plot(pd.read_csv(OUT/'filtering.csv'),primary)
    if primary is None:
        failed=pd.read_csv(OUT/'filtering.csv')
        failed=failed[~failed.passed]
        (OUT/'phase2_results.md').write_text('# Phase 2 support gate\n\nAll three candidates failed. '
            'The scheduled routing analyses stopped at the gate.\n\n[Filtering results](filtering.csv) · [Gate](gate.json)\n\n'
            +failed[['block','side','bp','eligible','feature_fraction','event_fraction','reasons']].to_string(index=False)+'\n')
        return
    deletion=pd.read_csv(OUT/'deletion_summary.csv')
    deletion_plot(deletion[deletion.bp==primary])
    heatmaps(pd.read_csv(OUT/'heatmap_bins.csv.gz'))
    pairs=pd.read_csv(OUT/'pairs.csv.gz')
    pairs_plot(pairs[(pairs.bp==primary)&(pairs.budget==4)])
    sensitivity(primary)
