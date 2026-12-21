"""Assemble Phase 4 tables and figures from frozen selections and held-out scores."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
GRAPH=OUT/'pearson_graph'
P2=HERE.parent/'routing_structure/results'
P1=HERE.parent/'reconstruction/results'
BLOCKS=(0,3,9,15,21,27)
BUDGETS=(1,4,16)


def assemble():
    original=pd.read_csv(OUT/'reconstruction_replay.csv')
    selections=pd.read_csv(OUT/'pearson_selections.csv')
    corr=selections.merge(pd.read_csv(GRAPH/'mse_checks.csv'),on=['block','router'],validate='many_to_one')
    all_rows=[]
    for name,df,folder in [('Reconstruction',original,P2/'all_budgets'),('Correlation',corr,GRAPH)]:
        df=df.copy()
        df['estimator']=name
        keys=['block','budget','router']
        detail=pd.read_csv(folder/'budget_comparison.csv')
        for direction,tag in [('out','fanout'),('in','reuse')]:
            selected=detail[detail.direction==direction].set_index(keys)[['raw','corrected','excess','eligible','capable','supported']]
            df=df.merge(selected.add_prefix(tag+'_'),on=keys,validate='one_to_one')
        deletion=pd.read_csv(folder/'deletion_summary.csv')
        df=df.merge(deletion[deletion.bp==50].set_index(keys)[['mean','positive','edges']].add_prefix('deletion_'),on=keys,validate='one_to_one')
        pairs=pd.read_csv(folder/'pair_summary.csv')
        df=df.merge(pairs[(pairs.bp==50)&(pairs.direction=='in')&(pairs.cohort=='ordinary')][keys+['median_E']],on=keys,validate='one_to_one')
        all_rows.append(df)
    metrics=pd.concat(all_rows,ignore_index=True).sort_values(['block','budget','estimator'])
    assert len(metrics)==36 and not metrics.duplicated(['block','estimator','budget']).any()
    metrics['nonzeros']=(2048*metrics.degree).round().astype(int)
    # Physical sparse coefficients, counting each trained dictionary once in the full setup.
    metrics['prediction_parameters']=2*2048*1536+2048+1536+metrics.nonzeros
    metrics['analysis_parameters']=4*2048*1536+2*2048+1536+metrics.nonzeros
    metrics.to_csv(OUT/'router_comparison.csv',index=False)
    tc=pd.read_csv(OUT/'transcoders.csv').set_index('block')
    assert len(tc)==6 and set(tc.index)==set(BLOCKS) and (tc.final_epoch==18).all()
    col=['test_mse','degree']
    split={name:df.set_index(['block','budget'])[col].add_prefix(name.lower()+'_')
           for name,df in metrics.groupby('estimator')}
    pairs=split['Reconstruction'].join(split['Correlation'])
    pairs['correlation_minus_reconstruction']=pairs.correlation_test_mse-pairs.reconstruction_test_mse
    pairs['transcoder_test_mse']=pairs.index.get_level_values('block').map(tc.test_mse)
    pairs.to_csv(OUT/'paired_mse.csv')
    return metrics,pairs,tc


def plots(metrics,tc):
    fig,axes=plt.subplots(2,3,figsize=(11,6.4),layout='constrained')
    for ax,block in zip(axes.flat,BLOCKS):
        selected=metrics[metrics.block==block]
        for (method,g),color,marker,dy in zip(selected.groupby('estimator'),['#256d68','#9b4d26'],['o','s'],[7,-12]):
            g=g.sort_values('degree')
            ax.plot(g.degree,g.test_mse,marker=marker,label=method,color=color,lw=1.5)
            for (d,m),rows in g.groupby(['degree','test_mse']):
                ax.annotate('/'.join(str(int(v)) for v in rows.budget),(d,m),xytext=(1,dy),textcoords='offset points',fontsize=8,color=color,
                            bbox=dict(facecolor='white',edgecolor='none',pad=.25,alpha=.75))
        ax.axhline(tc.loc[block,'test_mse'],label='Transcoder',color='#524783',linestyle='--')
        ax.margins(.13,.23)
        ax.set(title=f'Block {block}',xlabel='Realized mean out-degree',ylabel='Held-out MSE / coordinate')
        ax.grid(alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
    fig.savefig(OUT/'heldout_mse.png',dpi=175)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    epochs=pd.concat([pd.read_csv(OUT/f'epochs_{b}.csv') for b in BLOCKS],ignore_index=True)
    assert len(epochs)==108 and epochs[['train_mse','validation_mse','train_active','validation_active']].notna().all().all()
    epochs.to_csv(OUT/'epochs.csv',index=False)
    for ax,(block,g) in zip(axes.flat,epochs.groupby('block')):
        ax.plot(g.epoch,g.train_mse,color='#9b4d26',label='Training')
        ax.plot(g.epoch,g.validation_mse,color='#256d68',label='Validation')
        ax.set(title=f'Block {block}',xlabel='Epoch',ylabel='Native write MSE',xticks=[1,6,12,18])
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
    fig.savefig(OUT/'training_curves.png',dpi=150)
    plt.close(fig)
    return epochs


def discussion_tables(metrics, pairs, ci):
    lines = [
        '## Effect sizes across the six blocks', '',
        'Each of the first three columns gives the percent change in held-out MSE from the reconstruction router to the correlation router. Negative values favor correlation. The interval uses native squared-error units and paired test documents. The last column compares the transcoder with the reconstruction router at the prespecified cap of 4.', '',
        '| Block | Cap 1 | Cap 4 | Cap 16 | Cap-4 difference [95% interval], correlation − reconstruction | Cap-4 reduction with transcoder |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    intervals = ci[(ci.left == 'correlation') & (ci.right == 'reconstruction') & (ci.budget == 4)].set_index('block')
    for b in BLOCKS:
        rows = pairs.loc[b]
        pct = 100 * rows.correlation_minus_reconstruction / rows.reconstruction_test_mse
        r = intervals.loc[b]
        reduction = 100 * (1 - rows.loc[4, 'transcoder_test_mse'] / rows.loc[4, 'reconstruction_test_mse'])
        lines.append(f'| {b} | {pct[1]:+.2f}% | {pct[4]:+.2f}% | {pct[16]:+.2f}% | {r.difference:+.5f} [{r.lower95:+.5f}, {r.upper95:+.5f}] | {reduction:.1f}% |')
    lines.extend(['', 'Block 9 at cap 16 gives the closest observed comparison in graph size. Mean degrees were 15.81 and 16.00, and the reconstruction router had a small MSE advantage. Block 3 illustrates the opposite case. Its reconstruction router stayed at 4,389 edges at both caps 4 and 16, while its correlation router grew from 8,192 to 32,768. The paired intervals quantify sampling of documents given these particular fits. Variation across training seeds, corpora and models remains unmeasured. [Document losses](document_mse.csv.gz) · [Validation selections](pearson_selections.csv)',
        '', '## Context exclusivity and support', '',
        'For each active write, validation selects its two positive read neighbors with the highest co-occurrence counts. On test, let n1 and n2 count the positions where each read fires alongside the write, and let n12 count positions where all three fire. Both n1 and n2 must reach 10. Exclusivity is 1 − n12 / min(n1, n2). A value of 1 means the two observed read contexts were disjoint. A value of 0 means all occurrences of the rarer read overlapped the other. The median below gives each supported write one vote.', '',
        '| Block, cap 4 | Supported writes, reconstruction | Median exclusivity | Supported writes, correlation | Median exclusivity |',
        '|---:|---:|---:|---:|---:|'])
    for b in BLOCKS:
        g = metrics[(metrics.block == b) & (metrics.budget == 4)].set_index('estimator')
        old, new = g.loc['Reconstruction'], g.loc['Correlation']
        lines.append(f'| {b} | {int(old.reuse_supported):,} | {old.median_E:.3f} | {int(new.reuse_supported):,} | {new.median_E:.3f} |')
    lines.extend(['', 'For the neighbor-count curves, the conditional probability counts focal-active positions with at least T active positive neighbors and divides by the number of focal-active test positions. The background counts the same event across all 9,600 test positions and divides by 9,600. Excess is the conditional probability minus that feature’s background. Corrected curves average over eligible features with at least T positive neighbors. The main comparison uses T = 2. At cap 4 the correlation fits had more supported writes and lower median exclusivity in every block. The set of supported writes changes with the estimator, so these medians describe different populations. [Per-block denominators and graph metrics](router_comparison.csv)', ''])
    return lines


def findings(metrics,pairs,tc,epochs):
    lines=['# Phase 4 findings','',
        '**The matched transcoder achieved the lowest held-out write MSE at every block and cap.** Correlation-based QAP improved fidelity over L1-based QAP in 16 of 18 comparisons, while using more edges in every comparison. At cap 4, a larger fraction of the L1 edges helped prediction when tested individually. These results distinguish whole-write accuracy from the evidence for an individual route.', '',
        'Six independently trained Top-K transcoders predict the intact Qwen MLP write on the same 9,600 held-out Brown positions as the two QAP estimators. Reconstruction scores are mean squared errors per native write coordinate before error correction. Each block uses its own vertical scale. The transcoder and QAP read widths are 2,048, with Top-K 16 for both and 28,800 training positions per block.','',
        '![Held-out reconstruction error at each reporting cap](heldout_mse.png)','',
        '## Held-out fidelity','',
        '| Block | QAP MSE, cap 4 | Correlation MSE, cap 4 | Transcoder MSE | Validation-best TC epoch | Validation change, epochs 15 to 18 |',
        '|---:|---:|---:|---:|---:|---:|']
    for b in BLOCKS:
        p=pairs.loc[b,4]
        v=epochs[epochs.block==b].set_index('epoch').validation_mse
        lines.append(f'| {b} | {p.reconstruction_test_mse:.5f} | {p.correlation_test_mse:.5f} | {tc.loc[b,"test_mse"]:.5f} | {int(tc.loc[b,"best_epoch"])} | {100*(v[18]/v[15]-1):+.2f}% |')
    count=(pairs.correlation_minus_reconstruction<0).sum()
    tcwins=(pairs.transcoder_test_mse<pairs[['reconstruction_test_mse','correlation_test_mse']].min(axis=1)).sum()
    lines.extend(['',f'Correlation-selected supports with a joint unpenalized refit had lower held-out error in {count} of 18 block–cap comparisons. All 18 correlation winners used the full cap. At caps 1, 4 and 16 the reconstruction-based fits used mean degrees of 0.37, 2.03 and 7.78, respectively. The two exceptions to the correlation advantage were blocks 9 and 15 at cap 16, where the reconstruction fits used degrees of 15.81 and 13.71. The original model also retains its L1 shrinkage. These comparisons measure the complete fitting procedures. The matched transcoder had lower held-out MSE than both routers in {tcwins} of 18 cells. Repeated cap labels for the same fit are counted separately. [All paired differences and realized degrees](paired_mse.csv)',
        '','## Routing patterns','','At the primary firing cutoff (at least 48 of 9,600 test positions), the table averages each block’s summary equally. Fan-out and reuse measure the chance of at least two active positive neighbors given an active focal feature, averaged over focal features capable of reaching two neighbors. The final two columns sum contributing counts across blocks. [Per-block summaries and denominators](router_comparison.csv)',
        '','| Estimator | Cap | Mean realized degree | Edges helped by inclusion | Fan-out | Reuse | Eligible writes | Writes with supported pair |','|---|---:|---:|---:|---:|---:|---:|---:|'])
    for (method,budget),g in metrics.groupby(['estimator','budget']):
        lines.append(f'| {method} | {budget} | {g.degree.mean():.2f} | {g.deletion_positive.mean():.1%} | {g.fanout_corrected.mean():.1%} | {g.reuse_corrected.mean():.1%} | {g.reuse_eligible.sum()} | {g.reuse_supported.sum()} |')
    lines.extend(['','At cap 4 the correlation estimator recovered supported incoming read pairs for more focal writes, although a smaller fraction of its signed edges helped prediction on deletion. Its corrected fan-out rate was slightly lower and its corrected reuse rate slightly higher. The differing eligible neighborhoods matter for both comparisons.','', 'A positive edge-deletion effect means that removing that signed coefficient worsened prediction along its write direction on source-active positions. Fan-out, reuse and exclusivity use the positive graph and can select different feature populations under the two estimators. These graph statistics describe predicted routing. The deletion changes the surrogate prediction while the native MLP write stays fixed.',
        '','## Transcoder learning curves','','![Training and validation error by epoch](training_curves.png)','',
        'Training MSE decreased at every epoch for all six transcoders. Validation MSE also decreased every epoch at blocks 0, 21 and 27. Every primary checkpoint is epoch 18. The largest late validation decreases occurred in blocks 0 and 27. Blocks 3, 9 and 15 reached their lowest validation MSE at epoch 17 and ended within 0.05% of it. Across these curves there is little evidence of sustained overfitting at the endpoint. The continued validation improvement in blocks 0 and 27 merits discussion. All six transcoders averaged 16 active latents per held-out token. Any extension requires a separate decision. [Epoch MSE and realized active counts](epochs.csv)',
        '','## Feature interpretation','',
        'The pinned local explainer saw the five highest-activation fragments from the same discovery pool (177 fragments, 64 tokens each). A feature needed within-fragment activation variation in at least 20 fragments. Existing read labels were reused for every eligible QAP read, including disconnected reads. The secondary cap-4 subset requires at least one signed outgoing edge in the reconstruction-based router. Coverage counts eligibility for explanation. Label generation, including an unclear response, carries no independent accuracy assessment.'])
    if (OUT/'illustrative_panels.csv').exists():
        cover=pd.read_csv(OUT/'feature_coverage.csv')
        sample=pd.read_csv(OUT/'illustrative_panels.csv',keep_default_na=False)
        lines.extend(['','| Feature cohort | Eligible / total | Coverage |','|---|---:|---:|'])
        for (method,cohort),g in cover.groupby(['family','cohort']):
            lines.append(f'| {method}, {cohort} | {g.eligible.sum():,} / {g.total.sum():,} | {g.eligible.sum()/g.total.sum():.1%} |')
        lines.extend(['','The first seeded illustration per primary cohort and block is shown below. Every sampled panel, including unclear examples, is in the supporting table. Labels are machine suggestions. [Illustrative panels, peaks and fragment IDs](illustrative_panels.csv) · [Per-block coverage](feature_coverage.csv)',
                      '','| Block | QAP read, label | Transcoder latent, label |','|---:|---|---|'])
        for b in BLOCKS:
            entries=[]
            for fam in ('QAP read','transcoder'):
                row=sample[(sample.block==b)&(sample.family==fam)&(sample.cohort=='all')].iloc[0]
                entries.append(f'{row.feature}, {row.label}'.replace('|',' / ').replace('\n',' '))
            lines.append('| '+' | '.join([str(b),*entries])+' |')
        lines.extend(['','The seeded block-0 examples show why the activation evidence matters. QAP read 2004 peaked on “cannot” in four fragments and “unable” in the fifth. Transcoder latent 2005 peaked on “now” in all five. Both illustrate recognizable patterns even when the explainer’s short label is uninformative. The second sampled transcoder latent, 433, peaked on forms of “we” in three fragments and “To” in two, giving weaker evidence for a single interpretation. These observations concern five discovery fragments per feature.'])
        lines.extend(['','Both methods yielded features with recognizable activation patterns in the sampled text. The five-fragment review supplies qualitative evidence. It does not estimate a difference in interpretability between methods. The QAP decomposition also permits comparisons with independently observed write features.'])
    else:
        lines.append('\nBlinded labeling is in progress.')
    intervals=OUT/'paired_intervals.csv'
    if intervals.exists():
        ci=pd.read_csv(intervals)
        c=ci[(ci.left=='correlation')&(ci.right=='reconstruction')]
        t=ci[(ci.left=='transcoder')&(ci.budget==4)]
        lines[lines.index('## Routing patterns'):lines.index('## Routing patterns')]=[
            f'Paired 95% document-bootstrap intervals for correlation minus reconstruction lay below zero in {(c.upper95<0).sum()} of 18 cells and crossed zero in {((c.lower95<=0)&(c.upper95>=0)).sum()}. At cap 4, {(t.upper95<0).sum()} of 12 transcoder-versus-router intervals lay below zero. Intervals use 10,000 resamples of the 100 test documents and condition on the frozen models. [Paired intervals](paired_intervals.csv)', '']
    intro = [
        '## What Phase 4 tests', '',
        'Phase 4 compares two ways to choose sparse edges between frozen read and write SAE dictionaries, then compares both with a jointly trained transcoder. The backbone is the frozen base Qwen2.5-1.5B. Each example is the same-token input and raw output of one MLP branch before its write is added to the residual stream. Each reporting cap counts signed edges divided by all 2,048 reads, including disconnected reads. [Checkpoint verification](verification.json)', '',
        'For QAP the prediction is `b + Q A r`, where `r` is the lower read SAE code. A row of A selects a write feature and a column selects a read. The original estimator keeps the L1-fitted weights and intercept. The alternative ranks all eligible edges by absolute training Pearson correlation between the observed write SAE code and the read code, zeros included. It fits signed weights jointly by unpenalized least squares on seven nested supports (mean degrees 0.25 through 16), then chooses the lowest validation MSE under each reporting cap. Both predictors use only the read code at inference. [Candidate fits and convergence](pearson_candidates.csv)', '',
        'The transcoder jointly learns a Top-K read encoder and a free decoder on the same native pairs. Its prediction is `b + D h(z)`. A QAP read also has one effective write vector, given by the corresponding column of `Q A`. What the factorization adds is a decomposition of that vector along independently measured native write directions. A free decoder can represent the same total write. The matched comparison controls width, active inputs and training positions. The objectives for learning the read features and the output parameterizations differ. The transcoder has 6,295,040 trainable parameters. Both models use a width of 2,048. [Parameter counts by fit](router_comparison.csv)', '',
        'Brown documents are disjoint across the training, validation and test splits (300, 100 and 100 documents, 96 scored positions per document). Validation also supplies the discovery fragments used for feature labels. These documents were held out of Phase 4 fitting and selection. The six-block results concern reconstruction within one model. Output-distribution changes, behavioral effects and cross-model transfer would require separate measurements.', ''
    ]
    lines[lines.index('## Held-out fidelity'):lines.index('## Held-out fidelity')] = intro
    if intervals.exists():
        lines.extend(['', *discussion_tables(metrics, pairs, ci)])
    lines.extend(['## Working with the supporting files', '',
        'Use `(block, budget, estimator)` as the key for router summaries. Budget labels can share a checkpoint, and a router index is local to its estimator and block. For the annotated examples, join on block, feature family and feature ID, then use the fragment IDs to look up the discovery token strings. [Discovery fragments](catalogs/fragments.json) Primary and connected cohorts can contain the same read. At block 27, only 341 eligible reads were cap-4 connected out of 1,591 eligible reads in the full dictionary. The two cohorts answer different sampling questions. [Feature denominators](feature_coverage.csv) · [Illustrations](illustrative_panels.csv)',
        '', 'To reproduce a reported MSE difference, pair the models within block, cap and document, then average the 100 document differences. Each document contributes 96 positions. The interval table identifies the bootstrap seed, replicate count and subtraction order. [Document losses](document_mse.csv.gz) · [Six transcoder test scores](transcoders.csv)'])
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    metrics,pairs,tc=assemble()
    epochs=plots(metrics,tc)
    findings(metrics,pairs,tc,epochs)
