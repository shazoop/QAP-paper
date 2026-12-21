"""Freeze the training path, then evaluate exactly the two requested quantities."""
import csv
import sys
import numpy as np
import torch
from common import LAYERS, SIDES, OUT, RAW, WIDTH, pilot, read, write, load_sae, native
from router import RATIOS, GAP_TOL, KKT_TOL, load_fit


def freeze():
    fits=[]
    for l in LAYERS:
        degrees=[]
        for j,ratio in enumerate(RATIOS):
            m=read(RAW/f'convergence_{l}_{j}.json')
            assert m['relative_dual_gap']<=GAP_TOL and m['relative_kkt']<=KKT_TOL
            p=RAW/f'A_{l}_{j}.npz'
            assert m['sha256']==pilot.digest(p)
            with np.load(p) as a:degrees.append(len(a['weight'])/WIDTH)
            fits.append(m)
        assert degrees[0]==0
        # Require at least one nonempty sparse fit before exposing any test activations.
        if not any(0<d<=16 for d in degrees):raise RuntimeError(f'layer {l}: inspect discovery path before testing')
    lock=dict(fits=fits,saes={f'{l}_{s}':pilot.digest(RAW/f'sae_{l}_{s}.pt') for l in LAYERS for s in SIDES},
              catalogs={f'{l}_{s}':pilot.digest(OUT/'catalogs'/f'{l}_{s}.jsonl.gz') for l in LAYERS for s in SIDES},
              split_sha256=pilot.digest(OUT/'manifest.json'))
    write(OUT/'frozen_path.json',lock)


@torch.inference_mode()
def evaluate():
    lock=read(OUT/'frozen_path.json')
    assert lock['split_sha256']==pilot.digest(OUT/'manifest.json')
    torch.set_float32_matmul_precision('highest')
    rows=[]
    for layer in LAYERS:
        for s in SIDES:assert lock['saes'][f'{layer}_{s}']==pilot.digest(RAW/f'sae_{layer}_{s}.pt')
        z=native('test',layer,'z')
        y=native('test',layer,'u').double()
        read_sae=load_sae(layer,'z')
        h=torch.cat([read_sae.codes(x) for x in z.split(256)]).double()
        decoder=load_sae(layer,'u').D.double()
        for m in (item for item in lock['fits'] if item['layer']==layer):
            j=m['index']
            assert m['sha256']==pilot.digest(RAW/f'A_{layer}_{j}.npz')
            A,b=load_fit(layer,j)
            pred=b+(h@A.T)@decoder
            rows.append(dict(layer=layer,penalty=m['lambda'],average_out_degree=int((A!=0).sum())/A.shape[1],
                             test_mse=float((y-pred).square().mean())))
    with (OUT/'curves.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(11,6.8),layout='constrained')
    for ax,layer in zip(axes.flat,LAYERS):
        values=[r for r in rows if r['layer']==layer]
        ax.plot([r['average_out_degree'] for r in values],[r['test_mse'] for r in values],
                color='#166080',marker='o',ms=4)
        ax.set_xscale('symlog',linthresh=1,linscale=1)
        ax.set_xlim(left=-.12)
        ax.set_title(f'Block {layer}',loc='left')
        ax.grid(alpha=.18)
        ax.ticklabel_format(axis='y',useOffset=False)
    fig.supxlabel('Average outgoing edges per read feature (linear to 1, then logarithmic)')
    fig.supylabel('Held-out MSE per native write coordinate')
    fig.savefig(OUT/'curves.png',dpi=180)
    fig.savefig(OUT/'curves.pdf')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    colors = ('#0072B2', '#D55E00', '#00805F', '#945891', '#AC6800', '#393A58')
    for layer, color, marker in zip(LAYERS, colors, ('o', 's', '^', 'D', 'v', 'P')):
        values = [r for r in rows if r['layer'] == layer]
        ax.plot([r['average_out_degree'] for r in values], [r['test_mse'] for r in values],
                marker=marker, color=color, label=f'Block {layer}', markeredgecolor='white',
                markeredgewidth=0.6)
    ax.set_xscale('symlog', linthresh=0.01, linscale=0.85)
    ax.set_yscale('log')
    ax.set_xticks([0, .01, .1, 1, 10, 100, 500], ['0', '0.01', '0.1', '1', '10', '100', '500'])
    ax.set_yticks([.05, .1, .2, .5, 1, 2, 5, 10], ['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10'])
    ax.set_xlabel('Average outgoing edges per read feature (linear to 0.01, then logarithmic)')
    ax.set_ylabel('Held-out MSE per native write coordinate (log scale)')
    ax.set_title('Qwen MLP write reconstruction on 9,600 held-out positions', loc='left')
    ax.legend(ncol=3)
    ax.grid(alpha=.2)
    fig.savefig(OUT/'mse_vs_out_degree_overlay.png', dpi=180)
    plt.close(fig)


if __name__=='__main__':
    if sys.argv[1]=='plots':
        with (OUT/'curves.csv').open() as stream:
            rows=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(stream)]
        plot(rows)
    elif sys.argv[1]=='freeze':freeze()
    else:evaluate()
