"""Train one independent TopK SAE per layer and side, with epoch-level resume."""
from common import BATCH, DICT_EPOCHS, LAYERS, OUT, RAW, SEED, SIDES, Dictionary, load_sae, native, pilot, read, save, torch, unit, write


def train(layer,side,raw=RAW,out=OUT):
    key=f'{layer}_{side}'
    final=raw/f'sae_{key}.pt'
    report=out/f'sae_{key}.json'
    if report.exists() and final.exists():
        assert read(report)['sha256']==pilot.digest(final)
        return
    torch.set_float32_matmul_precision('high')
    x=native('train',layer,side,raw)
    torch.manual_seed(SEED+(side=='u'))
    m=Dictionary(x,'sae')
    target=(x-m.center)/m.scale
    opt=torch.optim.Adam(m.parameters(),lr=.0007)
    partial=raw/f'train_{key}.pt'
    logs=[]
    if partial.exists():
        state=torch.load(partial,weights_only=True)
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
        logs=state['logs']
    for ep in range(len(logs),DICT_EPOCHS):
        loss_sum=torch.zeros((),device='cuda')
        for idx in torch.randperm(len(x),device='cuda').split(BATCH):
            v=target[idx]
            pred=m.encode_norm(v)@m.D
            loss=(pred-v).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                m.D.copy_(unit(m.D))
                loss_sum+=loss*len(idx)
        logs.append(float(loss_sum/len(x)))
        save(partial,dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),logs=logs))
    save(final,m.state_dict())
    with torch.no_grad():
        torch.set_float32_matmul_precision('highest')
        v=native('discovery',layer,side,raw)
        reloaded=load_sae(layer,side,raw)
        torch.testing.assert_close(reloaded.codes(v[:256]),m.codes(v[:256]),atol=0,rtol=0)
        codes=torch.cat([reloaded.codes(a) for a in v.split(BATCH)])
        err=(m.center+m.scale*(codes@m.D)-v).square().sum()
        skill=1-float(err/(v-m.center).square().sum())
        count=(codes>0).sum(0)
        norms=m.D.norm(dim=1)
        assert 0<skill<=1 and int(count.max())>0 and float((norms-1).abs().max())<2e-5
        write(report,dict(layer=layer,side=side,sha256=pilot.digest(final),epoch_train_standardized_mse=logs,
              discovery_mse=float(err/v.numel()),discovery_variance_explained=skill,
              discovery_features_used=int((count>0).sum()),discovery_mean_active=float(count.sum()/len(v)),
              exact_reload=True))
    partial.unlink()
    print('frozen',key,round(skill,3),flush=True)


if __name__=='__main__':
    for l in LAYERS:
        for side in SIDES:train(l,side)
