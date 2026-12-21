"""Re-encode saved output changes and check any FP32 round-trip discrepancies directly."""
from contextlib import ExitStack
import numpy as np
import torch
from replay import BATCH, CACHE, LAYERS, RESULTS, load_sae, native, pilot, setup


@torch.inference_mode()
def run(stack):
    setup()
    assert pilot.read_json(RESULTS/'inference.json')['passed']
    checks = {}
    lm = None
    for b in LAYERS:
        folder = CACHE/f'block_{b}'
        sae = load_sae(b,'u')
        with np.load(folder/'observations.npz') as table:
            edit, write, expected = (table[name] for name in ('edit_index','write','edited_code'))
        with np.load(folder/'edits.npz') as key:
            rows = key['row']
        clean = native('test',b,'u')
        delta = np.load(folder/'delta.npy',mmap_mode='r')
        # Visit the observed writes in edit order, independent of the inference gather.
        order = np.argsort(edit,kind='stable')
        offsets = np.searchsorted(edit[order],np.arange(len(rows)+1))
        assert (np.diff(offsets)>0).all() and offsets[-1]==len(edit)
        observed = np.empty_like(expected)
        for start in range(0,len(rows),BATCH):
            stop = min(start+BATCH,len(rows))
            after = clean[rows[start:stop]] + delta[start:stop]
            assert (after.view(np.uint32) % 65536 == 0).all()
            x = torch.zeros(BATCH,after.shape[1],device='cuda')
            x[:stop-start] = torch.from_numpy(after).cuda()
            codes = sae.codes(x).cpu().numpy()
            ids = order[offsets[start]:offsets[stop]]
            observed[ids] = codes[edit[ids]-start,write[ids]]
        # A small BF16 value can lose low bits in a much larger FP32 difference.
        # Require the same active set, and directly replay any unequal codes.
        np.testing.assert_array_equal(observed>0,expected>0)
        mismatch = np.flatnonzero(observed != expected)
        details = []
        if len(mismatch):
            if lm is None:
                lm = stack.enter_context(pilot.frozen_qwen())
            with np.load(folder/'edits.npz') as key:
                js, doses = key['read'], key['dose']
            z = native('test',b,'z')
            sa = load_sae(b,'z')
            for k in np.unique(edit[mismatch]):
                ids = mismatch[edit[mismatch]==k]
                pos = rows[k]
                x = torch.tensor(z[pos],device='cuda')
                xp = x - float(doses[k])*sa.D[int(js[k])]*sa.scale
                up = lm.layers[b].mlp(xp.bfloat16().repeat(512,1)).float()
                actual = up[0].cpu().numpy()
                np.testing.assert_array_equal(actual-clean[pos],delta[k])
                value = sae.codes(up[:BATCH])[0].cpu().numpy()[write[ids]]
                np.testing.assert_array_equal(value,expected[ids])
                details.append(dict(edit_index=int(k),row=int(pos),read=int(js[k]),writes=write[ids].tolist(),
                                    recovered_native_max_error=float(np.max(abs((delta[k]+clean[pos])-actual))),
                                    exact_native_delta_and_direct_codes=True))
        checks[b] = dict(observations=len(observed),inactive_after=int((observed==0).sum()),
                         activity_mismatches=0, round_trip_mismatches=len(mismatch),
                         direct_checks=details,max_abs_difference=float(np.max(abs(observed-expected))))
        print(b,checks[b])
    assert sum(v['observations'] for v in checks.values()) == 5113450
    pilot.write_json(RESULTS/'write_checks.json',dict(passed=True,blocks=checks))


if __name__=='__main__':
    with ExitStack() as stack:
        run(stack)
