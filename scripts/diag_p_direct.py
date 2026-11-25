import json
import numpy as np
import torch
from leom.train_option import load_option


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    om, _, ocfg = load_option('runs/pusht_scratch/option_pr1_s0.pt', dev)
    print('ocfg:', ocfg, 'dev:', dev, flush=True)
    lat = torch.load('latents/pusht_scratch.pt', map_location='cpu', weights_only=False)
    ep = lat['episode'].numpy()
    z = lat['z']
    _, fi = np.unique(ep, return_index=True)
    es = np.zeros(int(ep.max()) + 1, dtype=np.int64)
    es[ep[fi]] = fi

    with torch.no_grad():
        for off in [50, 100, 150]:
            pj = json.load(open(f'results/audit_1000/pusht/episodes/pi_audit_off{off}_flat_pi_s0_s0.json'))
            hj = json.load(open(f'results/audit_1000/pusht/episodes/hier_audit_off{off}_landing_hilbert_w4p0_s0_s0.json'))
            eps = np.array(pj['episodes'], np.int64)
            sts = np.array(pj['starts'], np.int64)
            i0 = torch.from_numpy(es[eps] + sts)
            ig = i0 + off
            po = torch.tensor(pj['episode_successes'], dtype=torch.bool)
            ho = torch.tensor(hj['episode_successes'], dtype=torch.bool)
            out = om(z[i0].float().to(dev), z[ig].float().to(dev))
            p = torch.sigmoid(out['p_logit']).cpu()
            tau = out['tau'].cpu()
            print(f'=== OFF {off} pi={po.float().mean():.3f} hier_snap8={ho.float().mean():.3f} ===', flush=True)
            for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                m = p >= thr
                hyb = torch.where(m, po, ho)
                pi_m = po[m].float().mean() if m.any() else float('nan')
                hi_m = ho[m].float().mean() if m.any() else float('nan')
                print(f'  p>={thr:.1f}: frac={m.float().mean():.3f}  pi|m={pi_m:.3f}  hier|m={hi_m:.3f} -> est={hyb.float().mean():.3f}', flush=True)
            qs = torch.quantile(p, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])).tolist()
            print('  quantiles [10,25,50,75,90]:', [round(x, 3) for x in qs], 'tau mean:', round(float(tau.mean()), 2), flush=True)


if __name__ == '__main__':
    main()
