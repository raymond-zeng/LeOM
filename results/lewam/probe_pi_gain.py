"""Offline: on held-out frame/goal pairs, how much of the owed agent displacement does
the data's own first block cover, and how much does each pi command? State is used to
select and bin pairs only.   python probe_pi_gain.py name=heads.pt [name=heads.pt ...]"""
import math
import sys

import torch

from leom.data import LatentBuffer
from leom.train_heads import load_heads
from leom.train_odom import load_odom, raw_cumsum

torch.manual_seed(0)
val = LatentBuffer.load('latents/pusht.pt', 'cpu', 'val', seed=0)
pis = {}
for spec in sys.argv[1:]:
    name, path = spec.split('=')
    heads, ck = load_heads(path)
    pis[name] = heads['controller']
    print(f'{name}: {path}  eps {ck["eps"]:.3f}  near_goal {ck["args"].get("near_goal", "data")}')
odom, ock = load_odom('runs/pusht/odom_s0.pt')
fs, A = val.frameskip, val.action.size(1)
st, cs = val.extras['state'], raw_cumsum(val)
N = 2_000_000
rows = val.sample_rows(N, 2, 1)
k = torch.randint(1, 17, (N,))
later = rows + fs * k
ok = later < val.ep_end[rows]
rows, k, later = rows[ok], k[ok], later[ok]
dblock = (st[later, 2:4] - st[rows, 2:4]).norm(dim=-1)
dang = ((st[later, 4] - st[rows, 4] + math.pi).remainder(2 * math.pi) - math.pi).abs()
owed = st[later, :2] - st[rows, :2]
dist = owed.norm(dim=-1)
u = owed / dist.clamp(min=1e-6)[:, None]
lat = (val.z[later] - val.z[rows]).norm(dim=-1)
cmd = {'data': (cs[rows + fs] - cs[rows]).float()}
moved = st[rows + fs, :2] - st[rows, :2]
ppu = (cmd['data'] * moved).sum() / (cmd['data'] * cmd['data']).sum()
print(f'pairs {len(rows)}; px per action unit over a block {ppu:.1f}')


def raw_sum(pi, z, g):
    return (pi(z, g).view(-1, fs, A) * val.action_std + val.action_mean).sum(1)


with torch.no_grad():
    for name, pi in pis.items():
        cmd[name] = raw_sum(pi, val.z[rows], val.z[later])
    step = (odom(val.z[later]) - odom(val.z[rows])) / fs
    step = step * (ock['step_max'] / step.norm(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(max=1.0)
    cmd['odometry'] = step * fs
    z0 = val.z[torch.randint(len(val), (20000,))]
    for name, pi in pis.items():
        hold = raw_sum(pi, z0, z0).norm(dim=-1) * ppu
        print(f'goal = current frame, {name}: commands med {hold.median():.1f} px, q90 {hold.quantile(.9):.1f} px')


def rep(name, m):
    px = cmd[name][m] * ppu
    along = (px * u[m]).sum(-1)
    off = (px - along[:, None] * u[m]).norm(dim=-1)
    left = (owed[m] - px).norm(dim=-1)
    print(f'    {name:<12} n={int(m.sum()):>6}  share of owed covered med {(along / dist[m]).median():+.2f}'
          f'  |cmd| med {px.norm(dim=-1).median():5.1f}px  |cmd|<5px {100 * (px.norm(dim=-1) < 5).float().mean():3.0f}%'
          f'  off-axis med {off.median():4.1f}px  agent left after block med {left.median():5.1f}px')


still = (dblock < 2.0) & (dang < math.radians(1.0))
nudged = (dblock >= 2.0) & (dblock < 10.0) & (dang < math.radians(5.0))
for title, sel, bins in [('block stationary', still, [(0, 5), (5, 20), (20, 40), (40, 70), (70, 120)]),
                         ('block moved 2-10 px', nudged, [(20, 40), (40, 70)])]:
    for lo, hi in bins:
        b = sel & (dist >= lo) & (dist < hi)
        print(f'{title}, agent owes {lo}-{hi} px: n={int(b.sum())}  inside eps {100 * (lat[b] < 10.27).float().mean():.0f}%'
              f'  latent |g-z| med {lat[b].median():.2f}  gap 1: {100 * (k[b] == 1).float().mean():.0f}%')
        for name in cmd:
            rep(name, b)
            if name != 'odometry' and title.startswith('block moved'):
                rep(name, b & (lat < 10.27))
