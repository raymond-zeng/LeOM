"""Claim A mechanics on the toy world, against ground truth.

    uv run python -m leom.toy_demo --fast          # ~3 min on CPU, no coverage rounds
    uv run python -m leom.toy_demo --rounds 3      # ~15 min: the train_option coverage loop

Trains the option model and d_H on imagined hops of a greedy controller and
reports: calibration on held-out hops; per-anchor Spearman of each ladder rung
against BFS shortest paths; d_H across the one-way door in both directions;
the option model's predicted success at wall-hugging states with short
commands across the wall (truth: 0; these states are off the data, reached
only by the agent); and success on crossing tasks for pi aimed at the goal,
command search scored on predicted landings (ours, d_H and l2 costs), and the
commanded-target ablation. Each coverage round runs the hierarchy inside the
model, harvests (state, command) pairs where it searched, and retrains.
"""

import argparse
import copy

import torch

from leom.common import fmt, seed_all
from leom.distance import data_qrl_step, make_cost
from leom.heads import FlowOptionModel, OptionModel, QuasimetricHead
from leom.hops import CommandProposal, PairPool, generate_chained_hops, generate_hops, imagine
from leom.losses import QRLDual
from leom.lowlevel import Window
from leom.metrics import anchor_candidates, per_anchor_spearman
from leom.planner import CommandPlanner, FlatAgent, HierAgent, PlannerConfig, imagined_episodes
from leom.stage2 import dH_smdp_step, dH_step, evaluate_option_model, label_mask, option_step
from leom.toy import GridBFS, ToyWorld, crossing_tasks, greedy, make_buffer, run_episodes


def run(n_episodes=300, n_hops=30000, steps=3000, rounds=0, n_tasks=32, T_max=12,
        eps=0.03, seed=0, verbose=True, om_kind='mlp', dH_loss='qrl',
        chained_hops=0, om_chain_weight=0.0, teleport=False):
    log = print if verbose else (lambda *a, **k: None)
    gen = seed_all(seed)
    world, pi = ToyWorld(teleport=teleport), greedy()
    buf = make_buffer(world, n_episodes, seed=seed)
    proposal, pairs = CommandProposal(buf, T_max), PairPool()
    hops = generate_hops(world, pi, buf, proposal, n_hops, T_max, eps, gen=gen)
    val = generate_hops(world, pi, buf, proposal, n_hops // 8, T_max, eps, gen=gen)

    if om_kind == 'flow':
        om = FlowOptionModel(2, hidden=256, depth=3, scale=buf.latent_std().clamp(min=1e-3), n_steps=6)
    else:
        om = OptionModel(2, hidden=256)
    dH = QuasimetricHead(2, hidden=256, emb=64, components=8)
    dH_target = copy.deepcopy(dH).requires_grad_(False) if dH_loss == 'smdp_td' else None
    qrl = QuasimetricHead(2, hidden=256, emb=64, components=8)
    opt = torch.optim.AdamW(om.parameters(), lr=1e-3)
    opt_h = torch.optim.AdamW(dH.parameters(), lr=1e-3)
    dual = QRLDual()
    opt_l = torch.optim.Adam(dual.parameters(), lr=1e-2)

    ch_hops, ch_steps = None, None
    if chained_hops > 0:
        ch_hops, ch_steps = generate_chained_hops(
            world, pi, buf, proposal, chained_hops, T_max, eps, chain_len=2, gen=gen,
            return_steps=(om_chain_weight > 0.0),
        )

    def train(hops, n):
        keep = label_mask(hops, None)
        om.train()
        dH.train()
        for s in range(n):
            idx = torch.randint(len(hops), (512,), generator=gen)
            ch_idx = (torch.randint(len(ch_hops), (min(512, len(ch_hops)),), generator=gen)
                      if ch_hops is not None and len(ch_hops) > 0 else None)
            option_step(om, opt, hops, idx, keep,
                        chain_steps=ch_steps, chain_idx=ch_idx, w_chain=om_chain_weight, gen=gen)
            if s % 2 == 0:
                if dH_loss == 'smdp_td':
                    dH_smdp_step(dH, dH_target, opt_h, hops, idx, buf, eps, gen=gen,
                                 chained=ch_hops, chained_idx=ch_idx, expectile=0.85, gamma=0.98)
                else:
                    dH_step(dH, dual, opt_h, opt_l, hops, idx, buf, T_max, gen=gen,
                            chained=ch_hops, chained_idx=ch_idx, margin=3 * T_max, eps=0.5)
        om.eval()
        dH.eval()

    # rung 4 for comparison: QRL on the demonstrator's transitions
    q_dual, q_opt, q_l = QRLDual(), torch.optim.AdamW(qrl.parameters(), lr=1e-3), None
    q_l = torch.optim.Adam(q_dual.parameters(), lr=1e-2)
    for _ in range(steps // 2):
        loss, loss_d, _ = data_qrl_step(qrl, q_dual, buf, 512, gen, margin=3 * T_max, eps=0.5)
        q_opt.zero_grad(set_to_none=True)
        q_l.zero_grad(set_to_none=True)
        (loss + loss_d).backward()
        q_opt.step()
        q_l.step()
    qrl.eval()

    # wall-hugging probe: x pinned at the wall, short commands across it
    y = torch.rand(400, generator=gen) * 0.3 + 0.65
    zt = torch.stack([torch.full_like(y, 0.499), y], 1)
    ct = zt + torch.stack([torch.rand(400, generator=gen) * 0.1 + 0.03,
                           (torch.rand(400, generator=gen) - 0.5) * 0.06], 1)
    probe_truth = imagine(world, pi, Window.single(zt, 2), ct, T_max, eps)[2].float().mean().item()
    start, goal = crossing_tasks(n_tasks, seed + 1)
    cfg = PlannerConfig(n_hops=3, samples=128, elites=16, iters=3, support=128, bank_sample=2048,
                        noise=0.1, T_max=T_max, eps=eps, surprise=0.05, p_direct=0.0)

    def crossing(score='landing', cost='dH'):
        planner = CommandPlanner(om, make_cost(cost, {'dH': dH}), buf.z, cfg)
        cfg.score = score
        out = run_episodes(world, HierAgent(world, pi, om, planner), start, goal)[0]
        cfg.score = 'landing'
        return out

    train(hops, steps)
    for rnd in range(rounds):
        planner = CommandPlanner(om, make_cost('dH', {'dH': dH}), buf.z, cfg)
        agent = HierAgent(world, pi, om, planner, proposal=proposal, pairs=pairs)
        imagined_episodes(world, agent, buf, 128, 40, gen=gen)
        hops = hops.cat(generate_hops(world, pi, buf, proposal, n_hops * 2 // 3, T_max, eps,
                                      gen=gen, pairs=pairs, pair_frac=0.5))
        train(hops, steps)
        with torch.no_grad():
            p = torch.sigmoid(om(zt, ct)['p_logit']).mean().item()
        log(f'[round {rnd + 1}] pairs={len(pairs)} wall_probe_p={p:.3f} crossing={crossing():.3f}')

    res = {**evaluate_option_model(om, val)}
    with torch.no_grad():
        res['wall_probe_p'] = torch.sigmoid(om(zt, ct)['p_logit']).mean().item()
        res['wall_probe_truth'] = probe_truth
        bfs = GridBFS(world)
        rows, _, _ = anchor_candidates(buf, 48, 1, gen=gen)
        a, cand = buf.z[rows], torch.rand(48, 24, 2, generator=gen)
        truth = bfs.distances(a, cand)
        truth = torch.where(torch.isinf(truth), torch.full_like(truth, 1e6), truth)
        for name, cost in (('l2', make_cost('l2')), ('qrl', qrl), ('dH', dH)):
            d = cost(a.repeat_interleave(24, 0), cand.reshape(-1, 2)).view(48, 24)
            res[f'spearman_{name}_vs_bfs'] = per_anchor_spearman(d, truth)
        L = torch.stack([torch.rand(256, generator=gen) * 0.3 + 0.1,
                         0.42 + 0.16 * torch.rand(256, generator=gen)], 1)
        R = L + torch.tensor([0.4, 0.0])
        res['dH_left_to_right'] = dH(L, R).mean().item()
        res['dH_right_to_left'] = dH(R, L).mean().item()
    res['crossing_flat_pi'] = run_episodes(world, FlatAgent(pi), start, goal)[0]
    res['crossing_hier_dH'] = crossing()
    res['crossing_hier_l2'] = crossing(cost='l2')
    res['crossing_commanded_l2'] = crossing('commanded', 'l2')
    log(f'[toy] {fmt(res)}')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--rounds', type=int, default=0)
    ap.add_argument('--om-kind', default='mlp', choices=('mlp', 'flow'))
    ap.add_argument('--dH-loss', default='qrl', choices=('qrl', 'smdp_td'))
    ap.add_argument('--chained-hops', type=int, default=0)
    ap.add_argument('--om-chain-weight', type=float, default=0.0)
    ap.add_argument('--teleport', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    kw = dict(rounds=args.rounds, seed=args.seed, om_kind=args.om_kind, dH_loss=args.dH_loss,
              chained_hops=args.chained_hops, om_chain_weight=args.om_chain_weight,
              teleport=args.teleport)
    if args.fast:
        run(n_hops=15000, steps=1500, **kw)
    else:
        run(**kw)


if __name__ == '__main__':
    main()
