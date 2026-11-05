"""Stage 2 on the toy world, against ground truth (about 30 s on CPU)."""

import torch

from leom.common import seed_all
from leom.heads import OptionModel, QuasimetricHead
from leom.hops import CommandProposal, generate_hops, imagine
from leom.losses import QRLDual
from leom.lowlevel import Window
from leom.stage2 import dH_step, evaluate_option_model, label_mask, option_step
from leom.toy import ToyWorld, greedy, make_buffer


def test_option_model_and_dH_learn_the_wall():
    gen = seed_all(0)
    T, eps = 12, 0.03
    world, pi = ToyWorld(), greedy()
    buf = make_buffer(world, 150)
    prop = CommandProposal(buf, T)
    hops = generate_hops(world, pi, buf, prop, 12000, T, eps, gen=gen)
    val = generate_hops(world, pi, buf, prop, 3000, T, eps, gen=gen)
    keep = label_mask(hops, None)

    om = OptionModel(2, hidden=128)
    opt = torch.optim.AdamW(om.parameters(), lr=1e-3)
    dH = QuasimetricHead(2, hidden=128, emb=64, components=8)
    dual = QRLDual()
    opt_d = torch.optim.AdamW(dH.parameters(), lr=1e-3)
    opt_l = torch.optim.Adam(dual.parameters(), lr=1e-2)
    for s in range(1200):
        idx = torch.randint(len(hops), (512,), generator=gen)
        option_step(om, opt, hops, idx, keep)
        if s % 2 == 0:
            dH_step(dH, dual, opt_d, opt_l, hops, idx, buf, T, gen=gen, margin=36, eps=0.5)
    om.eval()
    dH.eval()

    ev = evaluate_option_model(om, val)
    assert ev['ece'] < 0.05 and ev['acc'] > 0.9

    # commands straight across the wall, away from the door: pi stalls, and
    # the option model says so and puts the landing at the wall
    y = torch.rand(200, generator=gen) * 0.25 + 0.05
    z = torch.stack([torch.full_like(y, 0.3), y], 1)
    c = torch.stack([torch.full_like(y, 0.7), y], 1)
    land, _, ok, _ = imagine(world, pi, Window.single(z, 2), c, T, eps)
    assert not ok.any()
    with torch.no_grad():
        out = om(z, c)
    assert torch.sigmoid(out['p_logit']).mean() < 0.2
    assert (out['landing'][:, 0] - land[:, 0]).abs().mean() < 0.08

    # through the door is possible left -> right only: d_H is directed
    L = torch.stack([torch.rand(256, generator=gen) * 0.3 + 0.1, 0.42 + 0.16 * torch.rand(256, generator=gen)], 1)
    R = L + torch.tensor([0.4, 0.0])
    with torch.no_grad():
        assert dH(R, L).mean() > 1.5 * dH(L, R).mean()


def test_dH_keeps_reached_commands_close():
    # a wide success radius, so a reached command can sit well off its landing:
    # d_H(z0, command) should still be about tau, not stretched past the landing
    gen = seed_all(0)
    T, eps = 12, 0.2
    world, pi = ToyWorld(), greedy()
    buf = make_buffer(world, 150)
    prop = CommandProposal(buf, T)
    hops = generate_hops(world, pi, buf, prop, 8000, T, eps, gen=gen)
    val = generate_hops(world, pi, buf, prop, 2000, T, eps, gen=gen)

    dH = QuasimetricHead(2, hidden=128, emb=64, components=8)
    dual = QRLDual()
    opt_d = torch.optim.AdamW(dH.parameters(), lr=1e-3)
    opt_l = torch.optim.Adam(dual.parameters(), lr=1e-2)
    for _ in range(600):
        idx = torch.randint(len(hops), (512,), generator=gen)
        dH_step(dH, dual, opt_d, opt_l, hops, idx, buf, T, gen=gen, margin=36, eps=0.5)
    dH.eval()

    ok = val.success
    with torch.no_grad():
        d_cmd = dH(val.z0, val.command)
    assert d_cmd[ok].mean() < val.tau[ok].mean() + 0.5
    assert d_cmd[~ok].mean() > 3 * d_cmd[ok].mean()
