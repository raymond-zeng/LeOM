"""The odometry head and the homing finisher that uses it."""

import torch
from torch import nn

from leom.controller import HomingFinisher
from leom.data import LatentBuffer
from leom.heads import OdometryHead
from leom.lowlevel import LowLevel, Window
from leom.train_odom import action_step_max, direct_blocks, evaluate, raw_cumsum, sample


def walk_buffer(n_ep=40, T=30, D=6, fs=2, mean=(0.1, -0.2), std=(0.5, 2.0)):
    """Episodes of an agent whose position is the running sum of its raw
    actions; the latent is a fixed nonlinear view of that position."""
    g = torch.Generator().manual_seed(0)
    mix = torch.randn(2, D, generator=g)
    zs, acts, eps, pos_all = [], [], [], []
    for ep in range(n_ep):
        raw = 0.3 * torch.randn(T, 2, generator=g)
        pos = torch.cat([torch.zeros(1, 2), raw.cumsum(0)[:-1]]) + torch.randn(1, 2, generator=g)
        zs.append(torch.tanh(0.3 * pos @ mix))
        acts.append(raw)
        eps.append(torch.full((T,), ep, dtype=torch.int32))
        pos_all.append(pos)
    return LatentBuffer(torch.cat(zs), torch.cat(acts), torch.cat(eps), fs, 1,
                        torch.tensor(mean), torch.tensor(std), extras={'state': torch.cat(pos_all)})


def test_cumsum_gives_raw_displacement_between_rows():
    buf = walk_buffer()
    cs = raw_cumsum(buf)
    z0, z1, disp, rows, later = sample(buf, cs, 256, 4, torch.Generator().manual_seed(1))
    # the buffer stores z-scored actions; the targets are in raw units and equal the true displacement
    moved = buf.extras['state'][later] - buf.extras['state'][rows]
    assert torch.allclose(disp, moved, atol=1e-4)
    assert (buf.episode[rows] == buf.episode[later]).all() and (later > rows).all()


def test_odometry_head_learns_displacement_from_latents_and_actions():
    torch.manual_seed(0)
    buf = walk_buffer()
    cs, gen = raw_cumsum(buf), torch.Generator().manual_seed(0)
    head = OdometryHead(buf.latent_dim, 2, hidden=128, depth=2)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for _ in range(600):
        z0, z1, disp, _, _ = sample(buf, cs, 256, 4, gen)
        loss = head.loss(z0, z1, disp)
        opt.zero_grad()
        loss.backward()
        opt.step()
    row = evaluate(head.eval(), buf, cs, 4, gen, n=2048)
    assert row['err'] < 0.25 * row['err_zero']
    # the state column is only read for this report: psi's displacement is the agent's, one unit per unit
    assert row['agent_r2'] > 0.9 and abs(row['px_per_unit'] - 1.0) < 0.15


class FirstTwo(nn.Module):
    def forward(self, z):
        return z[:, :2]


def test_homing_moves_the_owed_displacement_inside_the_radius_only():
    mean, std, fs = torch.tensor([0.1, -0.2]), torch.tensor([0.5, 2.0]), 5
    fin = HomingFinisher(FirstTwo(), mean, std, fs, radius=1.0, step_max=0.15, tol=0.05)
    goal = torch.zeros(4, 3)
    z = torch.tensor([[0.5, 0.0, 0.0],     # inside, owes (-0.5, 0): 0.1 per step
                      [3.0, 0.0, 0.0],     # outside the radius
                      [0.0, 0.9, 0.0],     # inside, owes (0, -0.9): capped at 0.15 per step
                      [0.01, 0.0, 0.0]])   # inside and already there
    block = torch.full((4, fs * 2), 7.0)
    out, home = fin(Window.single(z, fs * 2), goal, block)
    assert home.tolist() == [True, False, True, False]
    assert torch.equal(out[1], block[1]) and torch.equal(out[3], block[3])
    raw = out.view(4, fs, 2) * std + mean
    assert torch.allclose(raw[0], torch.tensor([-0.1, 0.0]).expand(fs, 2), atol=1e-6)
    assert torch.allclose(raw[2], torch.tensor([0.0, -0.15]).expand(fs, 2), atol=1e-6)


class PushOnly(LowLevel):
    """A model in which the homing block moves the agent's coordinates (the
    first two latent dims) by its summed raw action, and the controller's block
    (all 7s) moves the object coordinate (dim 2) by `push` instead."""

    history_size, latent_dim, action_dim = 1, 3, 10

    def __init__(self, mean, std, push):
        super().__init__()
        self.mean, self.std, self.push = mean, std, push

    def next(self, window, a_block):
        z = window.last.clone()
        keep = (a_block == 7.0).all(-1)
        raw = a_block.view(-1, 5, 2) * self.std + self.mean
        z[~keep, :2] += raw.sum(1)[~keep]
        z[keep, 2] += self.push
        return z


def test_model_check_keeps_the_controller_block_when_it_lands_closer():
    mean, std, fs = torch.tensor([0.1, -0.2]), torch.tensor([0.5, 2.0]), 5
    goal = torch.zeros(2, 3)
    z = torch.tensor([[0.3, 0.0, 0.0],     # object placed: only the agent is off
                      [0.3, 0.0, 0.8]])    # object still 0.8 away
    block = torch.full((2, fs * 2), 7.0)   # the controller's block
    ll = PushOnly(mean, std, push=-0.8)
    fin = HomingFinisher(FirstTwo(), mean, std, fs, radius=1.0, step_max=0.15, lowlevel=ll)
    out, home = fin(Window.single(z, fs * 2), goal, block)
    # row 0: homing ends at the goal, the controller's block pushes the placed object away
    # row 1: the controller's block removes 0.8 of error, homing only 0.3
    assert home.tolist() == [True, False]
    assert torch.equal(out[1], block[1]) and not torch.equal(out[0], block[0])
    # without the check both rows home
    assert HomingFinisher(FirstTwo(), mean, std, fs, 1.0, 0.15)(Window.single(z, fs * 2), goal, block)[1].all()


def test_direct_block_is_the_straight_move_to_the_goal_frame():
    buf = walk_buffer()
    cs, fs = raw_cumsum(buf), buf.frameskip
    rows = buf.sample_rows(256, 2, 1, torch.Generator().manual_seed(2))
    later = buf.future(rows, torch.randint(0, 4, (256,), generator=torch.Generator().manual_seed(3)))
    owed = buf.extras['state'][later] - buf.extras['state'][rows]

    def moved(block):  # what a normalised block moves the agent, in raw units
        return (block.view(-1, fs, 2) * buf.action_std + buf.action_mean).sum(1)

    free = moved(direct_blocks(buf, cs, rows, later, step_max=1e9))
    assert torch.allclose(free, owed, atol=1e-4)
    assert torch.allclose(free[later == rows], torch.zeros(2), atol=1e-5)  # the goal is this frame: hold
    cap = 0.5 * action_step_max(buf)
    capped = moved(direct_blocks(buf, cs, rows, later, step_max=cap))
    far = owed.norm(dim=-1) > fs * cap
    assert far.any() and torch.allclose(capped[far].norm(dim=-1), torch.full((int(far.sum()),), fs * cap), atol=1e-4)
    assert torch.allclose(capped[~far], owed[~far], atol=1e-4)
    # capped moves keep their direction
    assert torch.allclose(torch.nn.functional.cosine_similarity(capped[far], owed[far]), torch.ones(int(far.sum())), atol=1e-4)


def test_near_goal_targets_relabel_inside_the_radius_and_the_check_keeps_useful_data_blocks():
    from leom.train_heads import near_goal_targets

    # the latent is the agent position itself; raw actions are displacements
    g = torch.Generator().manual_seed(0)
    T, fs = 20, 2
    raw = 0.3 * torch.randn(8 * T, 2, generator=g)
    ep = torch.arange(8).repeat_interleave(T)
    pos = torch.cat([torch.cat([torch.zeros(1, 2), r.cumsum(0)[:-1]]) for r in raw.view(8, T, 2)])
    buf = LatentBuffer(pos, raw, ep, fs, 1, torch.zeros(2), torch.ones(2))
    cs = raw_cumsum(buf)

    class Exact(LowLevel):  # the true dynamics: an action block moves the latent by its summed actions
        history_size, latent_dim, action_dim = 1, 2, 2 * fs

        def next(self, window, a_block):
            return window.last + a_block.view(-1, fs, 2).sum(1)

    rows = buf.sample_rows(512, 2, 1, torch.Generator().manual_seed(1))
    k = torch.randint(0, 5, (512,), generator=torch.Generator().manual_seed(2))
    later = buf.future(rows, k)
    a = buf.blocks(rows)
    eps = 0.6
    target, near, relabel = near_goal_targets(buf, cs, rows, later, a, eps, step_max=1e9)
    assert near.any() and (~near).any() and torch.equal(near, relabel)
    assert torch.equal(target[~near], a[~near])
    assert torch.allclose(target[near].view(-1, fs, 2).sum(1), (pos[later] - pos[rows])[near], atol=1e-5)

    cap = 0.1  # a tightly capped straight move falls short of what the data block reaches
    target, near2, relabel = near_goal_targets(buf, cs, rows, later, a, eps, step_max=cap, lowlevel=Exact())
    assert torch.equal(near2, near) and (relabel <= near).all()
    moved = lambda block: block.view(-1, fs, 2).sum(1)
    data_lands = (pos[rows] + moved(a) - pos[later]).norm(dim=-1)
    straight_lands = (pos[rows] + moved(direct_blocks(buf, cs, rows, later, cap)) - pos[later]).norm(dim=-1)
    keep, swap = near & (data_lands < straight_lands - 1e-4), near & (straight_lands < data_lands - 1e-4)
    assert keep.any() and swap.any()
    assert not relabel[keep].any() and relabel[swap].all()
    assert relabel[near & (later == rows)].all()  # at the goal the demonstrator moves on, so the hold wins
    assert torch.equal(target[~relabel], a[~relabel])
