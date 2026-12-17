"""PushT Stage 1. Fixed controller draws and nested proposal streams."""

from dataclasses import dataclass
import numpy as np
import torch
from leom.branch_replay import seed, separation
from leom.evaluate import LatentPolicy


@dataclass(frozen=True)
class Arm:
    width: int
    depth: int
    terminal: str
    transition: str
    model: str = 'adapted'

    @property
    def tag(self):
        return f'{self.model}_s{self.width}_k{self.depth}_{self.terminal}_{self.transition}'


def matrix():
    arms = [Arm(1, 1, k, 'none', 'proposer') for k in ('uniform', 'fixed2')]
    arms.extend(Arm(s, 1, t, t) for s in (8, 64, 768) for t in ('cmd', 'geo', 'om'))
    arms.extend(
        Arm(768, 5, t, r)
        for t, r in [('cmd', 'cmd'), ('geo', 'geo'), ('cmd', 'om'), ('om', 'cmd'), ('om', 'om')]
    )
    return arms + [Arm(768, 5, 'om', 'om', model) for model in ('ens', 'matched')]


def coefficients(fit, episodes, device):
    values = np.asarray(fit['coefficients'])
    if values.shape != (5, 2) or not ((values >= 0) & (values <= 1)).all():
        raise ValueError('invalid geometry fit')
    # Held-out episode if previously screened. Otherwise all five fits are external.
    return torch.tensor(
        np.stack(
            [
                values[fit['folds'][str(ep)]] if str(ep) in fit['folds'] else values.mean(0)
                for ep in episodes
            ]
        ),
        device=device,
        dtype=torch.float32,
    )


def proposal_stream(proposer, keys, fixed=False, minimum=5.0, *, horizon=8):
    """Use the same candidate noise across widths, even after different retry masks."""

    def propose(z, g, depth):
        b, s, d = z.shape
        direct = int(s > 1)
        result = g.clone()
        if depth == 0:
            propose.horizons = torch.zeros((b,s),device=z.device,dtype=torch.long)
        mask = torch.ones((b, s), device=z.device, dtype=torch.bool)
        mask[:, :direct] = False
        for retry in range(4 if direct else 1):
            lanes, slots = mask.nonzero(as_tuple=True)
            if not len(lanes):
                break
            unique, inverse = lanes.unique(return_inverse=True)
            ks = []
            noises = []
            for lane in unique.tolist():
                gen = torch.Generator(device=z.device).manual_seed(seed('fm', keys[lane], depth, retry))
                ks.append(torch.randint(1, horizon + 1, (767,), generator=gen, device=z.device)[: s - direct])
                noises.append(torch.randn((767, d), generator=gen, device=z.device)[: s - direct])
            k = torch.stack(ks)[inverse, slots - direct]
            noise = torch.stack(noises)[inverse, slots - direct]
            if fixed:
                k = torch.full_like(k, 2 if fixed is True else int(fixed))
            if depth == 0:
                propose.horizons[lanes, slots] = k
            result[lanes, slots] = proposer.sample(
                z[lanes, slots], g[lanes, slots], k, noise=noise
            )
            mask = ((result - z).norm(dim=-1) < minimum) & ((g - z).norm(dim=-1) >= minimum)
            mask[:, :direct] = False
        return result

    return propose


class Continuations:
    """Paired suffix streams and per-decision diagnostics for Phase 3."""

    fields = ('root_score', 'suffix_sd', 'selected_score', 'mean_prefix',
              'first_choice_changed', 'root_rank', 'root_percentile', 'selected_k',
              'root_sd', 'corr_a_d', 'mc_var', 'mean_b_var', 'mean_d_var',
              'mean_min_agree', 'single_mean_agree', 'single_rank', 'valid_roots')

    def __init__(self, proposer, keys, minimum, mode):
        if mode not in ('mean8', 'shuffle', 'noise', 'mc_noise', 'shuffle_k', 'observe'):
            raise ValueError(mode)
        self.keys, self.mode = keys, mode
        self.proposer, self.minimum = proposer, minimum
        self.repeats = 8 if mode in ('mean8', 'mc_noise') else 1
        self.horizons = self.eligible = None

    def stream(self, m):
        keys = [(k, 'continuation', m) for k in self.keys] if m else self.keys
        return proposal_stream(self.proposer, keys, minimum=self.minimum)

    def reduce(self, root, scores, depths):
        # All rank/variance diagnostics exclude roots with a hard short-hop penalty.
        valid = self.eligible if self.eligible is not None else torch.ones_like(root, dtype=torch.bool)
        n = valid.sum(1).clamp_min(1)
        def avg(x):
            return x.masked_fill(~valid, 0).sum(1) / n

        def center(x):
            return x - avg(x)[:, None]

        delta = scores[0] - root
        a, d = center(root), center(delta)
        sd_a, sd_d = avg(a.square()).sqrt(), avg(d.square()).sqrt()
        stats = dict(root_sd=sd_a, suffix_sd=sd_d, valid_roots=n,
                     corr_a_d=avg(a*d)/(sd_a*sd_d))
        if self.repeats > 1:
            b = torch.stack(scores, dim=-1)
            mean = b.mean(-1)
            mc = avg(b.var(-1, unbiased=True))
            stats.update(mc_var=mc, mean_b_var=avg(center(mean).square()),
                         mean_d_var=avg(center(mean-root).square()),
                         mean_min_agree=mean.argmin(1) == b.amin(-1).argmin(1),
                         single_mean_agree=mean.argmin(1) == scores[0].argmin(1))

        if self.mode == 'mean8':
            total = mean
            selected_depths = torch.stack(depths, dim=-1)
        elif self.mode == 'observe':
            total = scores[0]
            selected_depths = depths[0][..., None]
        else:
            # Sorting a random permutation by group produces a uniform within-group shuffle.
            # Avoid Python loops over groups and leave invalid roots untouched.
            random = []
            for key in self.keys:
                gen = torch.Generator(device=root.device).manual_seed(seed(self.mode, key))
                random.append(torch.randn(root.size(1), device=root.device, generator=gen))
            noise = torch.stack(random)
            if self.mode in ('shuffle', 'shuffle_k'):
                groups = torch.zeros_like(root, dtype=torch.long)
                if self.mode == 'shuffle_k':
                    if self.horizons is None:
                        raise ValueError('missing final post-retry horizons')
                    groups = self.horizons
                groups = groups.masked_fill(~valid, -1)
                order = noise.argsort(1)
                src = order.gather(1, groups.gather(1, order).argsort(dim=1, stable=True))
                dst = groups.argsort(dim=1, stable=True)
                increment = torch.zeros_like(delta).scatter(1, dst, delta.gather(1, src))
            else:
                noise = center(noise)
                sigma = mc.sqrt() if self.mode == 'mc_noise' else sd_d
                increment = noise * (sigma / avg(noise.square()).sqrt().clamp_min(1e-8))[:, None]
            total = root + torch.where(valid, increment, delta)
            selected_depths = torch.ones_like(depths[0])[..., None]

        i = torch.arange(len(root), device=root.device)
        slot = total.argmin(1)
        def rank(choice):
            return 1 + (valid & (root < root[i, choice, None])).sum(1)
        r = rank(slot)
        stats.update(root_score=root[i, slot], root_rank=r,
                     root_percentile=(r-1)/(n-1).clamp_min(1),
                     single_rank=rank(scores[0].argmin(1)),
                     selected_score=total[i, slot],
                     mean_prefix=selected_depths[i, slot].float().mean(-1),
                     first_choice_changed=slot != root.argmin(1))
        if self.horizons is not None:
            stats['selected_k'] = self.horizons[i, slot]
        self.stats = stats
        return total, selected_depths[..., 0]


class FactorialAgent:
    def __init__(self, arm, planner, ctrl, keys, coeff, *, mode=None, horizon=8):
        self.mode, self.horizon = mode, horizon
        self.arm, self.planner, self.ctrl, self.keys, self.coeff = arm, planner, ctrl, keys, coeff

    def reset(self, n, device):
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.calls = np.zeros(n, dtype=int)
        self.cmd = None
        self.block = 0

    def act(self, window, goal, done):
        z = window.last
        cfg = self.planner.cfg
        if self.cmd is None:
            self.cmd = z.clone()
        live = ~torch.as_tensor(done, device=z.device)
        need = live & (
            (self.steps == 0) | (self.steps >= cfg.T_max) | ((z - self.cmd).norm(dim=1) < cfg.eps)
        )
        timeout = live & (self.steps >= cfg.T_max) & ((z - self.cmd).norm(dim=1) >= cfg.eps)
        snap = need & ((z - goal).norm(dim=1) < cfg.eps)
        self.cmd[snap] = goal[snap]
        slot = torch.full_like(self.steps, -1)
        depth = torch.zeros_like(slot)
        predicted = z.new_full((len(z),), torch.nan)
        tau, p = predicted.clone(), predicted.clone()
        stats = {name: predicted.new_full(predicted.shape, torch.nan) for name in
                 Continuations.fields} if self.mode else {}
        for idx in torch.where(need & ~snap)[0].split(32):
            if not len(idx):
                continue
            keys = [(*self.keys[j], int(self.calls[j])) for j in idx.tolist()]
            propose = proposal_stream(
                self.planner.proposer, keys, int(self.arm.terminal[5:]) if self.arm.terminal.startswith('fixed') else False,
                cfg.min_hop_dist, horizon=self.horizon,
            )
            if self.arm.terminal == 'flat':
                self.cmd[idx] = goal[idx]
            elif self.arm.terminal == 'retrieve':
                self.cmd[idx] = self.planner.retrieve(z[idx], goal[idx])
            elif self.arm.width == 1:
                self.cmd[idx] = propose(z[idx, None], goal[idx, None], 0)[:, 0]
                depth[idx] = 1
            else:
                control = (Continuations(self.planner.proposer, keys, cfg.min_hop_dist, self.mode)
                           if self.mode else None)
                self.cmd[idx], slot[idx], depth[idx], predicted[idx], tau[idx], p[idx] = (
                    self.planner.plan_factorial(
                        z[idx],
                        goal[idx],
                        self.arm.terminal,
                        self.arm.transition,
                        self.coeff[idx],
                        propose,
                        diagnostics=True, control=control,
                    )
                )
                if control:
                    for name, v in control.stats.items():
                        stats[name][idx] = v.float()
        self.calls[need.cpu().numpy()] += 1
        self.steps[need] = 0
        self.steps[live] += 1
        value = self.planner.cost(z, goal)
        self.record = dict(
            **stats,
            live=live,
            new=need,
            previous_timeout=timeout,
            snap=snap,
            slot=slot,
            depth=depth,
            value=value,
            predicted=value - predicted,
            tau=tau,
            p_fail=1 - p,
            d_cmd_goal=(self.cmd - goal).norm(dim=1),
            d_start_cmd=(z - self.cmd).norm(dim=1),
        )
        # Fixed lane order is verified against the archived pair list. Always draw
        # eight per lane so a radius change cannot shift another lane's stream.
        gen = torch.Generator(device=z.device).manual_seed(seed('control', self.block))
        noise = torch.randn((len(z), 8, 10), device=z.device, generator=gen)
        self.block += 1
        return self.ctrl(window, self.cmd, noise=noise)


def install_contact(u):
    u.factor_contact = False

    def count(arbiter, space, data):
        u._handle_collision(arbiter, space, data)
        if {s.body for s in arbiter.shapes} == {u.agent, u.block}:
            u.factor_contact = True

    u.space.on_collision(0, 0, post_solve=count)


class FactorialPolicy(LatentPolicy):
    def get_action(self, info, **kw):
        if self.t == 0:
            self.hit_step = np.zeros(self.n, dtype=int)
        self.hit_step[self.world.terminateds] = self.t
        return super().get_action(info, **kw)

    @torch.no_grad()
    def finish(self, success):
        # In wait mode, inactive lanes retain their final simulator frame.
        self.hit_step[self.world.terminateds] = self.t
        np.testing.assert_array_equal(self.hit_step > 0, success)
        z = self._encode(self.world.infos['pixels'][:, -1])
        cfg = self.agent.planner.cfg
        return hop_records(
            self.trace_arrays(),
            self.hit_step,
            self.t,
            self.fs,
            self.agent.planner.cost(z, self.goal).cpu().numpy(),
            (z - self.agent.cmd).norm(dim=-1).cpu().numpy(),
            cfg.eps,
            cfg.T_max,
        )

    def _record(self):
        contacts = []
        for env in self.env.envs:
            u = env.unwrapped
            if self.t == 0:
                install_contact(u)
            contacts.append(u.factor_contact or separation(env) <= 0)
            u.factor_contact = False
        for key, value in dict(self.agent.record, contact=torch.tensor(contacts)).items():
            self.trace.setdefault(key, []).append(value.detach().cpu().clone())


def summaries(trace):
    """Progress is paired only where the next decision endpoint was observed."""
    for i in range(trace['live'].shape[1]):
        d = {k: v[:, i] for k, v in trace.items()}
        start = np.flatnonzero(d['new'])
        completed = start[:-1]
        progress = d['value'][completed] - d['value'][start[1:]]
        retreat = np.diff(d['d_cmd_goal'][start]) > 0

        def mean(x):
            return float(x.mean()) if len(x) else None

        result = dict(contact_fraction=mean(d['contact'][d['live']]), blocks=int(d['live'].sum()))
        for label, mask in [
            ('all', d['live']),
            ('active', d['live'] & d['contact']),
            ('free', d['live'] & ~d['contact']),
        ]:
            hops = mask & d['new']
            search = hops & (d['slot'] >= 0)
            valid = mask[completed]
            paired = valid & np.isfinite(d['predicted'][completed])
            result[label] = dict(
                hops=int(hops.sum()),
                searches=int(search.sum()),
                snaps=int((hops & d['snap']).sum()),
                direct_selection=mean(d['slot'][search] == 0),
                direct_total=mean((d['snap'] | (d['slot'] == 0))[hops]),
                retreat=mean(retreat[mask[start[1:]]]),
                prefix_depth=mean(d['depth'][search]),
                observed_hops=int(valid.sum()),
                timeout=mean(d['previous_timeout'][start[1:]][valid]),
                direct_timeout=mean(
                    d['previous_timeout'][start[1:]][valid & (d['slot'][completed] == 0)]
                ),
                realized=mean(progress[valid]),
                paired_hops=int(paired.sum()),
                predicted=mean(d['predicted'][completed][paired]),
                paired_realized=mean(progress[paired]),
            )
        yield result


def hop_records(trace, hit, budget, fs, last_value, last_distance, eps, limit):
    """One row per issued command. Outcomes use the contact label at issuance."""
    block, lane = np.nonzero(trace['new'].T)[::-1]
    last = np.r_[lane[1:] != lane[:-1], True]
    stop = np.where(last, np.where(hit[lane] > 0, hit[lane], budget), np.roll(block, -1) * fs)
    duration = stop - block * fs
    if (duration <= 0).any() or (duration > limit * fs).any():
        raise ValueError('invalid hop duration')

    def at(key):
        return trace[key][block, lane]

    timeout = np.where(
        last,
        (duration == limit * fs) & (last_distance[lane] >= eps),
        np.roll(at('previous_timeout'), -1),
    )
    complete = ~last | ((stop % fs == 0) & ((last_distance[lane] < eps) | timeout))
    end = np.where(last, last_value[lane], np.roll(at('value'), -1))
    realized = np.where(complete, at('value') - end, np.nan)
    direct = at('slot') == 0
    return dict(
        lane=lane,
        block=block,
        steps=duration,
        **({'contact': at('contact')} if 'contact' in trace else {}),
        slot=at('slot'),
        snap=at('snap'),
        task_hit=last & (hit[lane] > 0),
        complete=complete,
        direct_selection=direct,
        selected_prefix_depth=at('depth'),
        timeout=timeout,
        direct_timeout=direct & timeout,
        real_hop_success=np.where(complete, ~timeout, np.nan),
        predicted=at('predicted'),
        realized=realized,
        realized_minus_predicted=realized - at('predicted'),
        tau=at('tau'),
        p_fail=at('p_fail'),
        distance=at('d_start_cmd'),
    )
