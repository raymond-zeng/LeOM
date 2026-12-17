from pathlib import Path
import numpy as np
import pytest
import torch

from leom.branch_replay import (
    Anchor,
    bodies,
    execute_hop,
    make_env,
    reference_trace,
    reset,
    restore_by_replay,
    verify_replay,
    window_from,
)
from leom.controller import HeadController
from leom.tasks import PUSHT_CALLABLES

pytest.importorskip('pymunk')


class Tiny:
    calls = 0

    def encode(self, frames):
        return torch.from_numpy(frames[:, ::32, ::32].copy()).float().mean((1, 2)) / 10

    def next(self, window, a):
        self.calls += len(a)
        return window.last + a[:, :3]


class Push:
    def __call__(self, z, c):
        return z.new_tensor([0.12, 0.0] * 5).expand(len(z), -1)


def fixture(t, near=False):
    a = Anchor(
        str(t),
        0,
        np.array([135.0, 265, 250, 250, 0, 0, 0]),
        np.array([164.0 if near else 400.0, 265, 250, 250, 0, 0, 0]),
        None,
        None,
        np.tile(np.float32([0.12, 0]), (t, 1)),
        np.tile(np.float32([0.12, 0]), (10, 1)),
        10,
    )
    env = make_env()
    try:
        reset(env, a)
        a.initial_rgb = env.render().copy()
        a.goal_rgb = a.initial_rgb.copy()
    finally:
        env.close()
    return a


@pytest.mark.parametrize('t', [0, 5, 10, 15])
def test_replay(t):
    w, report, _, _, _ = verify_replay(fixture(t), Tiny(), torch.zeros(2), torch.ones(2))
    assert w.z.shape[1] == min(1 + t // 5, 3)
    assert w.a.shape[1] == w.z.shape[1] - 1
    assert bool(sum(report['contact']['contacts'])) == (t >= 10)


def test_world_parity():
    import stable_worldmodel as swm

    a = fixture(0, near=True)
    env = make_env()
    frames, _ = restore_by_replay(env, a)
    expected = [(bodies(env), frames[0], False, False)] + reference_trace(env, a.reference)
    assert len(expected) == 4 and expected[-1][2]
    reset(env, a)
    ll = Tiny()
    mean, std = torch.zeros(2), torch.ones(2)
    w = window_from(ll, frames, a.prefix, mean, std)
    _, row, *_ = execute_hop(
        env, ll, HeadController(Push()), w, w.last, mean, std, eps=1.0, blocks=2, remaining=10, rng=0
    )
    assert row['first_hit_step'] == 3 and row['arrived'] is None and not row['endpoint_valid']
    env.close()

    class Dataset:
        column_names = ['pixels', 'state', 'seed']

        def load_chunk(self, *args):
            return [
                dict(
                    state=np.stack([a.state, a.goal]),
                    seed=np.array([a.reset_seed] * 2),
                    pixels=torch.from_numpy(np.stack([a.initial_rgb, a.goal_rgb])).permute(0, 3, 1, 2),
                )
            ]

    class Policy:
        t = 0

        def set_env(self, pool):
            self.pool = pool

        def get_action(self, info, **kw):
            b, rgb, *_ = expected[self.t]
            np.testing.assert_allclose(bodies(self.pool.envs[0]), b, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(info['pixels'][0, -1], rgb)
            self.t += 1
            return a.reference[self.t - 1 : self.t]

    # World passes NumPy scalars to Gym, which requires native int seeds.
    class SeededWorld(swm.World):
        def reset(self, seed=None, options=None):
            return super().reset(seed=[int(x) for x in seed], options=options)

    world = SeededWorld('swm/PushT-v1', num_envs=1, image_shape=(224, 224), max_episode_steps=20)
    world.set_policy(Policy())
    res = world.evaluate(
        dataset=Dataset(),
        episodes_idx=[0],
        start_steps=[0],
        goal_offset=1,
        eval_budget=3,
        callables=PUSHT_CALLABLES,
    )
    assert res['episode_successes'][0] and world.terminateds[0]
    np.testing.assert_allclose(bodies(world.envs.envs[0]), expected[-1][0], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(world.infos['pixels'][0, -1], expected[-1][1])
    world.envs.close()


class Proposer:
    k_max = 8

    def sample(self, z, g, k, gen):
        return z + torch.nn.functional.one_hot(k % 3, 3) * k[:, None] * 3.0


class FakeOption:
    def __call__(self, z, c):
        return dict(
            landings=torch.stack([c, z], 1),
            mode_logits=z.new_zeros(len(c), 2),
            tau=z.new_ones(len(c)),
            p_logit=z.new_zeros(len(c)),
        )


def test_four_anchor_campaign(tmp_path, monkeypatch):
    import json
    from leom.collect_branches import collect_anchor, Models
    from leom.heads import FlowActionHead
    from scripts.audit_branches import audit

    torch.manual_seed(0)
    model = Models(
        Tiny(),
        Push(),
        FlowActionHead(3, 10, hidden=16, depth=1, n_steps=1).eval(),
        Proposer(),
        torch.zeros(2),
        torch.ones(2) * 0.04,
        {'l2': lambda x, y: (x - y).norm(dim=-1)},
        {'dummy': FakeOption()},
    )
    anchors = [fixture(t) for t in [0, 5, 10, 15]]
    (tmp_path / 'run.json').write_text(json.dumps(dict(run_id='test', eps=10.21)))
    (tmp_path / 'anchors' / '.partial-crash').mkdir(parents=True)
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise InterruptedError()

        patch.setattr('leom.collect_branches.save_costs', interrupt)
        with pytest.raises(InterruptedError):
            collect_anchor(tmp_path, anchors[0], model, 'test', blocks=2)
        assert not (tmp_path / 'anchors' / anchors[0].key).exists()
    for a in anchors:
        out = collect_anchor(tmp_path, a, model, 'test', blocks=2)
        assert collect_anchor(tmp_path, a, model, 'test', blocks=2) == out
    report = audit(tmp_path, 4)
    assert report['branches'] == 384
    # An offline export must succeed even if environment construction is forbidden.
    from leom.collect_branches import predict_only, sha

    fake = str(tmp_path / 'heads.pt')
    Path(fake).write_bytes(b'fixture')
    run = dict(
        run_id='test', eps=10.21, mse_heads=fake, options={'stale': fake}, hashes={fake: sha(fake)}
    )
    (tmp_path / 'run.json').write_text(json.dumps(run))
    before = sha(out / 'complete.json')
    with monkeypatch.context() as patch:
        patch.setattr('leom.collect_branches.make_env', lambda: pytest.fail('unexpected physics'))
        patch.setattr('leom.train_heads.load_heads', lambda *a: ({}, {}))
        patch.setattr('leom.train_option.load_option', lambda *a: (FakeOption(), None, {}))
        patch.setattr('leom.distance.make_cost', lambda *a, **kw: model.costs['l2'])
        for _ in range(2):
            predict_only(tmp_path, {'new': fake}, 'cpu')
    assert sha(out / 'complete.json') == before
    assert len(list((tmp_path / 'exports').rglob('predictions/new.npz'))) == 4
    assert not list((tmp_path / 'exports').rglob('actual.npz'))
    assert audit(tmp_path, 4)['branches'] == 384
    other = collect_anchor(tmp_path / 'other', anchors[-1], model, 'test', blocks=2, reverse=True)
    for name in ('endpoints.npz', 'candidates.npz', 'costs/l2/actual.npz', 'costs/l2/dummy.npz'):
        with np.load(out / name) as x, np.load(other / name) as y:
            for field in x.files:
                np.testing.assert_array_equal(x[field], y[field])
    for name in ('branches.jsonl', 'continuations.jsonl'):

        def records(p):
            rows = [json.loads(line) for line in (p / name).read_text().splitlines()]
            for r in rows:
                r.pop('elapsed_ms')
            return rows

        assert records(out) == records(other)


def test_real_capture_interface_and_archive_check(tmp_path):
    import json
    from leom.collect_branches import Models, capture_smoke
    from leom.data import build_manifest
    from leom.evaluate import eval_starts
    from scripts.audit_pusht_split import audit_split

    a = fixture(0)

    class Reader:
        column_names = ['pixels', 'state', 'seed']
        _schema_names = ['episode_idx', 'step_idx']

        def get_col_data(self, key):
            return ep if key == 'episode_idx' else steps

        def load_chunk(self, *args):
            return [
                dict(
                    state=np.stack([a.state, a.goal]),
                    seed=np.zeros(2, dtype=int),
                    pixels=torch.from_numpy(np.stack([a.initial_rgb, a.goal_rgb])).permute(0, 3, 1, 2),
                )
            ]

    ds = Reader()
    ep = np.repeat(np.arange(100), 151)
    steps = np.tile(np.arange(151), 100)
    m = build_manifest(ep, steps, 'pusht', 'test', 'test')
    cache = dict(episode=torch.from_numpy(ep), step=torch.from_numpy(steps))
    eps, starts = eval_starts(ds, 10, 150, 0)
    archive = tmp_path / 'archive.json'
    payload = dict(
        row=dict(seed=0, eval_split='val', num_eval=10, goal_offset=150), episodes=eps, starts=starts
    )
    archive.write_text(json.dumps(payload))
    assert audit_split(ds, m, cache, [archive])['overlap'] == 0
    starts[0] += 1
    archive.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='pair mismatch'):
        audit_split(ds, m, cache, [archive])
    models = Models(Tiny(), Push(), Push(), Proposer(), torch.zeros(2), torch.ones(2), {}, {})
    config = dict(pair_seed=0, anchor_seed=0, goal_offset=150, budget_steps=300)
    selected = capture_smoke(ds, m, config, models, 4)
    assert [len(x.prefix) for x, _, _ in selected] == [0, 5, 10, 10]
    assert len({e for _, e, _ in selected}) == 4
    for anchor, _, _ in selected:
        verify_replay(anchor, models.ll, models.mean, models.std)
