import json
import numpy as np
import torch
from leom.branch_cohort import draw_windows, balanced_lottery, hierarchical_subset, CELLS


def test_design():
    rng = np.random.default_rng(1)
    for n in (176, 201):
        rows = draw_windows(dict.fromkeys(range(n), 5), 200, rng)
        assert len(set((e, s) for e, s, p in rows)) == 200
        assert len(set(e for e, s, p in rows)) == min(200, n)
        assert all(np.isclose(p, 200 / n / 5) for e, s, p in rows)
    cells, p, menu, j = balanced_lottery(np.ones((200, 4)), 7, 9, 8)
    assert np.array_equal(np.bincount(cells), [50] * 4)
    assert np.all(p == (menu == menu[j]).mean(0))
    assert all(len(set(v)) == 4 for v in menu.T)
    entries = [dict(anchor_id=str(i), episode=i, cell=CELLS[c]) for i, c in enumerate(cells)]
    ids = hierarchical_subset(entries, rng)
    assert np.array_equal(np.bincount([cells[int(i)] for i in ids]), [12, 13, 12, 13])


def test_batched_replay(tmp_path, monkeypatch):
    from test_branch_replay import Tiny, Push, Proposer, FakeOption, fixture
    from leom.collect_branches import collect_anchor, Models
    from leom.heads import FlowActionHead

    class Agent:
        def reset(self, b, device):
            assert b == 96

        def act(self, w, g, done):
            assert w.z.shape[:2] == (96, 3)
            return torch.zeros(96, 10)

    monkeypatch.setattr('leom.branch_hier.make_agent', lambda *args: Agent())
    models = Models(
        Tiny(),
        Push(),
        FlowActionHead(3, 10, hidden=16, depth=1, n_steps=1).eval(),
        Proposer(),
        torch.zeros(2),
        torch.ones(2) * 0.04,
        {'l2': lambda x, y: (x - y).norm(dim=-1)},
        {'dummy': FakeOption()},
    )
    out = collect_anchor(tmp_path, fixture(15), models, 'test', blocks=1, hier_batch=96, reuse_mse=True)

    def read(name):
        return list(map(json.loads, (out / (name + '.jsonl')).read_text().splitlines()))

    rows = read('branches')
    assert sum(r['reused_mse'] for r in rows) == 24
    assert all(
        a['branch_id'] == b['branch_id'] and b['extra_steps'] == 5
        for a, b in zip(rows, read('hier'), strict=True)
    )


def test_manual_render_tracks_pose_without_stepping():
    from test_branch_replay import make_env
    from scripts.phase1_eval import render_pose

    env = make_env()
    try:
        env.reset(seed=0)
        pose = np.array([100.0, 100, 210, 210, 0, 0, 0])
        first = render_pose(env, pose)
        second = render_pose(env, np.array([300.0, 200, 100, 210, 0.5, 0, 0]))
        assert not np.array_equal(first, second)
        np.testing.assert_array_equal(render_pose(env, pose), first)
    finally:
        env.close()
