import numpy as np
import pytest
import torch
from leom.factorial import matrix, proposal_stream, FactorialAgent, FactorialPolicy, summaries
from leom.planner import PlannerConfig, CommandPlanner
from leom.lowlevel import Window
from leom.controller import HeadController
from leom.heads import FlowActionHead, FlowMatchingSubgoalHead


def distance(x, y):
    return (x - y).norm(dim=-1)


@pytest.mark.parametrize(
    'terminal,transition,propagated,first',
    [('cmd', 'om', 3.0, 4.0), ('om', 'cmd', 4.0, 3.0), ('geo', 'geo', 3.5, 3.5)],
)
def test_propagation(terminal, transition, propagated, first):
    seen = []
    inputs = []

    def option(z, c):
        seen.append(z.clone())
        return dict(landing=c - 1, tau=torch.ones(len(c)), p_logit=torch.zeros(len(c)))

    def propose(state, goal, j):
        inputs.append(state.clone())
        return state + 4

    planner = CommandPlanner(option, distance, None, PlannerConfig(samples=2, iters=1, n_hops=2, eps=1))
    cmd, slot, depth, value = planner.plan_factorial(
        torch.zeros(2, 1),
        torch.full((2, 1), 10.0),
        terminal,
        transition,
        torch.full((2, 2), 0.5),
        propose,
    )
    assert len(seen) == 2
    assert (inputs[1] == propagated).all() and (seen[1] == propagated).all()
    assert (value == 10 - first).all() and (depth == 2).all()


def test_nested_and_control_draws():
    assert len(set(matrix())) == 18
    fm = FlowMatchingSubgoalHead(3, hidden=16, depth=1, n_steps=1)
    propose = proposal_stream(fm, [(42, 0, 0), (13, 0, 3)])

    def pool(s):
        return propose(torch.zeros(2, s, 3), torch.full((2, s, 3), 30.0), 0)

    torch.testing.assert_close(pool(8), pool(64)[:, :8])
    from test_branch_replay import Tiny

    head = FlowActionHead(3, 10, hidden=16, depth=1, n_steps=1)
    noise = torch.randn(2, 8, 10)
    w = Window.single(torch.zeros(2, 3), 10)
    goal = torch.tensor([[1.0, 1.0, 1.0], [100.0, 100.0, 100.0]])
    ctrl = HeadController(head, Tiny(), 8, 12)
    act = ctrl(w, goal, noise=noise)
    for j in range(2):
        torch.testing.assert_close(
            act[j : j + 1], ctrl(w.select([j]), goal[j : j + 1], noise=noise[j : j + 1])
        )


def test_proposer_snap_and_fixed():
    class Prop:
        def sample(self, z, g, k, noise):
            assert len(k) == 1 and k.item() == 2
            return z + 2

    p = CommandPlanner(None, distance, None, PlannerConfig(eps=1), proposer=Prop())
    agent = FactorialAgent(matrix()[1], p, lambda w, c, noise: c, [(1, 0), (2, 0)], None)
    agent.reset(2, 'cpu')
    cmd = agent.act(
        Window.single(torch.zeros(2, 1), 10), torch.tensor([[0.5], [10.0]]), np.zeros(2, bool)
    )
    assert cmd.tolist() == [[0.5], [2.0]] and p.om_rows == 0


def test_real_contact_trace():
    swm = pytest.importorskip('stable_worldmodel')
    from test_branch_replay import Tiny, fixture
    from leom.tasks import PUSHT_CALLABLES

    a = fixture(0)

    class Dataset:
        column_names = ['pixels', 'state', 'seed']

        def load_chunk(self, *args):
            return [
                dict(
                    state=np.stack([a.state, a.goal]),
                    seed=np.zeros(2, int),
                    pixels=torch.from_numpy(np.stack([a.initial_rgb, a.goal_rgb])).permute(0, 3, 1, 2),
                )
            ]

    ll = Tiny()
    ll.history_size, ll.frameskip, ll.action_dim = 3, 5, 10
    p = CommandPlanner(None, distance, None, PlannerConfig(eps=1))
    agent = FactorialAgent(
        matrix()[0], p, lambda w, c, noise: torch.tensor([[0.12, 0.0] * 5]), [(1, 0)], None
    )
    policy = FactorialPolicy(ll, agent, torch.zeros(2), torch.ones(2), 'cpu', trace=True)
    from scripts.stage1 import paired_world

    world = paired_world(swm)('swm/PushT-v1', num_envs=1, image_shape=(224, 224), max_episode_steps=60)
    try:
        policy.set_world(world)
        world.set_policy(policy)
        res = world.evaluate(
            dataset=Dataset(),
            episodes_idx=[0],
            start_steps=[0],
            goal_offset=1,
            eval_budget=20,
            callables=PUSHT_CALLABLES,
            reset_mode='wait',
        )
        hops = policy.finish(res['episode_successes'])
        assert hops['steps'].sum() == 20
        metrics = list(summaries(policy.trace_arrays()))[0]
        assert 0 < metrics['contact_fraction'] < 1
    finally:
        world.close()


def test_every_arm_has_identical_snap_and_finite_decision():
    class Prop:
        def sample(self, z, g, k, noise):
            return z + noise + k[:, None]

    def option(z, c):
        return dict(landing=(z + c) / 2, tau=torch.ones(len(z)), p_logit=torch.zeros(len(z)))

    z = torch.zeros(2, 3)
    goal = torch.tensor([[20.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    for arm in matrix():
        cfg = PlannerConfig(samples=arm.width, iters=1, n_hops=arm.depth, eps=1.0, min_hop_dist=5.0)
        planner = CommandPlanner(option, distance, None, cfg, proposer=Prop())
        agent = FactorialAgent(
            arm, planner, lambda w, c, noise: c, [(1, 0), (2, 0)], torch.full((2, 2), 0.5)
        )
        agent.reset(2, 'cpu')
        cmd = agent.act(Window.single(z, 10), goal, np.zeros(2, bool))
        assert cmd.isfinite().all() and torch.equal(cmd[1], goal[1])
        assert agent.record['snap'].tolist() == [False, True]
        assert planner.om_rows == (0 if arm.width == 1 else arm.width * arm.depth)


def test_strict_folds():
    from scripts.stage1 import audit_folds
    from leom.factorial import coefficients

    ids = list(range(200))
    folds = np.random.default_rng(409).permutation(200) % 5
    coeff = np.arange(10).reshape(5, 2) / 10
    fit = dict(folds=dict(zip(map(str, ids), folds.tolist())), coefficients=coeff.tolist())
    entries = [dict(episode=j) for j in ids]
    tested = ids + [200, 1]
    assert audit_folds(fit, entries, tested)['fold_by_lane'] == folds.tolist() + [-1, int(folds[1])]
    np.testing.assert_allclose(
        coefficients(fit, tested, 'cpu'), np.vstack([coeff[folds], coeff.mean(0), coeff[folds[1]]])
    )
    fit['folds']['0'] = (fit['folds']['0'] + 1) % 5
    with pytest.raises(ValueError):
        audit_folds(fit, entries, tested)


@pytest.mark.parametrize('factor', ['duration', 'failure'])
def test_same_running_terms_across_five_arms(factor):
    def option(z, c):
        bad = torch.arange(len(c)) % 2 == 0
        tau = 1 + bad.float() * (5 if factor == 'duration' else 0)
        logits = -bad.float() * (6 if factor == 'failure' else 0)
        return dict(landing=c, tau=tau, p_logit=logits)

    for arm in matrix()[11:16]:
        assert arm.model == 'adapted'
        cfg = PlannerConfig(samples=2, iters=1, n_hops=5)
        pl = CommandPlanner(option, distance, None, cfg)
        _, slot, _, _, tau, p = pl.plan_factorial(
            torch.zeros(1, 1),
            torch.ones(1, 1),
            arm.terminal,
            arm.transition,
            torch.zeros(1, 2),
            lambda z, g, j: g,
            diagnostics=True,
        )
        assert slot.item() == 1 and tau.item() == 1 and p.item() == 0.5 and pl.om_rows == 10


def test_hop_alignment():
    from leom.factorial import hop_records

    trace = dict(
        new=np.array([[1, 1], [0, 1], [1, 0]], bool),
        contact=np.array([[1, 0], [1, 1], [0, 0]], bool),
        slot=np.array([[0, 2], [-1, 3], [1, -1]]),
        previous_timeout=np.array([[0, 0], [0, 0], [1, 0]], bool),
        value=np.array([[10.0, 4], [9, 3], [7, 2]]),
        predicted=np.ones((3, 2)),
    )
    for key in ('depth', 'tau', 'p_fail', 'snap', 'd_start_cmd'):
        trace[key] = np.zeros((3, 2))
    r = hop_records(trace, np.array([13, 0]), 15, 5, np.array([0.0, 1.0]), np.array([0.0, 2.0]), 1, 2)
    assert r['contact'].tolist() == [True, False, False, True]
    assert r['direct_timeout'].tolist() == [True, False, False, False]
    np.testing.assert_equal(r['real_hop_success'], [0, np.nan, 1, 0])
    np.testing.assert_equal(r['realized_minus_predicted'], [2, np.nan, 0, 1])
