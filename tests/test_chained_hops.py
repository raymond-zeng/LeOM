"""Unit tests for chained hops generation and dH training."""

import pytest
import torch

from leom.common import seed_all
from leom.heads import QuasimetricHead
from leom.hops import CommandProposal, generate_chained_hops, imagine_chain
from leom.losses import QRLDual
from leom.stage2 import dH_step
from leom.toy import ToyWorld, greedy, make_buffer


def test_chained_hops_simulation_and_loss():
    gen = seed_all(42)
    world = ToyWorld()
    pi = greedy()
    buf = make_buffer(world, 100)
    T, eps = 12, 0.05
    prop = CommandProposal(buf, T)

    # 1. Test sample_chain
    start_rows = buf.sample_rows(16, buf.history, buf.history - 1, gen)
    cmds = prop.sample_chain(start_rows, chain_len=2, gen=gen)
    assert cmds.shape == (2, 16, 2)

    # 2. Test imagine_chain
    window, _ = buf.window(start_rows)
    chained_hop, single_hops = imagine_chain(world, pi, window, cmds, T, eps)
    assert len(single_hops) == 2
    assert chained_hop.z0.shape == (16, 2)
    assert chained_hop.landing.shape == (16, 2)
    assert chained_hop.tau.shape == (16,)
    # Verify cumulative tau: tau_chain == tau_1 + tau_2
    assert torch.allclose(chained_hop.tau, single_hops[0].tau + single_hops[1].tau)

    # 3. Test generate_chained_hops
    chained_pool, single_pool = generate_chained_hops(world, pi, buf, prop, 64, T, eps, chain_len=2, gen=gen)
    assert len(chained_pool) == 64
    assert len(single_pool) == 128  # 2 singles per chain

    # 4. Test dH_step with chained hops
    dH = QuasimetricHead(2, hidden=64, emb=32, components=4)
    dual = QRLDual()
    opt_d = torch.optim.AdamW(dH.parameters(), lr=1e-3)
    opt_l = torch.optim.Adam(dual.parameters(), lr=1e-2)

    idx = torch.arange(32)
    ch_idx = torch.arange(16)
    stats = dH_step(dH, dual, opt_d, opt_l, single_pool, idx, buf, T,
                    chained=chained_pool, chained_idx=ch_idx, gen=gen, margin=36)
    assert 'dH_qrl_push' in stats
    assert 'dH_qrl_viol' in stats
    assert stats['dH_qrl_push'] > 0
