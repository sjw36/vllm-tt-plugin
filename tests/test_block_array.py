# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_BLOCK_ARRAY in the persistent batch: each request's block ids are
kept as int32 arrays on its CachedRequestState and a re-add copies the arrays
instead. The batch's rows are the same with the switch on and off
through the decode groups' remove and re-add, with blocks appended between
calls and a resume that replaces a request's lists; no device."""

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams
from vllm.utils import torch_utils
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import input_batch as ib
from vllm_tt_plugin.input_batch import InputBatch, apply_cached_req_state_update
from vllm_tt_plugin.scheduler import KNOWN_SCHED_FLAGS, check_sched_flags

VOCAB = 128
BLOCKS = (16, 32)  # two KV-cache groups of different block sizes
MAX_MODEL_LEN = 4096


@pytest.fixture(autouse=True)
def _no_pinned_memory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)


def _req(req_id, n_prompt, seed):
    g = np.random.default_rng(seed)
    prompt = [int(x) for x in g.integers(1, VOCAB, n_prompt)]
    block_ids = tuple(
        [seed * 1000 + 100 * k + j for j in range(n_prompt // b + 1)]
        for k, b in enumerate(BLOCKS)
    )
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        generator=None,
        block_ids=block_ids,
        num_computed_tokens=n_prompt,
        output_token_ids=[],
    )


def _batch(monkeypatch, on, n=8, blocks=BLOCKS, kernel=BLOCKS):
    if on:
        monkeypatch.setenv(ib.BLOCK_ARRAY_ENV, "1")
    else:
        monkeypatch.delenv(ib.BLOCK_ARRAY_ENV, raising=False)
    return InputBatch(
        max_num_reqs=n,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=list(blocks),
        kernel_block_sizes=list(kernel),
    )


def _rows(b):
    n = b.num_reqs
    out = [list(b.req_ids[:n])]
    for bt in b.block_table.block_tables:
        out.append(bt.get_numpy_array()[:n].copy())
        out.append(bt.num_blocks_per_row[:n].copy())
    return out


def _same(a, b):
    assert a[0] == b[0]
    for x, y in zip(a[1:], b[1:], strict=True):
        np.testing.assert_array_equal(x, y)


def _cycle(b, states, groups, calls, grow_every=2, resume_at=None):
    """The runner under TT_SCHED_DECODE_GROUPS: each call removes the previous
    group and re-adds this call's into the freed rows; every ``grow_every``
    calls each request of the group gets a new block in each KV-cache group
    (``apply_cached_req_state_update``), and at call ``resume_at`` the first
    request is resumed from preemption (its lists replaced)."""
    snaps = []
    current: list[str] = []
    for call in range(calls):
        group = groups[call % len(groups)]
        for r in group:
            s = states[r]
            if call == resume_at and r == group[0]:
                fresh = tuple(
                    [7000 + 10 * k + j for j in range(3)] for k in range(len(BLOCKS))
                )
                apply_cached_req_state_update(s, s.num_computed_tokens, fresh, True)
            elif call % grow_every == 0:
                new = tuple([9000 + 100 * call + k] for k in range(len(BLOCKS)))
                apply_cached_req_state_update(s, s.num_computed_tokens + 1, new, False)
        removed = sorted(
            [i for i in (b.remove_request(r) for r in current) if i is not None],
            reverse=True,
        )
        for r in group:
            b.add_request(states[r], removed.pop() if removed else None)
        if removed:
            b.condense(removed)
        current = list(group)
        snaps.append(_rows(b))
    return snaps


def test_switch_parses():
    assert ib.block_array_enabled({}) is False
    assert ib.block_array_enabled({ib.BLOCK_ARRAY_ENV: ""}) is False
    assert ib.block_array_enabled({ib.BLOCK_ARRAY_ENV: "0"}) is False
    assert ib.block_array_enabled({ib.BLOCK_ARRAY_ENV: "1"}) is True
    with pytest.raises(ValueError, match="TT_SCHED_BLOCK_ARRAY"):
        ib.block_array_enabled({ib.BLOCK_ARRAY_ENV: "yes"})


def test_switch_is_a_known_sched_flag():
    assert ib.BLOCK_ARRAY_ENV in KNOWN_SCHED_FLAGS
    check_sched_flags({ib.BLOCK_ARRAY_ENV: "1", "TT_SCHED_DECODE_GROUPS": "4"})


@pytest.mark.parametrize("resume_at", [None, 5])
def test_rows_equal_on_and_off_through_the_groups(monkeypatch, resume_at):
    names = [f"r{i}" for i in range(8)]
    groups = [names[0:2], names[2:4], names[4:6], names[6:8]]
    lens = [3000, 17, 1024, 2999, 1, 640, 2048, 33]

    def run(on):
        states = {
            r: _req(r, n, seed=i + 1)
            for i, (r, n) in enumerate(zip(names, lens, strict=True))
        }
        b = _batch(monkeypatch, on, n=2)
        return _cycle(b, states, groups, calls=11, resume_at=resume_at), states

    off, s_off = run(False)
    on, s_on = run(True)
    assert len(off) == len(on) == 11
    for a, c in zip(off, on, strict=True):
        _same(a, c)
    for r in names:
        assert not hasattr(s_off[r], ib.BLOCK_ARRAY_ATTR)
        kept = getattr(s_on[r], ib.BLOCK_ARRAY_ATTR)
        for (src, arr), ids in zip(kept, s_on[r].block_ids, strict=True):
            assert src is ids and arr.dtype == np.int32
            np.testing.assert_array_equal(arr, np.asarray(ids, dtype=np.int32))


def test_a_readd_reuses_the_arrays(monkeypatch):
    b = _batch(monkeypatch, True, n=4)
    s = _req("a", 2500, seed=7)
    b.add_request(s)
    first = [arr for _, arr in getattr(s, ib.BLOCK_ARRAY_ATTR)]
    for _ in range(3):
        i = b.remove_request("a")
        b.add_request(s, i)
    assert all(
        arr is f
        for (_, arr), f in zip(getattr(s, ib.BLOCK_ARRAY_ATTR), first, strict=True)
    )


def test_a_replaced_list_rebuilds_its_array(monkeypatch):
    b = _batch(monkeypatch, True, n=2)
    s = _req("a", 100, seed=3)
    b.add_request(s)
    b.remove_request("a")
    s.block_ids = (
        [5, 6],
        [8],
    )  # the same lengths would not be enough: identity decides
    b.add_request(s, 0)
    bts = b.block_table.block_tables
    np.testing.assert_array_equal(bts[0].get_numpy_array()[0, :2], [5, 6])
    np.testing.assert_array_equal(bts[1].get_numpy_array()[0, :1], [8])
    assert (
        int(bts[0].num_blocks_per_row[0]) == 2
        and int(bts[1].num_blocks_per_row[0]) == 1
    )


def test_off_is_the_stock_path(monkeypatch):
    b = _batch(monkeypatch, False, n=2)
    assert b.block_array is False
    s = _req("a", 50, seed=5)
    b.add_request(s)
    assert not hasattr(s, ib.BLOCK_ARRAY_ATTR)


def test_hybrid_blocks_keep_the_stock_path(monkeypatch):
    b = _batch(monkeypatch, True, n=2, blocks=(32, 32), kernel=(16, 32))
    assert b.block_array is False
    s = _req("a", 50, seed=5)
    b.add_request(s)
    assert not hasattr(s, ib.BLOCK_ARRAY_ATTR)
