# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_PROMPT_ARRAY in the persistent batch: each request's prompt ids are
kept as an int32 array on its CachedRequestState and a re-add copies the array
instead. The batch's rows are the same with the
switch on and off through the decode groups' remove and re-add; no device."""

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils import torch_utils
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import input_batch as ib
from vllm_tt_plugin.input_batch import InputBatch, TTLaneInputBatch
from vllm_tt_plugin.scheduler import KNOWN_SCHED_FLAGS, check_sched_flags

VOCAB = 128
BLOCK = 16
MAX_MODEL_LEN = 4096


@pytest.fixture(autouse=True)
def _no_pinned_memory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)


def _req(req_id, n_prompt, n_out, seed):
    g = np.random.default_rng(seed)
    prompt = [int(x) for x in g.integers(1, VOCAB, n_prompt)]
    out = [int(x) for x in g.integers(1, VOCAB, n_out)]
    blocks = list(range(seed * 1000, seed * 1000 + (n_prompt + n_out) // BLOCK + 1))
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        generator=None,
        block_ids=(blocks,),
        num_computed_tokens=n_prompt + n_out - 1,
        output_token_ids=out,
    )


def _batch(monkeypatch, on, n=8):
    if on:
        monkeypatch.setenv(ib.PROMPT_ARRAY_ENV, "1")
    else:
        monkeypatch.delenv(ib.PROMPT_ARRAY_ENV, raising=False)
    return InputBatch(
        max_num_reqs=n,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        kernel_block_sizes=[BLOCK],
    )


def _rows(b):
    """Everything the runner reads from the batch's live rows."""
    n = b.num_reqs
    return (
        list(b.req_ids[:n]),
        b.token_ids_cpu[:n].copy(),
        b.num_tokens[:n].copy(),
        b.num_prompt_tokens[:n].copy(),
        b.num_computed_tokens_cpu[:n].copy(),
        b.block_table[0].get_numpy_array()[:n].copy(),
    )


def _same(a, b):
    assert a[0] == b[0]
    for x, y in zip(a[1:], b[1:]):
        np.testing.assert_array_equal(x, y)


def _groups_cycle(b, states, groups, calls):
    """The runner's _update_states under TT_SCHED_DECODE_GROUPS: each call
    removes the previous group (unscheduled) and adds this call's group into the
    freed rows, smallest first."""
    snapshots = []
    current: list[str] = []
    for call in range(calls):
        group = groups[call % len(groups)]
        removed = [b.remove_request(r) for r in current]
        removed = sorted([i for i in removed if i is not None], reverse=True)
        for r in group:
            b.add_request(states[r], removed.pop() if removed else None)
        if removed:
            b.condense(removed)
        current = list(group)
        snapshots.append(_rows(b))
    return snapshots


def test_switch_parses():
    assert ib.prompt_array_enabled({}) is False
    assert ib.prompt_array_enabled({ib.PROMPT_ARRAY_ENV: ""}) is False
    assert ib.prompt_array_enabled({ib.PROMPT_ARRAY_ENV: "0"}) is False
    assert ib.prompt_array_enabled({ib.PROMPT_ARRAY_ENV: "1"}) is True
    with pytest.raises(ValueError, match="TT_SCHED_PROMPT_ARRAY"):
        ib.prompt_array_enabled({ib.PROMPT_ARRAY_ENV: "yes"})


def test_switch_is_a_known_sched_flag():
    assert ib.PROMPT_ARRAY_ENV in KNOWN_SCHED_FLAGS
    check_sched_flags({ib.PROMPT_ARRAY_ENV: "1", "TT_SCHED_DECODE_GROUPS": "4"})


def test_rows_equal_on_and_off_through_the_groups(monkeypatch):
    names = [f"r{i}" for i in range(8)]
    groups = [names[0:2], names[2:4], names[4:6], names[6:8]]
    lens = [3000, 17, 1024, 2999, 1, 640, 2048, 33]

    def run(on):
        states = {
            r: _req(r, n, 5, seed=i + 1) for i, (r, n) in enumerate(zip(names, lens))
        }
        b = _batch(monkeypatch, on, n=2)
        return _groups_cycle(b, states, groups, calls=9), states

    off, s_off = run(False)
    on, s_on = run(True)
    assert len(off) == len(on) == 9
    for a, c in zip(off, on):
        _same(a, c)
    for r in names:
        assert not hasattr(s_off[r], ib.PROMPT_ARRAY_ATTR)
        arr = getattr(s_on[r], ib.PROMPT_ARRAY_ATTR)
        assert arr.dtype == np.int32
        np.testing.assert_array_equal(
            arr, np.asarray(s_on[r].prompt_token_ids, dtype=np.int32)
        )


def test_a_readd_reuses_the_array(monkeypatch):
    b = _batch(monkeypatch, True, n=4)
    s = _req("a", 2500, 3, seed=7)
    b.add_request(s)
    first = getattr(s, ib.PROMPT_ARRAY_ATTR)
    for _ in range(3):
        i = b.remove_request("a")
        b.add_request(s, i)
    # the same object: made once, at the first add, never converted again
    assert getattr(s, ib.PROMPT_ARRAY_ATTR) is first
    row = b.req_id_to_index["a"]
    np.testing.assert_array_equal(
        b.token_ids_cpu[row, :2500], np.asarray(s.prompt_token_ids)
    )


def test_a_changed_prompt_rebuilds_the_array(monkeypatch):
    b = _batch(monkeypatch, True, n=2)
    s = _req("a", 100, 0, seed=3)
    b.add_request(s)
    old = getattr(s, ib.PROMPT_ARRAY_ATTR)
    b.remove_request("a")
    s.prompt_token_ids = list(s.prompt_token_ids) + [9, 9]
    b.add_request(s, 0)
    new = getattr(s, ib.PROMPT_ARRAY_ATTR)
    assert new is not old and new.shape[0] == 102
    np.testing.assert_array_equal(
        b.token_ids_cpu[0, :102], np.asarray(s.prompt_token_ids)
    )
    assert int(b.num_prompt_tokens[0]) == 102


def test_off_is_the_stock_path(monkeypatch):
    b = _batch(monkeypatch, False, n=2)
    assert b.prompt_array is False
    s = _req("a", 50, 2, seed=5)
    b.add_request(s)
    assert not hasattr(s, ib.PROMPT_ARRAY_ATTR)


def test_lane_batch_takes_the_same_path(monkeypatch):
    monkeypatch.setenv(ib.PROMPT_ARRAY_ENV, "1")
    b = TTLaneInputBatch(
        num_lanes=2,
        per_lane=2,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN * 4,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        kernel_block_sizes=[BLOCK],
    )
    s = _req("a", 777, 1, seed=11)
    b.add_request_to_row(s, 3)
    assert getattr(s, ib.PROMPT_ARRAY_ATTR).shape[0] == 777
    np.testing.assert_array_equal(
        b.token_ids_cpu[3, :777],
        torch.tensor(s.prompt_token_ids, dtype=torch.int32).numpy(),
    )
