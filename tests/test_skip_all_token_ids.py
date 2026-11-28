# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_SKIP_ALL_TOKEN_IDS: the scheduler output carries no copy of a
running request's token ids.
The base's ``_make_cached_request_data``
is run for real on stand-in requests; every field but ``all_token_ids`` is the
same with the switch on and off, a resumed request is still copied, and the
scheduler's record of the previous step is left as it was. CPU only: no ttnn."""

from types import SimpleNamespace

import pytest
from vllm.v1.utils import ConstantList

from vllm_tt_plugin import scheduler as sched
from vllm_tt_plugin.scheduler import (
    KNOWN_SCHED_FLAGS,
    SKIP_ALL_TOKEN_IDS_ENV,
    TTScheduler,
    check_sched_flags,
    skip_all_token_ids_enabled,
)


class _Blocks:
    def __init__(self, ids):
        self.ids = ids

    def get_block_ids(self, allow_none=False):
        return self.ids


def _req(rid, n):
    return SimpleNamespace(
        request_id=rid,
        all_token_ids=ConstantList(list(range(n))),
        num_computed_tokens=n - 1,
        num_output_tokens=3,
        num_output_placeholders=1,
    )


def _scheduler(skip, prev=()):
    s = TTScheduler.__new__(TTScheduler)
    s.use_pp = False
    s.use_v2_model_runner = False
    s.scheduler_config = SimpleNamespace(async_scheduling=True)
    s.prev_step_scheduled_req_ids = set(prev)
    if skip is not None:
        s._skip_all_token_ids = skip
    return s


def _call(s, running, resumed=()):
    reqs = list(running) + list(resumed)
    return s._make_cached_request_data(
        list(running),
        list(resumed),
        {r.request_id: 1 for r in reqs},
        {},
        {r.request_id: _Blocks(([7],)) for r in reqs},
    )


def _fields(out):
    return (
        out.req_ids,
        out.resumed_req_ids,
        out.new_token_ids,
        out.new_block_ids,
        out.num_computed_tokens,
        out.num_output_tokens,
    )


# --- the flag --------------------------------------------------------------------


def test_flag_parse():
    assert skip_all_token_ids_enabled({}) is False
    assert skip_all_token_ids_enabled({SKIP_ALL_TOKEN_IDS_ENV: ""}) is False
    assert skip_all_token_ids_enabled({SKIP_ALL_TOKEN_IDS_ENV: "1"}) is True
    for bad in ("0", "yes", "2"):
        with pytest.raises(ValueError, match=SKIP_ALL_TOKEN_IDS_ENV):
            skip_all_token_ids_enabled({SKIP_ALL_TOKEN_IDS_ENV: bad})


def test_flag_is_known():
    assert SKIP_ALL_TOKEN_IDS_ENV in KNOWN_SCHED_FLAGS
    check_sched_flags({SKIP_ALL_TOKEN_IDS_ENV: "1"})


# --- the scheduler output ----------------------------------------------------------


def test_off_copies_every_rotated_request():
    """The base's rule, which the decode groups make every request's: a request
    not scheduled the step before is copied."""
    running = [_req(f"r{i}", 50 + i) for i in range(8)]
    out = _call(_scheduler(False, prev=[f"q{i}" for i in range(8)]), running)
    assert set(out.all_token_ids) == {r.request_id for r in running}
    for r in running:
        assert out.all_token_ids[r.request_id] == list(r.all_token_ids)
        assert out.all_token_ids[r.request_id] is not r.all_token_ids._x


def test_unset_attribute_is_off():
    """A scheduler built without ``__init__`` (as the other tests build them)
    behaves as the base."""
    running = [_req("r0", 10)]
    assert set(_call(_scheduler(None), running).all_token_ids) == {"r0"}


def test_on_copies_no_running_request_and_keeps_every_other_field():
    running = [_req(f"r{i}", 50 + i) for i in range(8)]
    prev = [f"q{i}" for i in range(8)]
    off = _call(_scheduler(False, prev=prev), running)
    s = _scheduler(True, prev=prev)
    on = _call(s, running)
    assert on.all_token_ids == {}
    assert _fields(on) == _fields(off)


def test_on_still_copies_a_resumed_request():
    running = [_req("r0", 20), _req("r1", 21)]
    resumed = [_req("p0", 30)]
    off = _call(_scheduler(False), running, resumed)
    on = _call(_scheduler(True), running, resumed)
    assert set(off.all_token_ids) == {"r0", "r1", "p0"}
    assert set(on.all_token_ids) == {"p0"}
    assert on.all_token_ids["p0"] == list(range(30))
    assert on.resumed_req_ids == off.resumed_req_ids == {"p0"}
    assert _fields(on) == _fields(off)


def test_on_leaves_the_previous_step_record_as_it_was():
    s = _scheduler(True, prev=["q0", "q1"])
    before = s.prev_step_scheduled_req_ids
    _call(s, [_req("r0", 5)])
    assert s.prev_step_scheduled_req_ids is before
    assert s.prev_step_scheduled_req_ids == {"q0", "q1"}


def test_on_restores_the_record_when_the_base_raises(monkeypatch):
    s = _scheduler(True, prev=["q0"])
    before = s.prev_step_scheduled_req_ids

    def boom(self, *args, **kwargs):
        assert "r0" in self.prev_step_scheduled_req_ids
        raise RuntimeError("base failed")

    monkeypatch.setattr(sched.AsyncScheduler, "_make_cached_request_data", boom)
    with pytest.raises(RuntimeError, match="base failed"):
        _call(s, [_req("r0", 5)])
    assert s.prev_step_scheduled_req_ids is before
    assert s.prev_step_scheduled_req_ids == {"q0"}


def test_on_with_no_running_request_is_the_base():
    resumed = [_req("p0", 30)]
    on = _call(_scheduler(True), [], resumed)
    assert set(on.all_token_ids) == {"p0"}
