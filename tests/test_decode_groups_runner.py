# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_DECODE_GROUPS in the runner: a decode step drains no pending step
and is submitted deferred, four in flight; a prefill step drains them all first
and hands the model each row's group; a scheduled request still in flight is
drained.
Imports the runner (and so ttnn); no device is opened."""

import threading
from collections import deque
from types import SimpleNamespace

from vllm_tt_plugin import decode_groups
from vllm_tt_plugin.model_runner import TTModelRunner


class _Step:
    def __init__(self, req_ids, log):
        self._context = SimpleNamespace(req_ids=list(req_ids))
        self.resolved, self.log = False, log

    def is_resolved(self):
        return self.resolved

    def ensure_finalized(self):
        if not self.resolved:
            self.resolved = True
            self.log.append(("readback", tuple(self._context.req_ids)))


class _Controller:
    def __init__(self, runner, log):
        self.runner, self.log = runner, log

    def apply_ready_completed_decode_steps(self):
        self.log.append("apply")

    def wait_for_all_pending_async_steps(self):
        self.log.append("drain")
        for step in list(self.runner._pending_async_steps):
            step.ensure_finalized()

    def submit_async_non_dp_decode(self, model_input, *, steady_decode_fast_path):
        assert steady_decode_fast_path is False
        step = _Step(model_input.req_ids, self.log)
        self.runner._pending_async_steps.append(step)
        self.log.append(("submit", tuple(model_input.req_ids)))
        return step


def _runner(log):
    r = TTModelRunner.__new__(TTModelRunner)
    r.decode_groups = 4
    r._prefill_decode_groups = None
    r._steady_decode_lock = threading.Lock()
    r._pending_async_steps = deque()
    r._pending_samples = deque()
    r.async_decode = _Controller(r, log)
    r.requests = {}
    r.input_batch = SimpleNamespace(req_ids=[], num_reqs=0)

    def build(scheduler_output, grammar_output, drain_on_layout_change=True):
        assert drain_on_layout_change is False
        ids = list(scheduler_output.num_scheduled_tokens)
        r.input_batch = SimpleNamespace(req_ids=ids, num_reqs=len(ids))
        prompt = bool(scheduler_output.scheduled_new_reqs)
        lens = [1028] * len(ids) if prompt else None
        return SimpleNamespace(req_ids=ids, prompt_lens=lens)

    def forward(model_input):
        groups = tuple(r._prefill_decode_groups)
        log.append(("prefill", tuple(model_input.req_ids), groups))
        return None

    r.build_model_input = build
    r._forward_with_model_input = forward
    return r


def _out(ids, new=False, groups=None):
    cached = SimpleNamespace(
        resumed_req_ids=set(),
        req_ids=[] if new else list(ids),
        num_computed_tokens=[2000] * (0 if new else len(ids)),
    )
    out = SimpleNamespace(
        num_scheduled_tokens={i: 1 for i in ids},
        scheduled_new_reqs=[SimpleNamespace(req_id=i) for i in ids] if new else [],
        scheduled_cached_reqs=cached,
    )
    if groups is not None:
        setattr(out, decode_groups.OUTPUT_ATTR, groups)
    return out


def test_decode_steps_stay_in_flight_and_a_prefill_drains_them():
    log = []
    r = _runner(log)
    groups = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 0}
    for ids in (["a"], ["b"], ["c"], ["d"]):
        for i in ids:
            r.requests[i] = SimpleNamespace(prompt_token_ids=[1] * 1028)
        assert r.execute_model(_out(ids)) is None
    assert "drain" not in log
    submits = [x for x in log if isinstance(x, tuple)]
    assert submits == [("submit", (i,)) for i in "abcd"]
    assert len(r._pending_samples) == 4
    log.clear()
    assert r.execute_model(_out(["e"], new=True, groups=groups)) is None
    assert log[:2] == ["apply", "drain"]
    readbacks = [x for x in log if isinstance(x, tuple) and x[0] == "readback"]
    assert readbacks == [("readback", (i,)) for i in "abcd"]
    assert log[-1] == ("prefill", ("e",), (0,))
    assert r._prefill_decode_groups is None


def test_a_scheduled_request_in_flight_is_drained_first():
    log = []
    r = _runner(log)
    r.requests["a"] = SimpleNamespace(prompt_token_ids=[1] * 1028)
    r.execute_model(_out(["a"]))
    log.clear()
    r.execute_model(_out(["a"]))
    assert log[:2] == ["apply", "drain"] and ("readback", ("a",)) in log
