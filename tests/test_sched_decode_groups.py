# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_DECODE_GROUPS: fixed decode groups, one a decode step, never one in
flight; the engine's batch queue at the groups' depth. CPU only: no ttnn."""

from types import SimpleNamespace

import pytest
from vllm.config import VllmConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

from vllm_tt_plugin import decode_groups
from vllm_tt_plugin.decode_groups import DecodeGroupPolicy
from vllm_tt_plugin.scheduler import (
    KNOWN_SCHED_FLAGS,
    TTScheduler,
    TTSchedulingMode,
    check_sched_flags,
)


def _req(rid, placeholders=0, partial=False):
    return SimpleNamespace(
        request_id=rid, num_output_placeholders=placeholders, is_prefill_chunk=partial
    )


def _output(new=(), resumed=(), preempted=()):
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=r) for r in new],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set(resumed)),
        preempted_req_ids=set(preempted),
    )


# --- the flag and the queue depth ----------------------------------------------


def test_flag_is_known_and_parsed():
    assert "TT_SCHED_DECODE_GROUPS" in KNOWN_SCHED_FLAGS
    check_sched_flags({"TT_SCHED_DECODE_GROUPS": "4"})
    assert decode_groups.value({}) is None
    assert decode_groups.value({"TT_SCHED_DECODE_GROUPS": ""}) is None
    assert decode_groups.value({"TT_SCHED_DECODE_GROUPS": "4"}) == 4
    for bad in ("1", "0", "x"):
        with pytest.raises(ValueError):
            decode_groups.value({"TT_SCHED_DECODE_GROUPS": bad})
    assert DecodeGroupPolicy.from_env(max_num_seqs=32, environ={}) is None
    with pytest.raises(ValueError):
        DecodeGroupPolicy.from_env(
            max_num_seqs=30, environ={"TT_SCHED_DECODE_GROUPS": "4"}
        )


def _config(async_scheduling, pp=1):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        use_v2_model_runner=False,
    )


def test_install_sets_the_queue_depth_under_async_scheduling():
    prop = VllmConfig.__dict__["max_concurrent_batches"]
    # vLLM 0.24's own
    assert prop.fget(_config(True)) == 2 and prop.fget(_config(False)) == 1
    try:
        decode_groups.install({})  # unset: nothing installed
        assert VllmConfig.__dict__["max_concurrent_batches"] is prop
        decode_groups.install({"TT_SCHED_DECODE_GROUPS": "4"})
        depth = VllmConfig.__dict__["max_concurrent_batches"].fget
        assert depth(_config(True)) == 4
        assert depth(_config(False)) == 1  # no async scheduling: the stock depth
        decode_groups.install({"TT_SCHED_DECODE_GROUPS": "4"})  # idempotent
        assert VllmConfig.__dict__["max_concurrent_batches"].fget(_config(True)) == 4
    finally:
        decode_groups.uninstall()
    assert VllmConfig.__dict__["max_concurrent_batches"] is prop


# --- the policy ----------------------------------------------------------------


def test_admission_is_least_loaded_and_capped():
    p = DecodeGroupPolicy(4, 8)
    p.observe(_output(new=[f"r{i}" for i in range(32)]))
    assert [p.of[f"r{i}"] for i in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert p.load() == [8, 8, 8, 8]
    p.drop("r5")  # group 1 has room again
    assert p.assign("n0") == 1
    assert p.assign("n0") == 1  # kept


def test_turn_order_and_never_in_flight():
    p = DecodeGroupPolicy(4, 8)
    reqs = [_req(f"r{i}") for i in range(16)]
    p.observe(_output(new=[r.request_id for r in reqs]))
    seen = []
    for _ in range(4):
        group = p.pick(reqs)
        assert {p.of[r.request_id] for r in group} == {len(seen)}
        for r in group:
            r.num_output_placeholders = 1  # scheduled: in flight until its output
        seen.append(len(group))
    assert seen == [4, 4, 4, 4]
    assert p.pick(reqs) == []  # all four in flight: an empty step
    for r in reqs:
        if p.of[r.request_id] == 2:
            r.num_output_placeholders = 0  # group 2's output popped
    assert {p.of[r.request_id] for r in p.pick(reqs)} == {2}


def test_a_group_with_one_member_in_flight_or_mid_prefill_waits():
    p = DecodeGroupPolicy(4, 8)
    a, b, c = _req("a"), _req("b"), _req("c")
    p.observe(_output(new=["a", "b", "c"]))  # groups 0, 1, 2
    d = _req("d", placeholders=1)  # its prefill's output not yet popped
    p.observe(_output(new=["d"]))  # group 3
    e = _req("e")
    p.of["e"] = 0
    a.num_output_placeholders = 0
    e.is_prefill_chunk = True
    assert p.pick([a, b, c, d, e]) == [b]
    b.num_output_placeholders = 1
    assert p.pick([a, b, c, d, e]) == [c]
    c.num_output_placeholders = 1
    # 3: d in flight; 0: e mid-prefill; 1, 2 in flight
    assert p.pick([a, b, c, d, e]) == []
    e.is_prefill_chunk = False
    assert {p.of[r.request_id] for r in p.pick([a, b, c, d, e])} == {0}


def test_completion_and_preemption_free_the_group():
    p = DecodeGroupPolicy(4, 2)
    p.observe(_output(new=[f"r{i}" for i in range(8)]))
    assert p.load() == [2, 2, 2, 2]
    p.drop("r6")  # finished (TTScheduler._free_request)
    out = _output(new=["n0"], preempted=["r1"])
    p.observe(out)  # the preempted leave first, then the new are admitted
    assert p.of["n0"] == 1 and "r1" not in p.of
    assert getattr(out, decode_groups.OUTPUT_ATTR) == p.of
    p.observe(_output(resumed=["r1"]))  # a resume is a new admission
    assert p.of["r1"] == 2


# --- the scheduler -------------------------------------------------------------


def _scheduler(running, waiting=0):
    s = TTScheduler.__new__(TTScheduler)
    s.policy = SchedulingPolicy.FCFS
    s.waiting = create_request_queue(s.policy)
    for _ in range(waiting):
        s.waiting.add_request(object())
    s.skipped_waiting = create_request_queue(s.policy)
    s.running = list(running)
    s.max_num_running_reqs = 32
    s._forced_mode = TTSchedulingMode.DEFAULT
    s._aligned_chunks = True
    s._interleave = None
    s._groups = DecodeGroupPolicy(4, 8)
    return s


def test_decode_step_sees_one_group_and_keeps_the_running_order(monkeypatch):
    reqs = [_req(f"r{i}") for i in range(12)]
    s = _scheduler(reqs)
    s._groups.observe(_output(new=[r.request_id for r in reqs]))
    seen = []

    def fake_base_schedule(self, throttle_prefills=False):
        seen.append([r.request_id for r in self.running])
        assert not self.waiting and not self.skipped_waiting
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)
    out = s.schedule()
    assert seen == [["r0", "r4", "r8"]]
    assert s.running == reqs  # restored, in order
    assert getattr(out, decode_groups.OUTPUT_ATTR)["r5"] == 1
    for r in reqs[0::4]:
        r.num_output_placeholders = 1
    s.schedule()
    assert seen[-1] == ["r1", "r5", "r9"]


def test_no_ready_group_is_an_empty_decode_step(monkeypatch):
    reqs = [_req(f"r{i}", placeholders=1) for i in range(4)]
    s = _scheduler(reqs)
    seen = []

    def fake_base_schedule(self, throttle_prefills=False):
        seen.append(list(self.running))
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)
    out = s.schedule()
    assert seen == [[]] and out.total_num_scheduled_tokens == 0
    assert s.running == reqs


def test_waiting_requests_take_a_prefill_step(monkeypatch):
    reqs = [_req(f"r{i}") for i in range(4)]
    s = _scheduler(reqs, waiting=2)
    called = []

    def prefill():
        called.append("prefill")
        return SchedulerOutput.make_empty()

    def base(self, throttle_prefills=False):
        called.append(len(self.running))
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(s, "_schedule_prefill_only", prefill)
    monkeypatch.setattr(AsyncScheduler, "schedule", base)
    s.schedule()
    # the prefill first; it scheduled nothing here, so the stock fallback decodes one
    # group
    assert called == ["prefill", 1]
