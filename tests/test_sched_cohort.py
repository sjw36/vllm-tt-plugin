# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_COHORT_FIRST: a cohort's first tokens held until its whole prefill is done, then decoded together, with
admission held while a cohort decodes (sched_cohort).
The policy alone, then the scheduler on a stub of the base scheduler's loop with the prefill
wave's admission (every waiting prompt whole, up to max_num_seqs) and the four decode groups. CPU only: no ttnn."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm_tt_plugin import sched_cohort
from vllm_tt_plugin.decode_groups import DecodeGroupPolicy
from vllm_tt_plugin.sched_cohort import CohortPolicy, parse
from vllm_tt_plugin.scheduler import (
    KNOWN_SCHED_FLAGS,
    TTScheduler,
    TTSchedulingMode,
    check_sched_flags,
)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# --- the flag ----------------------------------------------------------------------------------------------------


def test_flag_is_known_and_parsed():
    assert "TT_SCHED_COHORT_FIRST" in KNOWN_SCHED_FLAGS
    check_sched_flags({"TT_SCHED_COHORT_FIRST": "all"})
    assert parse({}) is None and parse({"TT_SCHED_COHORT_FIRST": ""}) is None
    assert parse({"TT_SCHED_COHORT_FIRST": "0"}) is None
    assert (
        parse({"TT_SCHED_COHORT_FIRST": "all"}) == sched_cohort.DEFAULT_WAIT_S == 600.0
    )
    assert parse({"TT_SCHED_COHORT_FIRST": "all,wait=30"}) == 30.0
    assert parse({"TT_SCHED_COHORT_FIRST": "all, wait=0"}) == 0.0
    for bad in ("1", "yes", "all,wait=", "all,wait=-1", "all,k=8", "8"):
        with pytest.raises(ValueError, match="TT_SCHED_COHORT_FIRST"):
            parse({"TT_SCHED_COHORT_FIRST": bad})
    assert CohortPolicy.from_env(max_num_seqs=32, environ={}) is None
    p = CohortPolicy.from_env(max_num_seqs=32, environ={"TT_SCHED_COHORT_FIRST": "all"})
    assert (
        p is not None
        and p.cap == 32
        and "cohort up to 32" in p.describe()
        and "600 s" in p.describe()
    )


# --- the policy alone --------------------------------------------------------------------------------------------


def _admit(p, *ids):
    p.observe(
        SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=i) for i in ids])
    )


def _out(*ids, finished=()):
    return {
        0: EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=i,
                    new_token_ids=[7],
                    finish_reason=FinishReason.LENGTH if i in finished else None,
                )
                for i in ids
            ]
        )
    }


def _ids(outputs):
    return [o.request_id for eco in outputs.values() for o in eco.outputs]


def test_a_cohort_of_one_is_released_in_the_step_its_token_arrives():
    p = CohortPolicy(32)
    _admit(p, "a")
    outs = _out("a")
    rec = p.intercept(outs, can_join=False)
    assert _ids(outs) == ["a"] and rec["members"] == 1 and rec["reason"] == "closed"
    assert p.decoding == {"a"} and not p.open and not p.held


def test_first_tokens_held_until_the_last_member_and_released_in_order():
    clock = Clock()
    p = CohortPolicy(32, clock=clock)
    _admit(p, "a")
    _admit(p, "b", "c")  # the next call admitted before the first call's output
    o1 = _out("a")
    assert (
        p.intercept(o1, can_join=False) is None and _ids(o1) == []
    )  # b and c still to come
    assert p.hidden() == {"a", "b", "c"}
    clock.t = 2.0
    o2 = _out("c", "b")
    rec = p.intercept(o2, can_join=False)
    assert _ids(o2) == ["a", "c", "b"]  # in the order the tokens arrived
    assert (
        rec["outputs"] == 3
        and rec["held_max_s"] == 2.0
        and rec["held_mean_s"] == pytest.approx(2.0 / 3)
    )
    assert p.decoding == {"a", "b", "c"} and p.hidden() == set()


def test_a_waiting_request_that_can_still_join_keeps_the_cohort_open():
    p = CohortPolicy(32)
    _admit(p, "a")
    o = _out("a")
    assert (
        p.intercept(o, can_join=True) is None and _ids(o) == []
    )  # arrivals waiting: they join first
    _admit(p, "b")
    o = _out("b")
    assert p.intercept(o, can_join=False)["outputs"] == 2 and _ids(o) == ["a", "b"]


def test_a_member_finishing_or_freed_while_held():
    p = CohortPolicy(32)
    _admit(p, "a", "b", "c")
    o = _out(
        "a", "b", finished=("b",)
    )  # b's first token is its last: it leaves at once, a stays held
    assert p.intercept(o, can_join=False) is None and _ids(o) == ["b"]
    p.drop("b")  # freed by the scheduler
    p.drop("a")  # aborted while held: its held output goes with it
    assert not p.held and p.open == {"c": None}
    o = _out("c")
    assert p.intercept(o, can_join=False)["outputs"] == 1 and _ids(o) == ["c"]


def test_stuck_and_timeout_release_what_is_held():
    clock = Clock()
    p = CohortPolicy(32, wait_s=10, clock=clock)
    _admit(p, "a")
    o = _out("a")
    assert p.intercept(o, can_join=True) is None
    p.stuck = True  # a prefill step admitted nothing
    assert p.intercept(o := _out(), can_join=True)["reason"] == "stuck" and _ids(o) == [
        "a"
    ]
    _admit(p, "b", "c")
    p.intercept(_out("b"), can_join=False)  # c's first token not yet in
    clock.t = 11.0
    o = _out()
    rec = p.intercept(o, can_join=False)
    assert rec["reason"] == "timeout" and _ids(o) == ["b"] and p.open == {"c": None}
    assert p.decoding == {"a", "b"}


def test_held_admission_and_its_bound():
    clock = Clock()
    p = CohortPolicy(32, wait_s=10, clock=clock)
    assert not p.admission_held(
        waiting=True, partial_in_progress=False
    )  # nothing decoding
    p.decoding = {"a"}
    assert p.admission_held(waiting=True, partial_in_progress=False)
    assert not p.admission_open()
    assert not p.admission_held(waiting=False, partial_in_progress=False)
    assert not p.admission_held(waiting=True, partial_in_progress=True)
    clock.t = 10.5
    assert (
        not p.admission_held(waiting=True, partial_in_progress=False)
        and p.admission_open()
    )
    p.decoding = set()
    clock.t = 12.0
    assert (
        not p.admission_held(waiting=True, partial_in_progress=False)
        and p.admission_held_s == 12.0
    )
    nolimit = CohortPolicy(32, wait_s=0, clock=clock)
    nolimit.decoding = {"a"}
    clock.t = 1e9
    assert nolimit.admission_held(waiting=True, partial_in_progress=False)


# --- the scheduler on a stub of the base loop --------------------------------------------------------------------

PROMPT = 1028


def _req(rid, max_tokens=4):
    return SimpleNamespace(
        request_id=rid,
        num_prompt_tokens=PROMPT,
        num_tokens=PROMPT,
        num_computed_tokens=0,
        is_prefill_chunk=False,
        num_output_placeholders=0,
        num_output_tokens=0,
        max_tokens=max_tokens,
    )


def _base_schedule(self, throttle_prefills=False):
    """The base loop as the TT scheduler leaves it visible: admit every waiting prompt whole while a slot is free (the
    wave's admission), else one decode row for every visible running request."""
    out = SchedulerOutput.make_empty()
    rows, new = {}, []
    while self.waiting and len(self.running) < self.max_num_running_reqs:
        r = self.waiting.pop_request()
        r.num_computed_tokens = r.num_prompt_tokens
        self.running.append(r)
        rows[r.request_id] = r.num_prompt_tokens
        new.append(SimpleNamespace(req_id=r.request_id))
    if not rows:
        for r in self.running:
            r.num_computed_tokens += 1
            rows[r.request_id] = 1
    out.num_scheduled_tokens = rows
    out.total_num_scheduled_tokens = sum(rows.values())
    out.scheduled_new_reqs = new
    return out


def _base_update(self, scheduler_output, model_runner_output):
    """One token a scheduled row; a request finishes at its max_tokens and is freed."""
    outs = []
    for rid in scheduler_output.num_scheduled_tokens:
        r = self.requests[rid]
        r.num_output_tokens += 1
        done = r.num_output_tokens >= r.max_tokens
        outs.append(
            EngineCoreOutput(
                request_id=rid,
                new_token_ids=[r.num_output_tokens],
                finish_reason=FinishReason.LENGTH if done else None,
            )
        )
        if done:
            self.running.remove(r)
            self._free_request(r)
    return {0: EngineCoreOutputs(outputs=outs)} if outs else {}


@pytest.fixture
def base(monkeypatch):
    monkeypatch.setattr(AsyncScheduler, "schedule", _base_schedule)
    monkeypatch.setattr(AsyncScheduler, "update_from_output", _base_update)
    monkeypatch.setattr(
        AsyncScheduler, "_free_request", lambda self, request, *a, **k: None
    )


def _scheduler(cohort=True, cap=32):
    s = TTScheduler.__new__(TTScheduler)
    s.policy = SchedulingPolicy.FCFS
    s.waiting = create_request_queue(s.policy)
    s.skipped_waiting = create_request_queue(s.policy)
    s.running = []
    s.requests = {}
    s.max_num_running_reqs = cap
    s.max_num_scheduled_tokens = 266240
    s._forced_mode = TTSchedulingMode.DEFAULT
    s._aligned_chunks = True
    s._interleave = None
    s._wave_admit = cap
    s._groups = DecodeGroupPolicy(4, cap // 4)
    s._cohort = CohortPolicy(cap, wait_s=0) if cohort else None
    return s


def _arrive(s, *reqs):
    for r in reqs:
        s.requests[r.request_id] = r
        s.waiting.add_request(r)


def _step(s):
    """One synchronous engine step (a batch queue of depth one): schedule, then the step's outputs. Returns the
    step's kind ('P<n>' a prefill of n prompts, 'D' + the decoded ids, '-' empty) and the ids the client got."""
    out = s.schedule()
    rows = out.num_scheduled_tokens
    if not rows:
        kind = "-"
    elif out.scheduled_new_reqs:
        kind = f"P{len(rows)}"
    else:
        kind = "D" + ",".join(sorted(rows))
    got = _ids(s.update_from_output(out, None))
    return kind, got


def _burst(s, cohort_arrivals):
    """The first prompt alone, the rest arriving while its call runs (AIPerf's burst): the first call's output is
    returned only after they are queued."""
    _arrive(s, _req("a"))
    out = s.schedule()
    _arrive(s, *[_req(f"b{i}") for i in range(cohort_arrivals)])
    return _ids(s.update_from_output(out, None))


def test_unset_each_call_returns_its_first_tokens(base):
    s = _scheduler(cohort=False)
    assert _burst(s, 3) == ["a"]  # the first token leaves with its call
    assert _step(s) == ("P3", ["b0", "b1", "b2"])


def test_on_the_cohort_takes_its_first_tokens_together_and_then_decodes(base):
    s = _scheduler()
    assert _burst(s, 3) == []  # held: three more are waiting and join
    assert s._cohort.hidden() == {"a"}
    kind, got = _step(s)
    assert kind == "P3" and got == [
        "a",
        "b0",
        "b1",
        "b2",
    ]  # all four first tokens in one step's outputs
    assert s._cohort.decoding == {"a", "b0", "b1", "b2"} and not s._cohort.open
    assert s._cohort.releases[-1]["reason"] == "closed"
    kinds = [_step(s)[0] for _ in range(4)]
    assert sorted(kinds) == [
        "Da",
        "Db0",
        "Db1",
        "Db2",
    ]  # one group a step, every member


def test_no_member_decodes_before_the_release(base):
    s = _scheduler()
    _arrive(s, _req("a"), _req("b"))
    first = s.schedule()  # the call for a and b, its output not yet back
    assert first.total_num_scheduled_tokens == 2 * PROMPT
    out = (
        s.schedule()
    )  # nothing waits and the members are held: an empty step, never a decode of a or b
    assert out.total_num_scheduled_tokens == 0
    assert _ids(s.update_from_output(first, None)) == ["a", "b"]
    assert _step(s)[0].startswith("D")


def test_admission_is_held_while_the_cohort_decodes(base):
    s = _scheduler()
    first = [_req(f"a{i}", max_tokens=3) for i in range(4)]
    _arrive(s, *first)
    assert _step(s) == ("P4", ["a0", "a1", "a2", "a3"])
    kinds = []
    for _ in range(3):
        kinds.append(_step(s)[0])
    late = _req("n0")
    _arrive(s, late)  # a replacement arrives while the cohort decodes
    while s._cohort.decoding:
        kind, _ = _step(s)
        assert not kind.startswith("P"), kind  # never a prefill while a member decodes
        kinds.append(kind)
    assert _step(s) == (
        "P1",
        ["n0"],
    )  # admitted once the last member finished: a cohort of one, released at once


def test_unset_admits_a_replacement_between_decode_steps(base):
    s = _scheduler(cohort=False)
    _arrive(s, *[_req(f"a{i}", max_tokens=3) for i in range(4)])
    _step(s)
    _step(s)
    _arrive(s, _req("n0"))
    assert _step(s)[0] == "P1"  # the stock prefill-first path


def test_a_full_cohort_closes_at_max_num_seqs(base):
    s = _scheduler(cap=8)
    _arrive(s, *[_req(f"a{i}") for i in range(10)])  # two more than fit
    kind, got = _step(s)
    assert kind == "P8" and len(got) == 8  # full: released though two wait
    assert len(s.waiting) == 2 and s._cohort.decoding == set(got)


def test_c1_sequence_is_unchanged(base):
    on, off = _scheduler(), _scheduler(cohort=False)
    traces = []
    for s in (on, off):
        t = []
        for k in range(3):
            _arrive(s, _req(f"r{k}", max_tokens=3))
            for _ in range(4):
                t.append(_step(s))
        traces.append(t)
    assert traces[0] == traces[1]
    assert [r["members"] for r in on._cohort.releases] == [1, 1, 1]
