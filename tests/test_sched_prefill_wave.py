# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_SCHED_PREFILL_WAVE: an aligned-chunk prefill step admits up to n whole
prompts that fit the token budget together; unset, one, as before."""

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

from vllm_tt_plugin.scheduler import (
    KNOWN_SCHED_FLAGS,
    TTScheduler,
    TTSchedulingMode,
    check_sched_flags,
    prefill_wave_admit,
)


def _request(tokens, computed=0):
    return SimpleNamespace(
        num_tokens=tokens, num_computed_tokens=computed, is_prefill_chunk=False
    )


def _scheduler(waiting, *, admit, budget=266240, running=()):
    scheduler = TTScheduler.__new__(TTScheduler)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(scheduler.policy)
    for n in waiting:
        scheduler.waiting.add_request(_request(n))
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    scheduler.running = list(running)
    scheduler.max_num_running_reqs = 32
    scheduler.max_num_scheduled_tokens = budget
    scheduler._forced_mode = TTSchedulingMode.PREFILL_ONLY
    scheduler._aligned_chunks = True
    scheduler._interleave = None
    scheduler._wave_admit = admit
    return scheduler


def _admitted(monkeypatch, scheduler):
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["max_num_running_reqs"] = self.max_num_running_reqs
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)
    scheduler.schedule()
    assert scheduler.max_num_running_reqs == 32  # restored after the step
    return seen["max_num_running_reqs"]


def test_unset_admits_one(monkeypatch):
    assert _admitted(monkeypatch, _scheduler([1031] * 32, admit=None)) == 1


def test_wave_admits_every_whole_prompt_that_fits(monkeypatch):
    assert _admitted(monkeypatch, _scheduler([1031] * 32, admit=32)) == 32
    assert (
        _admitted(monkeypatch, _scheduler([8199] * 32, admit=32)) == 32
    )  # 262,368 <= 266,240
    assert (
        _admitted(monkeypatch, _scheduler([16391] * 32, admit=32)) == 16
    )  # the 17th would be split


def test_wave_is_capped_and_never_below_one(monkeypatch):
    assert _admitted(monkeypatch, _scheduler([1031] * 32, admit=8)) == 8
    assert (
        _admitted(monkeypatch, _scheduler([300000], admit=32)) == 1
    )  # longer than the budget: chunked as before


def test_wave_counts_the_hidden_decodes(monkeypatch):
    decodes = [
        SimpleNamespace(is_prefill_chunk=False, request_id=f"d{i}") for i in range(30)
    ]
    assert (
        _admitted(monkeypatch, _scheduler([1031] * 32, admit=32, running=decodes)) == 2
    )


def test_flag_is_known_and_parsed():
    assert "TT_SCHED_PREFILL_WAVE" in KNOWN_SCHED_FLAGS
    check_sched_flags({"TT_SCHED_PREFILL_WAVE": "32"})
    assert prefill_wave_admit({}) is None
    assert prefill_wave_admit({"TT_SCHED_PREFILL_WAVE": "32"}) == 32
    with pytest.raises(ValueError):
        prefill_wave_admit({"TT_SCHED_PREFILL_WAVE": "0"})
