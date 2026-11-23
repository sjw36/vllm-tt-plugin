# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Decode groups: ``TT_SCHED_DECODE_GROUPS=<n>``.

A pipelined generator (the DeepSeek-V4.1 PP4 generator's ``TT_V41_PP4_DECODE_GROUPS``)
keeps ``n`` decode groups in
flight, one a pipeline stage: a decode call carries one group, runs one tick and returns
a deferred output that is
resolved ``n - 1`` calls later. Three pieces make vLLM drive it:

* the engine's batch queue at depth ``n``: vLLM's ``EngineCore`` runs
``step_with_batch_queue`` with
  ``VllmConfig.max_concurrent_batches`` futures in flight (its pipeline parallelism's
  mechanism); TT asserts PP = 1,
  so the depth is 1, or 2 under async scheduling. :func:`install` (from the plugin's
  general-plugin entry point, which
  vLLM runs in every process before the engine reads the depth) replaces that property
  with one that returns at
  least ``n`` under async scheduling, as ``detok_prime.install`` replaces the
  detokenizer's stream; vLLM is not
  edited;
* the scheduler (:class:`DecodeGroupPolicy`, used by ``TTScheduler``): a request joins
the least-loaded group at
  admission and keeps it until it is freed or preempted; a decode step schedules exactly
  one group, the first after
  the last scheduled one whose requests are all out of flight (no output placeholder)
  and none mid-prefill; the
  groups ride on the scheduler output (``tt_decode_groups``) to the runner, which hands
  a prefill call each row's
  group;
* the runner (``TTModelRunner``): a decode step drains no pending step; a prefill step
drains them all first.

Unset or empty: nothing is installed and the plugin is unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

ENV = "TT_SCHED_DECODE_GROUPS"
# the scheduler output's attribute: request id -> group
OUTPUT_ATTR = "tt_decode_groups"

_STOCK: Any = None  # VllmConfig.max_concurrent_batches before install


def value(environ: Mapping[str, str] | None = None) -> int | None:
    """The number of groups, or None when unset."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV, "").strip()
    if raw == "":
        return None
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"{ENV}={raw!r}: an integer of at least 2, or unset") from None
    if n < 2:
        raise ValueError(f"{ENV}={raw!r}: at least 2, or unset")
    return n


def install(environ: Mapping[str, str] | None = None) -> None:
    """Under ``TT_SCHED_DECODE_GROUPS=n``: ``VllmConfig.max_concurrent_batches`` returns
    ``max(n, stock)`` when async
    scheduling is on (the stock value otherwise). Idempotent."""
    global _STOCK
    n = value(environ)
    if n is None or _STOCK is not None:
        return
    from vllm.config import VllmConfig

    stock = VllmConfig.__dict__["max_concurrent_batches"]
    assert isinstance(stock, property), type(stock)
    _STOCK = stock

    def max_concurrent_batches(self) -> int:
        depth = stock.fget(self)
        if self.scheduler_config.async_scheduling:
            return max(n, depth)
        return depth

    VllmConfig.max_concurrent_batches = property(max_concurrent_batches)
    logger.info(
        "%s=%d: the engine's batch queue holds %d batches under async scheduling",
        ENV,
        n,
        n,
    )


def uninstall() -> None:
    """Restore the stock property (tests)."""
    global _STOCK
    if _STOCK is None:
        return
    from vllm.config import VllmConfig

    VllmConfig.max_concurrent_batches = _STOCK
    _STOCK = None


class DecodeGroupPolicy:
    """``n`` fixed decode groups of at most ``cap`` requests each."""

    def __init__(self, n: int, cap: int):
        assert n >= 2 and cap >= 1, (n, cap)
        self.n, self.cap = n, cap
        self.of: dict[str, int] = {}  # request id -> group
        # the last group a decode step scheduled; the next looks from (last + 1) % n
        self.last = n - 1
        self.steps = [0] * n  # decode steps scheduled per group

    @classmethod
    def from_env(
        cls, *, max_num_seqs: int, environ: Mapping[str, str] | None = None
    ) -> DecodeGroupPolicy | None:
        n = value(environ)
        if n is None:
            return None
        if max_num_seqs % n:
            raise ValueError(
                f"{ENV}={n}: max_num_seqs {max_num_seqs} does not split into {n} groups"
            )
        return cls(n, max_num_seqs // n)

    def describe(self) -> str:
        return f"{self.n} groups of up to {self.cap} requests, one group a decode step"

    def load(self) -> list[int]:
        load = [0] * self.n
        for g in self.of.values():
            load[g] += 1
        return load

    def assign(self, req_id: str) -> int:
        """The request's group: kept if it has one, else the least-loaded with room
        (ties to the lowest index)."""
        if req_id in self.of:
            return self.of[req_id]
        load = self.load()
        open_ = [g for g in range(self.n) if load[g] < self.cap] or list(range(self.n))
        g = min(open_, key=lambda k: (load[k], k))
        self.of[req_id] = g
        return g

    def drop(self, req_id: str) -> None:
        self.of.pop(req_id, None)

    def pick(self, running: Iterable[Any]) -> list[Any]:
        """The requests of the decode step: the first group, after the last scheduled,
        that has a running request,
        none in flight (``num_output_placeholders``) and none mid-prefill; [] when no
        group is ready."""
        members: list[list[Any]] = [[] for _ in range(self.n)]
        for request in running:
            members[self.assign(request.request_id)].append(request)
        for k in range(1, self.n + 1):
            g = (self.last + k) % self.n
            group = members[g]
            ready = all(
                getattr(r, "num_output_placeholders", 0) == 0 and not r.is_prefill_chunk
                for r in group
            )
            if group and ready:
                self.last = g
                self.steps[g] += 1
                return group
        return []

    def observe(self, scheduler_output: Any) -> None:
        """Every scheduler output: the step's new and resumed requests get their groups,
        the preempted leave theirs,
        and the output carries the map (``tt_decode_groups``)."""
        for req_id in scheduler_output.preempted_req_ids or ():
            self.drop(req_id)
        for new in scheduler_output.scheduled_new_reqs:
            self.assign(new.req_id)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        for req_id in getattr(cached, "resumed_req_ids", None) or ():
            self.assign(req_id)
        setattr(scheduler_output, OUTPUT_ATTR, dict(self.of))


def groups_of(scheduler_output: Any) -> dict[str, int] | None:
    """The scheduler output's request -> group map, or None when the scheduler set
    none."""
    return getattr(scheduler_output, OUTPUT_ATTR, None)
