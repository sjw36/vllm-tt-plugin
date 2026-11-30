# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A cohort's first tokens held until its whole prefill is done, then decoded together: ``TT_SCHED_COHORT_FIRST``

The earlier execution sequence at concurrency (its deferred finals with held admission and the final step,
``TT_SCHED_DEFER_FINAL=hold-all`` and ``TT_SCHED_FINAL_STEP=1``): the requests admitted together form a cohort; no
member's first token reaches the client until the whole cohort has been prefilled; then every member decodes
together; and no new request is admitted while a cohort decodes, so the next cohort forms from the requests that
arrived meanwhile. Under ``TT_SCHED_PREFILL_WAVE`` and ``TT_SCHED_DECODE_GROUPS`` a prefill call carries many whole
prompts and returns their first tokens, computed by the prefill as without this policy; the policy changes when those
tokens leave the engine and when the decode steps run, never what a step computes:

* **cohort**: every request admitted while the open cohort is not yet released joins it (a request arriving while the
  cohort's last call runs joins and is prefilled before the release), up to ``max_num_seqs``;
* **held first tokens**: a member's outputs are withheld from the client from its first token on, and the member is
  hidden from every decode step, until the release;
* **release**: once nothing more can join (the waiting queues empty, the cohort at ``max_num_seqs``, or admission
  held) and every member's first token has arrived, every held output is returned in one step's outputs, in the order
  the tokens arrived; the members then decode (under the decode groups, four groups of eight in turn);
* **held admission**: while a released cohort still has a running member, a waiting request is not admitted; a decode
  step is taken instead, and a decode step with nothing ready is an empty step (the engine then pops its batch queue)
  rather than a prefill;
* **the bound** (``wait=<s>``, default 600): a first token is held at most ``wait`` seconds and a waiting request at
  most ``wait`` seconds behind a decoding cohort; past it the cohort is released, or the request admitted, as the
  stock scheduler would. Every served cohort's hold is far under the default (about 107 s at 64K c32), so it is a
  bound, not a policy; ``wait=0`` turns the clock off (the hold is then bounded by the cohort's own prefill and the
  decoding cohort's ``max_tokens``).

Edge cases: a cohort of one (c1) is released in the same step its first token arrives; a member that finishes or is
aborted while held has its held outputs released at once, or dropped with it; a member preempted before its first
token stays a member and is prefilled again before the release; a prefill step that can admit nothing while the
cohort waits releases it (``stuck``). Unset or ``0``: the scheduler never consults the policy and nothing changes.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs

ENV = "TT_SCHED_COHORT_FIRST"
DEFAULT_WAIT_S = 600.0


def parse(environ: Mapping[str, str] | None = None) -> float | None:
    """The bound in seconds (0.0: no clock) when the policy is on, None when it is off.

    ``all`` (hold every first token of the cohort, then decode all of them together) with an optional ``,wait=<s>``.
    """
    env = os.environ if environ is None else environ
    raw = env.get(ENV, "").strip()
    if raw in ("", "0"):
        return None
    head, *rest = [p.strip() for p in raw.split(",")]
    if head != "all":
        raise ValueError(f"{ENV}={raw!r}: 'all' or 'all,wait=<seconds>', or unset")
    wait = DEFAULT_WAIT_S
    for part in rest:
        key, _, val = part.partition("=")
        if key != "wait" or not val:
            raise ValueError(
                f"{ENV}={raw!r}: unknown parameter {part!r} (only wait=<seconds>)"
            )
        wait = float(val)
        if wait < 0:
            raise ValueError(f"{ENV}={raw!r}: wait must be at least 0")
    return wait


class CohortPolicy:
    """The cohort's state, consulted by ``TTScheduler`` at schedule time and at output time."""

    def __init__(
        self,
        cap: int,
        wait_s: float = DEFAULT_WAIT_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        assert cap >= 1, cap
        self.cap = cap
        self.wait_s = wait_s
        self.clock = clock
        self.open: dict[
            str, None
        ] = {}  # members of the cohort not yet released, in admission order
        self.expected: set[str] = (
            set()
        )  # open members whose first token has not arrived
        self.held: list[
            tuple[int, Any, str, float]
        ] = []  # (client, EngineCoreOutput, req_id, arrival) in order
        self.decoding: set[str] = set()  # members of released cohorts still running
        self.stuck = False  # a prefill step admitted nothing while the open cohort waited: release it
        self.blocked_since: float | None = (
            None  # when held admission began holding a waiting request
        )
        self.admission_held_s = (
            0.0  # how long admission was last held behind a decoding cohort
        )
        self.cohorts = 0  # cohorts released
        self.releases: list[
            dict[str, Any]
        ] = []  # one record a release, for the log and the tests

    @classmethod
    def from_env(
        cls,
        *,
        max_num_seqs: int,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> CohortPolicy | None:
        wait = parse(environ)
        if wait is None:
            return None
        return cls(max_num_seqs, wait, clock or time.monotonic)

    def describe(self) -> str:
        bound = f"{self.wait_s:g} s" if self.wait_s else "none"
        return (
            f"cohort_first(cohort up to {self.cap}: every member's first token held until the cohort's prefill is "
            f"done, then all decode together; admission held while a cohort decodes; bound {bound})"
        )

    # --- schedule time ------------------------------------------------------------------------------------------
    def hidden(self) -> set[str]:
        """The requests no decode step may schedule: the open cohort's members."""
        return set(self.open)

    def admission_held(self, waiting: bool, partial_in_progress: bool) -> bool:
        """Whether a prefill step must not admit from the waiting queues (``waiting``: they are not empty): a
        released cohort is still decoding, no partial prefill is in progress (a member already admitted always
        finishes its prefill), and admission has not been held for ``wait`` s."""
        now = self.clock()
        if not self.decoding or not waiting or partial_in_progress:
            if self.blocked_since is not None and not self.decoding:
                self.admission_held_s = now - self.blocked_since
                self.blocked_since = None
            return False
        if self.blocked_since is None:
            self.blocked_since = now
        return not (self.wait_s and now - self.blocked_since > self.wait_s)

    def admission_open(self) -> bool:
        """Without side effects: whether a waiting request could be admitted now (no released cohort decoding, or
        the bound passed)."""
        if not self.decoding:
            return True
        return bool(
            self.wait_s
            and self.blocked_since is not None
            and self.clock() - self.blocked_since > self.wait_s
        )

    def observe(self, scheduler_output: Any) -> None:
        """Every scheduler output: the step's newly admitted requests join the open cohort."""
        for new in scheduler_output.scheduled_new_reqs:
            rid = new.req_id
            if rid not in self.open and rid not in self.decoding:
                self.open[rid] = None
                self.expected.add(rid)

    def drop(self, req_id: str) -> None:
        """A request freed (finished, aborted): it leaves the cohort; any held output of it is dropped with it."""
        self.open.pop(req_id, None)
        self.expected.discard(req_id)
        self.decoding.discard(req_id)
        self.held = [h for h in self.held if h[2] != req_id]

    # --- output time --------------------------------------------------------------------------------------------
    def intercept(
        self, outputs: dict[int, EngineCoreOutputs], can_join: bool
    ) -> dict[str, Any] | None:
        """Pull the open members' outputs out of this step's ``outputs`` (in place), and put every held one back
        when the cohort is due (``can_join`` false: nothing more can join it). Returns the release's record, or
        None."""
        now = self.clock()
        for client, eco in outputs.items():
            keep = []
            for out in eco.outputs:
                rid = out.request_id
                if rid not in self.open:
                    keep.append(out)
                    continue
                self.expected.discard(rid)
                if out.finished:
                    # finished while held (its first token was its last, or a stop): its outputs leave now, in order
                    keep.extend(h[1] for h in self.held if h[2] == rid)
                    keep.append(out)
                    self.held = [h for h in self.held if h[2] != rid]
                    self.open.pop(rid, None)
                    continue
                self.held.append((client, out, rid, now))
            eco.outputs = keep
        if not self.open:
            self.stuck = False
            return None
        timed_out = bool(
            self.wait_s and self.held and now - self.held[0][3] > self.wait_s
        )
        if self.expected and not timed_out:
            return None
        if can_join and not self.stuck and not timed_out:
            return None
        reason = (
            "timeout"
            if timed_out
            else ("stuck" if self.stuck and can_join else "closed")
        )
        return self.release(outputs, now, reason)

    def release(
        self, outputs: dict[int, EngineCoreOutputs], now: float, reason: str
    ) -> dict[str, Any]:
        from vllm.v1.engine import EngineCoreOutputs

        holds = [now - h[3] for h in self.held]
        for client, out, _, _ in self.held:
            eco = outputs.get(client)
            if eco is None:
                outputs[client] = eco = EngineCoreOutputs()
            eco.outputs.append(out)
        released = [rid for rid in self.open if rid not in self.expected]
        for rid in released:
            self.open.pop(rid)
            self.decoding.add(rid)
        self.cohorts += 1
        record = {
            "cohort": self.cohorts,
            "members": len(released),
            "outputs": len(self.held),
            "reason": reason,
            "held_mean_s": sum(holds) / len(holds) if holds else 0.0,
            "held_max_s": max(holds) if holds else 0.0,
            "still_expected": len(self.expected),
            "admission_held_s": self.admission_held_s,
        }
        self.admission_held_s = 0.0
        self.releases.append(record)
        self.held = []
        self.stuck = False
        return record
