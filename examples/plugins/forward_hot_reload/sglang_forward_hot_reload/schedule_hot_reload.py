"""Idle-only replacement of a waiting-queue ranker in a trusted dev engine."""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
from pathlib import Path
from typing import NamedTuple

import torch.distributed as dist

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker
from sglang.srt.managers.schedule_policies.rankers.cache_agnostic import FcfsRanker
from sglang.srt.managers.schedule_policies.rankers.hrrn import HrrnRanker

from . import BUSY_REFUSAL
from .forward_hot_reload import (
    ORIGINAL,
    _all_ranks,
    _deadline,
    _enabled,
    _parallel,
    _report,
)

logger = logging.getLogger(__name__)
_SUPPORTED_RANKERS = {"fcfs": FcfsRanker, "hrrn": HrrnRanker}


class RequestView(NamedTuple):
    prompt_tokens: int
    output_tokens: int
    max_new_tokens: int
    waited_tokens: int
    matched_tokens: int | None


def _load_score(path: str, sha256: str):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != sha256:
        raise ValueError("schedule candidate does not match sha256")
    # Compile the exact bytes checked above, even when a path is reused.
    namespace = {"__name__": "_sglang_schedule_trial", "__file__": path}
    exec(compile(source, path, "exec"), namespace)
    score = namespace.get("score")
    try:
        inspect.signature(score).bind(object())
    except (TypeError, ValueError) as exc:
        raise TypeError("schedule candidate must define score(request)") from exc
    return score


class _TrialRanker(BaseRanker):
    def __init__(self, tp_group, original, score, digest):
        self.tp_group = tp_group
        self.original = original
        self.match_plan = original.match_plan
        self.falls_back_to_fcfs = original.falls_back_to_fcfs
        self.score = score
        self.digest = digest
        self.calls = 0
        self.reordered = 0
        self.failed = False

    def sort(
        self,
        waiting_queue,
        temporary_deprioritized,
        *,
        processed_tokens=0,
        running_reqs=None,
    ):
        if len(waiting_queue) >= 2 and not self.failed:
            self.calls += 1
            ordered = self._order(
                waiting_queue, temporary_deprioritized, processed_tokens
            )
            if ordered is not None:
                self.reordered += any(
                    a is not b for a, b in zip(ordered, waiting_queue)
                )
                waiting_queue[:] = ordered
                return
            self.failed = True
            logger.error("Disabling schedule candidate %s on all TP ranks", self.digest)

        self.original.sort(
            waiting_queue,
            temporary_deprioritized,
            processed_tokens=processed_tokens,
            running_reqs=running_reqs,
        )

    def _order(self, waiting_queue, temporary_deprioritized, processed_tokens):
        def key(r):
            if r.rid in temporary_deprioritized:
                return math.inf
            view = RequestView(
                len(r.origin_input_ids),
                len(r.output_ids),
                r.sampling_params.max_new_tokens,
                max(0, processed_tokens - r.arrival_processed_tokens),
                (
                    r.num_matched_prefix_tokens
                    if isinstance(self.original, HrrnRanker)
                    else None
                ),
            )
            value = self.score(view)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("schedule score must be a finite number")
            return value

        # Sort a copy so even a late exception leaves the original queue intact.
        try:
            with _deadline(1.0):
                ordered = sorted(waiting_queue, key=key)
        except Exception:
            logger.exception("Schedule candidate failed while ranking")
            ordered = None

        if self.tp_group.world_size > 1:
            # Compare the actual decision, even for identical source bytes. A
            # scoring failure participates in the vote. Transport failures must
            # propagate since we cannot assume peers also reverted.
            vote = None if ordered is None else tuple(r.rid for r in ordered)
            votes = [None] * self.tp_group.world_size
            dist.all_gather_object(votes, vote, group=self.tp_group.cpu_group)
            if any(other != vote for other in votes):
                return None
        return ordered


def _change(scheduler, status_dir, *, path=None, sha256=None):
    trial = None
    original = None

    def check():
        nonlocal trial, original
        if not _enabled():
            raise RuntimeError("schedule hot reload is disabled")
        p = _parallel()
        if (
            p.nnodes != 1
            or p.pp_size != 1
            or p.num_dp_ranks != 1
            or p.attn_dp_enabled
            or p.attn_cp_size != 1
            or p.dcp_size != 1
            or scheduler.disaggregation_mode != DisaggregationMode.NULL
        ):
            raise RuntimeError("schedule hot reload requires single-node TP only")
        if not scheduler.is_fully_idle():
            raise RuntimeError(BUSY_REFUSAL)
        current = scheduler.schedule_planner.ranker
        trial = current if isinstance(current, _TrialRanker) else None
        original = trial.original if trial else current
        expected = _SUPPORTED_RANKERS.get(scheduler.schedule_policy)
        if scheduler.enable_priority_scheduling or type(original) is not expected:
            raise RuntimeError("expected fcfs or hrrn without priority scheduling")
        return scheduler.schedule_policy, trial.digest if trial else ORIGINAL, sha256

    policy, previous, _ = _all_ranks(scheduler, check)
    replacement = original
    result = dict(
        active=ORIGINAL if path is None else sha256,
        previous=previous,
        policy=policy,
        pid=os.getpid(),
        calls=trial.calls if trial else 0,
        reordered=trial.reordered if trial else 0,
        failed=trial.failed if trial else False,
    )

    def prepare():
        nonlocal replacement
        if path is not None:
            with _deadline(10.0):
                score = _load_score(path, sha256)
            replacement = _TrialRanker(scheduler.tp_group, original, score, sha256)
        # Finish fallible I/O before publishing the new ranker on any rank.
        _report(scheduler, status_dir, result)

    _all_ranks(scheduler, prepare)
    scheduler.schedule_planner.ranker = replacement


def hot_reload_schedule(scheduler, *, path: str, sha256: str, status_dir=None):
    _change(scheduler, status_dir, path=path, sha256=sha256)


def restore_schedule(scheduler, *, status_dir=None):
    _change(scheduler, status_dir)
