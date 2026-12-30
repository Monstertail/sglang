"""Opt-in supervisor for trusted, whole scheduler loop replacements.

The old loop finishes dispatching its entire input batch before unwinding.
The control RPC stays outstanding until every rank reaches the first input
poll in the new loop (or in the recovered loop after an entry failure).
"""

from __future__ import annotations

import ast
import hashlib
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Callable

from . import BUSY_REFUSAL
from .forward_hot_reload import ORIGINAL, _deadline, _parallel, _report


class _Redispatch(BaseException):
    """Unwind through DynamicGradMode, keeping the scheduler stream context."""


@dataclass
class _Loop:
    digest: str
    run: Callable[[], None]


def _load(scheduler, name, path, sha256):
    from sglang.srt.managers import scheduler as module

    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != sha256:
        raise ValueError("loop candidate does not match sha256")
    tree = ast.parse(source, filename=path)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError(f"expected a single def {name}(self)")
    fn = tree.body[0]
    if fn.name != name or ast.unparse(fn.args) != "self":
        raise ValueError(f"expected def {name}(self)")
    if [ast.unparse(d) for d in fn.decorator_list] not in ([], ["DynamicGradMode()"]):
        raise ValueError("only @DynamicGradMode() is supported")
    if not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "ingest_requests"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "self"
        for n in ast.walk(fn)
    ):
        raise ValueError("the loop must call self.ingest_requests()")
    # Compile in the scheduler's namespace without publishing module globals.
    fn.decorator_list = []
    namespace = vars(module).copy()
    exec(compile(tree, path, "exec"), namespace)
    run = module.DynamicGradMode()(namespace.pop(name))
    return _Loop(sha256, MethodType(run, scheduler))


def _vote(check):
    """Vote on local errors before any rank advances. Transport errors escape."""
    from sglang.srt.distributed.communication_op import (
        control_request_all_gather_object,
    )

    try:
        result, error = check(), None
    except Exception as exc:
        result, error = None, f"{type(exc).__name__}: {exc}"
    reports = control_request_all_gather_object((result, error))
    errors = dict.fromkeys(error for _, error in reports if error is not None)
    if errors:
        return "; ".join(errors)
    if any(report != reports[0] for report in reports):
        return "ranks disagree on the event loop generation"
    return None


class _Supervisor:
    def __init__(self, scheduler, name):
        self.scheduler = scheduler
        self.name = name
        self.original = self.active = _Loop(ORIGINAL, getattr(scheduler, name))
        self.generation = 0
        self.pending = None
        self.entering = None
        self.failure = None
        # Bound Python setup through the first poll, never the serving loop.
        self.timer = ExitStack()

    def reply(self, error):
        from sglang.srt.managers.io_struct import RpcReqOutput

        req, self.pending = self.pending, None
        self.scheduler.send_control_output(
            RpcReqOutput(success=error is None, message=error or ""), req
        )

    def check_idle(self):
        s = self.scheduler
        gate = s.kv_release_gate
        if (
            s.gracefully_exit
            or not s.pause_state.may_launch()
            or (gate is not None and (gate.closed or gate.holds_inputs()))
            or s.inflight_steps
            or not s.is_fully_idle()
        ):
            raise RuntimeError(BUSY_REFUSAL)

    def prepare(self):
        # The rest of this input batch may have admitted work after the RPC.
        # A refusal here leaves even the old loop's local variables intact.
        candidate = self.original

        def check():
            nonlocal candidate
            self.check_idle()
            if self.pending.method == "plugin_hot_reload_event_loop":
                params = self.pending.parameters
                with _deadline(5):
                    candidate = _load(
                        self.scheduler, self.name, params["path"], params["sha256"]
                    )
            return self.name, self.active.digest, self.generation, candidate.digest

        error = _vote(check)
        if error:
            self.reply(error)
            return
        self.entering = candidate
        raise _Redispatch

    def restart(self):
        # The old Python frame is gone. Never continue with partially reset KV.
        def flush():
            if not self.scheduler.flush_cache():
                raise RuntimeError("KV flush refused")

        if self.failure is None:
            error = _vote(flush)
            if error:
                raise SystemExit(f"event loop cache reset failed: {error}")
        setattr(self.scheduler, self.name, self.entering.run)
        self.timer.enter_context(_deadline(5))

    def first_poll(self, startup_error=None):
        """Both early exceptions and successful entries join this same vote."""
        self.timer.close()
        target, self.entering = self.entering, None

        def verify():
            if startup_error is not None:
                raise startup_error
            self.check_idle()
            if self.failure is None:
                _report(
                    self.scheduler,
                    self.pending.parameters["status_dir"],
                    dict(
                        active=target.digest,
                        previous=self.active.digest,
                        generation=self.generation + 1,
                        loop=self.name,
                        pid=os.getpid(),
                    ),
                )
            return target.digest

        error = _vote(verify)
        if error:
            if self.failure is not None:
                raise SystemExit(f"event loop recovery failed: {error}")
            self.failure = error
            self.entering = self.active
            return False
        if self.failure is None:
            self.generation += 1
            self.active = target
        self.reply(self.failure)
        self.failure = None
        return True

    def run(self, dispatch):
        # The dispatcher resets per-loop flags, then calls the bound loop.
        # Every redispatch starts at the same stack depth, on the same stream.
        while True:
            try:
                dispatch(self.scheduler)
            except _Redispatch:
                pass
            except Exception as exc:
                # Once the poll has consumed input, replay can duplicate work.
                if self.entering is None:
                    raise
                self.first_poll(exc)
            else:
                if self.entering is None:
                    if (
                        self.active is not self.original
                        and not self.scheduler.gracefully_exit
                    ):
                        raise RuntimeError("event loop candidate stopped serving")
                    return
                self.first_poll(RuntimeError("loop returned before first poll"))
            self.restart()


def supervise(dispatch, scheduler):
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import get_schedule

    p = _parallel()
    if (
        p.nnodes != 1
        or p.pp_size != 1
        or p.num_dp_ranks != 1
        or p.attn_dp_enabled
        or p.attn_cp_size != 1
        or p.dcp_size != 1
        or scheduler.disaggregation_mode != DisaggregationMode.NULL
        or scheduler.server_args.enable_pd_role_switch
        or scheduler.enable_overlap_mlx
        or scheduler.rust_server is not None
    ):
        return dispatch(scheduler)

    name = (
        "event_loop_overlap"
        if get_schedule().launches_before_result
        else "event_loop_normal"
    )
    slot = scheduler._plugin_loop = _Supervisor(scheduler, name)
    try:
        slot.run(dispatch)
    finally:
        slot.timer.close()
        del scheduler._plugin_loop


def ingest(original, scheduler, *args, **kwargs):
    slot = getattr(scheduler, "_plugin_loop", None)
    if slot is None:
        return original(scheduler, *args, **kwargs)
    if slot.entering is not None and not slot.first_poll():
        raise _Redispatch
    received = original(scheduler, *args, **kwargs)
    if slot.pending is not None:
        slot.prepare()
    return received
