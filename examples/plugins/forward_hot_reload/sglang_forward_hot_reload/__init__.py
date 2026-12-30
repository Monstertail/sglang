"""Plugin-first forward and scheduling hot reload for SGLang (no modifications to Core).

This plugin intercepts control RPCs for trusted local experiments. Forward
changes can require graph recapture. Event loop supervision needs a separate opt-in.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

ENABLE_ENV = "SGLANG_FORWARD_HOT_RELOAD"
LOOP_ENV = "SGLANG_EVENT_LOOP_HOT_RELOAD"
BUSY_REFUSAL = "the engine is serving requests"
BUSY_WAIT_S = 10.0
# Namespace our control RPCs to avoid collisions with built-in weight-update RPCs.
FORWARD_RPCS = {
    "plugin_forward_hot_reload": "hot_reload_forward",
    "plugin_restore_forward": "restore_forward",
    "plugin_set_recapture_shapes": "set_recapture_shapes",
}
SCHEDULE_RPCS = {
    "plugin_hot_reload_schedule": "hot_reload_schedule",
    "plugin_restore_schedule": "restore_schedule",
}
LOOP_RPCS = ("plugin_hot_reload_event_loop", "plugin_restore_event_loop")
RPCS = (*FORWARD_RPCS, *SCHEDULE_RPCS, *LOOP_RPCS)
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"

logger = logging.getLogger(__name__)
_registered = False


def register() -> None:
    """SGLang ``sglang.srt.plugins`` entry point, called before serving.

    Only the additional loop opt-in wraps dispatch and request ingestion.
    """
    global _registered
    if os.environ.get(ENABLE_ENV) != "1" or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(HOOK_TARGET, _rpc_hook, HookType.AROUND)
    if os.environ.get(LOOP_ENV) == "1":
        from .event_loop import ingest, supervise

        base = "sglang.srt.managers.scheduler"
        HookRegistry.register(f"{base}.dispatch_event_loop", supervise, HookType.AROUND)
        HookRegistry.register(
            f"{base}.Scheduler.ingest_requests", ingest, HookType.AROUND
        )
    _registered = True


def _rpc_hook(original, scheduler, recv_req):
    """Handle namespaced plugin methods, delegate all other RPCs to Core.

    Mirror the upstream ``Scheduler.handle_rpc_request`` contract:
    error aggregation uses the same control collective and the result is a
    ``RpcReqOutput``. Do not catch BaseException: fail-stop on an unrecoverable
    graph/rollback failure is intentional.
    """
    schedule = recv_req.method in SCHEDULE_RPCS
    handlers = SCHEDULE_RPCS if schedule else FORWARD_RPCS
    handler_name = handlers.get(recv_req.method)
    if handler_name is None and recv_req.method not in LOOP_RPCS:
        return original(scheduler, recv_req)

    # Import lazily: registration is early and must not import Scheduler or
    # ModelRunner while SGLang is still loading its worker modules.
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import RpcReqOutput

    if recv_req.method in LOOP_RPCS:
        slot = getattr(scheduler, "_plugin_loop", None)
        if slot is None:
            return RpcReqOutput(
                success=False,
                message=f"requires {LOOP_ENV}=1 and single-node TP normal or overlap scheduling",
            )
        if slot.pending is not None:
            return RpcReqOutput(success=False, message="another loop change is pending")
        # As for deferred cache flushes, reply later via send_control_output.
        slot.pending = recv_req
        return None

    error = None
    try:
        if schedule:
            from . import schedule_hot_reload as module
        else:
            from . import forward_hot_reload as module

        getattr(module, handler_name)(scheduler, **(recv_req.parameters or {}))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.error("Hot reload plugin RPC %s failed: %s", recv_req.method, error)

    # Every participating scheduler must enter this collective, even if one
    # failed. This mirrors Core's own handle_rpc_request implementation.
    errors = scheduler_module.control_request_all_gather_object(error)
    errors = [e for e in dict.fromkeys(errors) if e is not None]
    return RpcReqOutput(success=not errors, message="; ".join(errors))


def _call(engine, method: str, **kwargs) -> dict:
    """Call the plugin control RPC and collect the result written by rank 0.

    The rank-local result file is necessary because Engine.collective_rpc()
    returns only success/failure, not the inner handler's result payload.
    TP ranks must see the same status directory (tested on a single node).

    A refusal while serving, from a preflight that changes nothing, is retried
    for up to BUSY_WAIT_S: a request that has just returned counts as running.
    """
    deadline = time.monotonic() + BUSY_WAIT_S
    delay = 0.05
    while True:
        with tempfile.TemporaryDirectory(prefix="sglang-forward-hot-reload-") as status:
            try:
                engine.collective_rpc(method, status_dir=status, **kwargs)
            except RuntimeError as exc:
                if BUSY_REFUSAL not in str(exc) or time.monotonic() + delay > deadline:
                    raise
            else:
                return json.loads((Path(status) / "rank-0.json").read_text())
        time.sleep(delay)
        delay = min(2 * delay, 1.0)


def hot_reload_event_loop(engine, path: str, sha256: str | None = None) -> dict:
    """Replace the selected scheduler loop and wait for every rank to re-enter."""
    path = os.path.realpath(path)
    if sha256 is None:
        sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _call(engine, "plugin_hot_reload_event_loop", path=path, sha256=sha256)


def restore_event_loop(engine) -> dict:
    """Re-enter the original engine loop after an idle KV flush."""
    return _call(engine, "plugin_restore_event_loop")


def hot_reload_schedule(engine, path: str, sha256: str | None = None) -> dict:
    """Install a trusted score(request) on an idle engine's waiting queue."""
    path = os.path.realpath(path)
    if sha256 is None:
        sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _call(engine, "plugin_hot_reload_schedule", path=path, sha256=sha256)


def restore_schedule(engine) -> dict:
    """Restore the original ranker and report the retiring trial's counters."""
    return _call(engine, "plugin_restore_schedule")


def hot_reload_forward(
    engine,
    path: str,
    sha256: str | None = None,
    *,
    prefill_graphs: bool = False,
    eager_fallback: bool = False,
    build_timeout_s: float | None = None,
) -> dict:
    """Activate a trusted candidate on an idle engine.

    Experimental prefill_graphs=True requires make_layer_forward(original)
    to update the nested body captured by FULL/BREAKABLE prefill backends, and
    an engine that captures them; it cannot be combined with ``eager_fallback``.

    ``build_timeout_s`` bounds loading the module and calling ``make_forward``
    on each rank (default 60 s, or ``SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S``).
    ``eager_fallback`` serves the original forward for an eager call the
    candidate raises on. The result's ``calls`` holds each rank's capture and
    eager calls of the candidate, and with prefill_graphs=True of its layer
    forward too.

    Forward implementation, TP validation, graph recapture, process-state guard,
    and rollback live in the plugin's ``forward_hot_reload.py`` module.
    """
    path = os.path.realpath(path)
    if sha256 is None:
        sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _call(
        engine,
        "plugin_forward_hot_reload",
        path=path,
        sha256=sha256,
        prefill_graphs=prefill_graphs,
        eager_fallback=eager_fallback,
        build_timeout_s=build_timeout_s,
    )


def restore_forward(engine) -> dict:
    """Restore original forward and recapture its graphs.

    Calls the candidate module's ``teardown()`` first when it defines one. The
    result's ``calls`` holds each rank's calls of the candidate while it served.
    """
    return _call(engine, "plugin_restore_forward")


def set_recapture_shapes(
    engine,
    decode_bs: list[int] | None = None,
    prefill_tokens: list[int] | None = None,
) -> dict:
    """Capture decode graphs only at ``decode_bs``, and prefill graphs only at
    ``prefill_tokens``, from now on.

    Each must be some of the sizes the engine launched with; the original
    forward is recaptured at them at once, and every later swap and restore
    uses them, which makes each faster. A batch replays the next larger
    captured size (or runs eager above the largest), and a prefill runs eager
    when that size is more than twice its token count, so the sizes should
    cover the batches being measured. ``None`` goes back to the launch
    configuration.
    The result's ``decode_bs`` and ``prefill_tokens`` are what the runners
    captured.
    """
    return _call(
        engine,
        "plugin_set_recapture_shapes",
        decode_bs=_sizes_parameter(decode_bs),
        prefill_tokens=_sizes_parameter(prefill_tokens),
    )


def _sizes_parameter(sizes) -> str | None:
    # RpcReqInput.parameters holds only scalars: the MessagePack IPC that
    # multimodal models use rejects a list there.
    return None if sizes is None else json.dumps([int(size) for size in sizes])
