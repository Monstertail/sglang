"""How a hot recapture captures custom all-reduce.

A capture that binds the graph's own buffers (the registered capture, SGLang's
default) takes a row of custom all-reduce's fixed-size rank-data table for every
captured collective that reads its peers through it, and nothing frees a row:
an engine that recaptures often overflows the table ("Rank data buffer is
overflowed"), and the failed swap's rollback fails the same way. A recapture
therefore sets ``enable_register_for_capturing = False`` on every custom
all-reduce communicator while it runs, so captured collectives copy their input
into the buffer exchanged at init, which takes no row and registers no IPC
handle. SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1 keeps the registered
capture.

The experimental SGLANG_ENABLE_GRAPH_REGISTRATION_LIFETIME=1 core path instead
owns registrations with the decode graphs and releases them explicitly. In that
mode this plugin preserves every communicator's existing capture policy.
"""

import contextlib
import os
import sys

REGISTERED_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR"


def _comms() -> list:
    """Every process group's enabled custom all-reduce communicator, once each."""
    # An engine has imported it to create its groups; without it there are none.
    parallel_state = sys.modules.get("sglang.srt.distributed.parallel_state")
    if parallel_state is None:
        return []
    comms = []
    for ref in tuple(getattr(parallel_state, "_groups", {}).values()):
        comm = getattr(ref(), "ca_comm", None)
        if comm is None or getattr(comm, "disabled", True):
            continue
        if not any(comm is seen for seen in comms):
            comms.append(comm)
    return comms


def graph_lifetime_enabled() -> bool:
    # Keep the standalone example importable without installing SGLang. A real
    # worker has loaded environ while constructing its communicators/runners.
    environ = sys.modules.get("sglang.srt.environ")
    return (
        environ is not None
        and environ.envs.SGLANG_ENABLE_GRAPH_REGISTRATION_LIFETIME.get()
    )


def capture_mode() -> str | None:
    """How a recapture captures custom all-reduce: "copy_in", "registered", or
    "graph_owned" with explicit lifetime management, or None without custom all-reduce.
    """
    comms = _comms()
    if not comms:
        return None
    if graph_lifetime_enabled():
        return "graph_owned"
    if os.environ.get(REGISTERED_OPT_IN) == "1":
        return "registered"
    if all(hasattr(comm, "enable_register_for_capturing") for comm in comms):
        return "copy_in"
    return "registered"


def resource_stats() -> list[dict]:
    if not graph_lifetime_enabled():
        return []
    return [comm.graph_registration_stats() for comm in _comms()]


@contextlib.contextmanager
def copy_in():
    """Capture custom all-reduce through its init-time input buffer while open."""
    if graph_lifetime_enabled():
        # Core graph ownership keeps the backend's original per-op path. In
        # particular it does not turn correctness-required copy-in back on/off.
        yield
        return
    comms = []
    if os.environ.get(REGISTERED_OPT_IN) != "1":
        comms = [c for c in _comms() if hasattr(c, "enable_register_for_capturing")]
    previous = [comm.enable_register_for_capturing for comm in comms]
    try:
        for comm in comms:
            comm.enable_register_for_capturing = False
        yield
    finally:
        for comm, value in zip(comms, previous):
            comm.enable_register_for_capturing = value
