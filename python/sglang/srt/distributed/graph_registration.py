# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Communication resources owned by one backend's captured graphs.

The backend must retire these resources before dropping graph inputs or its
pool. No destructor performs distributed operations. This is opt-in and uses
the companion AITER gfx9 IPC implementation; other backends fail explicitly.
"""

import logging
from contextlib import contextmanager
from datetime import timedelta

logger = logging.getLogger(__name__)


def _barrier(group):
    import torch.distributed as dist

    if dist.get_backend(group) != "gloo":
        raise RuntimeError("graph registration retirement requires a Gloo CPU group")
    dist.monitored_barrier(
        group=group, timeout=timedelta(seconds=30), wait_all_ranks=True
    )


class GraphRegistrationResources:
    def __init__(self, device_module):
        self._device_module = device_module
        self._registrations = []
        self._active = set()
        self._retired = False
        self.retiring = False

    @contextmanager
    def capture(self, communicator):
        if self.retiring:
            raise RuntimeError("cannot capture with retired graph resources")
        if communicator is None or communicator.disabled:
            yield
            return
        key = id(communicator)
        if key in self._active:
            # Several logical groups can refer to one communicator.
            yield
            return
        if not getattr(communicator, "supports_graph_registration_lifetime", False):
            raise RuntimeError(
                "graph registration lifetime needs the companion AITER gfx9 IPC "
                "build; this communicator does not support it"
            )
        registration = communicator.new_graph_registration()
        self._registrations.append(registration)
        self._active.add(key)
        try:
            with registration.capture():
                yield
        finally:
            self._active.remove(key)

    def _communicators(self):
        seen = set()
        for registration in self._registrations:
            comm = registration.communicator
            if id(comm) not in seen:
                seen.add(id(comm))
                yield comm

    def report(self, phase):
        for comm in self._communicators():
            logger.info(
                "Graph registration %s rank=%s stats=%s",
                phase,
                comm.rank,
                comm.graph_registration_stats(),
            )

    def retire(self, reset_graphs):
        """Stop replay -> quiesce -> unmap peers -> barrier -> reset graphs.

        Graph reset itself may free exported pool allocations. Close all peer
        imports first, but retain address-table arenas until after graph reset.
        Errors leave ownership attached and replay disabled; do not resume serving.
        """
        if self._active:
            raise RuntimeError("cannot retire resources during capture")
        if self._retired:
            return
        self.retiring = True
        self._device_module.synchronize()
        for comm in self._communicators():
            _barrier(comm.group)
        for registration in self._registrations:
            registration.unmap()
        for comm in self._communicators():
            _barrier(comm.group)
        reset_graphs()
        for registration in self._registrations:
            registration.release()
        self.report("retired")
        self._registrations.clear()
        self._retired = True
