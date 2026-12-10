"""Retirement order protects peer mappings and graph input storage."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.distributed.graph_registration import GraphRegistrationResources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class Communicator:
    disabled = False
    supports_graph_registration_lifetime = True
    rank = 0
    group = "cpu-group"

    def __init__(self):
        self.live = 0
        self.active = 0
        self.graphs_live = True

    def graph_registration_stats(self):
        return {"generations": self.live}

    def new_graph_registration(self):
        comm = self

        class Registration:
            communicator = comm
            released = False

            @contextmanager
            def capture(self):
                comm.active += 1
                comm.live += 1
                try:
                    yield
                finally:
                    comm.active -= 1

            unmapped = False

            def unmap(self):
                assert not comm.active
                if not self.unmapped:
                    comm.live -= 1
                    self.unmapped = True

            def release(self):
                assert self.unmapped and not comm.graphs_live
                self.released = True

        return Registration()


class TestGraphRegistration(CustomTestCase):
    def test_retirement_barriers_enclose_graph_reset_and_peer_unmapping(self):
        comm = Communicator()
        events = []
        resources = GraphRegistrationResources(
            SimpleNamespace(synchronize=lambda: events.append("gpu-idle"))
        )
        with resources.capture(comm), resources.capture(comm):
            self.assertEqual(comm.live, 1)  # aliased group does not nest captures

        def barrier(group):
            events.append((comm.graphs_live, comm.live))

        def reset():
            self.assertEqual(events, ["gpu-idle", (True, 1), (True, 0)])
            comm.graphs_live = False

        with patch("sglang.srt.distributed.graph_registration._barrier", barrier):
            resources.retire(reset)
            resources.retire(lambda: self.fail("must be idempotent"))
        self.assertEqual(events, ["gpu-idle", (True, 1), (True, 0)])
        with self.assertRaisesRegex(RuntimeError, "retired"):
            with resources.capture(comm):
                pass

    def test_failed_partial_capture_remains_owned_until_retired(self):
        comm = Communicator()
        resources = GraphRegistrationResources(
            SimpleNamespace(synchronize=lambda: None)
        )
        with self.assertRaisesRegex(ValueError, "partial"):
            with resources.capture(comm):
                raise ValueError("partial graph")
        self.assertEqual(comm.live, 1)
        self.assertEqual(comm.active, 0)
        with patch("sglang.srt.distributed.graph_registration._barrier"):
            resources.retire(lambda: setattr(comm, "graphs_live", False))
        self.assertEqual(comm.live, 0)

    def test_failed_quiescence_does_not_reset_or_release(self):
        comm = Communicator()
        resources = GraphRegistrationResources(
            SimpleNamespace(synchronize=lambda: None)
        )
        with resources.capture(comm):
            pass
        with (
            patch(
                "sglang.srt.distributed.graph_registration._barrier",
                side_effect=RuntimeError("rank missing"),
            ),
            self.assertRaisesRegex(RuntimeError, "rank missing"),
        ):
            resources.retire(lambda: self.fail("must not invalidate live peers"))
        self.assertEqual(comm.live, 1)
        self.assertTrue(comm.graphs_live)
        self.assertTrue(resources.retiring)

    def test_failed_peer_unmap_barrier_keeps_graph_and_arena(self):
        comm = Communicator()
        resources = GraphRegistrationResources(
            SimpleNamespace(synchronize=lambda: None)
        )
        with resources.capture(comm):
            pass
        registration = resources._registrations[0]
        with (
            patch(
                "sglang.srt.distributed.graph_registration._barrier",
                side_effect=[None, RuntimeError("peer still mapped")],
            ),
            self.assertRaisesRegex(RuntimeError, "peer still mapped"),
        ):
            resources.retire(lambda: self.fail("peer may still read exported storage"))
        self.assertTrue(registration.unmapped)
        self.assertFalse(registration.released)
        self.assertTrue(comm.graphs_live)
        self.assertTrue(resources.retiring)

    def test_unsupported_communicator_fails_without_changing_its_policy(self):
        comm = SimpleNamespace(disabled=False, enable_register_for_capturing=False)
        resources = GraphRegistrationResources(None)
        with self.assertRaisesRegex(RuntimeError, "companion AITER"):
            with resources.capture(comm):
                self.fail("unsupported backend must not capture")
        self.assertFalse(comm.enable_register_for_capturing)


if __name__ == "__main__":
    unittest.main()
