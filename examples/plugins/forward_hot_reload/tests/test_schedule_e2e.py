"""Real CPU Engine test. See the plugin README for installation and launch."""

import hashlib
import inspect
import os
import statistics
import textwrap
import time

import pytest
import sglang_forward_hot_reload as plugin

PROMPTS = [[11, 12, 13], [14, 15, 16, 17, 18], [31, 32]]
SAMPLING = {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}


def _generate(engine, *, cached=None):
    # With one running slot the final streaming events give the admission
    # order. Non-streaming generate would return results in input order.
    stream = engine.generate(input_ids=PROMPTS, sampling_params=SAMPLING, stream=True)
    done = [row for row in stream if row["meta_info"]["finish_reason"]]
    if cached is not None:
        assert all((row["meta_info"]["cached_tokens"] > 0) == cached for row in done)
    return [(row["meta_info"]["prompt_tokens"], row["output_ids"]) for row in done]


pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_USE_CPU_ENGINE") != "1",
    reason="Requires an installed plugin and a CPU SGLang build",
)


def _cpu_engine(tp, *, overlap=False, cache=False):
    import sglang as sgl

    return sgl.Engine(
        model_path=os.environ.get(
            "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "HuggingFaceTB/SmolLM2-135M"
        ),
        tp_size=tp,
        device="cpu",
        dtype="float32",
        attention_backend="torch_native",
        sampling_backend="pytorch",
        skip_tokenizer_init=True,
        disable_overlap_schedule=not overlap,
        disable_cuda_graph=True,
        disable_prefill_cuda_graph=True,
        disable_custom_all_reduce=True,
        disable_radix_cache=not cache,
        max_total_tokens=2048,
        context_length=512,
        mem_fraction_static=0.85,
        max_running_requests=1,
        schedule_policy="fcfs",
        log_level="warning",
    )


def test_schedule_hot_reload(tmp_path, monkeypatch):
    monkeypatch.setenv(plugin.ENABLE_ENV, "1")
    tp = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_TP", "1"))
    cycles = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
    assert cycles > 0
    candidate = tmp_path / "policy.py"
    engine = _cpu_engine(tp)
    try:
        baseline = _generate(engine)
        assert [n for n, _ in baseline] == [3, 5, 2]
        assert all(len(ids) == SAMPLING["max_new_tokens"] for _, ids in baseline)
        pid = plugin.restore_schedule(engine)["pid"]
        switches_ms = []

        def timed_switch(fn, *args):
            start = time.perf_counter()
            result = fn(engine, *args)
            switches_ms.append(1000 * (time.perf_counter() - start))
            return result

        for i in range(cycles):
            candidate.write_text("def score(r): return r.prompt_tokens\n")
            active = timed_switch(plugin.hot_reload_schedule, str(candidate))
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            assert active["pid"] == pid and active["active"] == digest
            assert active["previous"] == "original"
            if i == 0:
                # Neither a stale digest nor a broken build can evict this trial.
                candidate.write_text("def score(): return 1\n")
                with pytest.raises(RuntimeError, match="sha256"):
                    plugin.hot_reload_schedule(engine, str(candidate), digest)
                with pytest.raises(RuntimeError, match="must define score"):
                    plugin.hot_reload_schedule(engine, str(candidate))
            assert _generate(engine) == sorted(baseline)

            candidate.write_text("def score(r): return -r.prompt_tokens\n")
            replaced = timed_switch(plugin.hot_reload_schedule, str(candidate))
            assert replaced["previous"] == digest and replaced["pid"] == pid
            assert replaced["reordered"] > 0 and not replaced["failed"]
            assert _generate(engine) == sorted(baseline, reverse=True)

            restored = timed_switch(plugin.restore_schedule)
            assert restored["pid"] == pid and restored["active"] == "original"
            assert restored["previous"] == replaced["active"]
            assert restored["reordered"] > 0 and not restored["failed"]
            assert _generate(engine) == baseline

        failures = ["return float('nan')", "raise ValueError('trial failed')"]
        if tp > 1:
            # Identical source can still produce different orders on peers.
            failures.append(
                "import torch.distributed as dist\n"
                "    return (-1 if dist.get_rank() else 1) * r.prompt_tokens"
            )
            failures.append(
                "import torch.distributed as dist\n"
                "    if dist.get_rank(): raise ValueError('one rank failed')\n"
                "    return r.prompt_tokens"
            )
        for body in failures:
            candidate.write_text("def score(r):\n    " + body + "\n")
            plugin.hot_reload_schedule(engine, str(candidate))
            assert _generate(engine) == baseline
            assert _generate(engine) == baseline
            report = plugin.restore_schedule(engine)
            assert report["failed"] and report["calls"] == 1
            assert report["reordered"] == 0 and report["pid"] == pid
        print(
            f"TP{tp} scheduler PID {pid}, {cycles} cycles, {len(switches_ms)} switches "
            f"(median {statistics.median(switches_ms):.2f} ms, max {max(switches_ms):.2f} ms), "
            f"baseline {baseline}"
        )
    finally:
        engine.shutdown()


def _edited_loop(name, root, label, *, reverse=False, fail_entry=False):
    """Edit a whole copy of this checkout's active loop, with per-rank frame traces."""
    from sglang.srt.managers.scheduler import Scheduler

    source = textwrap.dedent(inspect.getsource(getattr(Scheduler, name)))
    header, body = source.split(f"def {name}(self):\n")
    poll = "        self.ingest_requests()\n"
    assert body.count(poll) == 1
    body = body.replace(
        poll,
        poll
        + """        if len(self.waiting_queue) > 1:
            self.waiting_queue.reorder(sorted(
                self.waiting_queue, key=lambda r: len(r.origin_input_ids), reverse=longest
            ))
""",
    )
    return f'''{header}def {name}(self):
    import os
    import torch.distributed as dist
    from pathlib import Path

    rank = dist.get_rank()
    trace = Path({str(root)!r}) / f"rank-{{rank}}.log"
    def record(event):
        with trace.open("a") as out:
            print(os.getpid(), event, "{label}", file=out)

    longest = {reverse}
    record("enter")
    try:
        if {fail_entry} and rank == dist.get_world_size() - 1:
            raise ValueError("entry refused on last rank")
{textwrap.indent(body, "    ")}
    finally:
        record("exit")
'''


@pytest.mark.skipif(
    os.environ.get(plugin.LOOP_ENV) != "1", reason="Loop supervision is opt-in"
)
@pytest.mark.parametrize("overlap", [False, True], ids=["normal", "overlap"])
def test_event_loop_hot_reload(tmp_path, overlap, monkeypatch):
    monkeypatch.setenv(plugin.ENABLE_ENV, "1")
    name = "event_loop_overlap" if overlap else "event_loop_normal"
    tp = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_TP", "1"))
    cycles = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
    assert cycles > 0
    path = tmp_path / "loop.py"
    short = _edited_loop(name, tmp_path, "short")
    long = _edited_loop(name, tmp_path, "long", reverse=True)
    broken = _edited_loop(name, tmp_path, "bad", fail_entry=True)
    expected = []
    elapsed = []
    pids = {}

    def verify_frames():
        # Read immediately after the RPC, before submitting any more input.
        for rank in range(tp):
            lines = (tmp_path / f"rank-{rank}.log").read_text().splitlines()
            events = []
            for line in lines:
                pid, event = line.split(" ", 1)
                assert pids.setdefault(rank, int(pid)) == int(pid)
                events.append(event)
            assert events == expected

    def switch(source, previous):
        if source is not None:
            path.write_text(source)
        start = time.perf_counter()
        report = (
            plugin.restore_event_loop(engine)
            if source is None
            else plugin.hot_reload_event_loop(engine, str(path))
        )
        elapsed.append(1000 * (time.perf_counter() - start))
        verify_frames()
        assert report["pid"] == pids[0] and report["loop"] == name
        assert report["generation"] == len(elapsed)
        assert report["previous"] == previous
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if source else "original"
        assert report["active"] == digest
        return digest

    engine = _cpu_engine(tp, overlap=overlap, cache=True)
    try:
        # Bypass the public helper's idle retries to observe the raw refusal.
        stream = engine.generate(
            input_ids=[21, 22, 23],
            sampling_params={**SAMPLING, "max_new_tokens": 256},
            stream=True,
        )
        assert next(stream)["meta_info"]["finish_reason"] is None
        with pytest.raises(RuntimeError, match=plugin.BUSY_REFUSAL):
            engine.collective_rpc("plugin_restore_event_loop", status_dir=str(tmp_path))
        assert len(list(stream)[-1]["output_ids"]) == 256

        baseline = _generate(engine, cached=False)
        assert [n for n, _ in baseline] == [3, 5, 2]
        for i in range(cycles):
            assert _generate(engine, cached=True) == baseline
            expected.append("enter short")
            digest = switch(short, "original")
            assert _generate(engine, cached=False) == sorted(baseline)

            if i == 0:
                # Bad source never leaves the old frame or flushes its warm KV.
                path.write_text("def wrong_loop(self): pass")
                with pytest.raises(RuntimeError, match="sha256"):
                    plugin.hot_reload_event_loop(engine, str(path), digest)
                with pytest.raises(RuntimeError, match="expected def"):
                    plugin.hot_reload_event_loop(engine, str(path))
                verify_frames()
                assert _generate(engine, cached=True) == sorted(baseline)

                # One rank fails before polling. Every rank re-enters short.
                path.write_text(broken)
                with pytest.raises(RuntimeError, match="entry refused on last rank"):
                    plugin.hot_reload_event_loop(engine, str(path))
                expected.extend(["exit short", "enter bad", "exit bad", "enter short"])
                verify_frames()
                assert _generate(engine, cached=False) == sorted(baseline)

            expected.extend(["exit short", "enter long"])
            digest = switch(long, digest)
            assert _generate(engine, cached=False) == sorted(baseline, reverse=True)
            expected.append("exit long")
            switch(None, digest)
            assert _generate(engine, cached=False) == baseline

        print(
            f"{name} TP{tp} PIDs {pids}, {cycles} cycles, {len(elapsed)} switches "
            f"(median {statistics.median(elapsed):.2f} ms, max {max(elapsed):.2f} ms)"
        )
    finally:
        engine.shutdown()
