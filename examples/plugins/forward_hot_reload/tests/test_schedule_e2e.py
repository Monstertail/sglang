"""Real CPU Engine test. See the plugin README for installation and launch."""

import hashlib
import os
import statistics
import time

import pytest
import sglang_forward_hot_reload as plugin

PROMPTS = [[11, 12, 13], [14, 15, 16, 17, 18], [31, 32]]
SAMPLING = {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}


def _generate(engine):
    # With one running slot the final streaming events give the admission
    # order. Non-streaming generate would return results in input order.
    stream = engine.generate(input_ids=PROMPTS, sampling_params=SAMPLING, stream=True)
    return [
        (row["meta_info"]["prompt_tokens"], row["output_ids"])
        for row in stream
        if row["meta_info"]["finish_reason"]
    ]


@pytest.mark.skipif(
    os.environ.get("SGLANG_USE_CPU_ENGINE") != "1",
    reason="Requires an installed plugin and a CPU SGLang build",
)
def test_schedule_hot_reload(tmp_path, monkeypatch):
    import sglang as sgl

    monkeypatch.setenv(plugin.ENABLE_ENV, "1")
    tp = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_TP", "1"))
    cycles = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
    assert cycles > 0
    candidate = tmp_path / "policy.py"
    engine = sgl.Engine(
        model_path=os.environ.get(
            "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "HuggingFaceTB/SmolLM2-135M"
        ),
        tp_size=tp,
        device="cpu",
        dtype="float32",
        attention_backend="torch_native",
        sampling_backend="pytorch",
        skip_tokenizer_init=True,
        disable_overlap_schedule=True,
        disable_cuda_graph=True,
        disable_prefill_cuda_graph=True,
        disable_custom_all_reduce=True,
        disable_radix_cache=True,
        max_total_tokens=2048,
        context_length=512,
        mem_fraction_static=0.85,
        max_running_requests=1,
        schedule_policy="fcfs",
        log_level="warning",
    )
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
