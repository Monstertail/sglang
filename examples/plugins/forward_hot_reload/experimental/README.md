# Graph-owned custom-AR registrations: cluster experiment

This branch prototypes explicit registration ownership for **full decode graphs
with AITER's gfx9 IPC custom all-reduce**. It is based on SGLang PR #53817 at
`cbc24b9ba33ae26c5dee55d868275c83580c2166`; it does not update that PR's branch.
The companion [AITER patch](aiter-graph-registration.patch) applies to
`ROCm/aiter@581579ab51ca26ddd4a08a6aa6aa983a78aaf276`, the gfx942/gfx950 pin in this
SGLang checkout. It includes native changes, host tests and a multi-GPU stress test.
Do not apply it blindly to another AITER revision or use an old compiled extension.

## What changes

- `SGLANG_ENABLE_GRAPH_REGISTRATION_LIFETIME=1`, set **before engine startup**,
  gives each decode capture session a separate 8 MiB rank-data arena per enabled
  custom-AR communicator. All shapes captured in that session share its owner.
- The native backend switches only its host-side registration cursors during
  capture. Captured kernels retain addresses within that arena. On capture exit,
  the permanent table's cursors are restored. No device kernel is changed.
- IPC references are tracked by allocation handle and generation. Shared graph
  allocations stay mapped until the last generation releases them. Signal,
  staging, Lamport and other unscoped registrations remain communicator-owned.
- Retirement prevents further backend replay, synchronizes the GPU, waits for
  all participating ranks, drops this generation's peer mapping references,
  waits again, resets its graphs, then releases its arena and input owners.
  **Unmap precedes graph reset:** resetting the last graph can itself free an
  exported graph-pool allocation. The arena stays pinned through reset.
- A failed capture keeps its partial graph reachable for reset; pending native
  registration lists are discarded when its arena closes. If a rank returns a
  Python error at the capture boundary, all ranks reject the generation before
  exchanging buffer lists. This does not recover a rank hung inside warmup or
  a GPU collective, or a fatal HIP error; the plugin's watchdog must stop it.
- The hot-reload plugin reports `custom_ar_capture: "graph_owned"` and
  `custom_ar_resources` (generation, used-slot and IPC-handle counts, per rank
  and communicator). That mode describes ownership, **not a claim that every
  collective used direct registration**.

The original registered/copy-in policy is preserved, including backend-required
copy-in. AITER AR, AG, RS and fused operations that use the same registration
table benefit without switching algorithms. Independent NCCL/RCCL, Quick AR,
MSCCL++, DeepEP and other resource owners are not reclaimed by this prototype.
There is still a finite per-generation capacity; the intended bound is on
**simultaneously live generations**, not on the number of historical reloads.
The permanent table is never reset. Existing untracked prefill/draft resources
are not reclaimed or invalidated.

This bounds the native rank table and its graph-owned IPC references. AITER's
existing TCPStore metadata exchange still retains historical keys; this branch
does not establish a bound on that host-side store or on unrelated caches.

The flag defaults off. Missing AITER support, non-full decode backends, memory
saver and persisted graphs are rejected. This experiment targets single-node
TP on MI300X/MI355X, with eager prefill for the hot-reload plugin. Speculation,
DP/EP, gfx1250, CUDA custom AR v1/v2 and concurrent replay of graphs sharing one
communicator are not acceptance claims for this branch.
Explicit permanent buffer registration during an owned capture is rejected:
such consumers must initialize their permanent buffers before the capture scope.

## Prepare an isolated test environment

Use a compatible ROCm serving container and cached model. Keep the baseline
container/checkouts for a code-only A/B; do not replace a production deployment.
The existing image's Torch/ROCm/Triton dependencies must match the AITER pin.

```bash
git clone --branch codex/graph-registration-lifetime \
  https://github.com/Monstertail/sglang.git sglang-graph-lifetime
task_sglang=$(cd sglang-graph-lifetime && pwd)

git clone https://github.com/ROCm/aiter.git aiter-graph-lifetime
cd aiter-graph-lifetime
git switch -c graph-registration-lifetime 581579ab51ca26ddd4a08a6aa6aa983a78aaf276
git apply --check "$task_sglang/examples/plugins/forward_hot_reload/experimental/aiter-graph-registration.patch"
git apply "$task_sglang/examples/plugins/forward_hot_reload/experimental/aiter-graph-registration.patch"
git submodule update --init --recursive
task_aiter=$PWD

# Use a fresh JIT directory so an older module cannot satisfy the new API.
export AITER_JIT_DIR=$(mktemp -d /tmp/aiter-graph-lifetime.XXXXXX)
export AITER_USE_SYSTEM_TRITON=1
PREBUILD_KERNELS=0 python -m pip install --no-deps --no-build-isolation -e .
python -m pip install --no-deps -e "$task_sglang/examples/plugins/forward_hot_reload"
export PYTHONPATH="$task_sglang/python:$task_aiter${PYTHONPATH:+:$PYTHONPATH}"

python -c 'import aiter,sglang,torch; print(aiter.__file__); print(sglang.__file__); print(torch.__version__, torch.version.hip)'
```

Preserve the image tag, both base/head diffs, GPU model/count, driver and ROCm
versions, effective environment, source paths above and complete commands/logs.
The fresh JIT directory is intentional: this branch has not built the HIP
extension on the development Mac. Compilation is the first cluster gate.

## Gate 1: actual communication resource lifetime

On idle GPUs in one node, start with TP2; then repeat on TP4/TP8 as available.
This test intentionally fails rather than skips unsupported paths. It does not
download a model or need an SGLang server.

```bash
cd "$task_aiter"
set -o pipefail
GRAPH_REGISTRATION_CYCLES=128 \
  torchrun --standalone --nproc-per-node=2 \
  op_tests/multigpu_tests/test_graph_registration_lifetime.py \
  2>&1 | tee graph-registration-tp2.log
```

The test covers FP32/BF16 AR, AG, RS and BF16 fused AR+RMSNorm, retaining one
graph while repeatedly capturing/retiring another. Inputs alternate between a
shared allocation and fresh tensors. A rank-local exception is injected after
collectives have been recorded. After each retirement it checks exact resource
counts and replays the retained graph against a numerical reference; eager AR
also runs between generations. After the last retirement counts must return to
the initial baseline. Lamport is disabled inside this diagnostic so registration
cannot silently be bypassed. Quantized/fused MHC variants are not covered.

## Gate 2: model hot reload and rollback

Use a cached model path; choose the same model, TP, precision, attention backend
and graph buckets for baseline and candidate. The small-model example below
checks the integration flow; repeat with the actual deployment configuration.

```bash
cd "$task_sglang"
export SGLANG_ENABLE_GRAPH_REGISTRATION_LIFETIME=1
export SGLANG_USE_AITER_AR=1
export SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=0
export AITER_CUSTOM_AR_DISABLE_LAMPORT=1
export SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL=/absolute/path/to/cached/model
export SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS='["--tp-size","2","--disable-prefill-cuda-graph","--cuda-graph-max-bs-decode","4"]'
export SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES=100
python -m pytest examples/plugins/forward_hot_reload/tests/test_e2e.py -v -s \
  2>&1 | tee graph-lifetime-model-tp2.log
```

Confirm the model supports those flags using this checkout's `--help`. The
repeated-swap test performs three recaptures per cycle (300 at the setting
above), checks that generations/slots do not grow after restore, and prints
per-rank IPC counts and device free memory. It rejects a run with no exercised
direct registrations. The existing rollback test also must pass.

Token comparison in this existing E2E harness is conditional on the original
forward being reproducible. If it reports non-reproducibility, token correctness
is **not verified**; retain that result and run an appropriate paired numerical
or accuracy evaluation. Resource, numerical and dispatch results are separate.

## Gate 3: unchanged deployment behavior and performance

After correctness, compare the original direct-registration path
(`SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1`, lifetime flag off) to this
branch with the lifetime flag on, holding all deployment/workload knobs fixed.
Also keep a separate comparison with the original copy-in workaround if useful.
Do not interpret changing Lamport, AG/RS or fusion flags as a code-only gain.

Record unprofiled timing first, then a short trace or dispatch counts to verify
which AR/AG/RS/fused paths actually ran. Repeat with the production defaults,
including Lamport if normally enabled. Do not use a no-op/fallback run as evidence
that registered-buffer reclamation or a fused kernel works.

## Local evidence and remaining gates

See [validation.json](validation.json) for the exact local results. HIP build,
multi-GPU stress, model correctness, GPU memory plateau and decode performance
are **NOT RUN** on the development Mac and must be established on the cluster.
No GitHub GPU CI result is claimed by this branch.

The implementation and test handoff follow BBuf's
[replay-first guidance](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/8f300ab0f491ad87c1175af195ed94c79a7a59f6/skills/sglang-prod-incident-triage/SKILL.md)
and [paired validation guidance](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/8f300ab0f491ad87c1175af195ed94c79a7a59f6/skills/llm-serving-auto-benchmark/references/paired-validation.md):
pin revisions, preserve failing cases, prove executed dispatch, and keep lifetime,
numerical, performance and coverage verdicts separate.
