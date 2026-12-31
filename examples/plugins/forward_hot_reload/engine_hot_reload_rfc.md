# RFC — Engine-level function hot reload with zero core changes

**Status** — Proposal against [`codex/schedule-hot-reload` at `5bb17944e0`](https://github.com/Monstertail/sglang/tree/5bb17944e0e09500471fd2b5dd746931ed59da12/examples/plugins/forward_hot_reload).
The examples below describe proposed APIs. The [current plugin](README.md) already
supports forward, queue ranking and event-loop trials.

## Decision

Let a developer or agent name a Python function anywhere in the engine by its
defining module and qualified name. Install a compatible body in every owning
tensor-parallel (TP) rank, run a fixed workload, then restore the original on
the same engine. No per-target hook, source-tree scanner or core patch is needed.

**Location and state lifetime are separate decisions.** A scheduler helper
called once per batch can pick up new code on its next call. A helper traced
into a CUDA graph needs recapture. A helper used to pack weights has already
produced tensors. Replacing its body alone leaves those tensors unchanged.

The first release targets a **private synchronous Python Engine, one trusted
caller, one node, one TP group and one active trial**. The harness serializes
all generation, streaming, control and update calls. Candidate code has the
full privileges of the worker. Do not expose this RPC to untrusted clients.

## One experiment

Suppose an agent wants to test a smaller admission budget without changing
the queue ranking policy. The existing [`Scheduler.get_admission_cap`](../../../python/sglang/srt/managers/scheduler.py)
is a plain method. Save the following as `cap.py` outside the checkout.

```python
def get_admission_cap(self):
    return min(
        1, get_parallel().pp_max_micro_batch_size, self.get_max_running_requests()
    )
```

The plugin keeps the target's globals, so `get_parallel` resolves exactly where
the original method resolves it. Enable the plugin before engine startup.
The proposed helpers take an existing `engine` as their first argument.

```python
from sglang_forward_hot_reload import (
    hot_reload_function,
    inspect_function,
    restore_function,
)

target = "sglang.srt.managers.scheduler:Scheduler.get_admission_cap"
base = inspect_function(engine, target)
trial = hot_reload_function(engine, target, "cap.py", effect="runtime", expected=base)
try:
    outputs = engine.generate(prompts, sampling_params)
finally:
    restore_function(engine, trial)
```

A rejected apply raises before the workload starts. Choose a baseline cap
above one and issue several prompts together. Trace the admitted batch sizes
before, during and after the trial. Identical tokens alone would not prove
that the scheduler ran the candidate.

## What can change

The target format is `module:qualname`. There is no list of allowed model or
scheduler files. A request replaces **one definition** across the rank group,
including aliases and previously bound methods that reference that function.
All instances using the same definition change together. A class path cannot
override a different method that an instance has already bound.

| Target or effect | Action | Resources retained |
|---|---|---|
| `runtime` — plain helper such as `HrrnRanker._uncached_len` | Replace the body at idle and flush managed KV on apply and restore | Processes, weights, graphs |
| `graph` — inner layer, attention helper or `LogitsProcessor._get_logits` | Replace the body, flush KV and recapture every enabled, supported graph at the current shapes | Processes and weights |
| Active normal or overlap event loop | Use the existing [loop supervisor](sglang_forward_hot_reload/event_loop.py) with its separate opt-in | Scheduler, weights and graphs |
| Existing score callback or outer forward factory | Keep the existing `hot_reload_schedule` and `hot_reload_forward` APIs | Existing behavior |
| Other process owners, startup state, unknown dependencies or unsupported code | Return `restart_required` with the reason and owner if known | No live mutation |

The caller supplies the effect explicitly. Use `graph` for a shared runtime and
captured helper. For a target matching a live graph's model or layer forward,
reject `runtime` even if requested. Exclude known initializers, weight loaders,
active frames and code involved in request ingestion, trial control,
synchronization or recovery. The plugin trusts the caller's assessment of
how the target is used. It cannot infer all callers or detect every
incorrectly declared runtime-only edit. If the owner,
cached result or compiled use is uncertain, run a fresh revision.

`Engine.collective_rpc` reaches scheduler ranks. It cannot update the driver's
copy of a shared function, HTTP, tokenizer, detokenizer or a weight daemon.
The caller must identify rank-only execution. A missing definition on any
rank rejects the group. A definition used in more than one process role needs
a fresh revision even if it is loaded on all ranks.

## Implementation inside the plugin

### Resolve and compile once per rank

1. Resolve the defining module from `sys.modules` without importing anything.
   Walk module and class dictionaries directly to avoid descriptor execution.
   Unwrap `staticmethod` and `classmethod` via `__func__`. Check defining
   module, qualified name and the live descriptor again before writing.
2. Accept a plain synchronous Python function or method. For wrappers,
   closures, generators, coroutines, properties, native callables and compiled
   dispatch objects, require a plain caller or a fresh revision. Replace an
   enclosing function to change a local helper only if the old helper never
   escapes. Reject `__class__` cells and zero-argument `super()` in v1.
3. Verify the candidate bytes against the caller's SHA-256 digest. Accept exactly
   one undecorated `def` with the same name, parameter names and kinds,
   including varargs and keyword-only arguments. Omit defaults and annotations
   in the candidate. Keep the live defaults and annotations. Extract the code
   object from a compiled module without executing the module. Reject missing
   global names in the target namespace and builtins. Check nested code too.
4. Journal the function and both code objects. Assign `fn.__code__` in place,
   preserving identity, descriptors and existing references. A module reload
   or a class attribute assignment could leave imported aliases on old code.
   Do not patch a function used by background threads, suspended work or a
   cached compiler artifact. A live-frame check alone cannot establish this.

### Coordinate through the existing RPC hook

Extend [the plugin entry point](sglang_forward_hot_reload/__init__.py) with
one namespaced `plugin_function_trial` RPC and four operations. Use scalar
parameters and the existing shared temporary status directory. Keep the
current opt-in and avoid new flags, endpoints or hooks on the token path.
Serialize the expected snapshot or trial token as JSON in one string.
Return a reason code on refusal, including `restart_required` for unsupported
edits. Only a successful apply yields a trial token.

- `inspect` returns the engine session, monotonically increasing generation,
  target, live code fingerprint and active graph configuration. Compare
  equivalent code and configuration across ranks, never addresses or PIDs.
- `apply` takes the expected snapshot, effect, path and digest. A stale
  snapshot, changed binding or conflicting trial rejects before any write.
- `restore` takes the committed trial token. Verify the session, generation
  and the identity of the installed code object on each rank.
- `status` reads the current generation and active trial on all ranks.
  After a lost reply, query status before retrying. Discard the engine if
  the outcome cannot be established.

Share a rank-zero session nonce at first inspection. Hash the logical
code (bytecode, constants, names and argument layout) on the same Python
build, excluding local paths. Keep the journal on the scheduler.

While a generic trial is pending or active, refuse other writes, including
shape changes and the existing forward, ranker and loop controls. Conversely,
require the original forward, ranker and loop and no pending loop change before
a generic trial. Preserve previously selected capture shapes. Advance the
generation on successful apply and restore.

### Apply and recover

Reuse [the TP and graph helpers](sglang_forward_hot_reload/forward_hot_reload.py).
The RPC executes synchronously on each scheduler thread. The harness holds a
single lock for each Engine call through full response consumption. An idle
check is only an observation. A concurrent server would need admission control
through the whole transaction.

1. **Prepare.** Check topology, idle queues, outstanding overlap results,
   pending controls and the target on every rank. For graph trials, run
   `_preflight` and exclude draft, persistent, compiled or uncovered graphs,
   backend reinitialization and incompatible prefill ownership. Compile under
   the existing deadline. Vote with `_all_ranks` on the same version, old code,
   candidate digest, effect and graph recipe. Reject before mutation on a
   mismatch. Restrict the existing busy retry to explicit pre-write refusals.
2. **Drain and install.** Flush KV, synchronize outstanding device work when
   applicable and vote. Save the old code locally. Install the new code, then
   vote again **before** any rank enters graph capture. If a rank failed to
   install, undo the writes on every rank that succeeded and verify agreement.
3. **Rebuild.** For graph trials reuse the shape selections in `_slot`,
   `_recapture` and `_all_ranks(..., collective=True)`. Recapture
   decode and any supported FULL/BREAKABLE prefill graphs together. Require
   the existing Gloo capture barrier and custom all-reduce safeguards.
4. **Verify and publish.** Check local parameter layout, process guard, graph
   ownership and shapes. Stage per-rank reports with `_report` inside the last
   vote. Only unanimous success publishes the trial token and releases the
   caller. The client ignores staged results if the RPC fails.
5. **Recover.** After a failed rebuild or final check, restore old code on
   **all** ranks and vote before recapturing the old graph recipe. Verify
   before continuing. Explicit restore uses the same drain, inverse write,
   vote and rebuild order. If recovery, communication or a capture barrier
   fails, stop the engine. Never serve with an uncertain graph or rank state.

The existing `_swap` manages outer and layer forward bindings. Its recovery
could recapture a graph while a generic helper still has the candidate body.
Reuse the lower-level helpers above. Keep active loop replacement on the
existing deferred path, which unwinds at the batch boundary and votes before
the first poll. Never replay requests consumed by a failing candidate.

Undo restores a code revision and rebuilds managed graphs. KV may be cold.
It cannot rewind tensor writes, arbitrary caches, I/O or past scheduling
decisions. A parameter layout check cannot detect changes to tensor contents.
Use an isolated process for changes with these effects.

## Covering edits that require a new process

The optional second milestone is a small external experiment runner. It takes
a complete candidate checkout and a known-good checkout, the original launch
arguments and a replay workload. It starts an isolated child using the selected
checkout, checks the imported SGLang path and revision, runs the workload, and
can relaunch the known-good revision on failure. A loose candidate file cannot
supply a missing source revision. Never rewrite the developer's working tree.

This route can test a changed constructor, decorated function, driver or
detokenizer implementation without a per-target hook. A native edit needs a
matching build. The process, port, client handle, KV and graphs may all change.
For compatible weights, attach a fresh Engine to a [standalone weight daemon](../../../python/sglang/srt/entrypoints/engine.py)
using `--weight-cache-mode client`. The embedded daemon dies with its Engine.
If loading, packing, quantization, layout or weight contents changed, refresh
the producer or cold-load weights. Default to a cold load when in doubt.

## Comparison with Live Update

The [roadmap](https://github.com/sgl-project/sglang/issues/55337) and
[merged interface](https://github.com/sgl-project/sglang/pull/56515) describe
a broader development workflow. The comparison below uses the proposed
[five-PR series](https://github.com/sgl-project/sglang/pull/57166) as of
2026-12-31 UTC. Its first runnable server is [#57880](https://github.com/sgl-project/sglang/pull/57880).
The series has already moved most tooling into an optional package.

| Capability | This plugin proposal | Live Update series |
|---|---|---|
| Input and planning | One named definition and caller-declared effects | Isolated source revisions, function-level diff, observed stages and fallback rules |
| Python changes | Compatible rank-side bodies, one active trial | Multiple edits, supported new helpers and bindings, some frontend edits |
| Scheduling | Exclusive Python client and existing loop supervisor | Server-side admission gate, rank protocol and worker coordination |
| Resource recovery | Flush KV and recapture supported graphs. Restart for backend initialization | Rebuild affected backends and graphs, optionally retain one graph generation |
| Kernel edits | Change a Python caller of an available kernel. Rebuild native code separately | Supported Triton swaps and [CUDA JIT preparation](https://github.com/sgl-project/sglang/pull/57885) |
| Restart and configuration | Optional whole-engine runner, separate weight owner | Worker restart retaining HTTP and tokenizer, compatible snapshots and selected configuration updates |
| Undo | One in-memory inverse, recapture on graph undo | One source revision, binding journal and [optional graph restore](https://github.com/sgl-project/sglang/pull/59070) |

Neither path guarantees that arbitrary state mutations are reversible.
The [development guide](https://github.com/zanes-ops/sglang/blob/babfcdace653490b67eeb38c9e3f4d298ef979f5/tools/live_update/README.md#editing-rules-for-developers-and-agents)
also calls for validation against a fresh process.

## Estimated implementation size

At `5bb17944e0`, the seven plugin Python files contain **1,752** physical
lines. The plugin tests plus the [registered plugin test](../../../test/registered/unit/plugins/test_forward_hot_reload_plugin.py)
contain **2,579**. These counts include comments and blanks. The table budgets
additional Python lines, excluding this RFC and other documentation.

| Change | Implementation | Tests and probes |
|---|---:|---:|
| Qualified lookup, compilation and compatibility checks | 170–250 | 180–260 |
| RPC, inspection, status and interlocks with existing controls | 90–140 | 90–150 |
| Rank votes, journal, restore and failure handling | 180–280 | 170–260 |
| Graph recipe, capture checks and inverse rebuild | 90–160 | 160–260 |
| Eligibility checks and diagnostics | 70–120 | 100–170 |
| **First milestone** | **600–950** | **700–1,100** |
| Optional external revision runner | 180–320 | 150–260 |
| **Both milestones** | **780–1,270** | **850–1,360** |

The first milestone would bring the whole plugin to roughly **2,352–2,702**
implementation lines, with **zero changes under `python/sglang/`**. It assumes
reuse of RPCs, TP votes, graph cleanup and loop supervision. Cross-process live
patching, a dependency planner or a second capture engine would require a
separate estimate. Test budgets include development-only probes.

For scale, the Live Update series adds **7,653** Python lines in the optional
provider and **5,877** test lines. Under `python/sglang/`, the interface
directory changes by +304/−813 and 30 other Python files by +589/−118.
The combined diff is 88 paths, +14,952/−954 including documentation and
configuration. These figures compare different feature sets.

To reproduce the comparison, start at `4adb52550231`, take
[#57880 at `babfcdac`](https://github.com/sgl-project/sglang/pull/57880/files)
once, then merge the independent [JIT](https://github.com/zanes-ops/sglang/compare/babfcdace653490b67eeb38c9e3f4d298ef979f5...bf7756ac25464e6bb4b63b88f4995c568c9a16ab)
and [graph restore](https://github.com/zanes-ops/sglang/compare/babfcdace653490b67eeb38c9e3f4d298ef979f5...a3e9651f27ffdb55e01b19a583add5cb7ccc4bda)
deltas. This includes the [startup prerequisite](https://github.com/sgl-project/sglang/pull/62134).
The separate [graph editing project](https://github.com/sgl-project/sglang/pull/62323)
is outside the count.

## Acceptance criteria

1. **Python identity.** Check module functions, saved aliases, already bound
   methods and static/class methods through apply and restore. Reject changed
   signatures, closures, wrappers, missing names, stale tokens and active frames
   without publishing a change.
2. **Real scheduler.** On TP1 and TP2, run the admission example on normal and
   overlap loops for 20 cycles. Confirm the cap changes, the old cap
   returns, worker PIDs stay fixed and a busy or conflicting operation cannot
   publish. Exercise a rank-local rejection, partial write and lost reply.
3. **Real graph replay.** Install an observable logit change on a compatible
   text model. Verify the first token and subsequent decode tokens, replay at
   each selected bucket and exercise supported prefill modes. Compare token
   IDs and logprobs against the same edit in a fresh process. After undo,
   match the baseline with both reused and new prefixes.
4. **Recovery.** Inject a capture error on one rank and a report-write failure.
   Check that the old implementation runs on every rank after recoverable
   failures. Force a failed inverse capture or missing peer in a disposable
   engine and require termination within the configured watchdog deadline.
5. **Costs.** Report apply and undo separately, including synchronization and
   recapture. Record graph shapes, free device memory over repeated cycles,
   and a matched cold baseline. Compare normal serving with the plugin off
   and with control hooks enabled. Track restart reasons before adding more
   automatic analysis.
