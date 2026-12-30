# Preserving equality across loop iterations

Design proposal for [LLEQ #87](https://github.com/project-llzk/LLEQ/issues/87).

## Eligible loop nests

Restrict induction to standalone loops and essentially perfect nests. Check
each enclosing level from the candidate outwards. If the nest is imperfect, leave all
its loops to ordinary symbolic propagation. In particular, do not treat
an inner loop as a fresh standalone candidate after rejecting its parent.

With MLIR's structural definition, each non-innermost body contains only
the next loop and its terminator. The first implementation requires
result-free outer loops. A future extension for carried outer state
would need to check how inner results flow back into the next iteration.

Allow a chain of supported pure scalar computations before the inner
loop if all uses lead into its body. Check users in reverse program order.
Uses in the bounds, step or initial operands need the value before the
loop and prevent sinking. Do not actually move any operations.

In the saved main17 and main64 products, MLIR reports `felt.add` and
`felt.mul` as pure. The default asserting `cast.tofelt` and `cast.toindex`
operations are neither memory-effect-free nor speculatable. Preserve
them in place and allow the supported casts for nest recognition only.
In particular, the outer index casts feed the output code after the loop
and cannot be sunk into it.

Keep all four acceptance targets. For Mix, allow a local array write
of an inner result when the buffer's only other uses are member writes.
Allow a member array read immediately followed by its sole use in an
equality with an inner result. Require input arrays read by the inner
loop to have only direct read users. Reject other effects, sibling loops
and nested conditionals. Keep the barrier at the inner loop after the
prefix has run, so its captured symbols are available.

## Why main65 fails

Zequal's `main65` instantiates `MixLast` with two inputs and coefficients of 10.
The fused product loop computes the following recurrence for both executions.

```text
w = 0, c = 0
for j in [0, 2):
    w' = w + 10 * in[j]
    c' = c + 10 * in[j]
```

The unflattened store reports `add(?2, term)` and `add(?3, term)` for `out`.
The two unknowns leave equality unproved. Both accumulators may change on
every iteration while remaining equal to each other.

LLEQ already propagates yields back to iteration arguments in
[`ScalarSymbolAnalysis.cpp`](../lib/Analysis/ScalarSymbolAnalysis.cpp).
Its [join](../include/Analysis/ScalarSymbolAnalysis.h) generalizes symbolic
expressions by anti-unification. The missing fact is relational, `w = c`.

## Three more cases with fused loops

### main17 and main64 — nested accumulators

`main17` and `main64` instantiate `Mix` with five and two inputs,
respectively. For each output index `i`, the inner loop starts both sums
at zero and adds `10 * in[j]` to each. The store gives the sums distinct
unknowns even though the input, coefficient and indices agree.

Prove the inner sums equal for an arbitrary `i`, then use that fact when
comparing the witness write to `out[i]` with the constraint on `out[i]`.
The proof must apply afresh each time the outer loop starts a new sum.

### main76 — two dependent equalities

`Bits2Num(10)` carries a power of two and a running sum on each side.
The fused loop orders its arguments as `(power_w, sum_w, sum_c, power_c)`.
Pairing adjacent arguments would compare different quantities.

Each side starts with `power = 1` and `sum = 0`. Each iteration adds
`in[i] * power` to the sum and doubles the power. Equal powers remain
equal after doubling. Equal sums remain equal because the old powers
and the input bit agree. Prove both equalities together before using
`sum_w = sum_c` to establish output equality.

## What Zequal does

Zequal [tracks a Boolean per source value](https://github.com/utopia-group/zequal/blob/7e8a643dc3e77ac6bb16b3443f537d44eae59536/static_analysis/src/domains/equivalence/equivalence_value.rs).
At a merge, equality survives only if every incoming state establishes it.
Its [worklist](https://github.com/utopia-group/zequal/blob/7e8a643dc3e77ac6bb16b3443f537d44eae59536/static_analysis/src/analysis.rs#L167-L236)
renames SSA values across edges and revisits blocks whose input facts change.
In main65, zero establishes equality and adding the same term preserves it.

Zequal verified main3, main5, main17, main45, main61, main64, main65, main76,
main80, main93 and main94 with `--only-static-analysis`. On the December 24
unflattened snapshot (`4577c1f` with local changes), LLEQ's `dump-store`
proved `out` in 0 of these 11 cases. This selected set includes array and
component state. A scalar implementation may recover only a subset.

## Proposed analysis for a fused scf.for

1. Consider all type-compatible scalar iteration arguments, regardless of
   their position or product source. Include field elements, integers and
   indices.
2. Keep only pairs whose initial values are provably equal in the incoming
   state. This also handles a loop that executes zero times.
3. Interpret one iteration in a fresh local state. Give each candidate class
   a distinct shared symbol and use the same induction variable on both sides.
   Keep unrelated unknowns distinct. Reuse LLEQ's symbolic transfer functions.
4. Remove every pair whose corresponding yields cannot be proved equal on
   every path. Restart from the incoming state with the reduced relation.
5. At convergence, publish the surviving equalities on the loop results.
   Never expose provisional facts to the enclosing analysis.

The candidate set is finite and only shrinks. At convergence the initial
state satisfies the relation and one iteration preserves it. Induction
therefore establishes the relation at exit without a closed-form accumulator.

For example, suppose `a` and `b` each start equal across executions. Both
sides update `a` from the old `b`, but only one side increments `b`.
The first pass rejects equality of `b`. A second pass must also reject
equality of `a`, since the two values can differ after two iterations.

## Candidate representation

Represent candidate equalities as a partition of the iteration arguments.
Initially group arguments by type and provable equality of their initial
symbolic expressions. Uninitialized expressions cannot establish equality.

Interpret the body using one fixed symbolic input per class. Refine each class by
grouping its members according to equality of their yielded expressions.
Never merge previously separated classes.

Use `pool.index(args[group.front()], {})` for each class, including
singletons, and `pool.index(loop.getInductionVar(), {})` for the induction
variable. This is the existing representation of a scalar function input.
The representative block argument identifies both the loop and the class.
The printed name is for diagnostics only. An `Index` cannot equal an
`OpCall`, even if a nullary call uses exactly that name. Keep
`fresh_unknown()` and anti-unification unchanged.

Rebuild bindings in each isolated round. A split gives the separated
group its own representative. No body assumption may escape as a loop
result. Publication is a separate decision because ordinary result joins
can generalize an SSA-backed symbol.

This supports simultaneous induction over dependent and mutually dependent
equalities. For n arguments, at most n - 1 strict refinements are possible.

## Integration alternatives

### Relational MLIR dataflow analysis

Introduce a loop-level lattice tracking candidate equivalence classes.
Coordinate changes to this lattice with scalar expression propagation.
The existing anti-unification join cannot reliably retract shared unknowns,
so provisional equalities must remain isolated from scalar consumers.

### Fresh solver on the original IR (preferred)

Run one isolated solver per partition refinement round. This lets the
proof reuse scalar transfer functions and preserves SSA identity for
captures. One solver per pair would miss the dependence of the sums on
the powers in main76.

The installed MLIR API accepts an `Operation *` as the root of
`DataFlowSolver::initializeAndRun`. There is no block overload. Passing
the loop to the ordinary initializer includes its region control flow.
LLZK also visits zero-result operations, including the terminator. LLEQ's
scalar yield handler joins the yielded values into both the loop results
and the iteration arguments. A fresh solver alone isolates the outer
analysis but does not isolate one iteration.

For straight-line bodies, load `lleq::IterationAnalysis`, a subclass of `ScalarSymbolAnalysis`
whose `initialize` controls the traversal. Pass the original loop as the
root. Within initialization, call the existing public `visitOperation`
transfer directly for each supported operation in SSA order, with
operand and result lattices from the nested solver. This avoids block
entry, region edges, use-def subscriptions and the yield handler. The
outer solver still uses ordinary MLIR scheduling.

The four acceptance cases need only the scalar analysis inside the loop.
It already models reads from input block arguments. The dense
`SymbolicStoreAnalysis` remains active in the outer solve for writes and
constraints. Its initialization reads state from before the parent op
and its yield handler propagates to the parent exit. Defer running it
inside a proof until we need to model mutable storage.

### Experiment with both analyses inside one iteration

A temporary probe loaded the required liveness analyses on the enclosing
product in a fresh solver. It then scheduled both staged visitors for
the target body's operations, including nested regions, block starts and
nested terminators. It excluded the target loop, its block start and its
terminator. A separate dense store before the target loop supplied the
entry state expected by the first operation. Each case ran in its own
process to avoid sharing the anti-unification cache across products.

All 30 cases retained their original bindings and left the target loop's
scalar results and exit store untouched. This includes shared and split
bindings for the four benchmark products. The following results concern
symbol comparisons inside the probe, before any publication.

| Case | Observed result |
|---|---|
| Same expression on both arms of an if | Matching yields |
| Both sides add on one arm and subtract on the other | Distinct merged unknowns despite equality on each arm |
| Forward both accumulators on one arm, add on one side and subtract on the other arm | False match in either arm order |
| Add x twice in a nested loop versus once outside it | False match |
| Local array write followed by two reads, with or without an intervening different write | Match without the intervening write and distinct values with it |
| Function array argument read before and after a write | False match |
| Scalar free calls with identical or distinct operands | Both results uninitialized in both tests |
| Subcomponent compute calls followed by member reads | Matched equal inputs and distinguished different inputs |
| Unused free call or unrelated local write | Unaffected matching scalar updates |

The first two false matches arise because a shared `Unknown` serves as
both an arbitrary fixed input and a generalized lattice value. Joining
it with an update retains the unknown. A second run of all 30 cases
represented each argument class by a shared `pool.index(representative, {})`
instead. This prevented the conditional and nested-loop false matches
in these examples, but also lost some valid equalities. It did not fix
mutable array reads. A follow-up run also used the induction variable's
SSA identity. All 30 cases distinguished each class symbol from a
nullary call with the same printed name. The original four benchmarks
still distinguished shared and split bindings.

[ScalarSymbolAnalysis](../lib/Analysis/ScalarSymbolAnalysis.cpp) represents
block argument reads by array identity and index. The dense visitor skips
those reads, so a write to the argument does not change their symbol.
For a captured local buffer, seeding its pre-loop value of zero proved a
match against zero that disappeared with a seed of one or an empty store.
The first iteration's memory is therefore insufficient for induction.

Keep the conservative proof path until each extension has an independent
soundness check. Check conditional yields on every reachable arm, require
a validated summary for nested recurrences, and distinguish immutable
inputs and fresh local storage from shared mutable memory. Never accept
two uninitialized call results as evidence of equality.

The experiment also exposed an independent crash in the Piece 2a draft.
Comparing a missing `product_source` attribute with `"fused"` caused a
null dereference in `needsBarrier`. Barrier eligibility now ignores loop
provenance. Both untagged nested examples complete successfully.

### Fallback if the original body cannot be isolated

Clone the eligible operations into a temporary single-block function
using `mlir::IRMapping`. Map the induction variable, iteration arguments
and captures to explicit parameters. Seed the parameters with the same
bindings as above, replace the yield with a return and inspect its
operands. Run normal sparse traversal with the required liveness analyses.
Keep the function outside the product and discard it after the proof.
Only result positions may escape the temporary IR.

### Experiment with dependency-driven invalidation

An enclosing analysis can call `getLatticeElementFor(point, value)` on
each initial operand and capture. The dependency belongs to the enclosing
analysis. Its `visit` must handle the loop point and start a new isolated
round when needed. The temporary solver does not receive later updates.

A temporary probe used a Sum variant with distinct initial operands and
the existing scalar multiplication transfer. It simulated an initially
shared symbol, weakened the second input and replaced the second loop
result with a distinct unknown. This tests retraction after a change.
It does not establish that a particular benchmark exhibits that change.

| Action on the second multiplication | Loop revisits | Multiplication revisits | Outputs | Downstream notifications |
|---|---:|---:|---|---:|
| Ordinary join | 1 | 1 | Still equal | 0 |
| Clear its scalar value before recomputing | 1 | 1 | Distinct | 1 |

[Anti-unification](../lib/Analysis/Unification.cpp) recursively retains
the existing unknown in `mul(old, x)` when joining `mul(new, x)`.
The scalar lattice reports no change. This is why replacing just the
loop results cannot reliably retract a proof.

For a pure expression with one producer, recomputing from all current
operands can work. At a merge we must rebuild from **all** contributing
edges, including unchanged ones. Store joins, indices and reads that
feed back into scalar analysis also need handling. MLIR's `eraseState`
removes state at an anchor without rebuilding dependent states. A reset
must preserve or rebuild subscriptions and guarantee convergence on cycles.

An alternative to incremental invalidation is to finish the ordinary
solve, query stable input and capture lattices, then replay in a fresh
solver with proven summaries installed before scalar propagation. Only
use facts valid independently of the summaries. Check that the baseline
symbols justify equality, especially for opaque operations and joins.
This avoids recursive entry evaluation at the cost of another solve and
needs a policy for proofs that depend on earlier loop summaries.

### Experiment with staged convergence

The installed MLIR solver can drain manually enqueued work while keeping
the same analysis states. It has no operation-range filter. The optional
predicate on `initializeAndRun` selects analyses to initialize. Every
queued item still runs, including items scheduled by dependencies.

A temporary probe ran LLZK's required liveness and constant analyses on
the product first. It seeded function arguments, explicitly queued scalar
and dense visits for the prefix, and called
`solver.initializeAndRun(product, [](mlir::DataFlowAnalysis &) { return false; })`.
It repeated this for the loop and suffix on the same solver. For main17
and main64 the prefix included entry into the outer loop and the operations
before the inner loop. All four unflattened products reached the boundary
without creating any target loop result lattice. Resuming reproduced the
baseline store expressions. The experiment used one target loop per
product and did not publish equalities.

An empty worklist only establishes convergence for the work introduced
so far. In main65 the earlier `struct.readm @out` was uninitialized at
the boundary and acquired its expression from the later `constrain.eq`.
This particular read is independent of the initial accumulators. A loop
depending on a later constraint or an enclosing backedge would need a
separate stability argument before committing any equality.

Use staged convergence to query the enclosing solver directly. This
replaces the proposed recursive `EntryAnalysis`. Keep the nested solver
for testing one iteration under the candidate equalities.

#### Can the default initializers enforce barriers?

A second probe wrapped `visit(ProgramPoint *)` in both analyses. It
deferred visits at or beyond the first eligible loop, including block
starts and enclosing suffixes. With ordinary initialization, all six
inputs already had a populated loop result at the first barrier. LLZK's
sparse initializer calls the upstream base `visit` explicitly for block
starts and result-producing operations. It handles zero-result operations
such as `scf.yield` directly. The virtual worklist hook misses those calls.
The dense initializer also reached the function exit.

Replacing only the initial scheduling worked in the probe. After the
usual liveness prepass, a preorder MLIR walk assigned stages to program
points. The driver seeded function arguments and queued block starts and
operations for both analyses. The two `visit` wrappers deferred future
work, including dependency-triggered visits, and delegated admitted work
to the existing visitors. At each boundary the driver released the next
stage and drained the solver again.

Sum, the four saved products and a two-loop Sum variant all reached
their barriers with untouched loop arguments and results. The second
loop saw expressions computed by the first. This demonstrates scheduling
on these structured examples only. The driver still needs to account
for liveness subscriptions, dense lattice anchor equivalence and control
flow beyond these examples. It cannot make mutable inputs stable.

#### Symbol lifetime across repeated solves

The combined probe also exposed a separate issue in
[anti_unify](../lib/Analysis/Unification.cpp). Its function-static cache
retains symbol and anchor pointers after a product's pool and IR are
destroyed. Reusing addresses in the same process can return an earlier
product's symbol. Both ordinary and staged runs crashed intermittently
when each input had its own short-lived pool. Keeping pools alive avoided
the crash in 25 staged trials.

A temporary instrumented build tagged cache entries by product run.
Ignoring stale hits yielded 25 successful six-input runs per scheduling
mode. It detected 575 stale hits with staged scheduling and 629 with
ordinary scheduling. Treat pool-scoped caching as a separate fix. A new
solver alone does not isolate a process-wide cache.

### Scheduling and publication decision

Place a barrier immediately before each eligible loop. Drain earlier
work before inspecting inputs. Keep the loop operation, body and following
uses deferred until the proof finishes. Both MLIR region propagation and
LLEQ's manual yield joins must see the published result from the start.

The loop's own backedge stays within its stage. An enclosing backedge can
span an inner barrier. For example, an outer loop can carry two zeros,
use them to initialize an inner loop, then increment only the first zero
on its backedge. Equality at the first inner entry would fail on the next
outer iteration. Exclude such nested recurrences in the first version.
The Mix outer loops have no carried arguments and restart the sums at zero.

Also distinguish control flow from analysis dependencies. A later
`constrain.eq` can update an earlier read in
[SymbolicStoreAnalysis.cpp](../lib/Analysis/SymbolicStoreAnalysis.cpp#L287).
Only changes to facts used by the proof matter. An unresolved output read
unrelated to the accumulators does not prevent the main65 proof.

1. Query the enclosing solver for initial values and captures at the
   barrier. Use only established, stable equalities. Treat an uncertain
   scalar as opaque by SSA identity so repeated uses agree without
   identifying distinct values. Never infer equality from two missing
   or uninitialized entries.
2. For each round, bind the iteration arguments and induction variable
   before evaluating the yields. Rebuild all body expressions on a split.
   Check types and semantic attributes when comparing operations. The
   generic fallback based on operation name and operands alone cannot
   distinguish, for example, different integer comparison predicates.
3. For each surviving non-singleton class that needs a summary, use
   `pool.index(loop.getResult(group.front()), {})` for its separate result
   lattices. The representative result identifies the loop and class.
   Keep the summary fixed on these lattices alone. Downstream consumers
   join the symbol normally. Never export an iteration assumption as an
   exit value.
4. Leave statically empty loops to the existing entry path. Use
   `scf::ForOp::getStaticTripCount()` to recognize them. For unknown trip
   counts the proof covers both entry and backedge. An opaque summary can
   lose precision relative to an exact expression. Preserve the existing
   path for exact pass-throughs and identical yields. Test comparisons
   against a known input as well as comparisons between results.

MLIR also provides `unionLatticeAnchors<ScalarLattice>`. This would share
the state object itself. Sparse updates use the anchor's use-def chain, so
we would need to verify that users of every member are rescheduled. Separate
lattices keep the existing subscriptions for each result.

For Mix, prove the inner loop for an arbitrary outer index. Scope its
summary to that execution of the outer body. Keep the outer index on
the store entry and reject uses that require comparing different outer
iterations. No outer loop carries a sum in these examples.

All four product functions use their input array argument only for
`array.read`. Start with direct reads of such inputs and rule out writes
through aliases or escaping references. Treat casts to felt and back to
index as part of the input index expression.

## Initial implementation scope

- Support field elements, integers and indices.
- Support symbolic loop bounds and immutable input array reads.
- Support inner scalar loops within enclosing loops, as required by Mix.
- Support simultaneous induction over multiple candidate classes.
- Use existing symbolic equality without SMT queries.
- Defer general nested recurrences, conditional updates, loop-carried
  arrays and component state.
- Leave weakest-precondition generation unchanged.

## Implementation plan

Work in five steps. Keep all provisional expressions local to the proof.
The only new information that enters the solver is a set of proven
equalities between result positions of the same loop.

### 1. Verify one isolated iteration on the original IR

- Test the single-iteration initializer using the Sum regression. Load
  the nested analysis into a fresh solver and call `initializeAndRun`
  on the loop. Never call the outer initializer from the nested one.
  Seed independent lattices for all arguments and captures before visiting
  the body. Skip the terminator and look up each yield operand, including
  values forwarded directly from a block argument or capture.
- Check the isolation boundary with equal and unequal argument bindings.
  With a shared symbol P and capture X, both Sum yields should be
  `felt.add(P, X)`. With distinct symbols the yields must differ. Check
  that the arguments retain their bindings, no parent results are populated
  and a second round has no state from the first. Fail conservatively on
  missing operands or solver failure.
- Share constant handling, field arithmetic, the felt/index casts and
  supported integer and index arithmetic. Keep the ordinary visitor's
  fallback separate. In the proof, accept only deterministic operations
  whose semantics are fully represented. Check operand and result types
  throughout the expression, including intermediate casts. Reject unmodeled
  flags or predicates. Ignore only known provenance such as `product_source`.
- Compare expressions with `impl::equal` after these checks. Reject missing
  and uninitialized symbols before grouping. Two uninitialized symbols
  compare equal in [SymbolImpls.h](../include/Analysis/SymbolImpls.h).

Keep the prototype separate from publication until these checks pass.
The outer Sum regression should still fail at this stage.

#### Isolation experiment at `58643b8`

A temporary C++ probe linked against the existing LLEQ build passed all
16 runs on the original IR. An outer solver seeded a sentinel on the
first iteration argument and started fresh nested solvers during its
own initialization. Each nested initializer called the existing scalar
transfer on the body in order, excluding the terminator. Any scheduled
revisit would fail the run.

| Fused loop | Body operations per run | Runs |
|---|---:|---:|
| Sum regression | 2 | 3 |
| main65 | 10 | 3 |
| main17 inner loop | 10 | 3 |
| main64 inner loop | 10 | 3 |
| main76 | 12 | 4 |

For each loop, shared, distinct and shared bindings in sequence produced
equal, distinct and equal yields. With only the sums shared in main76,
both pairs of yields differed. Every binding retained its original
symbol, the outer sentinel survived and neither solver created result
lattices for the loop. Select the fused loop explicitly. The main76 file
also contains separate compute and constrain loops with two results each.

This verifies single-iteration isolation without cloning. The probe
supplied the candidate groups manually. Discovering them, refining them
and publishing results to the real store remain to be tested.

### 2a. Stage the enclosing analysis

Implement scheduling separately from proving equalities. Reuse the
existing liveness prepass and scalar and dense visitors. Defer both
initial work and revisits at future stages. Keep the ordinary path for
functions without eligible loops. Before adding summaries, verify that
each barrier sees untouched loop results, that sequential loops see
earlier results and that the final stores match ordinary scheduling.

The [shared header](../include/Analysis/LoopInductionAnalysis.h) declares
`IterationAnalysis` and `StagedAnalysis` in namespace `lleq`. Both use
MLIR's default type ID resolution. The [implementation](../lib/Analysis/LoopInductionAnalysis.cpp)
contains the single-iteration transfer and the scheduling logic.

The Piece 2a draft queues only the current stage. Each visitor tracks
the program points admitted so far. An early dependency notification for
a future point can be skipped because its first scheduled visit will read
the latest inputs. A preorder walk drains both analyses before admitting a
loop with a compatible scalar pair. Functions with multiple top-level
blocks or no eligible loops use the original initialization path.

Instrumentation checked nine barriers across Sum, two sequential-loop
variants and the four saved products. Initial operands were available
and body arguments and loop results had no scalar lattices. In the
diverging sequential case, the second loop saw the first loop's separate
`felt.add` and `felt.sub` expressions. The four unflattened output stores
matched the previous CLI byte for byte. Sequential runs can renumber
unknowns without changing their relationships.

### 2b. Discover candidates and refine the partition

Extend the loop induction analysis under `lib/Analysis/`. Take
an `scf::ForOp` and return groups of result indices. Keep scratch symbols
out of the return value. Use `llvm::SmallVector` for groups and
`llvm::DenseMap<mlir::Value, Symbol>` for local bindings.

1. Walk the product function for eligible loops, including inner loops under
   result-free outer loops. Skip loops with fewer than two compatible
   scalar arguments. Match initial operands, body arguments, yields and
   results by ordinal within each loop. Never pair different loops.
2. Read initial values and captures from the enclosing solver at the
   barrier. Keep their symbols alive across all nested rounds. Bind the
   body arguments separately from their initial expressions.
3. Group equal initial expressions of the same type. Bind each group to
   its representative argument's symbol and the induction variable to
   its own symbol. Evaluate each supported body operation once per round.
4. Split each old group by its yielded expressions. An unsupported yield
   cannot justify a pair. Keep its position separate and reconsider any
   groups depending on it. Abandon the proof for effects or control flow
   that could invalidate otherwise supported expressions.
5. Stop when no group splits or all groups are singletons. Return only
   groups of size two or more. A debug assertion can check that each
   changing round strictly increases the group count.

Exercise two refinements with the dependent counterexample above. Also
test three equal initial values where only two updates agree. Discarding
the entire group would lose the valid pair.

### 3. Publish once before releasing the loop

At the barrier, finish refinement before admitting any loop work. For each
eligible group, initialize its result lattices from one shared symbol
using the analysis pool and the usual `propagateIfChanged` path. Keep
the original yield and iteration-argument joins in place. Do not seed
the body with the exit symbol.

The first Piece 3 experiment exposed a false positive with a shared
`Unknown`. Suppose the loop results both equal `s`. An `scf.if` yields
`(s, s)` on one arm and `(s + x, s - x)` on the other. Anti-unification
retained the same unknown for both joins, incorrectly proving equality.
The implementation uses the representative result's SSA identity
instead. Each result lattice ignores later joins because the proof covers
entry and every backedge. The two branch results have ordinary lattices
and lose the equality when the arms disagree.

The Piece 3 benchmark run
reported both store entries and `out: equivalent` for main17, main64,
main65 and main76 without `--flatten`. The conditional
counterexample and a modified main76 with diverging powers both reported
`out: not equivalent`.

Apply these safeguards before publishing a group.

- Skip statically zero-trip loops entirely.
- Preserve an exact pass-through when a position yields its own iteration
  argument. If a group mixes pass-throughs and changing positions, keep
  the pass-throughs on the ordinary path and summarize only a remaining
  subgroup with at least two members.
- Leave groups yielding the same SSA value to ordinary propagation.
  Two distinct yields that become equal only under the induction
  hypothesis still need the proof. For symbolic bounds, identical yields
  alone give no information about equality on the zero-trip path.

Verify that initialization precedes the first scalar join and that both
result users receive updates. Check the Sum regression first, including
the downstream multiplications. Exercise two independent loops with
identical initial values and different trip counts. Their exit symbols
must remain distinct. Check zero trips, symbolic bounds, direct
pass-throughs and comparisons against an independently computed value.

### 4. Cover immutable input reads and nested sums

- Model a direct `array.read` with `SymbolPool::index` using the original
  input SSA value and all evaluated indices. Check the input's uses across
  the product function. Reject writes, escapes or unresolved aliases
  that might change what either read observes. Cache this check per input.
- Run main65 first. Then run main76 and check that positions 0 and 3
  form one group and 1 and 2 another. Include a negative variant where
  only one power doubles. It must also lose the sum equality.
- For main64 and main17, verify that the inner results feed matching
  indexed writes and constraints. Add a negative case with mismatched
  output indices. Avoid reusing an inner result across outer iterations
  or through an outer recurrence.

The Piece 4 experiments found a gap in checking only reads inside the
loop. Read `input[0]` into `before`, write zero to that slot, then read it
into `after`. Both scalar expressions print as the same indexed input.
Starting two accumulators from these values and adding `before` twice
produces `3 * before` and `2 * before`. Piece 3 incorrectly proved them
equal. The same problem arises when the initial values are zero and the
updates capture `before * before` and `after * after`.

Piece 4 checks array reads recursively in initial expressions
and captures. If an input can change, use the incoming scalar's SSA
identity instead. Repeated uses of one scalar still agree. Separate reads
cannot establish equality from their array and index alone. Both examples
lost the false equality and regained it when the write was removed.
The Piece 4 benchmark run
also confirmed both store entries and output equality for all four
unflattened products.

### 5. Complete regression coverage and measure acceptance

Group related LIT cases in the existing regression file where practical.
Place checks after each example. Check both written entries and the
equivalence verdict without relying on generated unknown numbers.

| Case | Expected evidence |
|---|---|
| Equal starts and matching updates, including mutual dependencies | Output equality survives downstream arithmetic |
| Unequal starts with zero trips | Distinct initial values reach the store |
| Exact pass-throughs or a common yielded input with positive count | Results still compare equal to the original input |
| Unequal starts with identical yields and known positive count | Existing independent proof still succeeds |
| Different updates or a failed dependency | No equality for the affected output |
| Different input indices, mutable reads or unsupported operations | No new proof based on those reads or operations |
| Equal integer and index recurrences | Equality survives conversion to a field output |

The original `tests/product/*/reduce.llzk` fixtures contained identical
IR. A dump at the entry to `runSymbolicAnalyses` showed two single-result
loops in each product. One computes the sum and the other constrains it.
Neither has an argument pair to compare. Keep the positive `XFAIL` until
alignment fuses these loops. The negative fixture subtracts on
the constraint side. Both check the store verdict and both entries.
The [explicitly fused reduction](../tests/product/positive/loop-induction.mlir)
uses the same symbolic bound and reports `out: equivalent`. The original
positive fixture reports `sum: not equivalent`.

Run `cmake --build build --target check-lit` and compare failures and
unexpected passes with the baseline. Run the four saved products below
without `--flatten`. Record commands, revision, timings, exit status,
store output and flattening mode under `zequal-benchmarks/results/`.
Use a shared 600-second deadline across measured stages and clean up
descendant processes. These checks need no WP or SMT invocation.

## Acceptance criteria

The following unflattened benchmarks must report output equivalence
directly from dump-store:

- main17
- main64
- main65
- main76

Add LIT coverage for downstream uses of equivalent results, mutually
dependent equalities, and independent classes with equal initial values
that subsequently diverge.

## Baseline and validation

The local Piece 5 acceptance report
records the working tree at `d93b25d` with Pieces 1 through 4 applied.
All four unflattened runs exited successfully with both store entries and
`out: equivalent`. Each timing measures one CLI invocation including
startup. Piece 5 changed only the regression tests and this document.

| Product | Struct | Elapsed |
|---|---|---:|
| main17 | Mix_0 | 32.4 ms |
| main64 | Mix_0 | 31.3 ms |
| main65 | MixLast_0 | 30.3 ms |
| main76 | Bits2Num_0 | 31.3 ms |

At `58643b8`, the local build returned `out: not equivalent` on all four
saved `zequal-benchmarks/results/mainN/product.llzk` files using
`lleq dump-store --struct NAME` without `--flatten`. The struct names are
`Mix_0` (17 and 64), `MixLast_0` (65) and `Bits2Num_0` (76).
Check that both output entries are present. The verifier compares written
index sets and two empty sets would pass vacuously.

In a main65 variant with initial values 0 and 10 and the same SSA value
yielded twice, the baseline returned distinct initial values for zero trips
and equal outputs for two trips. Failure to prove an inductive equality
must leave other valid proofs available.

Start with pure scalar updates and reads from demonstrably unchanged inputs.
Leave facts unknown when aliasing, effects or control flow prevent a proof.
Keep [#86](https://github.com/project-llzk/LLEQ/issues/86) for unsupported
WP state. [#79](https://github.com/project-llzk/LLEQ/issues/79) may skip
VC generation only when every required equivalence has been established.

Add LIT cases for main65, the nested sums in main17 and main64, and the
reordered pairs in main76. Cover unequal initial values, zero trips,
differing updates and the dependent pair above. Check equivalence outcomes
after each IR example without matching generated symbol IDs.

## First regression

[loop-carried-equivalence.mlir](../tests/product/positive/loop-carried-equivalence.mlir)
starts both accumulators with the same function argument and adds that
argument twice. Multiplication after the loop checks propagation through
downstream uses. On the baseline build, LIT matched both store entries
and failed only at the final `out: equivalent` check. The additions still
contain distinct unknowns.
