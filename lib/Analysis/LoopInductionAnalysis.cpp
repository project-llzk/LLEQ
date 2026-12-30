/**
 * Copyright 2026 Project LLZK
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Analysis/LoopInductionAnalysis.h"

#include "Analysis/SymbolImpls.h"
#include "Analysis/SymbolicStoreAnalysis.h"

#include <cassert>
#include <llvm/ADT/EquivalenceClasses.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llzk/Dialect/Array/IR/Ops.h>
#include <llzk/Dialect/Cast/IR/Ops.h>
#include <llzk/Dialect/Constrain/IR/Ops.h>
#include <llzk/Dialect/Felt/IR/Ops.h>
#include <llzk/Dialect/Felt/IR/Types.h>
#include <llzk/Dialect/LLZK/IR/Ops.h>
#include <llzk/Dialect/Struct/IR/Ops.h>
#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Visitors.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Transforms/RegionUtils.h>

namespace lleq {
namespace {
/// ScalarSymbolAnalysis's generic fallback omits semantic attributes. Limit
/// it to operations whose semantics are fixed for the supported inputs.
bool isSupported(mlir::Operation &op) {
  if (auto read = llvm::dyn_cast<llzk::array::ReadArrayOp>(op)) {
    auto arg = llvm::dyn_cast<mlir::BlockArgument>(read.getArrRef());
    return arg &&
           llvm::isa<llzk::function::FuncDefOp>(arg.getOwner()->getParentOp());
  }
  if (auto cast = llvm::dyn_cast<llzk::cast::IntToFeltOp>(op)) {
    return cast.getOverflow() == llzk::cast::OverflowSemantics::ASSERT &&
           op.getOperand(0).getType().isIndex();
  }
  if (auto cast = llvm::dyn_cast<llzk::cast::FeltToIndexOp>(op)) {
    return cast.getOverflow() == llzk::cast::OverflowSemantics::ASSERT;
  }
  if (auto constant = llvm::dyn_cast<mlir::arith::ConstantOp>(op)) {
    auto attr = llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue());
    return attr && attr.getValue().getBitWidth() <= 64;
  }
  if (llvm::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp>(
          op)) {
    auto flags =
        llvm::cast<mlir::arith::ArithIntegerOverflowFlagsInterface>(&op);
    return op.getResult(0).getType().isIntOrIndex() &&
           !flags.hasNoSignedWrap() && !flags.hasNoUnsignedWrap();
  }
  return llvm::isa<llzk::felt::FeltConstantOp, llzk::felt::AddFeltOp,
                   llzk::felt::SubFeltOp, llzk::felt::MulFeltOp>(op);
}

bool isBound(Symbol value) { return value && !llvm::isa<Uninitialized>(value); }

/// Asserting index casts are not speculatable. Leave them in place, including
/// casts that compute the output index for the code following the inner loop.
bool isIndexCast(mlir::Operation &op) {
  return llvm::isa<llzk::cast::IntToFeltOp, llzk::cast::FeltToIndexOp>(op) &&
         isSupported(op);
}

/// Check whether scalar computations before the loop could sink into its
/// body. Work backwards so a chain is accepted only if all its uses qualify.
bool hasSinkablePrefix(mlir::scf::ForOp inner) {
  llvm::SmallPtrSet<mlir::Operation *, 8> sinkable;
  for (auto *op = inner->getPrevNode(); op; op = op->getPrevNode()) {
    if (isIndexCast(*op)) {
      continue;
    }
    if (!isSupported(*op) || !mlir::isPure(op) ||
        !llvm::all_of(op->getUsers(), [&](mlir::Operation *user) {
          // A use by the loop itself (bounds, step or init) cannot sink.
          return inner->isProperAncestor(user) || sinkable.contains(user);
        })) {
      return false;
    }
    sinkable.insert(op);
  }
  return true;
}

/// Recognize the output-only suffix of Mix. The witness buffer is local
/// and cannot escape except through its member write. The constraint read
/// feeds only the equality with the corresponding inner-loop result.
bool hasOutputOnlySuffix(mlir::scf::ForOp inner) {
  for (auto *op = inner->getNextNode(); !llvm::isa<mlir::scf::YieldOp>(op);
       op = op->getNextNode()) {
    if (isIndexCast(*op)) {
      continue;
    }
    if (auto write = llvm::dyn_cast<llzk::array::WriteArrayOp>(op)) {
      auto buffer = write.getArrRef();
      if (write.getRvalue().getDefiningOp() != inner.getOperation() ||
          !llvm::isa_and_nonnull<llzk::NonDetOp, llzk::array::CreateArrayOp>(
              buffer.getDefiningOp()) ||
          !llvm::all_of(buffer.getUsers(), [&](mlir::Operation *use) {
            return use == op || llvm::isa<llzk::component::MemberWriteOp>(use);
          })) {
        return false;
      }
      continue;
    }
    auto read = llvm::dyn_cast<llzk::array::ReadArrayOp>(op);
    if (!read ||
        !read.getArrRef().getDefiningOp<llzk::component::MemberReadOp>() ||
        !read.getResult().hasOneUse()) {
      return false;
    }
    auto &use = *read.getResult().use_begin();
    auto eq = llvm::dyn_cast<llzk::constrain::EmitEqualityOp>(use.getOwner());
    if (!eq || eq.getOperation() != op->getNextNode()) {
      return false;
    }
    auto other = use.getOperandNumber() == 0 ? eq.getRhs() : eq.getLhs();
    if (other.getDefiningOp() != inner.getOperation()) {
      return false;
    }
    op = eq;
  }
  return true;
}

bool isScalar(mlir::Type type) {
  return type.isIntOrIndex() || llvm::isa<llzk::felt::FeltType>(type);
}

/// An array index names a stable value only if the input cannot be
/// written or escape, including through uses outside the loop.
bool isReadOnly(mlir::Value input) {
  return llvm::all_of(input.getUsers(), [](mlir::Operation *use) {
    return llvm::isa<llzk::array::ReadArrayOp>(use);
  });
}

/// A nested barrier is safe only inside result-free outer loops. A carried
/// outer argument could change after the inner loop has been summarized.
bool needsBarrier(mlir::scf::ForOp loop) {
  if (loop.getNumResults() < 2) {
    return false;
  }
  // Only the innermost loop gets a barrier. Reject a whole imperfect nest,
  // including siblings and conditionals, even if a child looks eligible.
  llvm::SmallDenseSet<mlir::Value> inputs;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (!isSupported(op)) {
      return false;
    }
    if (auto read = llvm::dyn_cast<llzk::array::ReadArrayOp>(op)) {
      auto input = read.getArrRef();
      if (inputs.insert(input).second && !isReadOnly(input)) {
        return false;
      }
    }
  }
  auto inner = loop;
  while (auto outer = llvm::dyn_cast<mlir::scf::ForOp>(inner->getParentOp())) {
    if (outer.getNumResults() || !hasSinkablePrefix(inner) ||
        !hasOutputOnlySuffix(inner)) {
      return false;
    }
    inner = outer;
  }
  if (!llvm::isa<llzk::function::FuncDefOp>(inner->getParentOp())) {
    return false;
  }
  llvm::SmallDenseSet<mlir::Type> types;
  for (auto type : loop.getResultTypes()) {
    if (isScalar(type) && !types.insert(type).second) {
      return true;
    }
  }
  return false;
}

using Group = llvm::SmallVector<unsigned>;
using Classes = llvm::EquivalenceClasses<unsigned>;

/// Check the entire incoming expression. Initial values and captures may
/// contain reads made on opposite sides of a write, even for a scalar body.
bool isStable(Symbol symbol) {
  if (!isBound(symbol)) {
    return false;
  }
  if (auto *call = llvm::dyn_cast<OpCall>(symbol)) {
    return llvm::all_of(call->arguments, isStable);
  }
  if (auto *index = llvm::dyn_cast<Index>(symbol)) {
    // An empty index list denotes the SSA value itself, not a load.
    return index->indices.empty() || (isReadOnly(index->signal) &&
                                      llvm::all_of(index->indices, isStable));
  }
  return true;
}

/// Union-find only merges classes. Rebuild it each round, allowing a
/// pair to join only if it also agreed in the previous round.
Classes classify(mlir::scf::ForOp loop, llvm::ArrayRef<Symbol> symbols,
                 const Classes *previous = nullptr) {
  Classes classes;
  for (unsigned i : llvm::seq(loop.getNumResults())) {
    classes.insert(i);
    auto type = loop.getResult(i).getType();
    if (!isScalar(type)) {
      continue;
    }
    for (unsigned j : llvm::seq(i)) {
      if (type == loop.getResult(j).getType() &&
          (!previous || previous->isEquivalent(i, j)) &&
          impl::equal(symbols[i], symbols[j])) {
        classes.unionSets(j, i);
        break;
      }
    }
  }
  return classes;
}

/// Prove simultaneous equalities at an eligible loop's entry barrier.
/// Only result positions escape the isolated iteration analyses.
llvm::SmallVector<Group, 4> findEquivalentIterArgs(mlir::scf::ForOp loop,
                                                   mlir::DataFlowSolver &solver,
                                                   SymbolPool &pool) {
  auto incoming = [&](mlir::Value value) -> Symbol {
    auto *lat = solver.lookupState<ScalarLattice>(value);
    if (lat && isStable(lat->getValue())) {
      return lat->getValue();
    }
    // For uncertain inputs, only repeated uses of the same SSA value agree.
    return pool.index(value, {});
  };
  auto args = loop.getRegionIterArgs();
  auto initial = llvm::map_to_vector(loop.getInitArgs(), incoming);
  auto classes = classify(loop, initial);
  unsigned count = classes.getNumClasses();
  if (count == args.size()) {
    return {};
  }

  llvm::SetVector<mlir::Value> captures;
  mlir::getUsedValuesDefinedAbove(loop->getRegions(), captures);
  llvm::DenseMap<mlir::Value, Symbol> bindings;
  for (auto value : captures) {
    bindings[value] = incoming(value);
  }
  auto iv = loop.getInductionVar();
  bindings[iv] = pool.index(iv, {});

  while (count < args.size()) {
    // Each leader identifies one arbitrary value, including singletons.
    for (const auto *entry : classes) {
      if (entry->isLeader()) {
        auto symbol = pool.index(args[entry->getData()], {});
        for (unsigned i : classes.members(*entry)) {
          bindings[args[i]] = symbol;
        }
      }
    }
    auto yields = evaluateLoopIteration(loop, pool, bindings);
    if (mlir::failed(yields)) {
      return {};
    }
    auto next = classify(loop, *yields, &classes);
    auto nextCount = next.getNumClasses();
    if (nextCount == count) {
      break;
    }
    assert(nextCount > count && "refinement must split a class");
    classes = next;
    count = nextCount;
  }

  llvm::SmallVector<Group, 4> groups;
  for (const auto *entry : classes) {
    if (entry->isLeader() && !llvm::hasSingleElement(classes.members(*entry))) {
      groups.push_back(llvm::to_vector(classes.members(*entry)));
    }
  }
  return groups;
}

/// Seed only loop exits. The ordinary backedge joins must still compute
/// the body state independently of the induction hypothesis.
void publishLoopEqualities(mlir::scf::ForOp loop, mlir::DataFlowSolver &solver,
                           SymbolPool &pool) {
  if (auto trips = loop.getStaticTripCount(); trips && trips->isZero()) {
    return;
  }

  auto args = loop.getRegionIterArgs();
  auto yields = loop.getBody()->getTerminator()->getOperands();
  for (auto &group : findEquivalentIterArgs(loop, solver, pool)) {
    // Preserve exact pass-throughs and common yields. Summarizing either
    // could lose an existing equality with an independently computed value.
    llvm::erase_if(group, [&](unsigned i) { return yields[i] == args[i]; });
    if (group.size() < 2 || llvm::all_of(group, [&](unsigned i) {
          return yields[i] == yields[group.front()];
        })) {
      continue;
    }

    // Use the representative result as an opaque scalar. A shared Unknown
    // would survive even a downstream join with a divergent branch.
    auto summary = pool.index(loop.getResult(group.front()), {});
    for (unsigned i : group) {
      auto *lat = solver.getOrCreateState<ScalarLattice>(loop.getResult(i));
      solver.propagateIfChanged(lat, lat->setLoopSummary(summary));
    }
  }
}

} // namespace

mlir::LogicalResult IterationAnalysis::initialize(mlir::Operation *root) {
  auto *body = llvm::cast<mlir::scf::ForOp>(root).getBody();
  // SSA order suffices here. Visiting the block start or terminator would
  // propagate initial values or yields into the assumed iteration state.
  for (auto &op : body->without_terminator()) {
    if (op.getNumResults() != 1 || !isSupported(op)) {
      return mlir::failure();
    }
    llvm::SmallVector<const ScalarLattice *> operands;
    for (auto value : op.getOperands()) {
      auto *input = getLatticeElement(value);
      if (!isBound(input->getValue())) {
        return mlir::failure();
      }
      operands.push_back(input);
    }
    auto *result = getLatticeElement(op.getResult(0));
    if (mlir::failed(visitOperation(&op, operands, {result}))) {
      return mlir::failure();
    }
  }
  return mlir::success();
}

llvm::FailureOr<llvm::SmallVector<Symbol>>
evaluateLoopIteration(mlir::scf::ForOp loop, SymbolPool &pool,
                      const llvm::DenseMap<mlir::Value, Symbol> &bindings) {
  mlir::DataFlowSolver solver;
  solver.load<IterationAnalysis>(pool);
  for (auto arg : loop.getBody()->getArguments()) {
    if (!isBound(bindings.lookup(arg))) {
      return mlir::failure();
    }
  }
  for (auto [value, symbol] : bindings) {
    // A result from an earlier round must never pre-populate a body op.
    if (!isBound(symbol) ||
        (value.getDefiningOp() && value.getParentBlock() == loop.getBody())) {
      return mlir::failure();
    }
    solver.getOrCreateState<ScalarLattice>(value)->getValue() = symbol;
  }
  if (mlir::failed(solver.initializeAndRun(loop))) {
    return mlir::failure();
  }

  // A yield can also forward a block argument or capture directly.
  llvm::SmallVector<Symbol> yields;
  for (auto value : loop.getBody()->getTerminator()->getOperands()) {
    auto *lat = solver.lookupState<ScalarLattice>(value);
    if (!lat || !isBound(lat->getValue())) {
      return mlir::failure();
    }
    yields.push_back(lat->getValue());
  }
  return yields;
}

mlir::LogicalResult runSymbolicAnalyses(mlir::DataFlowSolver &solver,
                                        llzk::function::FuncDefOp product,
                                        SymbolPool &pool) {
  llvm::SmallPtrSet<mlir::Operation *, 4> barriers;
  product.walk([&](mlir::scf::ForOp loop) {
    if (needsBarrier(loop)) {
      barriers.insert(loop);
    }
  });
  // A lexical prefix need not dominate a loop in an arbitrary CFG.
  if (barriers.empty() || !llvm::hasSingleElement(product.getFunctionBody())) {
    solver.load<ScalarSymbolAnalysis>(pool);
    solver.load<SymbolicStoreAnalysis>(pool);
    return solver.initializeAndRun(product);
  }

  auto *scalar = solver.load<StagedAnalysis<ScalarSymbolAnalysis>>(pool);
  auto *store = solver.load<StagedAnalysis<SymbolicStoreAnalysis>>(pool);
  // The usual initializers walk the entire function, bypassing visit().
  // Drain just the queued points and their dependencies at each barrier.
  auto converge = [&] {
    return solver.initializeAndRun(
        product, [](mlir::DataFlowAnalysis &) { return false; });
  };
  auto &entry = product.getFunctionBody().front();
  for (auto arg : entry.getArguments()) {
    scalar->setToEntryState(solver.getOrCreateState<ScalarLattice>(arg));
  }

  auto walk = product.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (barriers.contains(op)) {
      if (mlir::failed(converge())) {
        return mlir::WalkResult::interrupt();
      }
      // The incoming state is available here, before either analysis
      // propagates loop operands or yields to the loop results.
      assert(llvm::none_of(op->getResults(),
                           [&](mlir::Value value) {
                             return solver.lookupState<ScalarLattice>(value);
                           }) &&
             "loop result visited before its barrier");
      publishLoopEqualities(llvm::cast<mlir::scf::ForOp>(op), solver, pool);
    }
    if (op != product.getOperation()) {
      auto *point = solver.getProgramPointAfter(op);
      scalar->schedule(solver, point);
      store->schedule(solver, point);
    }
    for (auto &region : op->getRegions()) {
      for (auto &block : region) {
        auto *start = solver.getProgramPointBefore(&block);
        // Preserve the block subscriptions normally set up by the initializers.
        auto *live = solver.getOrCreateState<mlir::dataflow::Executable>(start);
        live->blockContentSubscribe(scalar);
        live->blockContentSubscribe(store);
        if (&block != &entry) {
          scalar->schedule(solver, start);
        }
        store->schedule(solver, start);
      }
    }
    return mlir::WalkResult::advance();
  });
  return walk.wasInterrupted() ? mlir::failure() : converge();
}
} // namespace lleq
