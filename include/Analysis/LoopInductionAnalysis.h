/**
 * Copyright 2026 Project LLZK
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "Analysis/ScalarSymbolAnalysis.h"
#include "Analysis/SymbolExpr.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/LogicalResult.h>
#include <llzk/Dialect/Function/IR/Ops.h>
#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/SCF/IR/SCF.h>

namespace lleq {
/// Interpret one iteration under fixed bindings, skipping the loop backedge.
class IterationAnalysis final : public ScalarSymbolAnalysis {
public:
  using ScalarSymbolAnalysis::ScalarSymbolAnalysis;

  mlir::LogicalResult initialize(mlir::Operation *root) override;
};

/// Admit each point once in program order. A dependency may request a visit
/// before its stage opens. The explicit first visit will see the latest inputs.
template <class Base> class StagedAnalysis final : public Base {
  llvm::DenseSet<mlir::ProgramPoint *> admitted;

public:
  using Base::Base;

  void schedule(mlir::DataFlowSolver &solver, mlir::ProgramPoint *point) {
    admitted.insert(point);
    solver.enqueue({point, this});
  }

  mlir::LogicalResult visit(mlir::ProgramPoint *point) override {
    return admitted.contains(point) ? Base::visit(point) : mlir::success();
  }
};

/// Evaluate one straight-line iteration without traversing the loop edges.
/// Bind the induction variable, iteration arguments and captures to symbols
/// in pool. Returned symbols live in that pool, in scf.yield operand order.
/// The caller must establish that input array reads observe immutable data.
llvm::FailureOr<llvm::SmallVector<Symbol>>
evaluateLoopIteration(mlir::scf::ForOp loop, SymbolPool &pool,
                      const llvm::DenseMap<mlir::Value, Symbol> &bindings);

/// Run scalar and store propagation after the required liveness prepass.
/// Converge before entering each eligible loop.
mlir::LogicalResult runSymbolicAnalyses(mlir::DataFlowSolver &solver,
                                        llzk::function::FuncDefOp product,
                                        SymbolPool &pool);
} // namespace lleq
