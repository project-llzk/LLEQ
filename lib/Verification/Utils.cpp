/**
 * Copyright 2026 Project LLZK.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Verification/Utils.h"

#include <llvm/ADT/StringRef.h>
#include <llzk/Analysis/LightweightSignalEquivalenceAnalysis.h>
#include <llzk/Dialect/Function/IR/Ops.h>
#include <llzk/Transforms/LLZKComputeConstrainToProductPass.h>
#include <llzk/Transforms/LLZKTransformationPasses.h>
#include <llzk/Util/SymbolHelper.h>
#include <mlir/Pass/PassManager.h>

using namespace mlir;
using namespace llzk;

namespace lleq::util {
void ensureProductFunc(ModuleOp module, component::StructDefOp structDef) {
  if (structDef.getProductFuncOp()) {
    return;
  }

  auto computeFunc = structDef.getComputeFuncOp();
  auto constrainFunc = structDef.getConstrainFuncOp();
  if (!computeFunc || !constrainFunc) {
    structDef.emitError()
        << "expected the selected struct to define either @product or both "
           "@compute and @constrain";
    return;
  }

  SymbolTableCollection tables;
  LightweightSignalEquivalenceAnalysis equivalence(module);
  ProductAligner aligner(tables, equivalence,
                         /*assumeSubcomponentSoundness=*/true);
  auto productFunc = aligner.alignFuncs(structDef, computeFunc, constrainFunc);
  if (!productFunc) {
    structDef.emitError()
        << "failed to align @compute/@constrain into @product";
    return;
  }

  ensure(succeeded(aligner.alignCalls(productFunc)),
         "failed to align subcomponent calls");

  // Now, try fusing loops
  PassManager pm{module->getContext()};
  pm.addPass(llzk::createFuseProductControlFlowPass());
  ensure(succeeded(pm.run(module)), "failed to align loops");
}

std::string getFQN(llzk::component::StructDefOp structDef) {
  std::string name;
  llvm::raw_string_ostream os{name};
  // "struct-" prefix so that the emitted SMTLIB is syntactically correct
  os << "struct-" << llzk::getFullyQualifiedName(structDef);
  return name;
}

} // namespace lleq::util
