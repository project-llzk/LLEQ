#include "lleq/CliOptions.h"
#include "Verification/SolverUtils.h"
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/ErrorHandling.h>

namespace lleq::cli {

llvm::cl::OptionCategory lleqCat("LLEQ", "Options to configure LLEQ");

// lleq verify --struct ... --field ... [--enable-store]
// lleq dump-smt --struct ... --field ... [--enable-store]
// lleq dump-store --struct ...

llvm::cl::SubCommand verifyCmd("verify", "Verify struct equivalence");

llvm::cl::SubCommand
    dumpSmtCmd("dump-smt", "Print the SMTLIB encoding of the selected struct");
llvm::cl::SubCommand dumpStoreCmd(
    "dump-store",
    "Print the symbolic store constructed for the selected struct");

llvm::cl::SubCommand wpCmd("wp", "Compute and dump weakest precondition");

// --struct ...
static llvm::cl::opt<std::string> structOpt(
    "struct", llvm::cl::desc("The struct to use for verification/debugging"),
    llvm::cl::sub(llvm::cl::SubCommand::getAll()), llvm::cl::Required);

// --flatten
static llvm::cl::opt<bool>
    flattenOpt("flatten",
               llvm::cl::desc("Flatten loops/arrays before verification?"),
               llvm::cl::sub(llvm::cl::SubCommand::getAll()));

// --field ...
static llvm::cl::opt<std::string> fieldNameOpt(
    "field",
    llvm::cl::desc("The prime field to use for SMT lowering, if not specified "
                   "in the LLZK file"),
    llvm::cl::sub(llvm::cl::SubCommand::getAll()));

// [--enable-store]
static llvm::cl::opt<bool>
    verifyEnableStoreOpt("enable-store",
                         llvm::cl::desc("Enable symbolic store construction"),
                         llvm::cl::sub(verifyCmd));
static llvm::cl::opt<bool>
    dumpEnableStoreOpt("enable-store",
                       llvm::cl::desc("Enable symbolic store construction"),
                       llvm::cl::sub(dumpSmtCmd));

// --solver-timeout=<ms>
static llvm::cl::opt<unsigned> solverTimeoutOpt(
    "solver-timeout",
    llvm::cl::desc("Per-query solver timeout in milliseconds (0 = no timeout)"),
    llvm::cl::value_desc("ms"), llvm::cl::init(lleq::kDefaultSolverTimeoutMs),
    llvm::cl::sub(llvm::cl::SubCommand::getAll()));

static llvm::cl::opt<std::string>
    inputFileOpt(llvm::cl::Positional, llvm::cl::desc("[.llzk file]"),
                 llvm::cl::sub(llvm::cl::SubCommand::getAll()));

SubCmd subCmd() {
  if (verifyCmd) {
    return SubCmd::Verify;
  }
  if (dumpSmtCmd) {
    return SubCmd::DumpSmt;
  }
  if (wpCmd) {
    return SubCmd::WeakestPrecondition;
  }
  return SubCmd::DumpStore;
}

std::string &smtStruct() { return structOpt; }
std::string &fieldName() { return fieldNameOpt; }
bool enableStore() {
  return verifyCmd ? verifyEnableStoreOpt : dumpEnableStoreOpt;
}
bool flattenStruct() { return flattenOpt; }
unsigned solverTimeoutMs() { return solverTimeoutOpt; }
std::string &inputFile() { return inputFileOpt; }

} // namespace lleq::cli
