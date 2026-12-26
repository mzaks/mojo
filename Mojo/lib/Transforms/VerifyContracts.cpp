//===- VerifyContracts.cpp - Modular contract verification on LIT ---------===//
//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Verifies each `lit.fn` once, before elaboration and inlining, against the
// `where` contracts of the functions it calls (see
// Mojo/proposals/modular-verification.md):
//
// - the function's own `kgen.requires` clauses are assumed at its entry;
// - at every `lit.call` to a callee with `kgen.requires` clauses, the clauses,
//   instantiated with the call's arguments, are obligations at the call;
// - nothing else about a callee is used: its results are unknowns, and memory
//   reachable through its `mut` reference arguments is unknown after the call.
//
// Integer and Boolean operators (`SIMD` methods on a width-1 integer dtype,
// `Bool` conversions) are modelled directly as bit-vector and Boolean
// operations, and `len(x)` as an uninterpreted function of `x`'s value.
// Local variables are tracked through `lit.var.decl`, `lit.ref.store` and
// `lit.ref.load`, fields through `lit.ref.struct.ger`, and `ref` locals to
// what they refer to. Control flow: `hlcf.if`, `hlcf.return`, `lit.try`, and
// `hlcf.loop`, whose invariants are found with Houdini over small templates
// (bounds against 0, values before the loop, lengths, and other loop
// variables). `range` iteration is modelled as the stdlib defines it.
// Anything else (comptime control flow, loops with loop-carried values) is
// not analyzed yet: memory is unknown after it, and the obligations inside
// it are reported as not analyzed.
//
// Obligations are answered by an external `z3` process, one per function,
// with a deterministic resource limit per query and a wall-clock cap on the
// process. Results are reported as MLIR diagnostics on the calls.
//
//===----------------------------------------------------------------------===//

#include "Mojo/ToolCommon/KGENPasses.h"

#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/POPDialect/POPAttrs.h"
#include "Mojo/TransformUtils/ContractUtils.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/xxhash.h"

#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <poll.h>
#include <set>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#ifdef __APPLE__
#include <crt_externs.h>
#define SOLVER_ENVIRON (*_NSGetEnviron())
#else
extern char **environ;
#define SOLVER_ENVIRON environ
#endif

using namespace M;
using namespace KGEN;

namespace M::KGEN {
#define GEN_PASS_DEF_VERIFYCONTRACTS
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {

using MaybeTerm = std::optional<std::string>;

/// An SMT sort: a bit-vector of some width, or Bool.
struct Sort {
  bool isBool = false;
  unsigned width = 64;
  bool isSigned = true;

  std::string str() const {
    return isBool ? "Bool" : "(_ BitVec " + std::to_string(width) + ")";
  }
};

/// Whether the IR printer can print `entity`: it asserts on a member alias
/// whose sugared value is not a type (seen in max/kernels/src/algorithm,
/// where `--mlir-print-ir-after-all` asserts too).
template <typename Entity>
bool printable(Entity entity) {
  bool ok = true;
  entity.walk([&](SugarAttr sugar) {
    if (sugar.getKind() == SugarKind::MemberAlias &&
        !isa<TypeParamAttr>(sugar.getSugared()))
      ok = false;
  });
  return ok;
}

/// The printed IR of `type`, or "<unprintable>" (which no model matches,
/// so its values are opaque).
std::string printed(Type type) {
  if (!printable(type))
    return "<unprintable>";
  std::string text;
  llvm::raw_string_ostream os(text);
  type.print(os);
  return text;
}

std::string printed(Attribute attr) {
  if (!printable(attr))
    return "<unprintable>";
  std::string text;
  llvm::raw_string_ostream os(text);
  attr.print(os);
  return text;
}

/// The integer dtype named in printed IR (`dtype index`, `dtype = si32`), as
/// a sort.
std::optional<Sort> dtypeSort(StringRef text) {
  static llvm::Regex re("dtype (= )?([a-z0-9]+)");
  SmallVector<StringRef> m;
  if (!re.match(text, &m))
    return std::nullopt;
  // Not one inside an expression still to be evaluated, which only names
  // it (`_get_index_type[Layout[...]](space)` names `index` in the
  // layout's type, and gives `int32`).
  // (Printed inside a type, such an expression is `apply(...)`.)
  StringRef before = text.take_front(m[0].data() - text.data());
  if (before.contains("#kgen.param.") || before.contains("apply("))
    return std::nullopt;
  StringRef name = m[2];
  if (name == "index")
    return Sort{false, 64, true};
  if (name == "uindex")
    return Sort{false, 64, false};
  bool isSigned = name.consume_front("si");
  if (!isSigned && !name.consume_front("ui"))
    return std::nullopt;
  unsigned width;
  if (name.getAsInteger(10, width) || !llvm::is_contained({8u, 16u, 32u, 64u},
                                                          width))
    return std::nullopt;
  return Sort{false, width, isSigned};
}

/// The elements of a printed list whose opening bracket was just consumed
/// from `text` (`a, b<c, d>]`), up to its closing `]` or `>`; `text` is
/// left after it. The arrow of a function type (`-> T`) is not a bracket.
SmallVector<StringRef> listElements(StringRef &text) {
  SmallVector<StringRef> elements;
  int depth = 0;
  size_t start = 0;
  for (size_t c = 0; c < text.size(); ++c) {
    char ch = text[c];
    if (ch == '>' && c > 0 && text[c - 1] == '-')
      continue;
    if (ch == '<' || ch == '[' || ch == '(' || ch == '{') {
      ++depth;
    } else if ((ch == ']' || ch == '>') && depth == 0) {
      if (!text.slice(start, c).trim().empty())
        elements.push_back(text.slice(start, c).trim());
      text = text.drop_front(c + 1);
      return elements;
    } else if (ch == '>' || ch == ')' || ch == '}' || ch == ']') {
      --depth;
    } else if (ch == ',' && depth == 0) {
      elements.push_back(text.slice(start, c).trim());
      start = c + 1;
    }
  }
  text = StringRef();
  return {};
}

/// List `which` (0 the shape, 1 the strides) of a printed `TileTensor`
/// layout type, as one printed type per mode; empty if it is not one.
SmallVector<StringRef> layoutList(StringRef layout, unsigned which) {
  size_t at = layout.find("@layout::@layout::@Layout<");
  if (at == StringRef::npos)
    return {};
  StringRef rest = layout.drop_front(at);
  SmallVector<StringRef> elements;
  for (unsigned i = 0; i <= which; ++i) {
    size_t open = rest.find('[');
    if (open == StringRef::npos)
      return {};
    rest = rest.drop_front(open + 1);
    elements = listElements(rest);
  }
  return elements;
}

/// The value of a printed `ComptimeInt` type with a literal value
/// (`ComptimeInt<:T {:scalar<index> 8}>`). An unevaluated one
/// (`ComptimeInt<:T apply(f, 8, 4)>`, from `vectorize`) has its operands
/// printed, not its value, and gives none.
std::optional<int64_t> comptimeIntValue(StringRef type) {
  static llvm::Regex literal("\\{:scalar<index> (-?[0-9]+)\\}>$");
  SmallVector<StringRef> m;
  int64_t n;
  if (!type.starts_with("@std::@utils::@coord::@ComptimeInt<") ||
      type.contains("apply(") || !literal.match(type, &m) ||
      m[1].getAsInteger(10, n))
    return std::nullopt;
  return n;
}

/// Whether a printed mode type of a layout's shape or strides is an extent
/// known only at run time: an integer (`Int`, `Scalar[dtype]`).
bool isRuntimeExtent(StringRef type) {
  return type.starts_with("@std::@simd::@SIMD<");
}

/// Whether printed parameter or type text names SIMD width 1.
bool isWidthOne(StringRef text) {
  return text.contains("{1}") || text.contains("_mlir_value = 1}");
}

/// The sort of a value of `type`: an integer (`Int`, `SIMD` of an integer
/// dtype and width 1, `index`, `kgen.scalar<index>`), a Boolean, or else an
/// opaque 64-bit handle (structs, references).
/// The struct type `type` names: itself, or the one a parameter type that
/// keeps an alias (`!kgen.param<:meta<...> sugar_preserved(...)>`, the
/// `MutPointer` a method's `self` is declared as) stands for.
LIT::StructType structTypeOf(Type type) {
  return dyn_cast_or_null<LIT::StructType>(KGEN::getCanonicalType(type));
}

Sort sortOf(Type type) {
  std::string text = printed(type);
  StringRef t(text);
  if (t == "!lit.struct<@std::@builtin::@bool::@Bool>" ||
      t == "!kgen.scalar<bool>" || t == "i1")
    return {true, 1, false};
  if (t == "index")
    return {false, 64, true};
  // `Int` and other scalars, possibly behind a comptime alias.
  t.consume_front("!kgen.param<:meta<");
  if (t.starts_with("!lit.struct<@std::@simd::@SIMD<") && isWidthOne(t))
    if (std::optional<Sort> sort = dtypeSort(t))
      return *sort;
  if (t.starts_with("!kgen.scalar<"))
    if (std::optional<Sort> sort =
            dtypeSort(("dtype " + t.drop_front(13).drop_back(1)).str()))
      return *sort;
  return {false, 64, false};
}

/// Whether values of `type` are integers or Booleans the encoding models
/// exactly (not opaque handles).
bool isScalar(Type type) {
  std::string text = printed(type);
  StringRef t(text);
  if (sortOf(type).isBool || t == "index" || t.starts_with("!kgen.scalar<"))
    return true;
  t.consume_front("!kgen.param<:meta<");
  return t.starts_with("!lit.struct<@std::@simd::@SIMD<") && isWidthOne(t) &&
         dtypeSort(t).has_value();
}

std::string bvConst(int64_t value, unsigned width) {
  // Truncated to the width: a literal like 255 is a valid `UInt8`, and
  // wider values wrap as the dtype does.
  APInt bits = APInt(64, static_cast<uint64_t>(value)).trunc(width);
  return "(_ bv" + llvm::toString(bits, 10, /*Signed=*/false) + " " +
         std::to_string(width) + ")";
}

/// The struct a local closure (`def g(): ...` in `f`) is lowered to
/// (`closure$f(...)::g::__storage`): its captures are the fields (by
/// reference for `mut` and borrowed ones, else by value), its parameters
/// the captures' origins and the parameters of `f` the body reads, and its
/// members the capture constructor, the body (`g()`), and the `__call__`
/// wrapper that calls it. The struct `fn` is a member of, when it is such
/// a closure; null otherwise.
LIT::StructDeclOp closureStructOf(LIT::FnOp fn) {
  auto parent =
      fn ? fn->getParentOfType<LIT::StructDeclOp>() : LIT::StructDeclOp();
  if (!parent)
    return {};
  StringRef name = parent.getSymName();
  if (!name.starts_with("closure$") || !name.ends_with("::__storage"))
    return {};
  return parent;
}

/// The storage struct type of a local closure, for a value of it or a
/// reference to one; null for any other type.
LIT::StructType closureTypeOf(Type type) {
  if (auto ref = dyn_cast<LIT::RefType>(type))
    type = ref.getElementType();
  auto st = structTypeOf(type);
  if (!st)
    return {};
  StringRef leaf = st.getSymbol().getLeafReference().getValue();
  if (!leaf.starts_with("closure$") || !leaf.ends_with("::__storage"))
    return {};
  return st;
}

/// The type value `attr` is a view of: a type passed where a wider trait is
/// expected (`upcast`), or given conformances it does not declare itself
/// (`extension`, how a closure whose convention differs from the trait's is
/// passed), is the same type.
TypedAttr stripTypeViews(TypedAttr attr) {
  while (true) {
    if (auto upcast = dyn_cast<UpcastAttr>(attr))
      attr = upcast.getInputTypeValue();
    else if (auto extension = dyn_cast<ExtensionAttr>(attr))
      attr = extension.getAnchor();
    else
      return attr;
  }
}

/// A capture of a local closure the closure writes: the parameter of its
/// storage struct (printed) is a mutable origin.
bool mutableCapture(StringRef param) {
  return param.contains("!lit.origin<true>");
}

/// The local closures a walk handed to a function without reaching a call
/// of them in its body (the body passes them on where the walk does not
/// follow: a kernel launch, a body nested too deeply): shared by the runs,
/// which verify these closures on their own afterwards.
struct UnreachedClosures {
  std::mutex mutex;
  DenseSet<Operation *> closures;
};

/// The traits of functions to call, one per convention of the closure's
/// `self` (a closure conforms to those its own convention allows).
constexpr StringRef closureTraits[] = {UNI_CLOSURE_TRAIT_IMM_NAME,
                                       UNI_CLOSURE_TRAIT_MUT_NAME,
                                       UNI_CLOSURE_TRAIT_DEINIT_NAME};

/// Whether `type` is a parameter of a closure trait, or names one.
bool namesClosureTrait(Type type) {
  std::string text = printed(type);
  return llvm::any_of(closureTraits, [&](StringRef name) {
    return StringRef(text).contains(name);
  });
}

/// Whether `callee` takes its argument `index` as a function to call (a
/// parameter of the closure trait, `func: Some[def(Int)]` or `F:
/// def(var T)`): a local closure passed there is handed to be called, not
/// stored as a value (`Tuple(f)`, `Optional(f)`).
bool closureParam(LIT::FnOp callee, unsigned index) {
  if (!callee || callee.getFunctionBody().empty())
    return false;
  Block &entry = callee.getFunctionBody().front();
  if (index >= entry.getNumArguments())
    return false;
  Type type = entry.getArgument(index).getType();
  if (auto ref = dyn_cast<LIT::RefType>(type))
    type = ref.getElementType();
  return namesClosureTrait(type);
}

/// The source file of a location, when it has one.
std::optional<StringRef> fileOf(Location loc) {
  if (auto file = dyn_cast<FileLineColLoc>(loc))
    return file.getFilename().getValue();
  if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location inner : fused.getLocations())
      if (std::optional<StringRef> file = fileOf(inner))
        return file;
    return std::nullopt;
  }
  if (auto name = dyn_cast<mlir::NameLoc>(loc))
    return fileOf(name.getChildLoc());
  if (auto site = dyn_cast<mlir::CallSiteLoc>(loc))
    return fileOf(site.getCallee());
  return std::nullopt;
}

/// `callee`'s symbol as `a::b::c`, and its parameter values as text.
struct CalleeName {
  std::string path;
  SmallVector<std::string> params;
};

/// The parameter values `symbol` binds, as the scope enclosing it sees
/// them. A generator with input parameters left (a function passed on with
/// some of its parameters unbound) gives its body's, which name those
/// inputs.
static ArrayRef<TypedAttr> boundParamValues(FuncSymbolGenerator symbol) {
  return symbol.isFullyBound() ? symbol.getParamValues()
                               : symbol.getFuncSymbol().getParamValues();
}

/// In a printed dtype: the index type `layout` chooses for a tensor.
static constexpr llvm::StringLiteral kLayoutIndexType =
    "@layout::@tile_tensor::@\"_get_index_type[";

/// The claim of a conversion whose types a parameter gives.
static constexpr llvm::StringLiteral kParametricConversion =
    "that this conversion to an integer type given by a parameter keeps "
    "the value";

/// The claim of a conversion to a type that is not evaluated.
static constexpr llvm::StringLiteral kUnevaluatedConversion =
    "that this conversion to an integer type computed at compile time "
    "keeps the value";

/// What `_get_index_type[LayoutType](address_space)` of the `layout`
/// package gives, from the printed call, where its arguments decide it:
/// `int32` in shared and constant GPU memory, and for a layout whose shape
/// and strides are all static and that spans fewer than 2^31 elements;
/// `int64` otherwise. None where they do not (a parameter not yet given, a
/// nested shape), or for any other text.
static std::optional<Sort> layoutIndexType(StringRef text) {
  static constexpr StringLiteral kCall =
      "#kgen.param.expr<apply, #kgen.gen<#kgen.func.symbol<"
      "@layout::@tile_tensor::@\"_get_index_type[";
  if (!text.starts_with(kCall))
    return std::nullopt;
  Sort narrow{false, 32, true}, wide{false, 64, true};
  // The address space, as its number (LLVM's): 3 is shared, 4 constant.
  static llvm::Regex spaceRe(
      "= \\{([0-9]+)\\}\\}> : "
      "!lit.struct<@std::@memory::@address_space::@AddressSpace>> : "
      "!lit.struct<@std::@builtin::@dtype::@DType>$");
  std::optional<unsigned> space;
  SmallVector<StringRef> m;
  unsigned number;
  if (spaceRe.match(text, &m) && !m[1].getAsInteger(10, number))
    space = number;
  if (space && (*space == 3 || *space == 4))
    return narrow;
  // The layout's shape and stride types: static sizes, or not.
  size_t at = text.find("@layout::@layout::@Layout<");
  if (at == StringRef::npos)
    return std::nullopt;
  StringRef rest = text.drop_front(at);
  static llvm::Regex sizeRe("\\{:scalar<index> (-?[0-9]+)\\}>$");
  bool known = true;
  SmallVector<int64_t> sizes[2];
  for (SmallVector<int64_t> &list : sizes) {
    size_t open = rest.find('[');
    if (open == StringRef::npos)
      return std::nullopt;
    rest = rest.drop_front(open + 1);
    for (StringRef element : listElements(rest)) {
      int64_t size;
      if (isRuntimeExtent(element)) {
        known = false;
      } else if (element.starts_with("@std::@utils::@coord::@ComptimeInt<") &&
                 sizeRe.match(element, &m) && !m[1].getAsInteger(10, size)) {
        list.push_back(size);
      } else {
        return std::nullopt;
      }
    }
  }
  if (known) {
    if (sizes[0].size() != sizes[1].size())
      return std::nullopt;
    llvm::APInt cosize(128, 1);
    for (auto [shape, stride] : llvm::zip(sizes[0], sizes[1]))
      cosize += llvm::APInt(128, shape - 1, /*isSigned=*/true) *
                llvm::APInt(128, stride, /*isSigned=*/true);
    if (cosize.sge(0) && cosize.slt(llvm::APInt(128, uint64_t(1) << 31)))
      return narrow;
  }
  return space ? std::optional<Sort>(wide) : std::nullopt;
}

/// "a signed 32-bit integer".
static std::string sortName(Sort sort) {
  return std::string(sort.isSigned ? "a signed " : "an unsigned ") +
         std::to_string(sort.width) + "-bit integer";
}

/// "si32".
static std::string variantName(Sort sort) {
  return (sort.isSigned ? "si" : "ui") + std::to_string(sort.width);
}

/// Whether `call` is an integer conversion (`Scalar[dtype](n)`) between
/// types of which one is given by a parameter of the function it is in: what
/// it may lose is known only where that parameter has a value.
static bool isParametricConversion(LIT::CallOp call) {
  auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
  if (!symbol || call.getNumOperands() != 1)
    return false;
  ArrayRef<FlatSymbolRefAttr> nested = symbol.getSymbol().getNestedReferences();
  if (nested.size() < 2 ||
      !nested.back().getValue().starts_with("__init__[::DType](::SIMD[") ||
      nested[nested.size() - 2].getValue() != "SIMD")
    return false;
  ArrayRef<TypedAttr> bound = boundParamValues(symbol);
  bool found = false;
  for (size_t i : {size_t(0), size_t(2)})
    if (i < bound.size())
      Attribute(bound[i]).walk([&](ParamDeclRefAttr) { found = true; });
  return found;
}

std::optional<CalleeName> calleeName(Attribute callee) {
  auto symbol = FuncSymbolGenerator::dynCast(callee);
  if (!symbol)
    return std::nullopt;
  CalleeName name;
  SymbolRefAttr ref = symbol.getSymbol();
  name.path = ref.getRootReference().str();
  for (FlatSymbolRefAttr nested : ref.getNestedReferences())
    name.path += "::" + nested.getValue().str();
  for (TypedAttr param : boundParamValues(symbol))
    name.params.push_back(printed(param));
  return name;
}

/// `fn`, or, if the parser split it for its checked preconditions (it then
/// only runs the checks and calls its copy without them), that copy: the
/// function with the body, and the same clauses.
static LIT::FnOp behindWrapper(LIT::FnOp fn) {
  if (!fn)
    return fn;
  auto copy = fn->getAttrOfType<FlatSymbolRefAttr>(kCheckedWrapperAttrName);
  if (!copy)
    return fn;
  auto target = dyn_cast_or_null<LIT::FnOp>(
      SymbolTable::lookupSymbolIn(fn->getParentOp(), copy.getAttr()));
  return target ? target : fn;
}

/// For each precondition of `fn` (its `kgen.requires` that are not
/// invariants, in order), whether a build in which `checked` clauses are
/// checked ("all", "bounds" or "none") checks it at run time: the parser
/// emitted a check for it (`kContractCheckAttrName`, in the function that
/// calls `fn` if it split it), and the assertion mode turns that check on.
/// The check of an ordinary clause asks `_contract_checks_enabled`, on with
/// all assertions; that of a function marked `@__checked_preconditions` asks
/// `_bounds_contract_checks_enabled`, on unless assertions are off.
static SmallVector<bool> checkedPreconditions(LIT::FnOp fn, StringRef checked) {
  SmallVector<bool> result;
  if (!fn || fn.getFunctionBody().empty())
    return result;
  // The checks of a split function are in the function that calls it.
  LIT::FnOp holder = fn;
  if (auto name = fn.getSymName(); name && name->ends_with(kUncheckedSuffix))
    if (auto wrapper = dyn_cast_or_null<LIT::FnOp>(SymbolTable::lookupSymbolIn(
            fn->getParentOp(), name->drop_back(strlen(kUncheckedSuffix))));
        wrapper && behindWrapper(wrapper) == fn)
      holder = wrapper;
  for (Operation &op : holder.getFunctionBody().front()) {
    if (auto req = dyn_cast<RequiresOp>(&op)) {
      if (!req.getInvariant())
        result.push_back(false);
      continue;
    }
    if (result.empty() || !isa<HLCF::IfOp>(op) ||
        !op.hasAttr(kContractCheckAttrName) || op.getNumOperands() == 0)
      continue;
    // The condition is `_..._checks_enabled().__mlir_bool__()`.
    bool bounds = false, known = false;
    Operation *def = op.getOperand(0).getDefiningOp();
    for (unsigned depth = 0; def && depth < 3 && !known; ++depth) {
      auto call = dyn_cast<LIT::CallOp>(def);
      if (!call)
        break;
      if (SymbolRefAttr callee = call.getDirectCallee()) {
        StringRef leaf = callee.getLeafReference().getValue();
        bounds = leaf.starts_with("_bounds_contract_checks_enabled");
        known = bounds || leaf.starts_with("_contract_checks_enabled");
      }
      def = call->getNumOperands() ? call->getOperand(0).getDefiningOp()
                                   : nullptr;
    }
    if (known && (checked == "all" || (bounds && checked == "bounds")))
      result.back() = true;
  }
  return result;
}

/// The kernel a launch (`ctx.enqueue_function[kernel](...)`, whose callee
/// is `call`) runs, and the symbol naming it with its parameters: the
/// function among the call's parameters, behind the `rebind` and the thunk
/// that converts it to the declared `def` type (a function of its own,
/// named `def[...]`, whose parameters hold the kernel). `resolve` resolves
/// a parameter in the caller's scope.
std::pair<LIT::FnOp, FuncSymbolGenerator>
launchedKernel(FuncSymbolGenerator call, ModuleOp module,
               SymbolTableCollection &symbols,
               llvm::function_ref<TypedAttr(TypedAttr)> resolve) {
  std::pair<LIT::FnOp, FuncSymbolGenerator> found;
  std::function<void(TypedAttr, int)> search = [&](TypedAttr param, int depth) {
    if (found.first || depth > 3)
      return;
    param = resolve(param);
    while (auto expr = dyn_cast<ParamOperatorAttr>(param)) {
      if (expr.getOpcode() != POC::Rebind || expr.getOperands().size() != 1)
        return;
      param = resolve(expr.getOperands()[0]);
    }
    auto symbol = FuncSymbolGenerator::dynCast(param);
    if (!symbol)
      return;
    auto fn = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
        symbols.lookupSymbolIn(module, symbol.getSymbol())));
    if (fn && !fn.getFunctionBody().empty() &&
        !symbol.getSymbol().getRootReference().getValue().starts_with("def[")) {
      found = {fn, symbol};
      return;
    }
    for (TypedAttr inner : boundParamValues(symbol))
      search(inner, depth + 1);
  };
  for (TypedAttr param : boundParamValues(call))
    search(param, 0);
  return found;
}

/// How a function is named in source: `List.__getitem__`, `ok_get`.
std::string displayName(LIT::FnOp fn) {
  std::string name;
  if (auto source = fn->getAttrOfType<StringAttr>("sourceName"))
    name = source.getValue().str();
  else if (fn.getSymName())
    name = fn.getSymName()->str();
  // The copy the parser makes of a function with checked preconditions
  // (`splitContractChecks`) is that function, to a reader.
  if (StringRef(name).ends_with(kUncheckedSuffix))
    name.resize(name.size() - StringRef(kUncheckedSuffix).size());
  if (Operation *parent = fn->getParentOp())
    if (auto parentName = parent->getAttrOfType<StringAttr>(
            SymbolTable::getSymbolAttrName());
        parentName && !isa<LIT::PackageOp>(parent) &&
        parent->getName().getStringRef() != "lit.file_module")
      name = (parentName.getValue() + "." + name).str();
  return name;
}

//===----------------------------------------------------------------------===//
// Solver
//===----------------------------------------------------------------------===//

enum class Answer { Proven, Unproven, Unknown, NotAnalyzed };

/// Solver settings for one run of the pass.
struct SolverConfig {
  std::string z3;
  unsigned rlimit = 100000000;
  /// The limit of each loop-invariant candidate's query (0: a twentieth
  /// of the function's query limit).
  unsigned houdiniRlimit = 0;
  unsigned wallSeconds = 600;
  std::string dumpDir;
  /// Where answers are cached by a hash of the script (empty: no cache).
  std::string cacheDir;
  /// The limit of each query whose goal is nonlinear (0: the query
  /// limit). Bit-vector products and quotients of unknowns can use up any
  /// limit where the integer retry decides them at once.
  unsigned nonlinearRlimit = 0;
  /// Whether `runCases` splits open queries over finite-domain unknowns.
  bool caseSplit = true;
  /// Whether an undecided invariant candidate is asked again with four
  /// times its limit.
  bool invariantRetry = false;
  /// Whether a function's scripts run in one solver process kept alive
  /// (`SolverSession`), a fresh process per script otherwise.
  bool liveSolver = true;
  /// Whether a query still undecided is asked over the integers with the
  /// products that provably do not overflow taken exactly
  /// (`exactIntegers`); with the integer retry.
  bool exactRetry = false;
  /// The work limit of each query asking whether a product is in range.
  unsigned rangeRlimit = 300000;
  /// Which contract clauses are checked at run time in the build the pass
  /// runs in (`checked-clauses`): "" when it only reports (every clause is
  /// then taken to hold where the language says it does), else "all",
  /// "bounds" or "none".
  std::string checkedClauses;
  /// In a build: the structs whose invariants a proof may assume (see
  /// `mayAssumeInvariant`).
  llvm::StringSet<> trustedInvariants;
  /// The scripts already run, or running, in this run of the pass.
  std::shared_ptr<struct ScriptMemo> memo = {};
};

/// Runs `program` and waits at most `seconds` for it; returns its exit
/// code, or -1 if it could not run or was killed at the cap. Not
/// `ExecuteAndWait`'s cap: that is the process-wide `alarm()`, which the
/// parallel solver runs overwrite (LLVM's own FIXME: "The alarm signal may
/// be delivered to another thread"), so z3 processes ran past it for an
/// hour and more. This polls the child instead.
int runWithCap(StringRef program, ArrayRef<StringRef> args,
               ArrayRef<std::optional<StringRef>> redirects, unsigned seconds) {
  bool failed = false;
  llvm::sys::ProcessInfo pi = llvm::sys::ExecuteNoWait(
      program, args, std::nullopt, redirects, 0, nullptr, &failed);
  if (failed || pi.Pid == llvm::sys::ProcessInfo::InvalidPid)
    return -1;
  // The time the process had, not the time that passed: a machine that
  // sleeps (a laptop's maintenance sleep took 15 minutes out of a 16 s
  // solver run) stops the process too, and the clock runs on. Each wait
  // counts for at most a second.
  auto budget = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::seconds(seconds));
  auto spent = std::chrono::milliseconds(0);
  auto last = std::chrono::steady_clock::now();
  auto pause = std::chrono::milliseconds(1);
  int status = 0;
  while (true) {
    pid_t done = ::waitpid(pi.Pid, &status, WNOHANG);
    if (done == pi.Pid)
      return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (done == -1 && errno != EINTR)
      return -1;
    auto now = std::chrono::steady_clock::now();
    spent += std::min(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last),
        std::chrono::milliseconds(1000));
    last = now;
    if (spent >= budget) {
      ::kill(pi.Pid, SIGKILL);
      while (::waitpid(pi.Pid, &status, 0) == -1 && errno == EINTR) {
      }
      return -1;
    }
    std::this_thread::sleep_for(pause);
    pause = std::min(pause * 2, std::chrono::milliseconds(50));
  }
}

/// One z3 process kept running through the scripts of a function. A script
/// is a header (the declarations, definitions and facts before its first
/// query) and `(push 1) ... (pop 1)` blocks. The header lines the process
/// has read are not sent again, so the solver keeps what it learned of
/// them: finding a model of the prelude and the path condition is most of
/// the cost of a query that a model answers, and a fresh process finds it
/// again at every query. The next script's header extends the last one's
/// (new declarations and facts); one that drops a line read restarts the
/// process. A script with `(reset)` is not served.
class SolverSession {
public:
  SolverSession(StringRef z3, unsigned wallSeconds)
      : z3(z3.str()), wallSeconds(wallSeconds) {}
  ~SolverSession() { stop(); }
  SolverSession(const SolverSession &) = delete;
  SolverSession &operator=(const SolverSession &) = delete;

  /// Whether a session can run `script`: its queries follow the header,
  /// each in a `(push 1) ... (pop 1)`, and nothing resets the solver.
  static bool serves(StringRef script) {
    return script.contains(kQuery) && !script.contains("(reset)");
  }

  /// Runs `script` and returns what the solver printed; `rc` as
  /// `runWithCap`'s: 0, 1 when it printed an error, -1 when it was
  /// stopped at the wall-clock cap or the process failed (what it printed
  /// until then is returned).
  std::optional<std::string> run(StringRef script, int &rc) {
    rc = -1;
    size_t at = script.find(kQuery);
    if (at == StringRef::npos)
      return std::nullopt;
    StringRef header = script.take_front(at), body = script.drop_front(at);
    SmallVector<StringRef> lines;
    header.split(lines, '\n', -1, /*KeepEmpty=*/false);
    // The lines the process has not read, in order. Every line read must
    // be in the header, in the order read: declarations and facts only
    // come after what they use, so new ones can follow the old.
    std::string fresh;
    size_t matched = 0;
    for (StringRef line : lines) {
      if (matched < sent.size() && line == sent[matched])
        ++matched;
      else
        fresh += line.str() + "\n";
    }
    if (matched != sent.size()) {
      stop();
      fresh = header.str();
    }
    if (pid < 0 && !start())
      return std::nullopt;
    std::string output;
    if (!exchange(fresh + body.str() + "(echo \"" + kEnd.str() + "\")\n",
                  output)) {
      stop();
      return output;
    }
    sent.clear();
    for (StringRef line : lines)
      sent.push_back(line.str());
    rc = output.find("(error") != std::string::npos ? 1 : 0;
    output.resize(output.size() - kEnd.size() - 1);
    return output;
  }

private:
  static constexpr StringLiteral kQuery = "(echo \"@@\")\n";
  static constexpr StringLiteral kEnd = "@@END";

  bool start() {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
      return false;
    ::fcntl(sv[0], F_SETFD, FD_CLOEXEC);
    // Not blocking: a `send` that waited for room for the whole script
    // would stop reading, and the process, once its answers fill the other
    // direction, stops reading the script (see `exchange`).
    ::fcntl(sv[0], F_SETFL, ::fcntl(sv[0], F_GETFL) | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(sv[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, sv[1], 0);
    posix_spawn_file_actions_adddup2(&actions, sv[1], 1);
    posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&actions, sv[1]);
    const char *argv[] = {z3.c_str(), "-in", "-smt2", nullptr};
    int err = ::posix_spawn(&pid, z3.c_str(), &actions, nullptr,
                            const_cast<char **>(argv), SOLVER_ENVIRON);
    posix_spawn_file_actions_destroy(&actions);
    ::close(sv[1]);
    if (err != 0) {
      ::close(sv[0]);
      pid = -1;
      return false;
    }
    fd = sv[0];
    return true;
  }

  void stop() {
    if (pid >= 0) {
      ::kill(pid, SIGKILL);
      int status = 0;
      while (::waitpid(pid, &status, 0) == -1 && errno == EINTR) {
      }
      pid = -1;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    sent.clear();
  }

  /// Writes `text` to the process and reads what it prints until the end
  /// marker closes a line; false when the process stopped or the cap (the
  /// time the process had, as `runWithCap` counts it) passed.
  bool exchange(StringRef text, std::string &output) {
    auto budget = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::seconds(wallSeconds));
    auto spent = std::chrono::milliseconds(0);
    auto last = std::chrono::steady_clock::now();
    size_t written = 0;
    char buffer[65536];
    while (true) {
      if (StringRef line = StringRef(output).rtrim('\n');
          output.ends_with("\n") && line.ends_with(kEnd) &&
          (line.size() == kEnd.size() ||
           line[line.size() - kEnd.size() - 1] == '\n'))
        return true;
      pollfd poll{fd, short(written < text.size() ? POLLIN | POLLOUT : POLLIN),
                  0};
      int ready = ::poll(&poll, 1, 100);
      if (ready < 0 && errno != EINTR)
        return false;
      if (ready > 0) {
        if (poll.revents & POLLIN) {
          ssize_t n = ::read(fd, buffer, sizeof buffer);
          if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR))
            return false;
          if (n > 0)
            output.append(buffer, n);
        } else if (poll.revents & (POLLHUP | POLLERR | POLLNVAL)) {
          return false;
        }
        if ((poll.revents & POLLOUT) && written < text.size()) {
          int flags = 0;
#ifdef MSG_NOSIGNAL
          flags = MSG_NOSIGNAL;
#endif
          ssize_t n =
              ::send(fd, text.data() + written, text.size() - written, flags);
          if (n < 0) {
            if (errno != EAGAIN && errno != EINTR)
              return false;
          } else {
            written += n;
          }
        }
      }
      auto now = std::chrono::steady_clock::now();
      spent += std::min(
          std::chrono::duration_cast<std::chrono::milliseconds>(now - last),
          std::chrono::milliseconds(1000));
      last = now;
      if (spent >= budget)
        return false;
    }
  }

  std::string z3;
  unsigned wallSeconds;
  pid_t pid = -1;
  /// This end of the socket that is the process's stdin and stdout.
  int fd = -1;
  /// The header lines the process has read, in order.
  std::vector<std::string> sent;
};

/// The answers to the scripts of one run of the pass, by script: the same
/// script is run once (the instantiations of a kernel that differ in a
/// parameter its proof does not read have the same scripts), and whoever
/// asks while it runs waits for it.
struct ScriptMemo {
  using Answers = std::optional<SmallVector<Answer>>;
  std::mutex mutex;
  std::map<std::string, std::shared_future<Answers>> answers;
};

std::optional<SmallVector<Answer>> runScript(const SolverConfig &config,
                                             StringRef script,
                                             StringRef dumpName,
                                             SolverSession *session = nullptr);

/// Solver runs stopped at the wall-clock cap, and the queries they left
/// unanswered: what makes a run's result depend on the machine's load.
std::atomic<unsigned> stoppedScripts{0}, stoppedQueries{0};

/// Solver runs that answered every query but printed an error: a script
/// the pass wrote wrongly (the solver skips the command it rejects, so a
/// fact or a definition is missing from the queries after it). Their
/// answers are not cached.
std::atomic<unsigned> erroredScripts{0};

/// Runs z3 on `script` with a wall-clock cap; returns one answer per query
/// (queries are separated by `(echo "@@")`). A script already run is not
/// run, or dumped, again. With `session`, in that process.
std::optional<SmallVector<Answer>> runZ3(const SolverConfig &config,
                                         StringRef script, StringRef dumpName,
                                         SolverSession *session = nullptr) {
  if (!config.memo)
    return runScript(config, script, dumpName, session);
  std::promise<ScriptMemo::Answers> promise;
  std::shared_future<ScriptMemo::Answers> running;
  {
    std::lock_guard<std::mutex> lock(config.memo->mutex);
    auto [it, inserted] = config.memo->answers.try_emplace(script.str());
    if (inserted)
      it->second = promise.get_future().share();
    else
      running = it->second;
  }
  if (running.valid())
    return running.get();
  ScriptMemo::Answers answers = runScript(config, script, dumpName, session);
  promise.set_value(answers);
  return answers;
}

/// The directory the `cache-dir` option names: by default the user's cache
/// directory (on macOS the per-user one, `getconf DARWIN_USER_CACHE_DIR`,
/// where clang keeps its module cache; elsewhere `$XDG_CACHE_HOME` or
/// `~/.cache`), under `mojo/verify-contracts`; `none` for no cache. Empty
/// for no cache.
std::string cacheDirectory(StringRef option) {
  if (option == "none")
    return "";
  if (!option.empty())
    return option.str();
  SmallString<128> dir;
  if (!llvm::sys::path::cache_directory(dir))
    return "";
  llvm::sys::path::append(dir, "mojo", "verify-contracts");
  return std::string(dir);
}

/// Removes the answers not used for 30 days, at most once a day (a marker
/// file holds the time of the last pruning). A cache hit refreshes its
/// file's time. Errors are ignored: the cache is only an optimization.
void pruneCache(StringRef dir) {
  using namespace std::chrono;
  auto now = system_clock::now();
  SmallString<128> marker(dir);
  llvm::sys::path::append(marker, ".last-prune");
  llvm::sys::fs::file_status status;
  if (!llvm::sys::fs::status(marker, status) &&
      now - status.getLastModificationTime() < hours(24))
    return;
  {
    std::error_code ec;
    llvm::raw_fd_ostream touch(marker, ec);
  }
  std::error_code ec;
  for (llvm::sys::fs::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    StringRef name = llvm::sys::path::filename(it->path());
    // Answers, and temporaries a writer left behind (`*.answers.XXXXXX`).
    if (!name.contains(".answers"))
      continue;
    llvm::sys::fs::file_status entry;
    if (llvm::sys::fs::status(it->path(), entry))
      continue;
    auto age = now - entry.getLastModificationTime();
    if (age > hours(24 * 30) ||
        (!name.ends_with(".answers") && age > hours(24)))
      (void)llvm::sys::fs::remove(it->path());
  }
}

/// Where the answers to `script` are cached, or "" without a cache: by a
/// hash of the script and one of the solver (its path, and its binary's
/// size and modification time, so an upgraded z3 does not reuse answers).
std::string cachePathOf(const SolverConfig &config, StringRef script) {
  if (config.cacheDir.empty())
    return "";
  uint64_t hash = llvm::xxh3_64bits(script);
  std::string solver = config.z3;
  llvm::sys::fs::file_status status;
  if (!llvm::sys::fs::status(config.z3, status))
    solver +=
        "|" + std::to_string(status.getSize()) + "|" +
        std::to_string(llvm::sys::toTimeT(status.getLastModificationTime()));
  uint64_t solverHash = llvm::xxh3_64bits(solver);
  SmallString<128> path(config.cacheDir);
  llvm::sys::path::append(path, llvm::utohexstr(hash) + "-" +
                                    llvm::utohexstr(solverHash) + ".answers");
  return std::string(path);
}

/// The text cached at `path`, if any; a file read is kept by the pruning
/// (see `pruneCache`).
std::optional<std::string> readCache(StringRef path) {
  if (path.empty())
    return std::nullopt;
  auto cached = llvm::MemoryBuffer::getFile(path);
  if (!cached)
    return std::nullopt;
  int fd;
  if (!llvm::sys::fs::openFileForRead(path, fd)) {
    (void)llvm::sys::fs::setLastAccessAndModificationTime(
        fd, std::chrono::system_clock::now());
    llvm::sys::Process::SafelyCloseFileDescriptor(fd);
  }
  return (*cached)->getBuffer().str();
}

/// Caches `text` at `path`: written to a temporary and renamed, so a
/// parallel reader never sees a partial file.
void writeCache(StringRef path, StringRef text) {
  if (path.empty())
    return;
  SmallString<128> temp;
  int fd;
  if (llvm::sys::fs::createUniqueFile(path + ".%%%%%%", fd, temp))
    return;
  {
    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    os << text;
  }
  if (llvm::sys::fs::rename(temp, path))
    llvm::sys::fs::remove(temp);
}

/// Runs z3 on `script` with the wall-clock cap and returns what it printed;
/// `rc` its exit code (1 after an error it printed), or -1 when it was
/// stopped at the cap or could not run. In `session`'s process when it
/// serves the script (the script is still dumped whole).
std::optional<std::string> runSolver(const SolverConfig &config,
                                     StringRef script, StringRef dumpName,
                                     int &rc,
                                     SolverSession *session = nullptr) {
  bool live = session && SolverSession::serves(script);
  SmallString<128> scriptPath, outPath;
  if (!config.dumpDir.empty()) {
    scriptPath = config.dumpDir;
    llvm::sys::path::append(scriptPath, dumpName + ".smt2");
  } else if (!live &&
             llvm::sys::fs::createTemporaryFile("verify", "smt2", scriptPath)) {
    return std::nullopt;
  }
  if (!scriptPath.empty()) {
    std::error_code ec;
    llvm::raw_fd_ostream os(scriptPath, ec);
    if (ec)
      return std::nullopt;
    os << script;
  }
  if (live)
    return session->run(script, rc);
  if (llvm::sys::fs::createTemporaryFile("verify", "out", outPath))
    return std::nullopt;
  std::optional<StringRef> redirects[] = {StringRef(""), StringRef(outPath),
                                          StringRef("")};
  StringRef z3 = config.z3;
  rc = runWithCap(z3, {z3, "-smt2", scriptPath}, redirects, config.wallSeconds);
  auto buffer = llvm::MemoryBuffer::getFile(outPath);
  llvm::sys::fs::remove(outPath);
  if (config.dumpDir.empty())
    llvm::sys::fs::remove(scriptPath);
  if (!buffer)
    return std::nullopt;
  return (*buffer)->getBuffer().str();
}

std::optional<SmallVector<Answer>> runScript(const SolverConfig &config,
                                             StringRef script,
                                             StringRef dumpName,
                                             SolverSession *session) {
  // The answers to a script are a function of the script and the solver:
  // the limits are deterministic, and runs stopped at the wall-clock cap are
  // not cached.
  size_t expected = script.count("(check-sat)");
  std::string cachePath = cachePathOf(config, script);
  if (std::optional<std::string> cached = readCache(cachePath)) {
    SmallVector<Answer> answers;
    for (char c : *cached)
      if (c == 'p' || c == 'u' || c == 'k')
        answers.push_back(c == 'p'   ? Answer::Proven
                          : c == 'u' ? Answer::Unproven
                                     : Answer::Unknown);
    if (answers.size() == expected)
      return answers;
  }
  int rc = 0;
  std::optional<std::string> output =
      runSolver(config, script, dumpName, rc, session);
  if (!output)
    return std::nullopt;
  bool stopped = rc != 0;
  // A process stopped at the cap answers nothing for the remaining queries,
  // which count as unknown.
  SmallVector<Answer> answers;
  SmallVector<StringRef> segments;
  StringRef(*output).split(segments, "@@");
  for (StringRef segment : ArrayRef(segments).drop_front()) {
    StringRef answer = segment.trim().split('\n').first.trim();
    answers.push_back(answer == "unsat" ? Answer::Proven
                      : answer == "sat" ? Answer::Unproven
                                        : Answer::Unknown);
  }
  if (rc == 1 && answers.size() == expected) {
    ++erroredScripts;
  } else if (stopped || answers.size() < expected) {
    ++stoppedScripts;
    stoppedQueries += expected - std::min(expected, answers.size());
  }
  if (!stopped && answers.size() == expected) {
    std::string text;
    for (Answer answer : answers)
      text += answer == Answer::Proven     ? 'p'
              : answer == Answer::Unproven ? 'u'
                                           : 'k';
    writeCache(cachePath, text);
  }
  return answers;
}

/// One `(push) ... (check-sat) (pop)` block asking whether `goal` follows
/// from `assumptions`.
std::string query(ArrayRef<std::string> assumptions, StringRef goal,
                  unsigned rlimit) {
  std::string text = "(echo \"@@\")\n(push 1)\n";
  for (const std::string &a : assumptions)
    text += "(assert " + a + ")\n";
  text += ("(assert (not " + goal + "))\n(set-option :rlimit " +
           Twine(rlimit) + ")\n(check-sat)\n(set-option :rlimit 0)\n(pop 1)\n")
              .str();
  return text;
}

/// Runs z3 on `script` and returns what it printed, cached by the script
/// like `runScript`'s answers; none when the run was stopped at the cap.
std::optional<std::string> runForOutput(const SolverConfig &config,
                                        StringRef script, StringRef dumpName,
                                        SolverSession *session) {
  std::string cachePath = cachePathOf(config, script);
  if (std::optional<std::string> cached = readCache(cachePath))
    return cached;
  int rc = 0;
  std::optional<std::string> output =
      runSolver(config, script, dumpName, rc, session);
  if (!output || rc == -1)
    return std::nullopt;
  writeCache(cachePath, *output);
  return output;
}

//===----------------------------------------------------------------------===//
// Integer retry
//===----------------------------------------------------------------------===//
//
// A query the solver answers `unknown` over bit-vectors (typically one with
// products of unknowns, `row * k + col < m * k`) is asked again over
// mathematical integers, which z3's nonlinear arithmetic handles far better.
// The translation is exact where it can be: a `w`-bit value is its signed
// value, arithmetic wraps (`mod 2^w`), unsigned operations work on the
// unsigned view, division keeps SMT-LIB's results for a zero divisor, and
// shifts, masks, extracts, extensions and concatenations by constants are
// arithmetic. Other bit operations become unknowns in range, which only
// makes a proof harder. So an `unsat` over the integers is an `unsat` over
// the bit-vectors; anything else stays unknown.

struct SExpr {
  std::string atom;
  std::vector<SExpr> list;
  bool isAtom() const { return list.empty() && !atom.empty(); }
};

/// Parses the scripts this pass writes: lists, atoms, string literals and
/// `;` comments (dropped).
std::optional<std::vector<SExpr>> parseSExprs(StringRef text) {
  std::vector<std::vector<SExpr>> stack(1);
  size_t i = 0;
  while (i < text.size()) {
    char c = text[i];
    if (c == ';') {
      while (i < text.size() && text[i] != '\n')
        ++i;
    } else if (isspace(static_cast<unsigned char>(c))) {
      ++i;
    } else if (c == '(') {
      stack.emplace_back();
      ++i;
    } else if (c == ')') {
      if (stack.size() < 2)
        return std::nullopt;
      SExpr e;
      e.list = std::move(stack.back());
      stack.pop_back();
      if (e.list.empty())
        e.atom = "()";
      stack.back().push_back(std::move(e));
      ++i;
    } else if (c == '"') {
      size_t j = text.find('"', i + 1);
      if (j == StringRef::npos)
        return std::nullopt;
      stack.back().push_back({text.slice(i, j + 1).str(), {}});
      i = j + 1;
    } else {
      size_t j = i;
      while (j < text.size() && !isspace(static_cast<unsigned char>(text[j])) &&
             text[j] != '(' && text[j] != ')' && text[j] != ';')
        ++j;
      stack.back().push_back({text.slice(i, j).str(), {}});
      i = j;
    }
  }
  if (stack.size() != 1)
    return std::nullopt;
  return std::move(stack.front());
}

/// The answer to a script whose one query is followed by a `(get-value
/// (...))` of boolean terms: with `sat`, each term's value in the model.
struct ModelAnswer {
  Answer answer = Answer::Unknown;
  SmallVector<bool> values;
};

/// Runs z3 on `script`, one `(check-sat)` followed by a `(get-value
/// (...))` of `values` boolean terms; returns the answer and, with `sat`,
/// the terms' values in the model found. Cached like `runScript`: the
/// answer's letter, then a `t` or `f` per value.
std::optional<ModelAnswer> runModelScript(const SolverConfig &config,
                                          StringRef script, StringRef dumpName,
                                          size_t values,
                                          SolverSession *session = nullptr) {
  auto parse = [&](StringRef text) -> std::optional<ModelAnswer> {
    if (text.empty())
      return std::nullopt;
    ModelAnswer result;
    result.answer = text[0] == 'p'   ? Answer::Proven
                    : text[0] == 'u' ? Answer::Unproven
                                     : Answer::Unknown;
    for (char c : text.drop_front())
      if (c == 't' || c == 'f')
        result.values.push_back(c == 't');
    if (result.answer == Answer::Unproven && result.values.size() != values)
      return std::nullopt;
    return result;
  };
  std::string cachePath = cachePathOf(config, script);
  if (std::optional<std::string> cached = readCache(cachePath))
    if (std::optional<ModelAnswer> result = parse(*cached))
      return result;
  // The `(get-value)` after an `unsat` or `unknown` is an error, which z3
  // reports in its exit code: only a run stopped at the cap is stopped.
  int rc = 0;
  std::optional<std::string> output =
      runSolver(config, script, dumpName, rc, session);
  if (!output || rc == -1) {
    ++stoppedScripts;
    ++stoppedQueries;
    return std::nullopt;
  }
  // The answer on its line, then the values: `((term true) (term false))`.
  StringRef rest = StringRef(*output).split("@@").second.trim();
  StringRef answer;
  std::tie(answer, rest) = rest.split('\n');
  answer = answer.trim();
  std::string text = answer == "unsat" ? "p" : answer == "sat" ? "u" : "k";
  if (answer == "sat") {
    std::optional<std::vector<SExpr>> parsed = parseSExprs(rest);
    if (!parsed || parsed->size() != 1 || (*parsed)[0].list.size() != values)
      return std::nullopt;
    for (const SExpr &pair : (*parsed)[0].list) {
      if (pair.list.size() != 2 || !pair.list[1].isAtom() ||
          (pair.list[1].atom != "true" && pair.list[1].atom != "false"))
        return std::nullopt;
      text += pair.list[1].atom == "true" ? 't' : 'f';
    }
  }
  writeCache(cachePath, text);
  return parse(text);
}

std::string printSExpr(const SExpr &e) {
  if (e.list.empty())
    return e.atom;
  std::string text = "(";
  for (auto [k, child] : llvm::enumerate(e.list))
    text += (k ? " " : "") + printSExpr(child);
  return text + ")";
}

class IntTranslator {
public:
  /// The translated script, or nothing if it uses what is not translated.
  std::optional<std::string> translate(StringRef script) {
    std::optional<std::vector<SExpr>> commands = parseSExprs(script);
    if (!commands)
      return std::nullopt;
    for (const SExpr &cmd : *commands)
      if (!command(cmd))
        return std::nullopt;
    return out;
  }

  /// A defined term that is a sum, difference or product at the top: its
  /// translation without the wrapping, its width, and (for a candidate of
  /// the exact retry) whether it is a product of two terms that are not
  /// literals, or a sum or difference with such a product as an operand.
  struct Arithmetic {
    std::string exact;
    unsigned width;
    bool candidate;
  };
  /// Those of the commands translated so far, in order.
  std::vector<std::pair<std::string, Arithmetic>> arithmetic;
  /// Defined terms translated without the wrapping (see `exactIntegers`).
  std::set<std::string> exact;

  /// The translation so far.
  const std::string &text() const { return out; }

private:
  std::string out;
  /// The body of the definition being translated, and its translation
  /// without the wrapping if it is arithmetic at the top.
  const SExpr *top = nullptr;
  std::string topExact;
  std::set<std::string> products;
  /// Bit width of each constant and defined term (0: not a bit-vector).
  llvm::StringMap<unsigned> widths;
  /// Result width of each declared function.
  llvm::StringMap<unsigned> functionWidths;
  /// Variables bound by enclosing quantifiers, with their widths.
  SmallVector<std::pair<std::string, unsigned>> bound;
  /// Unknowns standing for untranslated terms, by the term's text, with the
  /// `push` depth they were declared at.
  std::map<std::string, std::pair<std::string, unsigned>> abstractions;
  std::string pending; // Their declarations, written before the command.
  /// Applications of declared functions whose range is asserted, with the
  /// `push` depth it was asserted at.
  std::set<std::pair<std::string, unsigned>> ranged;
  unsigned depth = 0, counter = 0;

  static std::string pow2(unsigned k) {
    return llvm::toString(APInt::getOneBitSet(k + 1, k), 10, false);
  }
  static std::string range(unsigned w, const std::string &x) {
    return "(and (<= (- " + pow2(w - 1) + ") " + x + ") (< " + x + " " +
           pow2(w - 1) + "))";
  }
  static std::string wrap(unsigned w, const std::string &x) {
    return "(- (mod (+ " + x + " " + pow2(w - 1) + ") " + pow2(w) + ") " +
           pow2(w - 1) + ")";
  }
  static std::string unsignedView(unsigned w, const std::string &x) {
    return "(ite (< " + x + " 0) (+ " + x + " " + pow2(w) + ") " + x + ")";
  }
  /// The signed value of the unsigned `w`-bit value `x`.
  static std::string signedView(unsigned w, const std::string &x) {
    return "(ite (>= " + x + " " + pow2(w - 1) + ") (- " + x + " " + pow2(w) +
           ") " + x + ")";
  }

  static std::optional<unsigned> bvSort(const SExpr &sort) {
    unsigned w;
    if (sort.list.size() == 3 && sort.list[0].atom == "_" &&
        sort.list[1].atom == "BitVec" &&
        !StringRef(sort.list[2].atom).getAsInteger(10, w) && w > 0)
      return w;
    return std::nullopt;
  }
  /// The sort of the translation: `Int` for a bit-vector, else as is.
  static std::optional<std::string> sortText(const SExpr &sort,
                                             unsigned &width) {
    if (std::optional<unsigned> w = bvSort(sort)) {
      width = *w;
      return std::string("Int");
    }
    width = 0;
    if (sort.atom == "Bool" || sort.atom == "Int")
      return sort.atom;
    return std::nullopt;
  }

  bool command(const SExpr &cmd) {
    if (cmd.list.empty())
      return false;
    StringRef head = cmd.list[0].atom;
    std::string text;
    if (head == "declare-const" && cmd.list.size() == 3) {
      unsigned w;
      std::optional<std::string> sort = sortText(cmd.list[2], w);
      if (!sort)
        return false;
      widths[cmd.list[1].atom] = w;
      text = "(declare-const " + cmd.list[1].atom + " " + *sort + ")\n";
      if (w)
        text += "(assert " + range(w, cmd.list[1].atom) + ")\n";
    } else if (head == "declare-fun" && cmd.list.size() == 4) {
      std::string args;
      for (const SExpr &arg : cmd.list[2].list) {
        unsigned w;
        std::optional<std::string> sort = sortText(arg, w);
        if (!sort)
          return false;
        args += (args.empty() ? "" : " ") + *sort;
      }
      unsigned w;
      std::optional<std::string> result = sortText(cmd.list[3], w);
      if (!result)
        return false;
      functionWidths[cmd.list[1].atom] = w;
      text = "(declare-fun " + cmd.list[1].atom + " (" + args + ") " +
             *result + ")\n";
    } else if (head == "define-fun" && cmd.list.size() == 5 &&
               cmd.list[2].list.empty()) {
      unsigned w;
      std::optional<std::string> sort = sortText(cmd.list[3], w);
      unsigned bodyWidth;
      top = &cmd.list[4];
      topExact.clear();
      std::optional<std::string> body =
          sort ? term(cmd.list[4], bodyWidth) : std::nullopt;
      top = nullptr;
      if (!body || bodyWidth != w)
        return false;
      if (!topExact.empty() && w && !depth) {
        const std::string &name = cmd.list[1].atom;
        const SExpr &e = cmd.list[4];
        unsigned lw;
        size_t terms = 0;
        bool overProduct = false;
        for (size_t i = 1; i < e.list.size(); ++i) {
          terms += !literal(e.list[i], lw);
          overProduct |= products.count(e.list[i].atom) != 0;
        }
        bool product = e.list[0].atom == "bvmul" && terms >= 2;
        if (product)
          products.insert(name);
        arithmetic.push_back({name, {topExact, w, product || overProduct}});
        if (exact.count(name))
          body = topExact;
      }
      widths[cmd.list[1].atom] = w;
      text = "(define-fun " + cmd.list[1].atom + " () " + *sort + " " + *body +
             ")\n";
    } else if (head == "assert" && cmd.list.size() == 2) {
      unsigned w;
      std::optional<std::string> body = term(cmd.list[1], w);
      if (!body || w)
        return false;
      text = "(assert " + *body + ")\n";
    } else if (head == "push") {
      ++depth;
      text = printSExpr(cmd) + "\n";
    } else if (head == "pop") {
      if (depth)
        --depth;
      for (auto it = abstractions.begin(); it != abstractions.end();)
        it = it->second.second > depth ? abstractions.erase(it) : std::next(it);
      for (auto it = ranged.begin(); it != ranged.end();)
        it = it->second > depth ? ranged.erase(it) : std::next(it);
      text = printSExpr(cmd) + "\n";
    } else if (head == "set-option" || head == "echo" ||
               head == "check-sat") {
      text = printSExpr(cmd) + "\n";
    } else {
      return false;
    }
    out += pending + text;
    pending.clear();
    return true;
  }

  std::optional<unsigned> widthOf(StringRef name) const {
    for (auto it = bound.rbegin(); it != bound.rend(); ++it)
      if (it->first == name)
        return it->second;
    auto it = widths.find(name);
    if (it == widths.end())
      return std::nullopt;
    return it->second;
  }

  bool mentionsBound(const SExpr &e) const {
    if (e.list.empty())
      return llvm::any_of(bound, [&](auto &b) { return b.first == e.atom; });
    return llvm::any_of(e.list, [&](const SExpr &c) { return mentionsBound(c); });
  }

  /// An unknown `w`-bit value in range for `e`, the same for the same text.
  std::optional<std::string> abstraction(const SExpr &e, unsigned w) {
    if (mentionsBound(e))
      return std::nullopt;
    std::string key = printSExpr(e);
    auto it = abstractions.find(key);
    if (it != abstractions.end())
      return it->second.first;
    std::string name = "ia" + std::to_string(counter++);
    abstractions[key] = {name, depth};
    pending += "(declare-const " + name + " Int)\n(assert " + range(w, name) +
               ")\n";
    return name;
  }

  static std::optional<APInt> literal(const SExpr &e, unsigned &w) {
    StringRef a = e.atom;
    if (e.list.size() == 3 && e.list[0].atom == "_" &&
        StringRef(e.list[1].atom).starts_with("bv")) {
      if (StringRef(e.list[2].atom).getAsInteger(10, w) || !w)
        return std::nullopt;
      APInt v;
      if (StringRef(e.list[1].atom).drop_front(2).getAsInteger(10, v))
        return std::nullopt;
      return v.zextOrTrunc(w);
    }
    if (a.starts_with("#x") || a.starts_with("#b")) {
      unsigned radix = a[1] == 'x' ? 16 : 2;
      w = (a.size() - 2) * (radix == 16 ? 4 : 1);
      APInt v;
      if (!w || a.drop_front(2).getAsInteger(radix, v))
        return std::nullopt;
      return v.zextOrTrunc(w);
    }
    return std::nullopt;
  }

  static std::optional<unsigned> smallConstant(const SExpr &e) {
    unsigned w;
    std::optional<APInt> v = literal(e, w);
    if (!v || v->getActiveBits() > 16)
      return std::nullopt;
    return static_cast<unsigned>(v->getZExtValue());
  }

  /// The translation of `e`, and its bit width (0 for a Boolean).
  std::optional<std::string> term(const SExpr &e, unsigned &w) {
    if (unsigned lw; std::optional<APInt> v = literal(e, lw)) {
      w = lw;
      return llvm::toString(*v, 10, /*Signed=*/true);
    }
    if (e.list.empty()) {
      if (e.atom == "true" || e.atom == "false") {
        w = 0;
        return e.atom;
      }
      std::optional<unsigned> width = widthOf(e.atom);
      if (!width)
        return std::nullopt;
      w = *width;
      return e.atom;
    }
    const SExpr &head = e.list[0];
    ArrayRef<SExpr> args = ArrayRef(e.list).drop_front();
    // Indexed operators: `((_ extract hi lo) x)`, `((_ zero_extend n) x)`.
    if (!head.list.empty() && head.list.size() >= 3 &&
        head.list[0].atom == "_" && args.size() == 1) {
      unsigned xw;
      std::optional<std::string> x = term(args[0], xw);
      if (!x || !xw)
        return std::nullopt;
      StringRef op = head.list[1].atom;
      unsigned a, b = 0;
      if (StringRef(head.list[2].atom).getAsInteger(10, a) ||
          (head.list.size() == 4 &&
           StringRef(head.list[3].atom).getAsInteger(10, b)))
        return std::nullopt;
      if (op == "sign_extend") {
        w = xw + a;
        return x;
      }
      if (op == "zero_extend") {
        w = xw + a;
        return a ? unsignedView(xw, *x) : *x;
      }
      if (op == "extract" && head.list.size() == 4 && a >= b && a < xw) {
        w = a - b + 1;
        return signedView(w, "(mod (div " + unsignedView(xw, *x) + " " +
                                 pow2(b) + ") " + pow2(w) + ")");
      }
      return std::nullopt;
    }
    StringRef op = head.atom;
    if (op == "forall" || op == "exists") {
      if (args.size() != 2)
        return std::nullopt;
      std::string vars, guard = "true";
      size_t mark = bound.size();
      for (const SExpr &v : args[0].list) {
        if (v.list.size() != 2)
          return std::nullopt;
        unsigned vw;
        std::optional<std::string> sort = sortText(v.list[1], vw);
        if (!sort)
          return std::nullopt;
        vars += "(" + v.list[0].atom + " " + *sort + ")";
        bound.push_back({v.list[0].atom, vw});
        if (vw)
          guard = "(and " + guard + " " + range(vw, v.list[0].atom) + ")";
      }
      unsigned bw;
      std::optional<std::string> body = term(args[1], bw);
      bound.resize(mark);
      if (!body || bw)
        return std::nullopt;
      w = 0;
      return "(" + op.str() + " (" + vars + ") (" +
             (op == "forall" ? "=>" : "and") + " " + guard + " " + *body +
             "))";
    }
    SmallVector<std::string> xs;
    SmallVector<unsigned> ws;
    for (const SExpr &arg : args) {
      unsigned aw;
      std::optional<std::string> x = term(arg, aw);
      if (!x)
        return std::nullopt;
      xs.push_back(*x);
      ws.push_back(aw);
    }
    auto joined = [&] {
      std::string text;
      for (const std::string &x : xs)
        text += " " + x;
      return text;
    };
    // Booleans and the structural operators.
    if (op == "and" || op == "or" || op == "not" || op == "=>" ||
        op == "xor") {
      w = 0;
      return "(" + op.str() + joined() + ")";
    }
    if (op == "=" || op == "distinct") {
      w = 0;
      return "(" + op.str() + joined() + ")";
    }
    if (op == "ite" && xs.size() == 3) {
      w = ws[1];
      return "(ite" + joined() + ")";
    }
    // A declared function: its arguments translated, its result in range
    // (asserted once per application, or wrapped under a quantifier).
    if (auto it = functionWidths.find(op); it != functionWidths.end()) {
      w = it->second;
      std::string app = "(" + op.str() + joined() + ")";
      if (!w)
        return app;
      if (mentionsBound(e))
        return wrap(w, app);
      if (ranged.insert({app, depth}).second)
        pending += "(assert " + range(w, app) + ")\n";
      return app;
    }
    if (xs.empty() || !ws[0])
      return std::nullopt;
    unsigned bw = ws[0];
    std::string a = xs[0], b = xs.size() > 1 ? xs[1] : "";
    auto compare = [&](StringRef cmp, bool isUnsigned) {
      w = 0;
      if (isUnsigned)
        return "(" + cmp.str() + " " + unsignedView(bw, a) + " " +
               unsignedView(bw, b) + ")";
      return "(" + cmp.str() + " " + a + " " + b + ")";
    };
    if (xs.size() == 2) {
      if (op == "bvslt") return compare("<", false);
      if (op == "bvsle") return compare("<=", false);
      if (op == "bvsgt") return compare(">", false);
      if (op == "bvsge") return compare(">=", false);
      if (op == "bvult") return compare("<", true);
      if (op == "bvule") return compare("<=", true);
      if (op == "bvugt") return compare(">", true);
      if (op == "bvuge") return compare(">=", true);
    }
    w = bw;
    auto arith = [&](const std::string &x) {
      if (&e == top)
        topExact = x;
      return wrap(bw, x);
    };
    if (op == "bvadd")
      return arith("(+" + joined() + ")");
    if (op == "bvmul")
      return arith("(*" + joined() + ")");
    if (op == "bvsub" && xs.size() == 2)
      return arith("(- " + a + " " + b + ")");
    if (op == "bvneg" && xs.size() == 1)
      return wrap(bw, "(- " + a + ")");
    if (xs.size() == 2 && (op == "bvudiv" || op == "bvurem")) {
      std::string ua = unsignedView(bw, a), ub = unsignedView(bw, b);
      std::string r = signedView(
          bw, "(" + std::string(op == "bvudiv" ? "div" : "mod") + " " + ua +
                  " " + ub + ")");
      // SMT-LIB: `x udiv 0` is all ones (-1), `x urem 0` is `x`.
      return "(ite (= " + b + " 0) " + (op == "bvudiv" ? "(- 1)" : a) + " " +
             r + ")";
    }
    if (xs.size() == 2 && (op == "bvsdiv" || op == "bvsrem")) {
      // Truncating division of the magnitudes, with the signs applied.
      std::string q = "(div (abs " + a + ") (abs " + b + "))";
      std::string tq = "(ite (= (< " + a + " 0) (< " + b + " 0)) " + q +
                       " (- " + q + "))";
      if (op == "bvsdiv")
        return "(ite (= " + b + " 0) (ite (< " + a + " 0) 1 (- 1)) " +
               wrap(bw, tq) + ")";
      return "(ite (= " + b + " 0) " + a + " (- " + a + " (* " + b + " " + tq +
             ")))";
    }
    if (op == "concat" && xs.size() == 2 && ws[1]) {
      w = bw + ws[1];
      return signedView(w, "(+ (* " + unsignedView(bw, a) + " " +
                               pow2(ws[1]) + ") " + unsignedView(ws[1], b) +
                               ")");
    }
    // Shifts and masks by constants.
    if (xs.size() == 2)
      if (std::optional<unsigned> k = smallConstant(args[1])) {
        if (op == "bvshl")
          return *k >= bw ? std::string("0")
                          : wrap(bw, "(* " + a + " " + pow2(*k) + ")");
        if (op == "bvlshr")
          return *k >= bw ? std::string("0")
                          : signedView(bw, "(div " + unsignedView(bw, a) +
                                               " " + pow2(*k) + ")");
        if (op == "bvashr")
          return "(div " + a + " " + pow2(std::min(*k, bw - 1)) + ")";
      }
    if (op == "bvand" && xs.size() == 2) {
      unsigned lw;
      if (std::optional<APInt> mask = literal(args[1], lw);
          mask && mask->isMask() && mask->countr_one() < bw)
        return signedView(bw, "(mod " + unsignedView(bw, a) + " " +
                                  pow2(mask->countr_one()) + ")");
    }
    if (StringRef(op).starts_with("bv"))
      return abstraction(e, bw);
    return std::nullopt;
  }

public:
  static std::string inRange(unsigned w, const std::string &x) {
    return range(w, x);
  }
};

/// The exact integer retry. Over the integers every sum and product still
/// wraps (`mod 2^64`), and that is what keeps the solver from a bound like
/// `row * n + col < k * n`: without the wrapping it is immediate. So, for
/// each query of `script` (a header, then `query` blocks): first, for each
/// product of two unknowns the header defines, and each sum over one, is
/// its exact value in range under the query's assumptions? Then the query
/// again, with the terms for which that was proven defined without the
/// wrapping. That is the same query: in every model of the assumptions
/// those terms have their exact values. Returns which queries are proven.
std::vector<bool> exactIntegers(const SolverConfig &config, StringRef script,
                                StringRef name) {
  StringRef marker = "(echo \"@@\")";
  size_t first = script.find(marker);
  if (first == StringRef::npos)
    return {};
  StringRef head = script.take_front(first);
  SmallVector<StringRef> queries;
  for (StringRef rest = script.drop_front(first); !rest.empty();) {
    size_t next = rest.find(marker, marker.size());
    queries.push_back(rest.take_front(next));
    rest = rest.drop_front(std::min(next, rest.size()));
  }
  std::vector<bool> proven(queries.size(), false);
  IntTranslator wrapped;
  if (!wrapped.translate(head))
    return proven;
  std::vector<std::pair<std::string, IntTranslator::Arithmetic>> candidates;
  for (auto &entry : wrapped.arithmetic)
    if (entry.second.candidate)
      candidates.push_back(entry);
  if (candidates.empty())
    return proven;
  // What each defined term names, to find what a goal depends on.
  std::map<std::string, std::vector<std::string>> uses;
  std::function<void(const SExpr &, std::vector<std::string> &)> atoms =
      [&](const SExpr &e, std::vector<std::string> &into) {
        if (e.list.empty())
          into.push_back(e.atom);
        for (const SExpr &child : e.list)
          atoms(child, into);
      };
  if (std::optional<std::vector<SExpr>> commands = parseSExprs(head))
    for (const SExpr &cmd : *commands)
      if (cmd.list.size() == 5 && cmd.list[0].atom == "define-fun")
        atoms(cmd.list[4], uses[cmd.list[1].atom]);
  std::set<std::string> candidateNames;
  for (auto &[term, a] : candidates)
    candidateNames.insert(term);
  // A query's candidates: those its goal depends on, and the products of
  // two terms that are not candidates themselves (the `k * n` of an extent
  // clause, which is among the assumptions); at most 16.
  auto relevant = [&](StringRef block) {
    std::set<std::string> cone;
    std::vector<std::string> work;
    size_t goal = block.rfind("(assert (not ");
    if (goal != StringRef::npos)
      if (std::optional<std::vector<SExpr>> g =
              parseSExprs(block.drop_front(goal).take_until(
                  [](char c) { return c == '\n'; })))
        for (const SExpr &e : *g)
          atoms(e, work);
    while (!work.empty()) {
      std::string n = work.back();
      work.pop_back();
      if (!cone.insert(n).second)
        continue;
      if (auto it = uses.find(n); it != uses.end())
        work.insert(work.end(), it->second.begin(), it->second.end());
    }
    std::vector<bool> take;
    size_t taken = 0;
    for (auto &[term, a] : candidates) {
      bool leaf = llvm::none_of(uses[term], [&](const std::string &n) {
        return candidateNames.count(n) != 0;
      });
      take.push_back(taken < 16 && (cone.count(term) || leaf));
      taken += take.back();
    }
    return take;
  };
  // Each candidate's exact value, over the exact values of the candidates
  // it is computed from (`t!x`): a sum over a product is in range only as
  // the sum over the exact product. It is the term's value where those
  // are in range too.
  std::string chained;
  for (auto &[term, a] : candidates) {
    std::string body;
    for (size_t i = 0; i < a.exact.size();) {
      size_t j = i;
      while (j < a.exact.size() && a.exact[j] != ' ' && a.exact[j] != '(' &&
             a.exact[j] != ')')
        ++j;
      if (j == i) {
        body += a.exact[i++];
        continue;
      }
      std::string token = a.exact.substr(i, j - i);
      body += token + (candidateNames.count(token) ? "!x" : "");
      i = j;
    }
    chained += "(define-fun " + term + "!x () Int " + body + ")\n";
  }
  // Each query's block over the integers, and the same block asking for a
  // candidate's range instead of the goal (the last `(assert (not ...))`).
  std::string intHead = wrapped.text();
  std::string ranges = intHead + chained;
  std::vector<bool> translated(queries.size(), false);
  std::vector<std::vector<bool>> takes(queries.size());
  // The range queries asked, and for each one wanted, in order, which.
  llvm::StringMap<size_t> rangeSlots;
  std::vector<size_t> slots;
  for (auto [q, block] : llvm::enumerate(queries)) {
    IntTranslator one = wrapped;
    if (!one.translate(block))
      continue;
    std::string text = one.text().substr(intHead.size());
    size_t goal = text.rfind("(assert (not ");
    size_t end = goal == std::string::npos ? goal : text.find('\n', goal);
    if (end == std::string::npos)
      continue;
    translated[q] = true;
    takes[q] = relevant(block);
    // In range or not is quick to see over the integers, which can
    // otherwise run long without using up a limit.
    // Asked once where queries share their assumptions (the calls of one
    // block): a term out of range uses up its limit each time.
    for (auto [c, candidate] : llvm::enumerate(candidates))
      if (takes[q][c]) {
        std::string one = text.substr(0, goal) + "(assert (not " +
                          IntTranslator::inRange(candidate.second.width,
                                                 candidate.first + "!x") +
                          "))" + text.substr(end);
        auto [it, inserted] = rangeSlots.try_emplace(one, rangeSlots.size());
        if (inserted)
          ranges += one;
        slots.push_back(it->second);
      }
  }
  // Each with a small work limit of its own, not a time limit: what is in
  // range is seen with little work (at most 67k units on the MAX kernels),
  // and a query that is not costs the same on every machine.
  {
    const std::string option = "(set-option :rlimit ";
    std::string limit = std::to_string(config.rangeRlimit);
    for (size_t at = 0;
         (at = ranges.find(option, at)) != std::string::npos;) {
      at += option.size();
      size_t end = ranges.find(')', at);
      // `:rlimit 0` lifts the limit after a query.
      if (end != std::string::npos && ranges.compare(at, end - at, "0") != 0)
        ranges.replace(at, end - at, limit);
    }
  }
  std::optional<SmallVector<Answer>> inRange =
      runZ3(config, ranges, (name + ".ranges").str());
  if (!inRange)
    return proven;
  std::string again;
  SmallVector<size_t> asked;
  size_t at = 0;
  for (size_t q = 0; q < queries.size(); ++q) {
    if (!translated[q])
      continue;
    // In definition order: a candidate is exact if it is in range and
    // the candidates it is computed from are exact.
    IntTranslator exact;
    for (auto [c, candidate] : llvm::enumerate(candidates)) {
      if (!takes[q][c])
        continue;
      bool inner = llvm::all_of(uses[candidate.first],
                                [&](const std::string &n) {
                                  return !candidateNames.count(n) ||
                                         exact.exact.count(n);
                                });
      if (at < slots.size() && slots[at] < inRange->size() &&
          (*inRange)[slots[at]] == Answer::Proven && inner)
        exact.exact.insert(candidate.first);
      ++at;
    }
    if (exact.exact.empty() || !exact.translate(head) ||
        !exact.translate(queries[q]))
      continue;
    again += (asked.empty() ? "" : "(reset)\n") +
             exact.text();
    asked.push_back(q);
  }
  if (asked.empty())
    return proven;
  if (std::optional<SmallVector<Answer>> answers =
          runZ3(config, again, (name + ".exact").str()))
    for (auto [i, q] : llvm::enumerate(asked))
      proven[q] = i < answers->size() && (*answers)[i] == Answer::Proven;
  return proven;
}

//===----------------------------------------------------------------------===//
// Encoding
//===----------------------------------------------------------------------===//

/// The position of each value of the function being encoded, in walk
/// order: places are ordered by it, not by address, so the scripts (and the
/// answers cached for them) are the same from run to run.
thread_local DenseMap<Value, unsigned> *valueOrder = nullptr;

/// A place in memory: a root (a function argument or a local variable) and
/// a path of fields, each `/` followed by the field's printed attributes.
struct Loc {
  Value root;
  std::string path;
  bool operator<(const Loc &other) const {
    if (root != other.root) {
      // Values of other functions (a callee's contract region) get the next
      // position when first compared, which the deterministic walk makes the
      // same each run.
      if (valueOrder) {
        unsigned a = valueOrder->try_emplace(root, valueOrder->size())
                         .first->second;
        unsigned b = valueOrder->try_emplace(other.root, valueOrder->size())
                         .first->second;
        return a < b;
      }
      return root.getAsOpaquePointer() < other.root.getAsOpaquePointer();
    }
    return path < other.path;
  }
  bool operator==(const Loc &other) const {
    return root == other.root && path == other.path;
  }
};

/// A value of a struct whose invariant may not hold at the moment: code
/// outside the struct wrote into it (`write`, the last such write), and
/// nothing can have seen it since. Its invariant is not assumed, and is
/// proven before it can be seen (see `FunctionEncoder::closeBefore`).
struct OpenValue {
  /// A reference to the value, and its place.
  Value ref;
  Value root;
  std::string path;
  Operation *write = nullptr;
  /// An element of a collection or behind a pointer (`identity`: which),
  /// which other references may be to as well.
  bool heap = false;
  std::string identity;
  /// A pointer may refer to it: code that reads memory may see it.
  bool reachable = false;
};

/// What is known on a path through the function.
struct State {
  /// The path condition.
  std::string pc = "true";
  /// Values of places written on this path, or made unknown.
  std::map<Loc, std::string> env;
  /// Places a `ref` local refers to, by the local.
  std::map<Loc, Loc> refs;
  /// Places not in `env` (nor under a place in `env`) hold their value at
  /// entry if `epoch` is 0, and an unknown per place and epoch otherwise
  /// (after code whose writes are not tracked).
  unsigned epoch = 0;
  /// The version of the memory behind pointers: what is read there at the
  /// same address in the same version is the same value. Every operation
  /// that may write such memory starts a version (see `freshHeap`).
  unsigned heap = 0;
  /// With `type-invariants`: the values whose invariant may not hold now,
  /// by their place.
  std::map<std::string, OpenValue> open;
  /// False once the path has left (returned, broken out, continued, raised).
  bool alive = true;
  /// The version of each list's storage (by the list's place) that a
  /// call which may reallocate it has changed; others are as on entry.
  std::map<Loc, std::string> storage;
  /// The values of the region's terminator, when it yields.
  SmallVector<std::string> yields;
};

/// An obligation: `cond` must hold whenever `pc` does.
/// One step of how a function is instantiated: `symbol` (a call's callee,
/// with its parameter values) names `fn`, whose last `implicit` parameters
/// (implicit origins) it does not bind. For a local closure, `closure` is
/// its call's callee (`f[4]`) instead, binding its own parameters; the other
/// names in its body are the enclosing function's.
struct InstanceLink {
  FuncSymbolGenerator symbol;
  LIT::FnOp fn;
  size_t implicit = 0;

  ArrayRef<TypedAttr> values() const { return boundParamValues(symbol); }
};

struct Obligation {
  std::string pc, cond;
  Location callLoc, clauseLoc;
  std::string callee;
  bool analyzed = true;
  /// The function's own postcondition, at a return (`callLoc`).
  bool postcondition = false;
  /// For a postcondition that is a struct's invariant, the struct (`callee`
  /// is then the function).
  std::string invariant;
  /// For a refinement check, the implementation of the trait method
  /// `callee` that is held to its clauses.
  std::string implementation;
  /// What the obligation says, when it is not a callee's clause ("that the
  /// divisor is not 0").
  std::string claim;
  /// For a precondition of a direct call: the call, and the function called
  /// (`drop-proven-checks` points the call at its copy without checks).
  Operation *call = nullptr;
  Operation *checkedCallee = nullptr;
  /// When the clause holds, given what the calls inside it establish (`cond`
  /// says only that it follows from that, which a wrong guess of their
  /// results also satisfies); empty when that is `cond`.
  std::string holds;
  /// The clause's operands as terms, by what the callee calls them (`idx`,
  /// `len(self)`): what a counterexample gives the values of.
  std::vector<std::pair<std::string, std::string>> operands;
  /// Found by the solver for an obligation that is not proven: nothing that
  /// reaches it meets it.
  bool neverHolds = false;
  /// The operands' values in one case that breaks it (`idx = 0, len(self) =
  /// 0`), if asked for and found.
  std::string counterexample;
  /// For a conversion to a type a parameter gives: the call; and, for the
  /// obligations that follow the one reported, each saying that the value
  /// fits one type it may be converted to, that type ("si32"). Those are
  /// not reported: an instantiation is answered by the one of its type.
  Operation *conversion = nullptr;
  std::string variant;
};

/// The condition of an arm of an `hlcf.if` where the walk evaluated it:
/// `cond`, whenever `pc` holds. A condition walked more than once (in an
/// unrolled loop) has one of these for each.
struct Condition {
  HLCF::IfOp ifOp;
  /// 0 for the `if`, `n` for its `n`th `elif`.
  unsigned arm;
  std::string pc, cond;
};

/// What `FunctionEncoder::instantiate` tells of a clause besides its
/// condition (see `Obligation::holds` and `Obligation::operands`).
struct ClauseDetail {
  std::string holds;
  std::vector<std::pair<std::string, std::string>> operands;
};

/// A loop being walked: where its iterations continue and exit, and what
/// its body reads.
struct LoopFrame {
  StringRef label;
  /// A `comptime for`, which only its own `continue` and `break` target.
  bool comptime = false;
  SmallVector<State> continues, breaks;
  std::set<Loc> loaded;
  SmallVector<std::string> lengths;
  /// Conditions in the body (branches, comparisons, obligations): the
  /// invariants worth finding are about what they depend on.
  SmallVector<std::string> conditions;
  /// Of `loaded`, the places the body's own code read: not the value a
  /// store to a field or an element replaces.
  std::set<Loc> reads;
};

/// An `hlcf.match` being walked: the paths that leave the case being walked
/// for the next one (`hlcf.match.next`), and those that leave the match
/// (`hlcf.match.complete`, with the values it gives the match's results).
struct MatchFrame {
  Operation *match;
  SmallVector<State> nexts, completes;
};

/// A `lit.try` being walked: the paths that raise into each of its `except`
/// regions.
struct TryFrame {
  StringRef label;
  SmallVector<SmallVector<State>> raises;
};

/// A candidate loop invariant: `lhs op rhs`, where `lhs` is a place and
/// `rhs` a place (`rhsLoc`) or a term that does not change in the loop.
struct Candidate {
  Loc lhs;
  std::string op;
  std::optional<Loc> rhsLoc;
  std::string rhsTerm;
  /// The candidate is about `len(lhs)`, not `lhs`.
  bool length = false;
  /// `bvadd` or `bvsub`: the candidate is instead that `lhs` combined with
  /// `rhsLoc` keeps its value on entry (`len(xs) + i` when each iteration
  /// pops once and increments `i`).
  std::string combine = "";
  /// The candidate is instead that `lhs`, a strided range's cursor, is a
  /// whole number of steps (`rhsLoc`, as on entry) from where it started.
  bool stride = false;
  /// With `stride`: the candidate is instead that the cursor is as many
  /// steps from where it started as this variable is above its value on
  /// entry (a counter the body increments beside a strided loop).
  std::optional<Loc> counter;
  /// The candidate is instead that `lhs` is above its value on entry by
  /// this term for every step of `rhsLoc`, a unit range's cursor (`off +=
  /// per_iteration` in each iteration of `for i in range(n)`).
  std::string scale = "";
};

/// A function's postcondition: its `kgen.ensures` clauses, which are
/// repeated before every return; the ones before the first return.
SmallVector<EnsuresOp> postconditionClauses(LIT::FnOp fn) {
  EnsuresOp first;
  fn.getFunctionBody().walk([&](EnsuresOp op) {
    if (!first)
      first = op;
  });
  SmallVector<EnsuresOp> clauses;
  for (Operation *op = first.getOperation();
       op && !op->hasTrait<OpTrait::IsTerminator>(); op = op->getNextNode())
    if (auto ensures = dyn_cast<EnsuresOp>(op))
      clauses.push_back(ensures);
  return clauses;
}

/// Which struct methods implement which trait methods, from the structs'
/// conformance tables (structs without parameters only): by
/// `trait|method|struct`, and that key by implementation.
struct TraitImpls {
  std::map<std::string, LIT::FnOp> byKey;
  DenseMap<Operation *, std::string> keyOf;
};

std::string implKey(TraitSymbolAttr trait, StringRef method,
                    StringRef structSymbol) {
  return printed(trait) + "|" + method.str() + "|" + structSymbol.str();
}

/// The reference `op` writes a value through: a store's, or that of a copy
/// of a whole value over another (`lit.memcpy`, how a trivially copyable
/// struct is assigned). Null for any other operation.
Value writtenRef(Operation *op) {
  return isa<LIT::RefStoreOp, LIT::MemcpyOp>(op) ? op->getOperand(1) : Value();
}

/// Which functions may write memory that a caller reads through a pointer
/// (see `FunctionEncoder::fnWritesHeap`), shared by the encoders of a run.
struct HeapEffects {
  std::mutex mutex;
  DenseMap<Operation *, bool> writes;
  /// Whether a function may read or write such memory.
  DenseMap<Operation *, bool> touches;
  /// Whether a function may let the address of its argument (by the
  /// function and the argument's index) out: see `argumentEscapes`.
  DenseMap<std::pair<Operation *, unsigned>, bool> escapes;
  /// Whether a function may write what its argument refers to: see
  /// `argumentWritten`.
  DenseMap<std::pair<Operation *, unsigned>, bool> written;
  /// ... or read or write it.
  DenseMap<std::pair<Operation *, unsigned>, bool> used;
};

/// Whether `op`, which is not a call, a store or a copy, is known to leave
/// memory as it is. The operations are listed, so that one this does not
/// know counts as a write.
bool leavesMemory(Operation *op) {
  StringRef name = op->getName().getStringRef();
  if (name.starts_with("hlcf.") || name.starts_with("debuginfo.") ||
      name.starts_with("index.") || name == "llvm.intr.trap")
    return true;
  if (name.consume_front("kgen.")) {
    static const llvm::StringSet<> kgen(
        {"assume", "codegen.reachable", "conformance", "copy_marker", "cost_of",
         "deferred", "ensures", "forall", "is_run_in_comptime_interpreter",
         "obligation", "old", "rebind", "requires", "source_loc", "witness"});
    return kgen.contains(name) || name.starts_with("contract.") ||
           name.starts_with("param.") || name.starts_with("struct.") ||
           name.starts_with("variant.");
  }
  if (name.consume_front("lit.")) {
    static const llvm::StringSet<> lit({"access.scope",
                                        "access.yield",
                                        "alias.decl",
                                        "bind_params",
                                        "break",
                                        "continue",
                                        "end_fn",
                                        "enum.case",
                                        "error_return",
                                        "fn",
                                        "load.consume",
                                        "loop",
                                        "loop.break.else",
                                        "loop.continue",
                                        "loop.yield",
                                        "raise",
                                        "ref.assume_referent_lifetime",
                                        "ref.from_kgen_ptr",
                                        "ref.from_pointer",
                                        "ref.immut",
                                        "ref.load",
                                        "ref.pack.concat",
                                        "ref.pack.create",
                                        "ref.pack.extract",
                                        "ref.struct.ger",
                                        "ref.to_pointer",
                                        "ref.union.cast",
                                        "ref.upcast",
                                        "return",
                                        "struct.decl",
                                        "struct.extract",
                                        "struct.field",
                                        "struct.insert",
                                        "try",
                                        "try.raise",
                                        "try.yield",
                                        "var.decl",
                                        "var.lifetime.end",
                                        "var.lifetime.start"});
    return lit.contains(name) || name.starts_with("ownership.");
  }
  if (name.consume_front("pop.")) {
    static const llvm::StringSet<> pop({"abs",
                                        "add",
                                        "aligned_alloc",
                                        "and",
                                        "array.create",
                                        "array.gep",
                                        "array.get",
                                        "array.repeat",
                                        "array.replace",
                                        "bitcast",
                                        "cast",
                                        "cast_from_builtin",
                                        "cast_to_builtin",
                                        "ceil",
                                        "cmp",
                                        "div",
                                        "dtype.from_ui8",
                                        "dtype.to_ui8",
                                        "extern_ptr_symbol",
                                        "floor",
                                        "floordiv",
                                        "fma",
                                        "global_alloc",
                                        "global_constant",
                                        "load",
                                        "max",
                                        "min",
                                        "mul",
                                        "neg",
                                        "noalias_pointer_cast",
                                        "offset",
                                        "or",
                                        "pointer.bitcast",
                                        "pointer_to_index",
                                        "rem",
                                        "round",
                                        "select",
                                        "shl",
                                        "shr",
                                        "simd.and",
                                        "simd.extractelement",
                                        "simd.insertelement",
                                        "simd.or",
                                        "simd.select",
                                        "simd.shuffle",
                                        "simd.splat",
                                        "simd.xor",
                                        "stack_alloc.lifetime.end",
                                        "stack_alloc.lifetime.start",
                                        "stack_allocation",
                                        "sub",
                                        "trunc",
                                        "union.bitcast",
                                        "union.unwrap",
                                        "union.wrap",
                                        "variant.bitcast",
                                        "variant.discr_gep",
                                        "xor"});
    return pop.contains(name) || name.starts_with("simd.reduce_");
  }
  return false;
}

/// The symbol of the struct `fn` is a method of, if it has no parameters.
std::string plainStructOf(LIT::FnOp fn) {
  auto parent = fn->getParentOfType<LIT::StructDeclOp>();
  if (!parent || !parent.getParams().empty())
    return "";
  return printed(LIT::getFullyResolvedSymbolRef(parent));
}

class FunctionEncoder {
public:
  /// With `refines`, checks instead that `fn` implements the trait method
  /// `refines`: that the trait's precondition implies `fn`'s, and that `fn`
  /// establishes the trait's postcondition where it returns.
  FunctionEncoder(LIT::FnOp fn, ModuleOp module,
                  SymbolTableCollection &symbols, const SolverConfig &solver,
                  std::string dumpPrefix, const TraitImpls &impls,
                  LIT::FnOp refines = {})
      : fn(fn), module(module), symbols(symbols), solver(solver),
        dumpPrefix(std::move(dumpPrefix)), impls(impls), refines(refines),
        selfStruct(refines ? plainStructOf(fn) : "") {}

  /// The functions whose postconditions the proofs of this one assume,
  /// after calls of them.
  llvm::SmallPtrSet<Operation *, 8> assumedCallees;

  /// Encodes the function; returns false if it has no body.
  bool encode() {
    Region &body = fn.getFunctionBody();
    if (body.empty())
      return false;
    fn->walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            order.try_emplace(arg, order.size());
      for (Value result : op->getResults())
        order.try_emplace(result, order.size());
    });
    valueOrder = &order;
    llvm::scope_exit reset([] { valueOrder = nullptr; });
    Block &entry = body.front();
    // Arguments: integers and Booleans are unknowns of their sort; references
    // are places, whose values at entry are unknowns.
    for (BlockArgument arg : entry.getArguments()) {
      if (auto ref = dyn_cast<LIT::RefType>(arg.getType())) {
        roots.push_back(arg);
        // An immutable borrow (`self` of a method that only reads it):
        // nothing writes it while the function runs.
        if (ref.isMutableKnown(false))
          unborrowed.insert(arg);
      } else
        values[arg] = declare(sortOf(arg.getType()), "a");
    }
    registerLocals(fn);
    // The function's own constraints on its parameters (`where N <= 8`): the
    // compiler rejects any instantiation that breaks them, so they hold in
    // the body. One the parameter model cannot read is an unknown.
    // They name the parameters by position (`#kgen.param.index.ref<0, i>`),
    // the body by name: the position is read as the declaration.
    if (auto pogs = fn.getFuncTypeGenerator().getParamListAttrs()) {
      ArrayRef<ParamDeclAttr> own = fn.getParams();
      positionalParams = &own;
      for (ConstraintAttr constraint : pogs.getBodyConstraints())
        facts.push_back(
            paramTerm(constraint.getProposition(), Sort{true, 1, false}));
      positionalParams = nullptr;
    }
    State state;
    // A caller through the trait establishes only the trait's precondition,
    // which must imply the implementation's own.
    if (refines) {
      for (Operation &op : refines.getFunctionBody().front())
        if (auto req = dyn_cast<RequiresOp>(&op))
          if (MaybeTerm cond =
                  instantiate(req.getBody(), req.getArgs(), state,
                              entry.getArguments(), refines, nullptr,
                              /*assumed=*/true))
            facts.push_back(*cond);
      for (Operation &op : entry)
        if (auto req = dyn_cast<RequiresOp>(&op); req && !req.getInvariant()) {
          Obligation ob{state.pc, "false", fn.getLoc(), req.getLoc(),
                        displayName(refines)};
          ob.implementation = displayName(fn);
          if (MaybeTerm cond = instantiate(req.getBody(), req.getArgs(), state,
                                           {}, {}, nullptr, false))
            ob.cond = *cond;
          else
            ob.analyzed = false;
          addObligation(ob);
        }
    }
    // The memory behind the places the clauses name is tracked.
    SmallVector<std::string> entryBases;
    for (const ClausePlace &place : memoryClauses(fn).places)
      if (const Allocation *a = trackPlace(place, state))
        entryBases.push_back(a->base);
    // The function's own preconditions hold at its entry (when refining,
    // after they are proven there: on the path, not as global facts).
    // In a build, only those the build checks at run time: what follows
    // from a clause nothing checks must not remove a check.
    SmallVector<ClauseRange> ranges;
    rangeSink = &ranges;
    SmallVector<bool> checked;
    if (!solver.checkedClauses.empty())
      checked = checkedPreconditions(fn, solver.checkedClauses);
    unsigned precondition = 0;
    for (Operation &op : entry)
      if (auto req = dyn_cast<RequiresOp>(&op)) {
        if (!req.getInvariant() && !solver.checkedClauses.empty()) {
          unsigned index = precondition++;
          if (index >= checked.size() || !checked[index])
            continue;
        }
        if (!mayAssumeInvariant(req.getInvariant()))
          continue;
        if (MaybeTerm cond = instantiate(req.getBody(), req.getArgs(), state,
                                         {}, {}, nullptr, /*assumed=*/true)) {
          if (refines)
            state.pc = define({true, 1, false},
                              "(and " + state.pc + " " + *cond + ")", "r");
          else
            facts.push_back(*cond);
        }
      }
    rangeSink = nullptr;
    // The function touches only the elements its preconditions name of
    // the memory tracked from entry (none, when they name no range).
    for (const std::string &base : entryBases) {
      hulls[base] = hullOf(base, ranges)
                        .value_or(std::pair{bvConst(0, 64), bvConst(0, 64)});
      store(slot(pointerBases[base], "/outside"), state, bvConst(0, 64));
    }
    entryState = state;
    walkBlock(entry, state);
    // The body's own obligations are checked by the function's own run.
    if (refines)
      llvm::erase_if(obligations, [](const Obligation &ob) {
        return ob.implementation.empty();
      });
    return true;
  }

  /// The declarations and facts the queries share.
  std::string scriptHeader() const { return header(); }
  void solveCases(const std::string &text, SmallVectorImpl<Answer> &answers,
                  StringRef name, ArrayRef<bool> reask, bool exact = false) {
    runCases(text, answers, name, reask, exact);
  }
  bool obligationDependsOnCases(const Obligation &ob) {
    return dependsOnCases(ob.cond) || dependsOnCases(ob.pc);
  }

  std::string script() {
    std::string text = header();
    for (const Obligation &ob : obligations)
      if (ob.analyzed)
        text += query({ob.pc}, ob.cond, limitOf(ob));
    return text;
  }

  /// What can be said of the obligations in `open`, which are not proven:
  /// whether nothing that reaches one meets it (`neverHolds`) and, with
  /// `examples`, the values of its operands in one case that breaks it
  /// (`counterexample`). Each question gets at most 5M units: what decides
  /// it is a constant or a simple bound, or nothing does.
  void explain(ArrayRef<Obligation *> open, bool examples, StringRef name) {
    if (open.empty())
      return;
    auto block = [&](const Obligation &ob, StringRef goal, StringRef after) {
      return ("(echo \"@@\")\n(push 1)\n(assert " + ob.pc + ")\n(assert " +
              goal + ")\n(set-option :rlimit " +
              Twine(std::min<unsigned>(limitOf(ob), 5000000)) +
              ")\n(check-sat)\n(set-option :rlimit 0)\n" + after + "(pop 1)\n")
          .str();
    };
    std::string text = header();
    // Per obligation: whether a counterexample is asked for.
    SmallVector<bool> asked;
    for (Obligation *ob : open) {
      text += block(*ob, ob->holds.empty() ? ob->cond : ob->holds, "");
      asked.push_back(examples && !ob->operands.empty());
      if (!asked.back())
        continue;
      std::string terms;
      for (auto &[label, term] : ob->operands)
        terms += " " + term;
      text +=
          block(*ob, "(not " + ob->cond + ")", "(get-value (" + terms + "))\n");
    }
    std::optional<std::string> output =
        runForOutput(solver, text, name, liveSolver());
    if (!output)
      return;
    SmallVector<StringRef> segments;
    StringRef(*output).split(segments, "@@");
    size_t next = 1;
    for (auto [ob, example] : llvm::zip(open, asked)) {
      if (next >= segments.size())
        return;
      ob->neverHolds =
          segments[next++].trim().split('\n').first.trim() == "unsat";
      if (!example)
        continue;
      if (next >= segments.size())
        return;
      auto [answer, model] = segments[next++].trim().split('\n');
      if (answer.trim() != "sat")
        continue;
      std::optional<std::vector<SExpr>> parsed = parseSExprs(model);
      if (!parsed || parsed->size() != 1 ||
          parsed->front().list.size() != ob->operands.size())
        continue;
      std::string shown;
      for (auto [operand, pair] :
           llvm::zip(ob->operands, parsed->front().list)) {
        if (pair.list.size() != 2 || !pair.list[1].isAtom()) {
          shown.clear();
          break;
        }
        StringRef value = pair.list[1].atom;
        std::string number;
        if (value == "true" || value == "false") {
          number = value == "true" ? "True" : "False";
        } else {
          unsigned radix = value.consume_front("#x")   ? 16
                           : value.consume_front("#b") ? 2
                                                       : 0;
          if (!radix || value.empty()) {
            shown.clear();
            break;
          }
          llvm::APInt bits(value.size() * (radix == 16 ? 4 : 1), value, radix);
          SmallString<24> digits;
          bits.toString(digits, 10, sortOfTerm(operand.second).isSigned);
          number = std::string(digits);
        }
        shown += (shown.empty() ? "" : ", ") + operand.first + " = " + number;
      }
      ob->counterexample = std::move(shown);
    }
  }

  /// Which of the recorded conditions the solver decides: true or false
  /// where every evaluation of it is. Both (`unreachable`) if nothing
  /// reaches it.
  struct DecidedCondition {
    HLCF::IfOp ifOp;
    unsigned arm;
    bool value, unreachable;
  };
  SmallVector<DecidedCondition> decideConditions(unsigned rlimit,
                                                 StringRef name) {
    // By condition, in the order of the walk.
    llvm::MapVector<std::pair<Operation *, unsigned>, std::pair<bool, bool>>
        always;
    llvm::erase_if(conditions, [&](const Condition &c) {
      return undecidable.count({c.ifOp, c.arm});
    });
    if (conditions.empty())
      return {};
    std::string text = header();
    for (const Condition &c : conditions) {
      always.insert({{c.ifOp, c.arm}, {true, true}});
      text += query({c.pc}, c.cond, rlimit);
      text += query({c.pc}, "(not " + c.cond + ")", rlimit);
    }
    SmallVector<DecidedCondition> result;
    std::optional<SmallVector<Answer>> answers =
        runZ3(solver, text, name, liveSolver());
    if (!answers || answers->size() != 2 * conditions.size())
      return result;
    for (auto [i, c] : llvm::enumerate(conditions)) {
      auto &[isTrue, isFalse] = always[{c.ifOp, c.arm}];
      isTrue &= (*answers)[2 * i] == Answer::Proven;
      isFalse &= (*answers)[2 * i + 1] == Answer::Proven;
    }
    for (auto &[at, found] : always)
      if (found.first || found.second)
        result.push_back({cast<HLCF::IfOp>(at.first), at.second, found.first,
                          found.first && found.second});
    return result;
  }

  /// The query limit of every obligation.
  unsigned fullLimit() const {
    return queryRlimit ? queryRlimit : solver.rlimit;
  }

  /// The limit `ob` is first asked with: lower for a nonlinear goal
  /// (`nonlinear-rlimit`), which is then asked over the integers and only
  /// if that does not decide it, again with the full limit.
  unsigned limitOf(const Obligation &ob) {
    unsigned limit = fullLimit();
    if (solver.nonlinearRlimit && solver.nonlinearRlimit < limit &&
        nonlinear(ob.cond))
      limit = solver.nonlinearRlimit;
    return limit;
  }

  /// Whether `ob`'s goal multiplies or divides two unknowns.
  bool isNonlinear(const Obligation &ob) { return nonlinear(ob.cond); }
  /// Whether `attr` says that one parameter equals one of a few integer
  /// constants (`n == 64 or n == 128 or ...`): the parameter's term and
  /// the constants.
  bool finiteChoice(TypedAttr attr, std::string &unknown,
                    SmallVector<int64_t> &choices, int depth = 0) {
    if (depth > 12)
      return false;
    if (auto value = dyn_cast<LIT::LITStructAttr>(attr);
        value && value.getValues().size() == 1)
      return finiteChoice(std::get<1>(value.getValues()[0]), unknown, choices,
                          depth + 1);
    if (auto extract = dyn_cast<LIT::StructExtractAttr>(attr);
        extract && extract.getField().getValue() == "_mlir_value")
      return finiteChoice(extract.getStructValue(), unknown, choices,
                          depth + 1);
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      if (auto canonical = dyn_cast<TypedAttr>(sugar.getCanonical()))
        return finiteChoice(canonical, unknown, choices, depth + 1);
    if (auto chain = dyn_cast<PropositionChainAttr>(attr))
      return chain.getKind() == PropositionChainKind::Or &&
             llvm::all_of(chain.getOperands(), [&](TypedAttr op) {
               return finiteChoice(op, unknown, choices, depth + 1);
             });
    auto expr = dyn_cast<ParamOperatorAttr>(attr);
    auto identical = dyn_cast<ParamIdenticalAttr>(attr);
    if (!expr && !(identical && identical.getOperands().size() == 2))
      return false;
    ArrayRef<TypedAttr> ops =
        expr ? expr.getOperands() : identical.getOperands();
    // `a == b` of integers: "the same value", or the call of `__eq__`.
    bool equality = identical || expr.getOpcode() == POC::EQ;
    if (expr && expr.getOpcode() == POC::Apply && ops.size() == 3)
      if (std::optional<CalleeName> callee = calleeName(ops[0]);
          callee &&
          StringRef(callee->path).starts_with("std::simd::SIMD::__eq__(")) {
        ops = ops.drop_front();
        equality = true;
      }
    switch (equality ? POC::EQ : expr.getOpcode()) {
    case POC::Or:
      return !ops.empty() && llvm::all_of(ops, [&](TypedAttr op) {
        return finiteChoice(op, unknown, choices, depth + 1);
      });
    case POC::Cond:
      // `a or b` is `a if a else b`: whichever arm is the value, it holds.
      return ops.size() == 3 &&
             finiteChoice(ops[1], unknown, choices, depth + 1) &&
             finiteChoice(ops[2], unknown, choices, depth + 1);
    case POC::EQ: {
      if (ops.size() != 2 || sortOf(ops[0].getType()).isBool ||
          sortOf(ops[0].getType()).width != 64)
        return false;
      Sort i64{false, 64, true};
      std::string a = paramTerm(ops[0], i64), b = paramTerm(ops[1], i64);
      static llvm::Regex constRe("^\\(_ bv([0-9]+) 64\\)$");
      SmallVector<StringRef> m;
      if (constRe.match(a, &m))
        std::swap(a, b);
      int64_t value;
      if (!constRe.match(b, &m) || m[1].getAsInteger(10, value) ||
          definitions.count(a) || !sorts.count(a) || a.empty() ||
          a[0] != 'p' || (!unknown.empty() && unknown != a))
        return false;
      unknown = a;
      choices.push_back(value);
      return true;
    }
    default:
      return false;
    }
  }


  /// Encodes the instantiation that `chain` names: a launched kernel with
  /// its parameters, then the function launching it with the parameters a
  /// call of it gives, and so on outwards. Each step's values are in the
  /// scope of the next. A value that is a parameter the next step does not
  /// bind (the outermost function's own) stays unbound: the parameter it
  /// gives is then an unknown, so what is proven holds for every value of
  /// it, and a parameter of one function cannot be read as a parameter of
  /// the same name of another.
  void bindInstance(ArrayRef<InstanceLink> chain, bool kernel = true) {
    // A launched kernel runs on the GPU: its own target is one.
    if (kernel)
      if (MaybeTerm gpu =
              targetPredicate("std::sys::info::is_gpu()", Sort{true, 1, false}))
        facts.push_back(*gpu);
    instanceFrames.clear();
    for (const InstanceLink &link : chain)
      instanceFrames.push_back(
          paramFrame(link.symbol, link.fn, link.implicit, ParamFrame{}));
    for (size_t k = 0; k + 1 < instanceFrames.size(); ++k)
      instanceFrames[k].parent = &instanceFrames[k + 1];
    // Whether the frames from `frame` on give `name` a value: a closure's
    // frame passes the names it does not bind on to its caller's.
    auto bound = [](ParamFrame *frame, StringRef name) {
      for (; frame; frame = frame->transparent ? frame->parent : nullptr)
        if (frame->values.count(name))
          return true;
      return false;
    };
    for (size_t k = instanceFrames.size(); k-- > 0;) {
      ParamFrame *next = instanceFrames[k].parent;
      SmallVector<std::string> open;
      for (auto &entry : instanceFrames[k].values) {
        TypedAttr value = entry.second;
        value = stripTypeViews(value);
        if (auto ref = dyn_cast<ParamDeclRefAttr>(value);
            ref && !bound(next, ref.getName()))
          open.push_back(entry.first().str());
      }
      for (const std::string &name : open)
        instanceFrames[k].values.erase(name);
    }
    rootParams = instanceFrames.empty() ? nullptr : &instanceFrames.front();
    params = rootParams;
  }

  /// After `bindInstance`: the type the conversion `op` (see
  /// `parametricConversion`) converts to in this instantiation, if its
  /// parameters give it. `assumed`: it is the 32-bit index type of a layout
  /// whose `_get_index_type` is not decided, which may give 64 bits.
  /// `generic`: the caller's own parameter gives the type, so this call is
  /// no instantiation of the conversion.
  std::optional<Sort> conversionTarget(Operation *op, bool &assumed,
                                       bool &generic) {
    assumed = false;
    generic = false;
    auto symbol =
        FuncSymbolGenerator::dynCast(cast<LIT::CallOp>(op).getCallee());
    if (!symbol || boundParamValues(symbol).empty())
      return std::nullopt;
    std::string dtype = printed(resolveDeep(boundParamValues(symbol)[0]));
    if (std::optional<Sort> index = layoutIndexType(dtype))
      return index;
    // The layout's index type, not decided: 32-bit unless shown otherwise.
    if (StringRef(dtype).contains(kLayoutIndexType)) {
      assumed = true;
      return Sort{false, 32, true};
    }
    // Still a parameter of the caller: the call gives no type.
    generic = StringRef(dtype).contains("param.decl.ref");
    if (StringRef(dtype).contains("#kgen.param."))
      return std::nullopt;
    return dtypeSort(dtype);
  }

  /// After `bindInstance`: the name of an integer parameter of the kernel
  /// whose value in this instantiation is computed by a function outside
  /// the standard library that elaboration evaluates and the verifier does
  /// not (`config[1]` of `comptime config = _gemv_config[...]()`), if any.
  /// Such an instantiation is not verified: loops are unrolled and tiles
  /// sized by these values, so with them unknown next to nothing is proven,
  /// at the cost of the longest solver runs. It is what the launch compiles
  /// to only once the launcher's own parameters are given.
  std::optional<std::string> opaqueParameter() {
    return opaqueParameterOf(fn);
  }
  /// The same of `kernel`, with its parameters as `params` binds them (at
  /// its launch).
  std::optional<std::string> opaqueParameterOf(LIT::FnOp kernel) {
    for (ParamDeclAttr decl : kernel.getParams()) {
      auto ref = ParamDeclRefAttr::get(decl);
      std::string type = printed(ref.getType());
      if (!StringRef(type).contains("@std::@simd::@SIMD<") ||
          !StringRef(type).contains("{:dtype index}"))
        continue;
      TypedAttr value = resolveParam(ref);
      while (auto sugar = dyn_cast<SugarAttr>(value))
        value = sugar.getCanonical();
      bool opaque = false;
      value.walk([&](FuncSymbolAttr symbol) {
        // The stdlib's functions, and the ones naming the build's
        // accelerator (`get_gpu_target()`), are what `paramTerm` models.
        std::string path = printed(symbol.getSymbol());
        if (opaque || StringRef(path).starts_with("@std::") ||
            StringRef(path).starts_with("@max::@gpu::@host::@info::"))
          return;
        opaque = isa_and_nonnull<LIT::FnOp>(
            symbols.lookupSymbolIn(module, symbol.getSymbol()));
      });
      if (opaque)
        return decl.getName().str();
    }
    return std::nullopt;
  }

  /// The resource limit of each query, if not the solver's.
  unsigned queryRlimit = 0;
  /// Where to note the local closures a callee was handed and never called
  /// (see `UnreachedClosures`).
  UnreachedClosures *unreached = nullptr;
  /// Whether integer divisors that may be 0 are obligations.
  bool checkDivision = false;
  /// `check-conversions`: 1 reports integer conversions to a narrower type
  /// that may change the value, 2 also those that may change its sign.
  unsigned checkConversions = 0;
  /// Whether a struct's invariant holds of every value of it that a function
  /// outside the struct reads, and is checked where one writes a field.
  bool typeInvariants = false;
  /// Which functions may write memory behind pointers, shared by the
  /// encoders of a run (see `fnWritesHeap`); null: kept by this one.
  HeapEffects *heapEffects = nullptr;
  /// Whether the compilation target's unknowns are declared.
  bool targetDeclared = false;
  /// Whether target predicates are read for a kernel at its launch.
  bool deviceView = false;

  LIT::FnOp fn;
  SmallVector<Obligation, 0> obligations;
  unsigned invariantsFound = 0, loopsAnalyzed = 0;
  /// Whether to record the conditions of the function's own code.
  bool recordConditions = false;
  SmallVector<Condition, 0> conditions;
  /// Conditions the walk does not evaluate everywhere the program does: in
  /// a range loop walked once per iteration (`unrollRangeLoop`), which
  /// leaves out the evaluation that ends it. Never decided.
  std::set<std::pair<Operation *, unsigned>> undecidable;
  unsigned countedWalks = 0;
  /// Whether the walk met code it does not follow.
  bool incomplete = false;

  /// The solver process this function's scripts share; null with
  /// `live-solver=false`.
  SolverSession *liveSolver() {
    if (!solver.liveSolver)
      return nullptr;
    if (!session)
      session = std::make_unique<SolverSession>(solver.z3, solver.wallSeconds);
    return session.get();
  }

private:
  ModuleOp module;
  SymbolTableCollection &symbols;
  const SolverConfig &solver;
  DenseMap<Value, unsigned> order;
  /// The blocks whose values `numberValues` has numbered.
  DenseSet<Block *> numbered;
  std::string dumpPrefix;
  const TraitImpls &impls;
  LIT::FnOp refines;
  /// When refining a method of a struct without parameters: the struct,
  /// which the trait's `Self` is.
  std::string selfStruct;
  unsigned houdiniRuns = 0;
  std::unique_ptr<SolverSession> session;

  DenseMap<Value, std::string> values;
  /// Fields of struct values the encoder builds (`range`s), by path.
  DenseMap<Value, std::map<std::string, std::string>> records;
  /// Places that reference values loaded from `ref` locals refer to.
  DenseMap<Value, Loc> derivedPlaces;
  /// A pointer into memory this function allocated (`unsafe_alloc`) or
  /// took from a list (`xs.unsafe_ptr()`): the allocation's place (for heap
  /// memory the allocating call's result, whose fields `/alive`, `/upto`
  /// and `/initv` hold its state; for a list, the list) and the pointer's
  /// offset from its start.
  struct Allocation {
    Loc place;
    std::string offset;
    /// For a list's storage: its version when the pointer was taken.
    std::string storage;
    /// The pointer to the start of the memory (whose extent is its size).
    std::string base;
    /// Stack memory (`stack_allocation`), which is not freed.
    bool stack = false;
    /// The version of `initv` at allocation, where nothing is initialized
    /// (stated only where "every element destroyed" is to be proven: as a
    /// fact of the script it made the invariant search's queries unknown).
    std::string initv0;
  };
  /// A range of elements a memory clause names, `_initialized(p, lo, hi)`:
  /// from `first` to `last` of the memory behind `base`.
  struct ClauseRange {
    std::string base, first, last;
  };
  /// Where the ranges of the clauses being instantiated are collected: at
  /// entry, those of the function's own preconditions (its hull); at a
  /// call, those of the callee's (the frame of the call).
  SmallVector<ClauseRange> *rangeSink = nullptr;
  /// While a callee's precondition is instantiated at a call: where what a
  /// report of it needs goes.
  ClauseDetail *clauseSink = nullptr;
  /// The hull of the elements the function's preconditions name of memory
  /// tracked from entry (by `base`): the function touches no other.
  std::map<std::string, std::pair<std::string, std::string>> hulls;

  /// The hull of the ranges named of `base`: the least `first` and the
  /// greatest `last`; none when no range names it.
  std::optional<std::pair<std::string, std::string>>
  hullOf(const std::string &base, ArrayRef<ClauseRange> ranges) {
    std::optional<std::pair<std::string, std::string>> hull;
    Sort i64{false, 64, true};
    for (const ClauseRange &range : ranges) {
      if (range.base != base)
        continue;
      if (!hull) {
        hull = {range.first, range.last};
        continue;
      }
      hull->first =
          define(i64, "(ite (bvslt " + range.first + " " + hull->first + ") " +
                          range.first + " " + hull->first + ")");
      hull->second =
          define(i64, "(ite (bvsgt " + range.last + " " + hull->second + ") " +
                          range.last + " " + hull->second + ")");
    }
    return hull;
  }

  /// The field `field` of the allocation's state (`/alive`, `/from`,
  /// ...): under its place, which is the pointer's value for memory this
  /// function allocates, and a place of its own under the argument for
  /// memory tracked from entry (`trackPlace`).
  static Loc slot(const Allocation &a, const char *field) {
    return Loc{a.place.root, a.place.path + field};
  }
  /// By the pointer's term.
  std::map<std::string, Allocation> pointerBases;
  /// References to a pointee (`p[]`, `p[unsafe_offset=i]`) of such a pointer.
  DenseMap<Value, Allocation> pointeeRefs;
  /// The heap allocations of the function being verified, in order.
  SmallVector<Loc> allocationPlaces;
  /// Each list's storage version on entry, once a pointer is taken from it.
  std::map<Loc, std::string> entryStorage;
  bool initvDeclared = false;
  std::map<Loc, std::string> entryValues;
  std::map<std::pair<Loc, unsigned>, std::string> epochValues;
  std::map<std::pair<std::string, std::string>, std::string> fieldValues;
  /// The fields of values modelled constructors built (`storeFields`).
  std::map<std::pair<std::string, std::string>, std::string> builtFields;
  /// The struct value and field path each field value belongs to.
  std::map<std::string, std::pair<std::string, std::string>> fieldOwners;
  DenseMap<Value, Loc> refArgs; // Contract block arguments bound to places.
  /// The function's reference arguments and local variables.
  SmallVector<Value> roots;
  /// The references made with an origin of their own (their origins' names,
  /// quoted): the origin is not the only one of the storage.
  SmallVector<std::pair<std::string, Value>> freshOrigins;
  /// The local variables that are never borrowed (see `encode`).
  DenseSet<Value> unborrowed;
  /// What the last `writtenRoots` found written by name, also where the
  /// code may write anything a reference leads to.
  llvm::DenseSet<Value> storedRoots;
  /// The places of those roots it found written (the empty path: the whole
  /// root). A root declared in the code has none: it is written whole.
  DenseMap<Value, std::set<std::string>> storedPaths;
  std::string prelude;
  SmallVector<std::string> facts;
  std::map<std::string, Sort> sorts;
  std::map<std::string, SmallVector<std::string>> deps;
  std::map<std::string, std::string> parameterValues;
  std::map<std::string, std::string> definitions;
  /// Defined expressions (with their sort), to their names.
  std::map<std::string, std::string> defined;
  std::map<std::pair<std::string, std::string>, bool> dependsMemo;
  /// The state at the function's `kgen.contract.entry`, for its `old`s.
  std::optional<State> entryState;
  /// While evaluating a contract: where its `kgen.old`s look, whether its
  /// quantifiers are assumed, and the caller's values of the callee's
  /// arguments.
  State *oldState = nullptr;
  bool assuming = false;
  DenseMap<Value, Value> actuals;
  /// The call whose callee's postcondition is being assumed: its result.
  Value callResult;
  /// While evaluating a callee's contract: the call's values of the callee's
  /// parameters (its struct's, then its own), which are expressions in the
  /// caller's parameters (`parent`). `scope` keeps the callee's unknown
  /// parameter expressions apart from the caller's of the same name.
  /// A local closure's frame (`transparent`) holds its own parameters only:
  /// every other name in its body is its caller's, looked up in `parent`.
  struct ParamFrame {
    llvm::StringMap<TypedAttr> values;
    ParamFrame *parent = nullptr;
    std::string scope;
    bool transparent = false;
    /// The function whose parameters these are, when it is known.
    LIT::FnOp fn;
    /// Binds `values` when they are first asked for (`resolveParam`): for
    /// a frame that is seldom read, since binding instantiates the
    /// callee's symbol.
    std::function<void(ParamFrame &)> fill;
  };
  ParamFrame *params = nullptr;
  /// While the function's own constraints are read: its parameters, which
  /// they refer to by position.
  ArrayRef<ParamDeclAttr> *positionalParams = nullptr;
  /// The function's own parameters' frame: none, or an instantiation's.
  std::vector<ParamFrame> instanceFrames;
  ParamFrame *rootParams = nullptr;
  /// While a kernel's clause is instantiated at its launch: the launch's
  /// dimensions (`grid_dim_x`, `block_dim_y`, ...) that its GPU ids read.
  const std::map<std::string, std::string> *launchDims = nullptr;
  /// The `end` of each `comptime for` over `range(end)`, by the printed
  /// reference to its iterator parameter.
  std::map<std::string, std::string> comptimeRangeEnds;
  /// While a `comptime for` is walked unrolled: the current iteration's
  /// value, by the loop's iterator (`"iter`30"`).
  std::map<std::string, std::string> comptimeIterations;
  /// How many times the innermost unrolled body is walked.
  uint64_t unrolledBodies = 1;
  /// The references a variadic pack holds, by the pack's term.
  std::map<std::string, SmallVector<Value>> packRefs;
  /// The references a tuple literal was built from, by the variable it
  /// was built into (a launch's `host_args=(...)`).
  DenseMap<Value, SmallVector<Value>> tupleRefs;
  /// Element references `__getitem__` returned: the list's place and the
  /// index.
  DenseMap<Value, std::pair<Loc, std::string>> elements;
  std::set<std::string> elementFunctions;
  bool tensorDimDeclared = false;
  /// `pidx(pack, k)`: `index` of element `k` of a variadic pack that is
  /// a parameter of the function (its elements are not known one by one).
  bool packIndexDeclared = false;
  /// The results of `pack[k]` for such a pack: the pack and `k`.
  DenseMap<Value, std::pair<std::string, std::string>> packElements;
  bool pointerExtentDeclared = false;
  /// The GPU id constants declared (see `evalGpuId`).
  std::set<std::string> gpuIds;
  /// The results of `TileTensor.dim` (see `evalTileTensor`).
  llvm::DenseSet<Value> tensorDims;
  /// The valid extents (`_valid_dim`) of the partial tiles and views of
  /// them, by the tensor's term; any other tensor's are its `dim`s.
  std::map<std::string, SmallVector<std::string>> partialValid;
  /// The shapes of layout values `row_major(Coord(...))` built, by term.
  std::map<std::string, SmallVector<std::string>> layoutShapes;
  /// While a closure's body is walked at a call: where its returns and
  /// raises leave it.
  SmallVector<SmallVector<State> *> closureExits;
  /// How often each local closure's body was walked at a call.
  DenseMap<Operation *, unsigned> closureWalks;
  /// A reference argument of a body walked inline, for the origins the
  /// body's calls name (`self` of `Optional.deinit_with`, walked at its
  /// call): the root of the caller's place bound to it; or, with none, an
  /// owned argument (`var key`, memory of its own that nothing else
  /// reaches), or else the origin of the caller's operand.
  struct InlinedArg {
    std::string name;
    Value root;
    bool owned = false;
    std::string origin;
  };
  SmallVector<InlinedArg> inlinedArgs;
  /// The collection an iterator (by its place's root) iterates.
  DenseMap<Value, Loc> iterSources;
  /// The types of places named by a value of another type (an element an
  /// iterator yields, named by its `__next__` call).
  DenseMap<Value, Type> elementTypes;
  /// The functions standing for read-only trait method calls, by trait,
  /// method, type and signature (see `evalTraitQuery`).
  std::map<std::string, std::string> traitQueries;
  unsigned counter = 0;
  bool lenDeclared = false;
  /// Inside a contract region: calls there are evaluated, not checked.
  unsigned inContract = 0;
  /// While a library body is walked inline (a function handed a local
  /// closure): its obligations are the library's, and are not recorded.
  unsigned trusted = 0;

  /// Records an obligation of this function: not one met while a library
  /// body is walked inline.
  void addObligation(Obligation ob) {
    if (!trusted)
      obligations.push_back(std::move(ob));
  }

  /// Records the condition of arm `arm` of `ifOp`, in the function's own
  /// code: not in a clause, nor in a body walked at its call, which other
  /// callers share.
  void recordCondition(HLCF::IfOp ifOp, unsigned arm, const State &state,
                       const std::string &cond) {
    if (!recordConditions || inContract || predicateDepth || transparentDepth ||
        ifOp->getParentOfType<LIT::FnOp>() != fn || !sortOfTerm(cond).isBool)
      return;
    if (countedWalks)
      undecidable.insert({ifOp, arm});
    else
      conditions.push_back({ifOp, arm, state.pc, cond});
  }
  SmallVector<LoopFrame *> loops;
  SmallVector<TryFrame *> tries;
  SmallVector<MatchFrame *> matches;

  /// Case splitting: `answers` of the queries of `text`, upgraded to
  /// proven where every case proves them. A case is a combination of
  /// values of the finite-domain unknowns `text` declares, defined as those
  /// constants, so products and quotients by them fold (a bit-vector
  /// product of two unknowns is what z3 cannot decide within its limits).
  /// Only where an answer is unknown, and for at most 64 cases.
  /// With `exact`, each case is asked with `exactIntegers` instead (and
  /// the script as it is, where it has no finite-domain unknown).
  void runCases(const std::string &text, SmallVectorImpl<Answer> &answers,
                StringRef name, ArrayRef<bool> reask = {},
                bool exact = false) {
    // A refuted query may hold with the case facts (an exact quotient where
    // the script only bounds it): asked again where `reask` says it depends
    // on what the cases change.
    if (!solver.caseSplit)
      return;
    auto open = [&](size_t i) {
      return answers[i] == Answer::Unknown ||
             (answers[i] == Answer::Unproven && !caseFacts.empty() &&
              i < reask.size() && reask[i]);
    };
    bool any = false;
    for (size_t i = 0; i < answers.size(); ++i)
      any = any || open(i);
    if (!any)
      return;
    // The finite-domain unknowns the open queries depend on (through
    // definitions); others stay unknowns, which is sound.
    std::set<std::string> used;
    {
      size_t at = text.find("(echo \"@@\")");
      SmallVector<std::string> work;
      if (at != std::string::npos)
        for (const std::string &n : namesIn(StringRef(text).drop_front(at)))
          work.push_back(n);
      while (!work.empty()) {
        std::string n = work.pop_back_val();
        if (!used.insert(n).second)
          continue;
        if (auto def = definitions.find(n); def != definitions.end())
          for (const std::string &m : namesIn(def->second))
            work.push_back(m);
      }
    }
    // Every one the script declares (facts, such as loop invariants, may
    // relate them to the queries); only those the queries depend on if
    // that is more than 64 cases.
    SmallVector<std::pair<std::string, ArrayRef<int64_t>>> domains;
    size_t cases = 1;
    for (bool onlyUsed : {false, true}) {
      domains.clear();
      cases = 1;
      for (auto &[unknown, values] : finiteDomains) {
        std::string decl = "(declare-const " + unknown + " (_ BitVec 64))\n";
        if ((onlyUsed && !used.count(unknown)) ||
            text.find(decl) == std::string::npos)
          continue;
        domains.push_back({unknown, values});
        cases *= values.size();
      }
      if (cases <= 64)
        break;
    }
    if (exact && domains.empty()) {
      std::vector<bool> proven = exactIntegers(solver, text, name);
      for (auto [i, a] : llvm::enumerate(answers))
        if (open(i) && i < proven.size() && proven[i])
          a = Answer::Proven;
      return;
    }
    if (domains.empty() || cases > 64)
      return;
    std::string extra;
    for (const std::string &fact : caseFacts)
      extra += "(assert " + fact + ")\n";
    // The header, and each query (from its `(echo "@@")`).
    StringRef marker = "(echo \"@@\")";
    size_t firstQuery = text.find(marker.str());
    if (firstQuery == std::string::npos)
      return;
    std::string head = text.substr(0, firstQuery) + extra;
    SmallVector<StringRef> queries;
    for (StringRef rest = StringRef(text).drop_front(firstQuery);
         !rest.empty();) {
      size_t next = rest.find(marker, marker.size());
      queries.push_back(rest.take_front(next));
      rest = rest.drop_front(std::min(next, rest.size()));
    }
    if (queries.size() != answers.size())
      return;
    // In a case the finite-domain unknowns are constants, so what holds is
    // quick to prove: each query gets at most 5M (a refuted query re-asked
    // for the case facts would otherwise cost its full limit in every case).
    static llvm::Regex limitRe("\\(set-option :rlimit ([0-9]+)\\)");
    SmallVector<std::string> capped;
    for (StringRef q : queries) {
      std::string text = q.str();
      SmallVector<StringRef> m;
      uint64_t limit;
      if (limitRe.match(text, &m) && !m[1].getAsInteger(10, limit) &&
          limit > 5000000) {
        size_t at = text.find(m[0].str());
        text.replace(at, m[0].size(), "(set-option :rlimit 5000000)");
      }
      capped.push_back(std::move(text));
    }
    // What a case can change: the unknowns it fixes and the quotients it
    // makes exact, the terms defined from them, and whatever a fact relates
    // to those. A query mentioning none of it is not asked again: a case
    // cannot decide it, only cost its limit once more (a kernel loop's
    // invariant search asked 200 undecided candidates again for a warp
    // size none of them depends on, 200M of work for nothing).
    auto mentions = [](StringRef expr, StringRef name) {
      for (size_t at = expr.find(name); at != StringRef::npos;
           at = expr.find(name, at + name.size())) {
        bool before = at == 0 || (!llvm::isAlnum(expr[at - 1]) &&
                                  expr[at - 1] != '_');
        size_t end = at + name.size();
        bool after = end == expr.size() ||
                     (!llvm::isAlnum(expr[end]) && expr[end] != '_');
        if (before && after)
          return true;
      }
      return false;
    };
    SmallVector<std::string> seeds;
    for (auto &[unknown, values] : domains)
      seeds.push_back(unknown);
    // The names an expression uses, the fixed unknowns included (`namesIn`
    // reads only a letter followed by digits).
    auto namesOf = [&](StringRef expr) {
      SmallVector<std::string> names = namesIn(expr);
      for (const std::string &unknown : seeds)
        if (mentions(expr, unknown))
          names.push_back(unknown);
      return names;
    };
    llvm::StringSet<> affected;
    if (!exact) {
      for (const std::string &quotient : caseQuotients)
        seeds.push_back(quotient);
      llvm::StringMap<SmallVector<std::string>> users;
      for (auto &[name, expr] : definitions)
        for (const std::string &used : namesOf(expr))
          users[used].push_back(name);
      SmallVector<SmallVector<std::string>> factNames;
      for (const std::string &fact : facts)
        factNames.push_back(namesOf(fact));
      llvm::StringMap<SmallVector<size_t>> factsOf;
      for (auto [k, names] : llvm::enumerate(factNames))
        for (const std::string &name : names)
          factsOf[name].push_back(k);
      SmallVector<std::string> work(seeds.begin(), seeds.end());
      while (!work.empty()) {
        std::string name = work.pop_back_val();
        if (!affected.insert(name).second)
          continue;
        if (auto it = users.find(name); it != users.end())
          work.append(it->second.begin(), it->second.end());
        if (auto it = factsOf.find(name); it != factsOf.end())
          for (size_t k : it->second)
            work.append(factNames[k].begin(), factNames[k].end());
      }
    }
    auto caseCanChange = [&](size_t i) {
      if (exact)
        return true;
      for (const std::string &name : namesOf(queries[i]))
        if (affected.count(name))
          return true;
      return false;
    };
    // Still to decide: open and not refuted by a case so far (a query a case
    // refutes is not asked again, so a real failure costs one or two cases).
    SmallVector<bool> pending;
    for (size_t i = 0; i < answers.size(); ++i)
      pending.push_back(open(i) && caseCanChange(i));
    // The script of case `c` for the queries `asked`.
    auto caseScript = [&](size_t c, ArrayRef<size_t> asked) {
      std::string t = head;
      for (size_t i : asked)
        t += capped[i];
      size_t rest = c;
      for (auto &[unknown, values] : domains) {
        int64_t v = values[rest % values.size()];
        rest /= values.size();
        std::string decl = "(declare-const " + unknown + " (_ BitVec 64))\n";
        t.replace(t.find(decl), decl.size(),
                  "(define-fun " + unknown + " () (_ BitVec 64) " +
                      bvConst(v, 64) + ")\n");
      }
      return t;
    };
    // The first case alone (a refuted query is dropped from the rest), then
    // the others in groups of 8 per solver process, separated by `(reset)`:
    // starting a process per case cost more than the cases' own work.
    for (size_t first = 0; first < cases;) {
      size_t last = first == 0 ? 1 : std::min(cases, first + 8);
      SmallVector<size_t> asked;
      for (size_t i = 0; i < pending.size(); ++i)
        if (pending[i])
          asked.push_back(i);
      if (asked.empty())
        break;
      if (exact) {
        for (size_t c = first; c < last && !asked.empty(); ++c) {
          std::vector<bool> proven = exactIntegers(
              solver, caseScript(c, asked), (name + ".case" + Twine(c)).str());
          SmallVector<size_t> still;
          for (auto [j, i] : llvm::enumerate(asked)) {
            if (j < proven.size() && proven[j])
              still.push_back(i);
            else
              pending[i] = false;
          }
          asked = std::move(still);
        }
        first = last;
        continue;
      }
      std::string t;
      for (size_t c = first; c < last; ++c)
        t += (c == first ? "" : "(reset)\n") + caseScript(c, asked);
      std::optional<SmallVector<Answer>> r =
          runZ3(solver, t, (name + ".case" + Twine(first)).str());
      if (!r || r->size() != asked.size() * (last - first))
        return;
      // A query undecided in a case is not proven either.
      for (size_t c = 0; c < last - first; ++c)
        for (auto [j, i] : llvm::enumerate(asked))
          if ((*r)[c * asked.size() + j] != Answer::Proven)
            pending[i] = false;
      first = last;
    }
    for (auto [i, a] : llvm::enumerate(answers))
      if (pending[i])
        a = Answer::Proven;
  }

  std::string header() const {
    std::string text = "; " + displayName(fn) + "\n" +
                       "(set-option :print-success false)\n" + prelude;
    for (const std::string &fact : facts)
      text += "(assert " + fact + ")\n";
    return text;
  }

  std::string declare(Sort sort, StringRef prefix = "u") {
    std::string name = (prefix + Twine(counter++)).str();
    prelude += "(declare-const " + name + " " + sort.str() + ")\n";
    sorts[name] = sort;
    return name;
  }

  std::string define(Sort sort, StringRef expr, StringRef prefix = "t") {
    // The same expression is the same term: equal computations (a callee's
    // contract and its body evaluating the same helper calls) then share
    // names, which the solver sees without reasoning about them.
    std::string key = sort.str() + " " + expr.str();
    if (auto it = defined.find(key); it != defined.end())
      return it->second;
    std::string name = (prefix + Twine(counter++)).str();
    defined[key] = name;
    prelude += ("(define-fun " + name + " () " + sort.str() + " " + expr +
                ")\n")
                   .str();
    sorts[name] = sort;
    deps[name] = namesIn(expr);
    definitions[name] = expr.str();
    return name;
  }

  /// The elements of the application `(head a b ...)`, head first; empty
  /// for anything else.
  static SmallVector<StringRef> application(StringRef term) {
    SmallVector<StringRef> parts;
    term = term.trim();
    if (!term.consume_front("(") || !term.consume_back(")"))
      return parts;
    size_t start = 0;
    int depth = 0;
    for (size_t i = 0; i <= term.size(); ++i) {
      char c = i < term.size() ? term[i] : ' ';
      if (c == '(')
        ++depth;
      else if (c == ')')
        --depth;
      else if (c == ' ' && depth == 0) {
        if (i > start)
          parts.push_back(term.slice(start, i));
        start = i + 1;
      }
    }
    return parts;
  }

  /// The value of a 64-bit term that is a constant by its definition.
  /// The value of a 64-bit literal `(_ bvN 64)`.
  static std::optional<int64_t> literalInt(StringRef term) {
    uint64_t v;
    if (term.consume_front("(_ bv") && term.consume_back(" 64)") &&
        !term.empty() && !term.getAsInteger(10, v))
      return (int64_t)v;
    return std::nullopt;
  }

  /// Memoized: a term's definition never changes, and the definitions
  /// form a DAG that walking as a tree (`(bvadd t t)` at every level, as
  /// an unrolled loop's arithmetic is) makes exponential.
  std::map<std::string, std::optional<int64_t>> constantInts;
  std::map<std::string, std::optional<bool>> decidedTerms;

  std::optional<int64_t> constantInt(StringRef term, unsigned depth = 0) {
    term = term.trim();
    if (std::optional<int64_t> v = literalInt(term))
      return v;
    auto memo = constantInts.find(term.str());
    if (memo != constantInts.end())
      return memo->second;
    std::optional<int64_t> value = constantIntOf(term, depth);
    if (depth < 32)
      constantInts[term.str()] = value;
    return value;
  }

  std::optional<int64_t> constantIntOf(StringRef term, unsigned depth) {
    if (auto it = definitions.find(term.str());
        it != definitions.end() && depth < 32)
      return constantInt(it->second, depth + 1);
    // A choice whose condition is decided (a range's end, clamped at 0:
    // `(ite (bvslt 2 0) 0 2)`), and sums and differences of constants.
    SmallVector<StringRef> parts = application(term);
    if (parts.size() == 4 && parts[0] == "ite" && depth < 32)
      if (std::optional<bool> cond = decided(parts[1]))
        return constantInt(parts[*cond ? 2 : 3], depth + 1);
    if (parts.size() == 3 && depth < 32 &&
        (parts[0] == "bvadd" || parts[0] == "bvsub" || parts[0] == "bvmul" ||
         parts[0] == "bvsdiv" || parts[0] == "bvsrem" || parts[0] == "bvudiv" ||
         parts[0] == "bvurem"))
      if (std::optional<int64_t> a = constantInt(parts[1], depth + 1),
          b = constantInt(parts[2], depth + 1);
          a && b) {
        StringRef op = parts[0];
        uint64_t x = *a, y = *b;
        if (op == "bvadd")
          return (int64_t)(x + y);
        if (op == "bvsub")
          return (int64_t)(x - y);
        if (op == "bvmul")
          return (int64_t)(x * y);
        if (y == 0)
          return std::nullopt;
        if (op == "bvudiv")
          return (int64_t)(x / y);
        if (op == "bvurem")
          return (int64_t)(x % y);
        if (*a == INT64_MIN && *b == -1)
          return std::nullopt;
        // SMT-LIB's signed division truncates, as C's does.
        return op == "bvsdiv" ? *a / *b : *a % *b;
      }
    return std::nullopt;
  }

  /// Whether a Boolean term is decided by its definition alone: constants
  /// compared with constants, under `and`, `or`, `not` and `xor`. A
  /// launched instantiation's `comptime if` over its parameters is.
  std::optional<bool> decided(StringRef term, unsigned depth = 0) {
    term = term.trim();
    if (term == "true")
      return true;
    if (term == "false")
      return false;
    if (depth > 32)
      return std::nullopt;
    auto memo = decidedTerms.find(term.str());
    if (memo != decidedTerms.end())
      return memo->second;
    std::optional<bool> value = decidedOf(term, depth);
    decidedTerms[term.str()] = value;
    return value;
  }

  std::optional<bool> decidedOf(StringRef term, unsigned depth) {
    if (auto it = definitions.find(term.str()); it != definitions.end())
      return decided(it->second, depth + 1);
    SmallVector<StringRef> parts = application(term);
    if (parts.empty())
      return std::nullopt;
    StringRef head = parts[0];
    ArrayRef<StringRef> args = ArrayRef(parts).drop_front();
    if (head == "and" || head == "or") {
      bool all = true;
      for (StringRef arg : args) {
        std::optional<bool> v = decided(arg, depth + 1);
        if (v && *v == (head == "or"))
          return head == "or";
        all = all && v.has_value();
      }
      if (all)
        return head == "and";
      return std::nullopt;
    }
    if (head == "not" && args.size() == 1) {
      if (std::optional<bool> v = decided(args[0], depth + 1))
        return !*v;
      return std::nullopt;
    }
    if (head == "xor" && args.size() == 2) {
      std::optional<bool> a = decided(args[0], depth + 1),
                          b = decided(args[1], depth + 1);
      if (a && b)
        return *a != *b;
      return std::nullopt;
    }
    if (args.size() == 2 &&
        (head == "=" || head == "bvslt" || head == "bvsle" || head == "bvsgt" ||
         head == "bvsge")) {
      std::optional<int64_t> a = constantInt(args[0]), b = constantInt(args[1]);
      if (!a || !b)
        return std::nullopt;
      return head == "="       ? *a == *b
             : head == "bvslt" ? *a < *b
             : head == "bvsle" ? *a <= *b
             : head == "bvsgt" ? *a > *b
                               : *a >= *b;
    }
    return std::nullopt;
  }

  /// Whether `term` multiplies, divides or takes the remainder of two
  /// non-constant values anywhere in its definition.
  bool nonlinear(StringRef term) {
    if (auto it = nonlinearTerms.find(term); it != nonlinearTerms.end())
      return it->second;
    nonlinearTerms[term] = false; // Definitions are acyclic; guard anyway.
    bool result = false;
    auto def = definitions.find(term.str());
    if (def != definitions.end())
      if (std::optional<std::vector<SExpr>> exprs = parseSExprs(def->second))
        for (const SExpr &e : *exprs)
          result = result || nonlinear(e);
    nonlinearTerms[term] = result;
    return result;
  }
  bool nonlinear(const SExpr &e) {
    if (e.list.empty())
      return nonlinear(StringRef(e.atom));
    static const char *ops[] = {"bvmul",  "bvudiv", "bvsdiv",
                                "bvurem", "bvsrem", "bvsmod"};
    if (llvm::is_contained(ops, StringRef(e.list[0].atom))) {
      unsigned unknowns = 0;
      for (const SExpr &arg : ArrayRef(e.list).drop_front()) {
        bool constant = (arg.list.size() == 3 && arg.list[0].atom == "_") ||
                        StringRef(arg.atom).starts_with("#");
        unknowns += !constant;
      }
      if (unknowns >= 2)
        return true;
    }
    return llvm::any_of(ArrayRef(e.list).drop_front(),
                        [&](const SExpr &arg) { return nonlinear(arg); });
  }
  llvm::StringMap<bool> nonlinearTerms;

  /// Whether the Boolean `term` is built only from comparisons of a value
  /// with a constant.
  bool boundsOnly(StringRef term, int depth = 0) {
    if (term == "true" || term == "false")
      return true;
    auto def = definitions.find(term.str());
    if (def == definitions.end() || depth > 16)
      return false;
    std::optional<std::vector<SExpr>> parsed = parseSExprs(def->second);
    if (!parsed || parsed->size() != 1)
      return false;
    std::function<bool(const SExpr &, int)> ok = [&](const SExpr &e,
                                                     int d) -> bool {
      if (e.list.empty())
        return boundsOnly(e.atom, d + 1);
      StringRef head = e.list[0].atom;
      auto constant = [](const SExpr &x) {
        return x.list.size() == 3 && x.list[0].atom == "_";
      };
      if (e.list.size() == 3 &&
          llvm::is_contained({"bvslt", "bvsle", "bvsgt", "bvsge", "bvult",
                              "bvule", "bvugt", "bvuge", "="},
                             head) &&
          (constant(e.list[1]) || constant(e.list[2])))
        return true;
      if (llvm::is_contained({"and", "or", "not", "xor", "ite", "=", "=>"},
                             head) &&
          d < 16)
        return llvm::all_of(ArrayRef(e.list).drop_front(),
                            [&](const SExpr &x) { return ok(x, d + 1); });
      return false;
    };
    return ok((*parsed)[0], depth);
  }

  /// Whether `term` depends on the compilation target (`target_*`).
  bool mentionsTarget(StringRef term) {
    if (term.contains("target_"))
      return true;
    if (auto it = targetTerms.find(term); it != targetTerms.end())
      return it->second;
    targetTerms[term] = false;
    bool result = false;
    if (auto def = definitions.find(term.str()); def != definitions.end()) {
      result = StringRef(def->second).contains("target_");
      for (const std::string &name : namesIn(def->second))
        if (!result && name != term)
          result = mentionsTarget(name);
    } else {
      for (const std::string &name : namesIn(term))
        if (!result && name != term)
          result = mentionsTarget(name);
    }
    targetTerms[term] = result;
    return result;
  }
  llvm::StringMap<bool> targetTerms;
  /// The `rank` and `flat_rank` of each layout type parameter seen, by name
  /// and `layoutKey`.
  std::map<std::pair<std::string, std::string>, std::string> layoutWitnesses;
  /// The terms of each generic layout's `static_shape[k]` and of its
  /// tensors' `dim[k]()`, by `layoutKey` and `k`.
  std::map<std::pair<std::string, int64_t>, SmallVector<std::string>>
      staticShapeTerms, dimTerms;
  /// A struct value made by writing one field of another: the other value
  /// and the field's path in it.
  std::map<std::string, std::pair<std::string, std::string>> updates;
  /// The pointer each tensor built with `TileTensor(ptr, layout)` holds.
  std::map<std::string, std::string> tensorPointers;
  /// `Int(x)` of each value of a type that is not known to be `Int`.
  std::map<std::string, std::string> intConversions;
  /// The value of each field read of a tensor (`t.ptr`), by the tensor's
  /// term and the getter.
  std::map<std::pair<std::string, std::string>, std::string> tensorFields;
  /// The term of each generic layout's `static_stride[k]`, by `layoutKey`
  /// and `k`.
  std::map<std::pair<std::string, int64_t>, std::string> staticStrideTerms;
  /// Facts that are added once however often their terms are met.
  std::set<std::string> addedFacts;
  /// Unknowns that range over a few values (a SIMD width, the warp size),
  /// by name: what `runCases` substitutes.
  std::map<std::string, SmallVector<int64_t>> finiteDomains;
  /// The `simd_width_of` widths, by dtype and target (`simdWidth`).
  std::map<std::string, std::string> simdWidths;
  /// Facts asserted only in the cases of `runCases`, where they are cheap:
  /// exact unsigned quotients, whose divisor a case makes a constant.
  SmallVector<std::string> caseFacts;
  /// The quotients `caseFacts` make exact.
  std::set<std::string> caseQuotients;
  llvm::StringMap<bool> caseTerms;

  /// Whether a term depends (through definitions) on a finite-domain
  /// unknown or a quotient made exact in the cases: whether case splitting
  /// can change its answer.
  bool dependsOnCases(StringRef term) {
    if (finiteDomains.count(term.str()) || caseQuotients.count(term.str()))
      return true;
    if (auto it = caseTerms.find(term); it != caseTerms.end())
      return it->second;
    caseTerms[term] = false;
    bool result = false;
    auto def = definitions.find(term.str());
    for (const std::string &name :
         namesIn(def != definitions.end() ? StringRef(def->second) : term))
      if (!result && name != term)
        result = dependsOnCases(name);
    caseTerms[term] = result;
    return result;
  }

  /// The names of terms (`t12`, `h3`) used in an expression.
  static SmallVector<std::string> namesIn(StringRef expr) {
    SmallVector<std::string> names;
    for (size_t i = 0; i < expr.size();) {
      if (llvm::isAlpha(expr[i]) && (i == 0 || !llvm::isAlnum(expr[i - 1]))) {
        size_t j = i + 1;
        while (j < expr.size() && llvm::isDigit(expr[j]))
          ++j;
        if (j > i + 1 && (j == expr.size() || !llvm::isAlnum(expr[j])))
          names.push_back(expr.slice(i, j).str());
        i = j;
        continue;
      }
      ++i;
    }
    return names;
  }

  /// The names `roots` depend on, through definitions.
  llvm::StringSet<> closure(ArrayRef<std::string> roots) const {
    llvm::StringSet<> seen;
    SmallVector<std::string> work;
    for (const std::string &root : roots)
      for (std::string &name : namesIn(root))
        work.push_back(std::move(name));
    while (!work.empty()) {
      std::string name = work.pop_back_val();
      if (!seen.insert(name).second)
        continue;
      if (auto it = deps.find(name); it != deps.end())
        work.append(it->second.begin(), it->second.end());
    }
    return seen;
  }

  Sort sortOfTerm(StringRef term) const {
    if (auto it = sorts.find(term.str()); it != sorts.end())
      return it->second;
    if (term == "true" || term == "false")
      return {true, 1, false};
    unsigned width;
    if (term.consume_front("(_ bv")) {
      term = term.drop_until([](char c) { return c == ' '; }).trim();
      if (!term.drop_back(1).getAsInteger(10, width))
        return {false, width, true};
    }
    return {false, 64, false};
  }

  std::string lenOf(StringRef handle) {
    if (!lenDeclared) {
      prelude += "(declare-fun len ((_ BitVec 64)) (_ BitVec 64))\n";
      lenDeclared = true;
    }
    std::string term = ("(len " + handle + ")").str();
    // `Sized.__len__` states it; the refinement check holds implementations
    // outside the stdlib to it (the stdlib's with `include-stdlib=true`).
    facts.push_back("(bvsge " + term + " " + bvConst(0, 64) + ")");
    for (LoopFrame *frame : loops)
      frame->lengths.push_back(term);
    return term;
  }

  //===--------------------------------------------------------------------===//
  // Places
  //===--------------------------------------------------------------------===//

  /// The place a reference value denotes.
  std::optional<Loc> placeOf(Value ref) {
    if (auto it = refArgs.find(ref); it != refArgs.end())
      return it->second;
    // A reference to an element (`xs[i]`, used as a place itself, as in
    // `xs[i][j]` or `xs[i].append(v)`): a place of its own, rooted at the
    // reference, whose value is the element (see `load` and `store`).
    if (elements.count(ref))
      return Loc{ref, ""};
    if (auto it = derivedPlaces.find(ref); it != derivedPlaces.end())
      return it->second;
    if (isa<BlockArgument>(ref)) {
      if (ref.getParentRegion() == &fn.getFunctionBody())
        return Loc{ref, ""};
      return std::nullopt;
    }
    Operation *def = ref.getDefiningOp();
    if (isa<LIT::VarDeclOp>(def))
      return Loc{ref, ""};
    // The same place, seen as immutable, rebound, or with a wider origin.
    if (isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp,
            LIT::RefAssumeReferentLifetimeOp>(def))
      return placeOf(def->getOperand(0));
    // A reference taken apart into its pointer and put together again (how
    // a tuple pattern takes the elements out of the tuple): the same place.
    if (isa<LIT::RefFromPointerOp>(def))
      if (auto toPointer = dyn_cast_or_null<LIT::RefToPointerOp>(
              def->getOperand(0).getDefiningOp()))
        return placeOf(toPointer->getOperand(0));
    if (auto gep = dyn_cast<LIT::RefStructGEROp>(def)) {
      std::optional<Loc> base = placeOf(gep->getOperand(0));
      if (!base)
        return std::nullopt;
      // `/` separates fields: by name when the field has one (so the fields
      // built-ins write, like a slice's `start`, are the same places),
      // else by the printed attributes (which contain no `/`).
      if (auto field = gep->getAttrOfType<StringAttr>("field"))
        base->path += "/" + field.getValue().str();
      else
        base->path += "/" + printed(gep->getAttrDictionary());
      return base;
    }
    return std::nullopt;
  }

  Type placeType(const Loc &loc) {
    if (auto it = elementTypes.find(loc.root); it != elementTypes.end())
      return it->second;
    if (auto ref = dyn_cast<LIT::RefType>(loc.root.getType()))
      return ref.getElementType();
    return loc.root.getType();
  }

  std::string load(const Loc &loc, State &state, Sort sort) {
    auto cell = cells.find(loc.root);
    // (An element behind a pointer is no candidate for a loop's invariants.)
    if (cell == cells.end())
      for (LoopFrame *frame : loops) {
        frame->loaded.insert(loc);
        if (!storing)
          frame->reads.insert(loc);
      }
    if (auto it = state.env.find(loc); it != state.env.end())
      return it->second;
    // An element behind a pointer: what its address holds in this version
    // of the memory.
    if (cell != cells.end() && loc.path.empty())
      return readCell(state.heap, cell->second.key(), sort);
    // An element's place: the element, as the collection holds it now.
    if (loc.path.empty())
      if (auto it = elements.find(loc.root); it != elements.end()) {
        auto [list, index] = it->second;
        return elem(load(list, state, placeType(list)), index, sort);
      }
    // A field of a place whose value is known: a function of that value.
    StringRef path(loc.path);
    while (!path.empty()) {
      path = path.take_front(path.rfind('/'));
      auto it = state.env.find(Loc{loc.root, path.str()});
      if (it == state.env.end())
        continue;
      std::string rest = StringRef(loc.path).drop_front(path.size()).str();
      if (MaybeTerm n = spanLength(loc, it->second, rest, sort))
        return *n;
      return fieldOf(it->second, rest, sort);
    }
    // A field of a root whose value is unknown: a function of that value
    // (which is not read whole).
    if (!loc.path.empty()) {
      ++storing;
      std::string root = load(Loc{loc.root, ""}, state, Sort{false, 64, false});
      --storing;
      if (MaybeTerm n = spanLength(loc, root, loc.path, sort))
        return *n;
      return fieldOf(root, loc.path, sort);
    }
    if (state.epoch) {
      auto [it, inserted] = epochValues.try_emplace({loc, state.epoch}, "");
      if (inserted)
        it->second = declare(sort, "h");
      return it->second;
    }
    auto [it, inserted] = entryValues.try_emplace(loc, "");
    if (inserted)
      it->second = declare(sort, "e");
    return it->second;
  }

  /// The `_len` of a span, read at `loc` as field `rest` of `value` (the
  /// value of a place above it): the field when something determines it,
  /// else the span's `len` (what `Span.__len__` returns), kept as the
  /// field. None when `loc` is not a span's `_len`.
  MaybeTerm spanLength(const Loc &loc, const std::string &value, StringRef rest,
                       Sort sort) {
    if (!rest.ends_with("/_len") || sort.isBool || sort.width != 64)
      return std::nullopt;
    if (!isSpanType(
            placeType(Loc{loc.root, loc.path.substr(0, loc.path.size() - 5)})))
      return std::nullopt;
    Sort handle{false, 64, false};
    std::string span = rest == "/_len"
                           ? value
                           : fieldOf(value, rest.drop_back(5).str(), handle);
    std::string n = fieldOf(span, "/_len", sort, /*declare=*/false);
    if (n.empty()) {
      n = define(sort, lenOf(span));
      fieldValues[{span, "/_len"}] = n;
    }
    return n;
  }

  /// What `load` returns when a value written at `loc` or at a place above
  /// it determines it; none when it would be an unknown.
  MaybeTerm loadKnown(const Loc &loc, State &state, Sort sort) {
    if (auto it = state.env.find(loc); it != state.env.end())
      return it->second;
    StringRef path(loc.path);
    while (!path.empty()) {
      path = path.take_front(path.rfind('/'));
      auto it = state.env.find(Loc{loc.root, path.str()});
      if (it == state.env.end())
        continue;
      std::string rest = StringRef(loc.path).drop_front(path.size()).str();
      std::string field = fieldOf(it->second, rest, sort, /*declare=*/false);
      if (field.empty())
        return std::nullopt;
      return field;
    }
    return std::nullopt;
  }

  /// Field `rest` of the struct value `value`; with `declare` false, empty
  /// when nothing determines it (instead of an unknown).
  std::string fieldOf(const std::string &value, const std::string &rest,
                      Sort sort, bool declare = true) {
    if (auto it = fieldValues.find({value, rest}); it != fieldValues.end()) {
      // An unknown declared for the field determines nothing.
      if (!declare && fieldOwners.count(it->second))
        return "";
      return it->second;
    }
    // A field of a field: the field at the joined path, so that `x.a`
    // loaded whole and then read at `.b` is `x.a.b`.
    if (auto it = fieldOwners.find(value); it != fieldOwners.end()) {
      std::pair<std::string, std::string> owner = it->second;
      return fieldOf(owner.first, owner.second + rest, sort);
    }
    // A value chosen by a condition (where two paths join, one of which
    // wrote a field): the field chosen by the same condition, which is the
    // one field where both paths hold the same.
    if (auto def = definitions.find(value); def != definitions.end()) {
      StringRef body(def->second);
      if (body.consume_front("(ite ") && body.consume_back(")")) {
        size_t b = body.rfind(' ');
        size_t a = b == StringRef::npos ? b : body.rfind(' ', b - 1);
        if (a != StringRef::npos) {
          StringRef cond = body.take_front(a), first = body.slice(a + 1, b),
                    second = body.drop_front(b + 1);
          auto plain = [](StringRef t) {
            return !t.empty() && !t.contains('(') && !t.contains(')');
          };
          if (plain(first) && plain(second)) {
            std::string x = fieldOf(first.str(), rest, sort);
            std::string y = fieldOf(second.str(), rest, sort);
            std::string joined =
                x == y ? x
                       : define(sort, ("(ite " + cond + " " + x + " " + y + ")")
                                          .str());
            fieldValues[{value, rest}] = joined;
            return joined;
          }
        }
      }
    }
    // A value that is another with one field written (`store`): its other
    // fields are that value's. Not a field the written one is part of.
    if (auto it = updates.find(value); it != updates.end()) {
      const std::string &written = it->second.second;
      if (rest != written && !StringRef(rest).starts_with(written + "/") &&
          !StringRef(written).starts_with(rest + "/"))
        return fieldOf(it->second.first, rest, sort);
    }
    // Through a field a constructor built it with (`/1` of a tuple literal,
    // for `/1/has`).
    for (size_t cut = rest.rfind('/'); cut != 0 && cut != std::string::npos;
         cut = rest.rfind('/', cut - 1))
      if (auto it = builtFields.find({value, rest.substr(0, cut)});
          it != builtFields.end())
        return fieldOf(it->second, rest.substr(cut), sort);
    if (!declare)
      return "";
    auto [field, inserted] = fieldValues.try_emplace({value, rest}, "");
    if (inserted) {
      field->second = this->declare(sort, "f");
      fieldOwners[field->second] = {value, rest};
    }
    return field->second;
  }

  std::string load(const Loc &loc, State &state, Type type) {
    return load(loc, state, sortOf(type));
  }

  void store(const Loc &loc, State &state, std::string value,
             Value stored = {}) {
    // Writing a place replaces the values of its fields, and of the places
    // of its elements, which are read from it again...
    for (auto it = state.env.begin(); it != state.env.end();) {
      auto element = elements.find(it->first.root);
      if ((it->first.root == loc.root &&
           StringRef(it->first.path).starts_with(loc.path + "/")) ||
          (element != elements.end() && element->second.first.root == loc.root))
        it = state.env.erase(it);
      else
        ++it;
    }
    // ... and changes the values of the places containing it (`x` when `x.f`
    // is written): each is a new value that differs from the old one in
    // that field only.
    SmallVector<std::pair<std::string, std::string>> outer;
    StringRef path(loc.path);
    ++storing;
    while (!path.empty()) {
      path = path.take_front(path.rfind('/'));
      outer.push_back(
          {path.str(),
           load(Loc{loc.root, path.str()}, state, Sort{false, 64, false})});
    }
    --storing;
    for (auto &[prefix, old] : outer) {
      std::string fresh = declare({false, 64, false}, "h");
      updates[fresh] = {old, loc.path.substr(prefix.size())};
      // The new value's written field is what was written: known of the
      // value too, for where it is read from another place (an element
      // of a list, read again through `xs[i]`).
      fieldValues[{fresh, loc.path.substr(prefix.size())}] = value;
      state.env[Loc{loc.root, prefix}] = fresh;
    }
    state.env[loc] = std::move(value);
    state.refs.erase(loc);
    if (stored) {
      if (auto it = records.find(stored); it != records.end())
        for (auto &[field, term] : it->second)
          state.env[Loc{loc.root, loc.path + field}] = term;
      if (isa<LIT::RefType>(stored.getType()))
        if (std::optional<Loc> target = placeOf(stored))
          state.refs[loc] = *target;
    }
    // Writing an element's place writes the element: the collection gets
    // the element's new value (and keeps its length).
    if (auto it = elements.find(loc.root); it != elements.end()) {
      auto [list, index] = it->second;
      storeElement(list, index, state.env[Loc{loc.root, ""}], state);
    }
    commitCell(loc.root, state);
  }

  /// Everything reachable through `loc` becomes unknown.
  /// The field `loc` (not a root) holds an unknown: as `store`, without a
  /// value for it, whose sort is its reader's to know (a field's type is
  /// not tracked). It is then read as that field of its new parent.
  void forget(const Loc &loc, State &state) {
    SmallVector<std::pair<std::string, std::string>> outer;
    StringRef path(loc.path);
    ++storing;
    while (!path.empty()) {
      path = path.take_front(path.rfind('/'));
      outer.push_back(
          {path.str(),
           load(Loc{loc.root, path.str()}, state, Sort{false, 64, false})});
    }
    --storing;
    for (auto it = state.env.begin(); it != state.env.end();)
      it = it->first.root == loc.root &&
                   (it->first.path == loc.path ||
                    StringRef(it->first.path).starts_with(loc.path + "/"))
               ? state.env.erase(it)
               : std::next(it);
    for (auto &[prefix, old] : outer) {
      std::string fresh = declare({false, 64, false}, "h");
      updates[fresh] = {old, loc.path.substr(prefix.size())};
      state.env[Loc{loc.root, prefix}] = fresh;
    }
    state.refs.erase(loc);
    // Forgetting a field of an element's place writes the element, as
    // `store` does: the collection gets the element's new value.
    if (!loc.path.empty())
      if (auto it = elements.find(loc.root); it != elements.end()) {
        auto [list, index] = it->second;
        storeElement(list, index, state.env[Loc{loc.root, ""}], state);
      }
    commitCell(loc.root, state);
  }

  void havoc(const Loc &loc, State &state, Type type) {
    store(loc, state, declare(sortOf(type), "h"));
  }

  /// The top-level elements of a printed `#kgen<exprs[a, b]>` list.
  static SmallVector<StringRef> topLevelElements(StringRef text) {
    SmallVector<StringRef> elements;
    size_t open = text.find('[');
    if (open == StringRef::npos)
      return elements;
    int depth = 0;
    size_t start = open + 1;
    for (size_t i = start; i < text.size(); ++i) {
      char c = text[i];
      if (c == '<' || c == '[' || c == '(' || c == '{') {
        ++depth;
      } else if (c == '>' || c == ']' || c == ')' || c == '}') {
        if (depth == 0) {
          StringRef element = text.slice(start, i).trim();
          if (!element.empty())
            elements.push_back(element);
          break;
        }
        --depth;
      } else if (c == ',' && depth == 0) {
        elements.push_back(text.slice(start, i).trim());
        start = i + 1;
      }
    }
    return elements;
  }

  /// The name of the declaration a root's reference type's origin names
  /// (`xs`` in `#kgen.param.decl.ref<"xs`">`), quoted.
  static std::string quotedOriginName(Value root) {
    auto ref = dyn_cast<LIT::RefType>(root.getType());
    if (!ref)
      return "";
    std::string origin = printed(ref.getOrigin());
    StringRef text(origin);
    size_t pos = text.find("param.decl.ref<\"");
    if (pos == StringRef::npos)
      return "";
    text = text.drop_front(pos + strlen("param.decl.ref<"));
    size_t end = text.find('"', 1);
    if (end == StringRef::npos)
      return "";
    return text.take_front(end + 1).str();
  }

  /// The roots a mutable origin (printed) may reach; nullopt if it names none
  /// of the function's roots, so it may reach any of them.
  std::optional<SmallVector<Value>> rootsNamedBy(StringRef origin,
                                                 unsigned depth = 0) {
    SmallVector<Value> named;
    // The empty union (`#lit<origin.union >`, no origin at all) reaches no
    // root; `MutAnyOrigin` is `#lit.any.origin`, which this does not match.
    if (origin.starts_with("#lit<origin.union >"))
      return named;
    for (Value root : roots) {
      std::string name = quotedOriginName(root);
      if (!name.empty() && origin.contains(name))
        named.push_back(root);
    }
    // An origin an op declared for storage that has others too: the place the
    // reference denotes, or any if that is not known.
    for (const auto &[name, ref] : freshOrigins) {
      if (!origin.contains(name))
        continue;
      std::optional<Loc> place = placeOf(ref);
      if (!place)
        return std::nullopt;
      if (!llvm::is_contained(named, place->root))
        named.push_back(place->root);
    }
    // The arguments of the bodies walked inline, innermost first.
    bool matched = false;
    llvm::StringSet<> seen;
    for (const InlinedArg &arg : llvm::reverse(inlinedArgs)) {
      if (!seen.insert(arg.name).second || !origin.contains(arg.name))
        continue;
      matched = true;
      if (arg.root) {
        if (!llvm::is_contained(named, arg.root))
          named.push_back(arg.root);
      } else if (!arg.owned) {
        if (depth >= 4)
          return std::nullopt;
        std::optional<SmallVector<Value>> through =
            rootsNamedBy(arg.origin, depth + 1);
        if (!through)
          return std::nullopt;
        for (Value root : *through)
          if (!llvm::is_contained(named, root))
            named.push_back(root);
      }
    }
    if (named.empty() && !matched)
      return std::nullopt;
    return named;
  }

  /// Whether the field path `rest` leads from a value of `type` into an
  /// allocation handle: what is written through it is the memory the
  /// handle owns. `rest` follows the root's name in a printed origin,
  /// `#lit.origin.field<#lit.origin.field<ref<"self">, "_storage">,
  /// "_alloc">`: the field names come in order, from the root.
  bool reachesAllocationHandle(Type type, StringRef rest) {
    while (true) {
      size_t at = rest.find(", \"");
      if (at == StringRef::npos)
        return false;
      rest = rest.drop_front(at + 3);
      StringRef field = rest.take_until([](char c) { return c == '"'; });
      rest = rest.drop_front(field.size());
      if (!rest.starts_with("\">"))
        return false;
      auto st = structTypeOf(type);
      if (!st || field.empty())
        return false;
      auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
          symbols.lookupSymbolIn(module, st.getSymbol()));
      if (!decl)
        return false;
      type = {};
      for (Region &region : decl->getRegions())
        for (Block &block : region)
          for (auto f : block.getOps<LIT::StructFieldOp>())
            if (f.getName() == field)
              type = f.getType();
      if (!type)
        return false;
      if (isAllocationHandle(type))
        return true;
    }
    return false;
  }

  /// Memory a mutable origin (printed) may reach becomes unknown. With
  /// `pointee`, the type the reference written through refers to: a part
  /// of a variable of another type (an element of a list, through a span
  /// of it: the reference `Span.__getitem__` returns has the list's
  /// origin), not the variable itself.
  /// What a call's by-value operands (a span, a pointer) reach through
  /// the origin named by a root (`Span(self)`, over a list's elements):
  /// the root's name (quoted) and the operand's element type.
  SmallVector<std::pair<std::string, Type>> pointeesVia(LIT::CallOp call) {
    SmallVector<std::pair<std::string, Type>> via;
    for (Value operand : call.getOperands()) {
      Type type = operand.getType();
      if (isa<LIT::RefType>(type))
        continue;
      bool span =
          StringRef(printed(type))
              .starts_with("!lit.struct<@std::@collections::@span::@Span<");
      if (!span && !isPointerType(type))
        continue;
      Type element = typeParamOf(type, span ? 0 : 2);
      if (!element)
        continue;
      // `*"self`2x"` then `>` or `,`: the whole root, not a field of it.
      StringRef text(printed(type));
      for (size_t at = text.find("*\""); at != StringRef::npos;
           at = text.find("*\"", at + 1)) {
        size_t end = text.find('"', at + 2);
        if (end == StringRef::npos)
          break;
        if (end + 1 < text.size() &&
            (text[end + 1] == '>' || text[end + 1] == ','))
          via.push_back({text.slice(at + 1, end + 1).str(), element});
      }
    }
    return via;
  }

  void havocOrigin(StringRef origin, State &state, bool confined = false,
                   Type pointee = {},
                   ArrayRef<std::pair<std::string, Type>> via = {}) {
    if (std::optional<SmallVector<Value>> named = rootsNamedBy(origin)) {
      for (Value root : *named) {
        Loc loc{root, ""};
        // An interior origin (`xs["element"]` in source,
        // `#lit.interior.origin<xs, "element">` here) reaches what the root
        // owns (a collection's elements), not the root's own fields: its
        // length is kept. So does a write to a part of the root through a
        // reference of another type (not a field a method hands out, which
        // `placeOf` tracks as the field).
        std::string name = quotedOriginName(root);
        size_t at = origin.find(name);
        // A write to the memory an allocation handle owns (through a span
        // of it) changes nothing of the handle: its pointer and layout.
        if (pointee && pointee != placeType(loc) &&
            isAllocationHandle(placeType(loc)))
          continue;
        // Nor of a struct holding the handle in a field the origin names
        // (`"self"->_storage->_alloc`, the origin of a span over a list's
        // storage).
        if (at != StringRef::npos &&
            reachesAllocationHandle(placeType(loc),
                                    origin.drop_front(at + name.size())))
          continue;
        // A write to the elements of a struct whose memory is tracked (a
        // list, through a span of it): its fields and what is known of
        // the memory's state are kept; the elements' values are not.
        Type element = pointee;
        if (!element)
          for (const auto &[viaName, viaElement] : via)
            if (viaName == name)
              element = viaElement;
        if (element && element != placeType(loc) &&
            !isa<LIT::RefType>(placeType(loc)) &&
            trackedPointerOf(root, state)) {
          SmallVector<std::pair<Loc, std::string>> fields;
          for (const auto &[field, value] : state.env)
            if (field.root == root && !field.path.empty())
              fields.push_back({field, value});
          std::string old = load(loc, state, placeType(loc));
          std::string fresh = declare({false, 64, false}, "h");
          facts.push_back("(= " + lenOf(fresh) + " " + lenOf(old) + ")");
          store(loc, state, fresh);
          for (const auto &[field, value] : fields)
            state.env[field] = value;
          continue;
        }
        if ((at != StringRef::npos &&
             origin.take_front(at).ends_with(
                 "#lit.interior.origin<#kgen.param.decl.ref<")) ||
            (pointee && pointee != placeType(loc) &&
             !isScalar(placeType(loc)) && !isa<LIT::RefType>(placeType(loc)))) {
          std::string old = load(loc, state, placeType(loc));
          std::string fresh = declare({false, 64, false}, "h");
          facts.push_back("(= " + lenOf(fresh) + " " + lenOf(old) + ")");
          store(loc, state, fresh);
          continue;
        }
        havoc(loc, state, placeType(loc));
      }
      return;
    }
    // An origin that names no root (`MutAnyOrigin`, a tensor's) may reach
    // any memory a reference or pointer leads to: not the local variables
    // that are never borrowed, which keep what they hold. A call with
    // `confinedWrites` reaches no memory in the default address space.
    pinBorrowed(state);
    std::map<Loc, std::string> kept;
    for (auto &[loc, value] : state.env)
      if (unborrowed.count(loc.root) || (confined && genericRoot(loc.root)))
        kept.insert({loc, value});
    std::map<Loc, Loc> keptRefs;
    for (auto &[loc, target] : state.refs)
      if (unborrowed.count(loc.root) || (confined && genericRoot(loc.root)))
        keptRefs.insert({loc, target});
    havocAll(state);
    state.env = std::move(kept);
    state.refs = std::move(keptRefs);
  }

  /// Gives the immutably borrowed arguments their values in `state` where
  /// it holds none for them yet (they are read from the entry lazily), so
  /// that they are among what is kept when everything else is forgotten.
  void pinBorrowed(State &state) {
    for (Value root : roots)
      if (isa<BlockArgument>(root) && unborrowed.count(root)) {
        Loc loc{root, ""};
        if (!state.env.count(loc))
          state.env[loc] = load(loc, state, Sort{false, 64, false});
      }
  }

  void havocAll(State &state) {
    ++state.epoch;
    state.env.clear();
    state.refs.clear();
    freshHeap(state);
  }

  //===--------------------------------------------------------------------===//
  // Memory behind pointers
  //===--------------------------------------------------------------------===//
  //
  // An element behind a pointer (`p[i]`) is a place: the reference
  // `Pointer.__getitem__` returns is its root (`cells`), and its value is
  // that of its address in the path's memory version (`State::heap`). A
  // read there is an unknown per version and address, so two reads with no
  // write between agree. A write through such a reference starts a version
  // in which only the written element is known; every other operation that
  // may write memory a pointer can reach starts one in which nothing is.
  // Addresses are compared as terms (the pointer, the index and the
  // element type): equal terms are one element, and of unequal ones nothing
  // is taken to be known, so no assumption is made about which pointers
  // alias or overlap.

  /// The functions' effects when no run shares them (`heapEffects`).
  HeapEffects ownHeapEffects;
  /// The number of memory versions made.
  unsigned heapVersions = 0;
  /// What is read at an address (`cells`) in a version.
  std::map<std::pair<unsigned, std::string>, std::string> heapCells;
  /// The address of the element each `Pointer.__getitem__` reference
  /// refers to, as walked last: the element type and the pointer (its
  /// `family`, the elements one pointer leads to), and the index.
  struct Cell {
    std::string family, index;
    std::string key() const { return family + "|" + index; }
  };
  DenseMap<Value, Cell> cells;

  /// The versions made where paths join: each path's condition and the
  /// version it left.
  std::map<unsigned, SmallVector<std::pair<std::string, unsigned>, 2>>
      heapJoins;

  /// Whether something is known of the element at `key` in `version`:
  /// read or written there, or, in a version made by a join, on one of
  /// its paths.
  bool cellKnown(unsigned version, const std::string &key, int depth = 0) {
    if (heapCells.count({version, key}))
      return true;
    auto join = heapJoins.find(version);
    if (join == heapJoins.end() || depth > 8)
      return false;
    return llvm::any_of(join->second, [&](auto &path) {
      return cellKnown(path.second, key, depth + 1);
    });
  }

  /// What the element at `key` holds in `version`: what was read or
  /// written there; in a version made by a join whose paths know of it,
  /// what the path that was taken left there; else an unknown.
  std::string readCell(unsigned version, const std::string &key, Sort sort) {
    if (auto it = heapCells.find({version, key}); it != heapCells.end())
      return it->second;
    std::string value;
    auto join = heapJoins.find(version);
    if (join != heapJoins.end() && cellKnown(version, key)) {
      SmallVector<std::string> vals;
      for (auto &path : join->second)
        vals.push_back(readCell(path.second, key, sort));
      if (llvm::all_equal(vals)) {
        value = vals.front();
      } else {
        std::string chosen = vals.back();
        for (size_t i = vals.size() - 1; i-- > 0;)
          chosen = "(ite " + join->second[i].first + " " + vals[i] + " " +
                   chosen + ")";
        value = define(sort, chosen);
      }
    } else {
      value = declare(sort, "m");
    }
    heapCells[{version, key}] = value;
    return value;
  }

  /// From here the memory behind pointers holds nothing known.
  void freshHeap(State &state) {
    state.heap = ++heapVersions;
    for (auto it = state.env.begin(); it != state.env.end();)
      it = cells.count(it->first.root) ? state.env.erase(it) : std::next(it);
  }

  /// The element behind a pointer `ref` refers to, or a field of it. Kept
  /// apart from `placeOf`: only reads and plain stores go through it, and
  /// a store there still makes unknown what the pointer may alias.
  std::optional<Loc> cellPlaceOf(Value ref) {
    std::string path;
    while (true) {
      if (cells.count(ref))
        return Loc{ref, path};
      Operation *def = ref.getDefiningOp();
      if (!def)
        return std::nullopt;
      if (isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp>(def)) {
        ref = def->getOperand(0);
        continue;
      }
      if (!isa<LIT::RefStructGEROp>(def))
        return std::nullopt;
      auto field = def->getAttrOfType<StringAttr>("field");
      path =
          "/" +
          (field ? field.getValue().str() : printed(def->getAttrDictionary())) +
          path;
      ref = def->getOperand(0);
    }
  }

  /// The element at a cell written whole or in a field: a version in which
  /// it holds the cell's new value, and nothing else is known.
  void commitCell(Value root, State &state) {
    auto it = cells.find(root);
    auto value = state.env.find(Loc{root, ""});
    if (it == cells.end())
      return;
    std::string written = value == state.env.end() ? "" : value->second;
    unsigned before = state.heap;
    const Cell &cell = it->second;
    freshHeap(state);
    if (written.empty())
      return;
    heapCells[{state.heap, cell.key()}] = written;
    // The other elements of the same pointer that were read keep their
    // values, unless their index is this one: elements of one type at one
    // pointer are whole elements apart, so two of them are one or disjoint.
    Sort sort = sortOfTerm(written);
    std::string prefix = cell.family + "|";
    SmallVector<std::pair<std::string, std::string>> kept;
    for (auto other = heapCells.lower_bound({before, prefix});
         other != heapCells.end() && other->first.first == before &&
         StringRef(other->first.second).starts_with(prefix);
         ++other) {
      std::string index = other->first.second.substr(prefix.size());
      Sort was = sortOfTerm(other->second);
      if (index == cell.index || was.isBool != sort.isBool ||
          was.width != sort.width || sortOfTerm(index).width != 64 ||
          sortOfTerm(cell.index).width != 64)
        continue;
      kept.push_back(
          {other->first.second,
           define(sort, "(ite (= " + index + " " + cell.index + ") " + written +
                            " " + other->second + ")")});
    }
    for (auto &[key, value] : kept)
      heapCells[{state.heap, key}] = value;
  }

  /// After a call of `Pointer.__getitem__`: its result refers to the
  /// element at the pointer and index it was given.
  void registerCell(LIT::CallOp call, State &state) {
    if (call->getNumResults() != 1)
      return;
    Value result = call->getResult(0);
    cells.erase(result);
    auto ref = dyn_cast<LIT::RefType>(result.getType());
    std::optional<CalleeName> name = calleeName(call.getCallee());
    ValueRange ops = call.getOperands();
    if (!ref || !name ||
        !StringRef(name->path)
             .starts_with("std::memory::pointer::Pointer::__getitem__") ||
        ops.empty() || ops.size() > 2 || isa<LIT::RefType>(ops[0].getType()))
      return;
    std::string pointer = term(ops[0], state);
    std::string index = bvConst(0, 64);
    if (ops.size() == 2) {
      MaybeTerm k = indexOperand(ops[1], state);
      if (!k)
        return;
      index = *k;
    }
    cells[result] = {printed(ref.getElementType()) + "|" + pointer, index};
  }

  /// Whether `user` is the first operation to use the local variable `ref`
  /// declares, in the block that declares it: it initializes the variable
  /// (once: no loop is between them), which nothing can refer to yet.
  static bool firstUseOfLocal(Operation *user, Value ref) {
    Operation *decl = ref.getDefiningOp();
    if (!decl || !isa<LIT::VarDeclOp>(decl) ||
        decl->getBlock() != user->getBlock())
      return false;
    unsigned steps = 0;
    for (Operation *op = decl->getNextNode(); op && op != user;
         op = op->getNextNode()) {
      if (++steps > 64)
        return false;
      bool uses = false;
      op->walk([&](Operation *nested) {
        if (!nested->getName().getStringRef().starts_with("lit.var.lifetime."))
          uses |= llvm::is_contained(nested->getOperands(), ref);
      });
      if (uses)
        return false;
    }
    return true;
  }

  /// Whether the address of what the reference `ref` refers to may get
  /// out of the code that uses it: into a pointer, into something that
  /// keeps the reference, or out of the function. Reading and writing
  /// through it does not let it out, nor does a call that gives back only
  /// numbers and whose callee does not let its argument out. Anything
  /// else is taken to.
  bool
  referenceEscapes(Value ref,
                   SmallVectorImpl<std::pair<Operation *, unsigned>> &stack,
                   bool &open, int depth = 0) {
    if (depth > 12)
      return true;
    for (OpOperand &use : ref.getUses()) {
      Operation *user = use.getOwner();
      StringRef op = user->getName().getStringRef();
      if (isa<LIT::RefLoadOp, LIT::MemcpyOp, RequiresOp, EnsuresOp>(user) ||
          op == "lit.load.consume" || op.starts_with("lit.var.lifetime.") ||
          op.starts_with("lit.ownership.") || op.starts_with("debuginfo.") ||
          op == "kgen.contract.entry" ||
          (isa<LIT::RefStoreOp>(user) && use.getOperandNumber() == 1))
        continue;
      if (isa<RebindOp, LIT::RefImmutOp, LIT::RefUpcastOp, LIT::RefStructGEROp>(
              user)) {
        if (referenceEscapes(user->getResult(0), stack, open, depth + 1))
          return true;
        continue;
      }
      auto call = dyn_cast<LIT::CallOp>(user);
      if (!call || isa<GetWitnessAttr>(call.getCallee()))
        return true;
      // What the call gives back could hold the address.
      for (Value result : call->getResults())
        if (!isScalar(result.getType()) &&
            printed(result.getType()) != "!kgen.none")
          return true;
      SymbolRefAttr symbol = call.getDirectCallee();
      auto callee = symbol ? behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                                 symbols.lookupSymbolIn(module, symbol)))
                           : LIT::FnOp();
      if (!callee ||
          argumentEscapes(callee, use.getOperandNumber(), stack, open))
        return true;
    }
    return false;
  }

  /// Whether `callee` may let the address of its argument `index` out
  /// (`referenceEscapes` of the argument in its body). As `fnWritesHeap`:
  /// one being looked at is taken not to, and a result that rests on that
  /// is kept only when the outermost one is done.
  bool argumentEscapes(LIT::FnOp callee, unsigned index,
                       SmallVectorImpl<std::pair<Operation *, unsigned>> &stack,
                       bool &open) {
    HeapEffects &effects = heapEffects ? *heapEffects : ownHeapEffects;
    std::pair<Operation *, unsigned> key{callee.getOperation(), index};
    {
      std::lock_guard<std::mutex> lock(effects.mutex);
      if (auto it = effects.escapes.find(key); it != effects.escapes.end())
        return it->second;
    }
    if (llvm::is_contained(stack, key)) {
      open = true;
      return false;
    }
    if (callee.getFunctionBody().empty() ||
        callee.getFunctionBody().front().getNumArguments() <= index ||
        stack.size() > 24)
      return true;
    stack.push_back(key);
    bool rests = false;
    bool escapes = referenceEscapes(
        callee.getFunctionBody().front().getArgument(index), stack, rests);
    stack.pop_back();
    open |= rests;
    if (escapes || !rests || stack.empty()) {
      std::lock_guard<std::mutex> lock(effects.mutex);
      effects.escapes[key] = escapes;
    }
    return escapes;
  }

  /// Whether the code that uses the reference `ref` may write what it
  /// refers to: a store or a copy to it or a field of it, a call that may
  /// write it, or any use not known to leave it (moving out of it). Taking
  /// its address writes nothing: a write through the pointer is a write of
  /// memory behind a pointer, where it happens. With `reads`, whether it
  /// may read or write it: a load, a copy of it and a call that may read
  /// it count too.
  bool
  referenceWritten(Value ref,
                   SmallVectorImpl<std::pair<Operation *, unsigned>> &stack,
                   bool &open, int depth = 0, bool reads = false) {
    if (depth > 12)
      return true;
    for (OpOperand &use : ref.getUses()) {
      Operation *user = use.getOwner();
      StringRef op = user->getName().getStringRef();
      if (reads && (isa<LIT::RefLoadOp, LIT::MemcpyOp>(user) ||
                    op == "lit.load.consume"))
        return true;
      if (reads && isa<LIT::RefImmutOp>(user)) {
        if (referenceWritten(user->getResult(0), stack, open, depth + 1, true))
          return true;
        continue;
      }
      // (Nothing is written through an immutable view.)
      if (isa<LIT::RefLoadOp, LIT::RefImmutOp, RequiresOp, EnsuresOp>(user) ||
          op.starts_with("lit.var.lifetime.") ||
          op.starts_with("lit.ownership.") || op.starts_with("debuginfo.") ||
          op == "kgen.contract.entry" || op == "lit.ref.to_pointer" ||
          (isa<LIT::MemcpyOp>(user) && use.getOperandNumber() == 0))
        continue;
      if (isa<RebindOp, LIT::RefUpcastOp, LIT::RefStructGEROp>(user)) {
        if (referenceWritten(user->getResult(0), stack, open, depth + 1, reads))
          return true;
        continue;
      }
      auto call = dyn_cast<LIT::CallOp>(user);
      if (!call || isa<GetWitnessAttr>(call.getCallee()))
        return true;
      if (leavesMemory(call))
        continue;
      auto type = dyn_cast<LIT::RefType>(ref.getType());
      if (!reads && type && type.isMutableKnown(false))
        continue;
      SymbolRefAttr symbol = call.getDirectCallee();
      auto callee = symbol ? behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                                 symbols.lookupSymbolIn(module, symbol)))
                           : LIT::FnOp();
      if (!callee ||
          argumentWritten(callee, use.getOperandNumber(), stack, open, reads))
        return true;
    }
    return false;
  }

  /// Whether `callee` may write what its argument `index` refers to
  /// (`referenceWritten` of the argument in its body), kept as
  /// `argumentEscapes` is.
  bool argumentWritten(LIT::FnOp callee, unsigned index,
                       SmallVectorImpl<std::pair<Operation *, unsigned>> &stack,
                       bool &open, bool reads = false) {
    HeapEffects &effects = heapEffects ? *heapEffects : ownHeapEffects;
    std::pair<Operation *, unsigned> key{callee.getOperation(), index};
    {
      std::lock_guard<std::mutex> lock(effects.mutex);
      auto &known = reads ? effects.used : effects.written;
      if (auto it = known.find(key); it != known.end())
        return it->second;
    }
    if (llvm::is_contained(stack, key)) {
      open = true;
      return false;
    }
    if (callee.getFunctionBody().empty() ||
        callee.getFunctionBody().front().getNumArguments() <= index ||
        stack.size() > 24)
      return true;
    stack.push_back(key);
    bool rests = false;
    bool written =
        referenceWritten(callee.getFunctionBody().front().getArgument(index),
                         stack, rests, 0, reads);
    stack.pop_back();
    open |= rests;
    if (written || !rests || stack.empty()) {
      std::lock_guard<std::mutex> lock(effects.mutex);
      (reads ? effects.used : effects.written)[key] = written;
    }
    return written;
  }

  /// Whether a call of `callee` may write what its operand `index`, a
  /// reference, refers to.
  bool operandWritten(LIT::FnOp callee, Value operand, unsigned index) {
    auto ref = dyn_cast<LIT::RefType>(operand.getType());
    if (!ref || ref.isMutableKnown(false))
      return false;
    SmallVector<std::pair<Operation *, unsigned>, 8> stack;
    bool open = false;
    return !callee || argumentWritten(callee, index, stack, open);
  }

  /// ... or read or write it.
  bool operandUsed(LIT::FnOp callee, Value operand, unsigned index) {
    if (!isa<LIT::RefType>(operand.getType()))
      return false;
    SmallVector<std::pair<Operation *, unsigned>, 8> stack;
    bool open = false;
    return !callee || argumentWritten(callee, index, stack, open, true);
  }

  /// A local variable no pointer can refer to: its address is never let
  /// out (`referenceEscapes`).
  DenseMap<Value, bool> privateLocals;
  bool privateLocal(Value root) {
    if (!root.getDefiningOp<LIT::VarDeclOp>())
      return false;
    if (auto it = privateLocals.find(root); it != privateLocals.end())
      return it->second;
    SmallVector<std::pair<Operation *, unsigned>, 8> stack;
    bool open = false;
    bool is = !referenceEscapes(root, stack, open);
    privateLocals[root] = is;
    return is;
  }

  /// Whether the reference `ref` is to a local variable of the function
  /// its code is in, to one of that function's arguments, or to a field of
  /// one: not to memory reached through a pointer or a call's result.
  static bool localOrArgument(Value ref) {
    for (int depth = 0; depth < 16; ++depth) {
      if (auto arg = dyn_cast<BlockArgument>(ref))
        return isa_and_nonnull<LIT::FnOp>(arg.getOwner()->getParentOp());
      Operation *def = ref.getDefiningOp();
      if (isa<LIT::VarDeclOp>(def))
        return true;
      if (!isa<RebindOp, LIT::RefImmutOp, LIT::RefUpcastOp,
               LIT::RefStructGEROp>(def))
        return false;
      ref = def->getOperand(0);
    }
    return false;
  }

  /// Calls that leave memory as it is, although their bodies are not
  /// followed: the contract checks, which return or abort, and `index(i)`,
  /// the value of an `Indexer` (assumed of every implementation of
  /// `__mlir_index__`, which the call's generic body does not name). And
  /// `rebind(x)`, which gives a value (or a reference) another type.
  static bool leavesMemory(LIT::CallOp call) {
    // (By the symbol's parts: printing the callee of every call looked at
    // took a quarter more time than the verification without this.)
    SymbolRefAttr symbol = call.getDirectCallee();
    if (!symbol || symbol.getRootReference().getValue() != "std")
      return false;
    ArrayRef<FlatSymbolRefAttr> nested = symbol.getNestedReferences();
    if (nested.size() < 3 || nested[0].getValue() != "builtin")
      return false;
    return nested[1].getValue() == "_verification" ||
           (nested[1].getValue() == "int" && nested.size() == 3 &&
            nested[2].getValue().starts_with("index[")) ||
           (nested[1].getValue() == "rebind" && nested.size() == 3 &&
            nested[2].getValue().starts_with("rebind["));
  }

  /// `Pointer(to=x)`: takes the address of `x` and touches nothing. What is
  /// later written through the pointer is found where that is done.
  static bool takesAddress(LIT::CallOp call) {
    SymbolRefAttr symbol = call.getDirectCallee();
    if (!symbol || symbol.getRootReference().getValue() != "std")
      return false;
    ArrayRef<FlatSymbolRefAttr> nested = symbol.getNestedReferences();
    return nested.size() == 4 && nested[0].getValue() == "memory" &&
           nested[1].getValue() == "pointer" &&
           nested[2].getValue() == "Pointer" &&
           nested[3].getValue().starts_with("__init__(to:");
  }

  /// Mode `k` of a concrete layout's shape (or of its strides), for the
  /// type expression `LayoutType._shape_types[k]` (`TileTensor.dim[k]`
  /// reads its extent through it) with `LayoutType` bound by the frames to a
  /// `Layout` and `k` a constant: `ComptimeInt[n]`, `Scalar[dtype]` or a
  /// nested `Coord`, and in `scope` the frame its own parameters belong to.
  /// Null for anything else.
  TypedAttr shapeElement(TypedAttr attr, ParamFrame **scope) {
    std::string k;
    ParamListAttr shape = shapeModes(attr, scope, k);
    static llvm::Regex constRe("^\\(_ bv([0-9]+) 64\\)$");
    SmallVector<StringRef> m;
    uint64_t index;
    if (!shape || !constRe.match(k, &m) || m[1].getAsInteger(10, index) ||
        index >= shape.getValues().size())
      return {};
    return shape.getValues()[index];
  }

  /// The modes of that layout's shape, and in `k` the index as a term.
  ParamListAttr shapeModes(TypedAttr attr, ParamFrame **scope, std::string &k) {
    for (int depth = 0; depth < 8; ++depth) {
      attr = unwrapValue(attr);
      auto type = dyn_cast<TypeParamAttr>(attr);
      auto param = type ? dyn_cast<KGEN::ParamType>(type.getTypeValue())
                        : KGEN::ParamType();
      if (!param)
        break;
      attr = param.getParam();
    }
    auto get = dyn_cast<ParamListGetAttr>(attr);
    auto witness =
        get ? dyn_cast<GetWitnessAttr>(unwrapValue(get.getParamList()))
            : GetWitnessAttr();
    StringRef list = witness ? witness.getWitnessName().getValue() : "";
    list.consume_front("_");
    // The strides are the layout's second list, read the same way.
    if (list != "_shape_types" && list != "_stride_types")
      return {};
    ParamFrame *frame = nullptr;
    auto layout = dyn_cast<TypeParamAttr>(
        unwrapValue(resolveParam(witness.getTypeValue(), &frame)));
    auto st = layout ? structTypeOf(layout.getTypeValue()) : LIT::StructType();
    if (!st || st.getParamValues().size() < 2 ||
        printed(st.getSymbol()) != "@layout::@layout::@Layout")
      return {};
    auto shape = dyn_cast<ParamListAttr>(
        st.getParamValues()[list == "_stride_types" ? 1 : 0]);
    k = paramTerm(get.getIndex(), Sort{false, 64, true});
    if (!shape || sortOfTerm(k).isBool || sortOfTerm(k).width != 64)
      return {};
    if (scope)
      *scope = frame;
    return shape;
  }

  /// `LayoutType._shape_types[k].value()` (or `.product()`) of a mode
  /// that `shapeElement` gives as `ComptimeInt[n]`: `n`, as
  /// `TileTensor.dim[k]` reads a static extent.
  bool evalShapeMode(LIT::CallOp call) {
    auto witness = dyn_cast<GetWitnessAttr>(call.getCallee());
    if (!witness || call->getNumResults() != 1 ||
        (witness.getWitnessName() != "value($0)" &&
         witness.getWitnessName() != "product($0)"))
      return false;
    Sort sort = sortOf(call->getResult(0).getType());
    ParamFrame *scope = nullptr;
    std::string k;
    ParamListAttr shape = shapeModes(witness.getTypeValue(), &scope, k);
    if (!shape || shape.getValues().empty() || sort.isBool || sort.width != 64)
      return false;
    // For an index that is not a constant (a `comptime for`'s), the mode
    // it selects: every mode has to be static then. An index outside the
    // shape does not compile.
    std::string value;
    {
      llvm::SaveAndRestore<ParamFrame *> saved(params, scope);
      ArrayRef<TypedAttr> modes = shape.getValues();
      for (size_t at = modes.size(); at-- > 0;) {
        MaybeTerm n = comptimeIntTerm(unwrapValue(modes[at]));
        std::string here = "(= " + k + " " + bvConst(at, 64) + ")";
        std::optional<bool> is = decided(here);
        if (is && !*is)
          continue;
        if (!n)
          return false;
        value = value.empty() || (is && *is)
                    ? *n
                    : "(ite " + here + " " + *n + " " + value + ")";
        if (is && *is)
          break;
      }
    }
    if (value.empty())
      return false;
    values[call->getResult(0)] = define(sort, value);
    return true;
  }

  /// The implementation a call through a trait (`T.__len__` with `T` bound
  /// to a struct type by the frames) is of, and in `frame` the struct's
  /// parameters as the call's type gives them. Null when the type is not
  /// a struct known here or does not state the method.
  LIT::FnOp witnessImpl(GetWitnessAttr witness, ParamFrame &frame) {
    ParamFrame *scope = nullptr;
    TypedAttr type = shapeElement(witness.getTypeValue(), &scope);
    if (!type)
      type = resolveParam(witness.getTypeValue(), &scope);
    auto typed = dyn_cast_or_null<TypeParamAttr>(unwrapValue(type));
    LIT::StructType st =
        typed ? structTypeOf(typed.getTypeValue()) : LIT::StructType();
    auto decl = st ? dyn_cast_or_null<LIT::StructDeclOp>(
                         symbols.lookupSymbolIn(module, st.getSymbol()))
                   : LIT::StructDeclOp();
    if (!decl)
      return {};
    ArrayRef<ParamDeclAttr> decls = decl.getParams();
    ArrayRef<TypedAttr> bound = st.getParamValues();
    if (decls.size() != bound.size())
      return {};
    LIT::FnOp impl;
    for (auto conformance : decl.getBody()->getOps<ConformanceOp>()) {
      if (conformance.getTraitSymbol() != witness.getTraitSymbol())
        continue;
      for (auto member : conformance.getBody().getOps<WitnessOp>())
        if (member.getSymName() == witness.getWitnessName())
          if (auto value = FuncSymbolGenerator::dynCast(member.getValue()))
            // (A function split for its checks: the copy with the body.
            // The checks pass or abort.)
            impl = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                symbols.lookupSymbolIn(module, value.getSymbol())));
    }
    if (!impl)
      return {};
    frame.parent = scope;
    frame.fn = impl;
    frame.scope = printed(st);
    for (auto [param, value] : llvm::zip(decls, bound))
      frame.values[param.getName()] = value;
    return impl;
  }

  /// The function `call` calls and, in `frame`, its parameters: a direct
  /// callee, or the implementation a call through a trait resolves to
  /// (`contextual`: by the frames). Null for any other callee.
  LIT::FnOp calleeIn(LIT::CallOp call, ParamFrame &frame, bool &contextual) {
    if (auto witness = dyn_cast<GetWitnessAttr>(call.getCallee())) {
      contextual = true;
      if (LIT::FnOp impl = selfImpl(witness)) {
        frame.parent = params;
        return impl;
      }
      return witnessImpl(witness, frame);
    }
    SymbolRefAttr symbol = call.getDirectCallee();
    auto callee = symbol ? dyn_cast_or_null<LIT::FnOp>(
                               symbols.lookupSymbolIn(module, symbol))
                         : LIT::FnOp();
    // Its parameters, as `paramFrame` binds them (without the frame's
    // name, which only the encoding uses).
    if (callee) {
      frame.parent = params;
      frame.fn = callee;
      frame.fill = [call, callee](ParamFrame &frame) mutable {
        auto generator = FuncSymbolGenerator::dynCast(call.getCallee());
        if (!generator)
          return;
        SmallVector<ParamDeclAttr> decls;
        if (auto parent = callee->getParentOfType<LIT::StructDeclOp>())
          llvm::append_range(decls, parent.getParams());
        else if (auto trait = callee->getParentOfType<LIT::TraitDeclOp>())
          llvm::append_range(decls, trait.getParams());
        ArrayRef<ParamDeclAttr> own = callee.getParams();
        size_t implicit = call.getImplicitOrigins().size();
        if (implicit <= own.size())
          llvm::append_range(decls, own.drop_back(implicit));
        ArrayRef<TypedAttr> values = boundParamValues(generator);
        if (decls.size() == values.size())
          for (auto [decl, value] : llvm::zip(decls, values))
            frame.values[decl.getName()] = value;
      };
    }
    // A function split for its checks: the copy with the body, which has
    // its parameters. The checks pass or abort.
    return behindWrapper(callee);
  }

  /// How many more operations `fnWritesHeap` looks at for the call being
  /// decided: beyond that, the call writes.
  unsigned heapBudget = 0;

  /// Whether a call of `target` may write memory its caller can read
  /// through a pointer: anything but its own locals and the arguments it
  /// is given by reference (which the caller sees it is given). Unknown
  /// code writes. Its calls through traits are resolved by the frames
  /// (`params`), which makes the answer the call's and not the function's
  /// (`contextual`: then it is not kept). `stack` holds the functions
  /// being looked at; one of them called again is taken not to write (it
  /// is found out where it is looked at), which `open` records, since a
  /// result that rests on it is kept only once the outermost function is
  /// done.
  /// With `reads`, whether it may read or write such memory: a load
  /// through anything but its locals and arguments counts too.
  bool fnWritesHeap(LIT::FnOp target, SmallPtrSetImpl<Operation *> &stack,
                    bool &open, bool &contextual, bool reads = false) {
    HeapEffects &effects = heapEffects ? *heapEffects : ownHeapEffects;
    {
      std::lock_guard<std::mutex> lock(effects.mutex);
      auto &known = reads ? effects.touches : effects.writes;
      if (auto it = known.find(target.getOperation()); it != known.end())
        return it->second;
    }
    if (!stack.insert(target.getOperation()).second) {
      open = true;
      return false;
    }
    bool writes = target.getFunctionBody().empty();
    bool rests = false, byFrames = false;
    std::function<void(Operation *)> look = [&](Operation *op) {
      if (writes || isa<RequiresOp, EnsuresOp>(op))
        return;
      if (!heapBudget) {
        writes = byFrames = true; // Not decided: not kept.
        return;
      }
      --heapBudget;
      if (auto call = dyn_cast<LIT::CallOp>(op)) {
        if (!leavesMemory(call)) {
          ParamFrame frame;
          LIT::FnOp callee = calleeIn(call, frame, byFrames);
          // Given a reference to memory that is not a local or an argument
          // of this function, which it may write.
          for (auto [index, operand] : llvm::enumerate(call.getOperands()))
            if (!localOrArgument(operand) && !takesAddress(call) &&
                (operandWritten(callee, operand, index) ||
                 (reads && operandUsed(callee, operand, index))))
              callee = {};
          if (callee) {
            ParamFrame *saved = params;
            params = &frame;
            writes = fnWritesHeap(callee, stack, rests, byFrames, reads);
            params = saved;
          } else {
            writes = true;
          }
        }
      } else if (Value dest = writtenRef(op)) {
        writes =
            !localOrArgument(dest) || (reads && isa<LIT::MemcpyOp>(op) &&
                                       !localOrArgument(op->getOperand(0)));
      } else if (reads &&
                 (isa<LIT::RefLoadOp>(op) ||
                  op->getName().getStringRef() == "lit.load.consume")) {
        writes = !localOrArgument(op->getOperand(0));
      } else if (reads && (op->getName().getStringRef() == "pop.load" ||
                           op->getName().getStringRef() ==
                               "kgen.struct.load_indirect")) {
        writes = true;
      } else if (op != target.getOperation() && !::leavesMemory(op)) {
        writes = true;
      }
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Operation &nested : block)
            look(&nested);
    };
    look(target.getOperation());
    stack.erase(target.getOperation());
    open |= rests;
    contextual |= byFrames;
    if (!byFrames && (writes || !rests || stack.empty())) {
      std::lock_guard<std::mutex> lock(effects.mutex);
      (reads ? effects.touches : effects.writes)[target.getOperation()] =
          writes;
    }
    return writes;
  }

  /// Whether `call`, in code that is walked, may read or write memory
  /// behind a pointer other than through the references it is given:
  /// its callee, or one that calls, loads or stores through a pointer.
  DenseMap<Operation *, bool> callsTouchHeap, ownCallsTouchHeap;
  bool callTouchesHeap(LIT::CallOp call) {
    if (auto it = callsTouchHeap.find(call.getOperation());
        it != callsTouchHeap.end())
      return it->second;
    bool own = params == rootParams;
    if (own)
      if (auto it = ownCallsTouchHeap.find(call.getOperation());
          it != ownCallsTouchHeap.end())
        return it->second;
    bool contextual = false, touches = true;
    if (leavesMemory(call)) {
      touches = false;
    } else {
      ParamFrame frame;
      if (LIT::FnOp target = calleeIn(call, frame, contextual)) {
        SmallPtrSet<Operation *, 16> stack;
        bool open = false;
        heapBudget = 20000;
        ParamFrame *saved = params;
        params = &frame;
        touches = fnWritesHeap(target, stack, open, contextual, true);
        params = saved;
      }
    }
    if (!contextual)
      callsTouchHeap[call.getOperation()] = touches;
    else if (own)
      ownCallsTouchHeap[call.getOperation()] = touches;
    return touches;
  }

  /// Whether `call`, in code that is walked, may write memory behind a
  /// pointer: it is given a reference it may write through (which a
  /// pointer may refer to as well), or its callee may write.
  /// The answers for the calls looked at: those that do not depend on the
  /// frame the call is walked in, and those of the function's own frame.
  DenseMap<Operation *, bool> callsWriteHeap, ownCallsWriteHeap;
  bool callWritesHeap(LIT::CallOp call) {
    if (auto it = callsWriteHeap.find(call.getOperation());
        it != callsWriteHeap.end())
      return it->second;
    bool own = params == rootParams;
    if (own)
      if (auto it = ownCallsWriteHeap.find(call.getOperation());
          it != ownCallsWriteHeap.end())
        return it->second;
    bool contextual = false;
    bool writes = decideCallWritesHeap(call, contextual);
    if (!contextual)
      callsWriteHeap[call.getOperation()] = writes;
    else if (own)
      ownCallsWriteHeap[call.getOperation()] = writes;
    return writes;
  }
  bool decideCallWritesHeap(LIT::CallOp call, bool &contextual) {
    if (leavesMemory(call))
      return false;
    ParamFrame frame;
    LIT::FnOp target = calleeIn(call, frame, contextual);
    if (!target)
      return true;
    // A reference the callee may write through, to what a pointer may
    // refer to as well: not a local the call initializes (its result,
    // which nothing refers to yet), nor one whose address is never let
    // out.
    for (auto [index, operand] : llvm::enumerate(call.getOperands()))
      if (!firstUseOfLocal(call, operand) &&
          operandWritten(target, operand, index)) {
        std::optional<Loc> loc = placeOf(operand);
        if (!loc || !privateLocal(loc->root))
          return true;
      }
    SmallPtrSet<Operation *, 16> stack;
    bool open = false;
    heapBudget = 20000;
    ParamFrame *saved = params;
    params = &frame;
    bool writes = fnWritesHeap(target, stack, open, contextual);
    params = saved;
    return writes;
  }

  /// Whether `op`, which is not a call, may write memory behind a pointer:
  /// a store or a copy to anything but a local variable no pointer can
  /// refer to, or an operation not known to leave memory as it is.
  bool opWritesHeap(Operation *op) {
    if (Value dest = writtenRef(op)) {
      std::optional<Loc> loc = placeOf(dest);
      return !firstUseOfLocal(op, dest) && (!loc || !privateLocal(loc->root));
    }
    return !::leavesMemory(op);
  }

  /// Whether the code of `root` may write memory behind a pointer.
  bool codeWritesHeap(Operation *root) {
    bool writes = false;
    root->walk([&](Operation *op) {
      if (writes || op == root)
        return;
      if (auto call = dyn_cast<LIT::CallOp>(op))
        writes = callWritesHeap(call);
      else
        writes = opWritesHeap(op);
    });
    return writes;
  }

  /// After `op` was walked from a state in version `before`: a version
  /// starts if it may have written memory behind a pointer and did not
  /// start one itself (a write of a cell, a call).
  void noteHeap(Operation *op, State &state, unsigned before) {
    auto call = dyn_cast<LIT::CallOp>(op);
    if (state.heap == before &&
        (call ? callWritesHeap(call) : opWritesHeap(op)))
      freshHeap(state);
    if (call)
      registerCell(call, state);
  }

  //===--------------------------------------------------------------------===//
  // Values
  //===--------------------------------------------------------------------===//

  std::string term(Value value, State &state) {
    if (auto it = values.find(value); it != values.end())
      return it->second;
    // A value from outside the region being evaluated (e.g. a constant).
    if (Operation *def = value.getDefiningOp())
      if (isa<ParamConstantOp>(def)) {
        evalOp(def, state);
        if (auto it = values.find(value); it != values.end())
          return it->second;
      }
    std::string fresh = declare(sortOf(value.getType()));
    values[value] = fresh;
    return fresh;
  }

  /// The value a reference refers to, for a call argument passed by
  /// reference (e.g. `len(xs)`).
  std::string valueThrough(Value ref, State &state) {
    std::optional<Loc> loc = placeOf(ref);
    if (!loc)
      loc = cellPlaceOf(ref);
    if (loc)
      return load(*loc, state,
                  cast<LIT::RefType>(ref.getType()).getElementType());
    return declare({false, 64, false}, "h");
  }

  void setResultsUnknown(Operation *op) {
    for (Value result : op->getResults())
      values[result] = declare(sortOf(result.getType()));
  }

  void noteCondition(StringRef cond) {
    for (LoopFrame *frame : loops)
      frame->conditions.push_back(cond.str());
  }

  //===--------------------------------------------------------------------===//
  // Allocations: memory still allocated, elements initialized
  //===--------------------------------------------------------------------===//

  /// `(initv v o)`: whether element `o` of an allocation is initialized in
  /// version `v` of its initialization state; each write makes a new
  /// version, equal to the old one at every other element.
  std::string initvOf(const std::string &version, const std::string &offset) {
    if (!initvDeclared) {
      prelude += "(declare-fun initv ((_ BitVec 64) (_ BitVec 64)) Bool)\n";
      initvDeclared = true;
    }
    return "(initv " + version + " " + offset + ")";
  }

  /// `hv(version, index)`: the bits of element `index` of heap memory,
  /// by the version of its values (`/valv`: new at every write, which
  /// keeps the elements not written; a move or copy of a range gives the
  /// bits of the source). What `_same_elements` compares.
  std::string hvOf(const std::string &version, const std::string &index) {
    if (!hvDeclared) {
      prelude +=
          "(declare-fun hv ((_ BitVec 64) (_ BitVec 64)) (_ BitVec 64))\n";
      hvDeclared = true;
    }
    return "(hv " + version + " " + index + ")";
  }
  bool hvDeclared = false;

  /// The version of a list's storage: a new one at each call that may
  /// reallocate it (`append`, `reserve`, ...).
  std::string storageOf(const Loc &list, State &state) {
    if (auto it = state.storage.find(list); it != state.storage.end())
      return it->second;
    auto [it, inserted] = entryStorage.try_emplace(list, "");
    if (inserted)
      it->second = declare({false, 64, false}, "sv");
    return it->second;
  }

  /// Whether the memory a pointer points into is still allocated: heap
  /// memory not freed; a list's storage not reallocated since the pointer
  /// was taken.
  std::string aliveOf(const Allocation &a, State &state) {
    if (!a.storage.empty())
      return define({true, 1, false},
                    "(= " + storageOf(a.place, state) + " " + a.storage + ")");
    return load(slot(a, "/alive"), state, Sort{true, 1, false});
  }

  /// The windows of initialized elements of heap memory: `[from, upto)`,
  /// which writes in order extend and which the invariant search follows
  /// through a loop, and above it `[from2, upto2)` (empty where `from2 ==
  /// upto2`), which a move out of an element inside the first leaves,
  /// and a move of the elements above the gap back down joins again.
  struct Windows {
    std::string from, upto, from2, upto2;
  };
  Windows windowsOf(const Allocation &a, State &state) {
    Sort i64{false, 64, true};
    return {load(slot(a, "/from"), state, i64),
            load(slot(a, "/upto"), state, i64),
            load(slot(a, "/from2"), state, i64),
            load(slot(a, "/upto2"), state, i64)};
  }

  /// Stores the windows. An empty first window stays where it is (where
  /// a loop's counter left it) even with a second above it: the
  /// elements are contiguous then too (`contiguousOf`).
  void storeWindows(const Allocation &a, const Windows &w, State &state) {
    store(slot(a, "/from"), state, w.from);
    store(slot(a, "/upto"), state, w.upto);
    store(slot(a, "/from2"), state, w.from2);
    store(slot(a, "/upto2"), state, w.upto2);
  }

  /// Whether `[lo, hi)` lies in `[from, upto)`.
  static std::string within(const std::string &lo, const std::string &hi,
                            const std::string &from, const std::string &upto) {
    return "(and (bvsle " + from + " " + lo + ") (bvsle " + hi + " " + upto +
           "))";
  }

  /// Whether element `offset` of heap memory is initialized: in a window,
  /// or written on its own.
  std::string initializedAt(const Allocation &a, const std::string &offset,
                            State &state) {
    Windows w = windowsOf(a, state);
    std::string version =
        load(slot(a, "/initv"), state, Sort{false, 64, false});
    return define({true, 1, false},
                  "(or (and (bvsle " + w.from + " " + offset + ") (bvslt " +
                      offset + " " + w.upto + ")) (and (bvsle " + w.from2 +
                      " " + offset + ") (bvslt " + offset + " " + w.upto2 +
                      ")) " + initvOf(version, offset) + ")");
  }

  /// Whether `width` elements from `offset` are initialized.
  std::string initializedRange(const Allocation &a, const std::string &offset,
                               int64_t width, State &state) {
    Sort i64{false, 64, true};
    if (width > 16) {
      Windows w = windowsOf(a, state);
      std::string end = "(bvadd " + offset + " " + bvConst(width, 64) + ")";
      return define({true, 1, false},
                    "(or " + within(offset, end, w.from, w.upto) + " " +
                        within(offset, end, w.from2, w.upto2) + ")");
    }
    std::string all = "true";
    for (int64_t k = 0; k < width; ++k)
      all = "(and " + all + " " +
            initializedAt(
                a, define(i64, "(bvadd " + offset + " " + bvConst(k, 64) + ")"),
                state) +
            ")";
    return define({true, 1, false}, all);
  }

  /// After `n` elements from `d` of heap memory are written: the first
  /// window grows at either end (and joins the second where they meet),
  /// the second at either end, a range above the first where there is no
  /// second yet becomes the second, one inside a window is already there,
  /// and any other is astray (known to `initv` alone).
  void writeRange(const Allocation &a, const std::string &d,
                  const std::string &n, State &state) {
    Sort i64{false, 64, true}, b{true, 1, false};
    Windows w = windowsOf(a, state);
    std::string zero = bvConst(0, 64), one = bvConst(1, 64);
    std::string end = define(i64, "(bvadd " + d + " " + n + ")");
    std::string some = "(bvsgt " + n + " " + zero + ")";
    std::string empty1 = "(= " + w.from + " " + w.upto + ")";
    std::string empty2 = "(= " + w.from2 + " " + w.upto2 + ")";
    std::string atUpto = "(= " + d + " " + w.upto + ")";
    std::string atFrom =
        "(and (not " + empty1 + ") (= " + end + " " + w.from + "))";
    std::string joins =
        "(and (not " + empty2 + ") (= " + end + " " + w.from2 + "))";
    std::string atUpto2 =
        "(and (not " + empty2 + ") (= " + d + " " + w.upto2 + "))";
    std::string above = "(and " + empty2 + " (bvsgt " + d + " " + w.upto + "))";
    std::string in1 = within(d, end, w.from, w.upto);
    std::string in2 = within(d, end, w.from2, w.upto2);
    for (const std::string &c :
         {empty1, empty2, atUpto, atFrom, joins, atUpto2, above, in1})
      noteCondition(define(b, c));
    std::string stray = load(slot(a, "/stray"), state, i64);
    noteCondition(define(b, "(= " + stray + " " + zero + ")"));
    // In order of precedence.
    std::string c1 = "(and " + some + " " + empty1 + " " + empty2 + ")";
    std::string c2 = "(and " + some + " (not " + c1 + ") " + atUpto + ")";
    std::string rest = "(and " + some + " (not " + c1 + ") (not " + c2 + ") ";
    std::string c3 = rest + joins + ")";
    std::string c4 = rest + atUpto2 + ")";
    std::string c5 = rest + above + ")";
    std::string c6 = rest + atFrom + ")";
    std::string known = "(or (not " + some + ") " + c1 + " " + c2 + " " + c3 +
                        " " + c4 + " " + c5 + " " + c6 + " " + in1 + " " + in2 +
                        ")";
    Windows after;
    after.from = define(i64, "(ite (or " + c1 + " " + c6 + ") " + d + " " +
                                 w.from + ")");
    after.upto = define(i64, "(ite " + c1 + " " + end + " (ite " + c2 +
                                 " (ite " + joins + " " + w.upto2 + " " + end +
                                 ") " + w.upto + "))");
    after.from2 = define(i64, "(ite (and " + c2 + " " + joins + ") " + w.upto2 +
                                  " (ite (or " + c3 + " " + c5 + ") " + d +
                                  " " + w.from2 + "))");
    after.upto2 = define(i64, "(ite (or " + c4 + " " + c5 + ") " + end + " " +
                                  w.upto2 + ")");
    storeWindows(a, after, state);
    store(slot(a, "/stray"), state,
          define(i64, "(ite " + known + " " + stray + " " + one + ")"));
  }

  /// After `n` elements from `s` of heap memory are moved out or
  /// destroyed: a window loses them at its start or its end; the first
  /// window cut inside leaves the elements above the cut as the second
  /// (where there is none yet, else they are astray); the second cut
  /// inside leaves them astray. Elements in no window are `initv`'s.
  void removeRange(const Allocation &a, const std::string &s,
                   const std::string &n, State &state) {
    Sort i64{false, 64, true}, b{true, 1, false};
    Windows w = windowsOf(a, state);
    std::string zero = bvConst(0, 64), one = bvConst(1, 64);
    std::string end = define(i64, "(bvadd " + s + " " + n + ")");
    std::string some = "(bvsgt " + n + " " + zero + ")";
    std::string empty2 = "(= " + w.from2 + " " + w.upto2 + ")";
    std::string in1 =
        "(and " + some + " " + within(s, end, w.from, w.upto) + ")";
    std::string in2 = "(and " + some + " (not " + in1 + ") " +
                      within(s, end, w.from2, w.upto2) + ")";
    std::string atFrom = "(= " + s + " " + w.from + ")";
    std::string atUpto = "(= " + end + " " + w.upto + ")";
    std::string atFrom2 = "(= " + s + " " + w.from2 + ")";
    std::string atUpto2 = "(= " + end + " " + w.upto2 + ")";
    std::string stray = load(slot(a, "/stray"), state, i64);
    for (const std::string &c : {empty2, atFrom, atUpto, atFrom2, atUpto2, in1,
                                 "(= " + stray + " " + zero + ")"})
      noteCondition(define(b, c));
    std::string p1 = "(and " + in1 + " " + atFrom + ")";
    std::string q1 = "(and " + in1 + " (not " + atFrom + ") " + atUpto + ")";
    std::string i1 =
        "(and " + in1 + " (not " + atFrom + ") (not " + atUpto + "))";
    std::string cut = "(and " + i1 + " " + empty2 + ")";
    std::string p2 = "(and " + in2 + " " + atFrom2 + ")";
    std::string q2 = "(and " + in2 + " (not " + atFrom2 + ") " + atUpto2 + ")";
    std::string i2 =
        "(and " + in2 + " (not " + atFrom2 + ") (not " + atUpto2 + "))";
    Windows after;
    after.from = define(i64, "(ite " + p1 + " " + end + " " + w.from + ")");
    after.upto = define(i64, "(ite (or " + q1 + " " + cut + ") " + s + " " +
                                 w.upto + ")");
    after.from2 = define(i64, "(ite " + cut + " " + end + " (ite " + p2 + " " +
                                  end + " " + w.from2 + "))");
    after.upto2 = define(i64, "(ite " + cut + " " + w.upto + " (ite " + q2 +
                                  " " + s + " " + w.upto2 + "))");
    storeWindows(a, after, state);
    store(slot(a, "/stray"), state,
          define(i64, "(ite (or (and " + i1 + " (not " + empty2 + ")) " + i2 +
                          ") " + one + " " + stray + ")"));
  }

  /// After a write to (`init`) or a move out of `n` elements from
  /// `offset` of heap memory.
  void markRange(const Allocation &a, const std::string &offset,
                 const std::string &n, bool init, State &state,
                 const std::optional<std::pair<std::string, std::string>>
                     &copied = std::nullopt) {
    if (!a.storage.empty() || inContract)
      return;
    Sort i64{false, 64, true}, handle{false, 64, false};
    std::string version = load(slot(a, "/initv"), state, handle);
    std::string next = declare(handle, "iv");
    std::string end = define(i64, "(bvadd " + offset + " " + n + ")");
    std::string in = "(and (bvsle " + offset + " x) (bvslt x " + end + "))";
    facts.push_back("(forall ((x (_ BitVec 64))) (! (= " + initvOf(next, "x") +
                    " (ite " + in + " " + (init ? "true" : "false") + " " +
                    initvOf(version, "x") + ")) :pattern ((initv " + next +
                    " x))))");
    store(slot(a, "/initv"), state, next);
    // The values: those written are unknown, unless `copied` from the
    // elements from `second` of the memory whose values are `first`.
    if (init) {
      std::string values = load(slot(a, "/valv"), state, handle);
      std::string written = declare(handle, "vv");
      facts.push_back("(forall ((x (_ BitVec 64))) (! (=> (not " + in +
                      ") (= " + hvOf(written, "x") + " " + hvOf(values, "x") +
                      ")) :pattern ((hv " + written + " x))))");
      if (copied)
        facts.push_back("(forall ((x (_ BitVec 64))) (! (=> " + in +
                        " (= " + hvOf(written, "x") + " " +
                        hvOf(copied->first, "(bvadd (bvsub x " + offset + ") " +
                                                copied->second + ")") +
                        ")) :pattern ((hv " + written + " x))))");
      store(slot(a, "/valv"), state, written);
    }
    // Memory tracked from entry: an element outside the hull of what the
    // preconditions name is one the function promised not to touch.
    if (auto hull = hulls.find(a.base); hull != hulls.end()) {
      Loc outsideLoc = slot(a, "/outside");
      std::string inHull =
          "(or (bvsle " + n + " " + bvConst(0, 64) + ") " +
          within(offset, end, hull->second.first, hull->second.second) + ")";
      std::string outside = load(outsideLoc, state, i64);
      noteCondition(define({true, 1, false}, inHull));
      noteCondition(define({true, 1, false},
                           "(= " + outside + " " + bvConst(0, 64) + ")"));
      store(outsideLoc, state,
            define(i64, "(ite " + inHull + " " + outside + " " +
                            bvConst(1, 64) + ")"));
    }
    if (init)
      writeRange(a, offset, n, state);
    else
      removeRange(a, offset, n, state);
  }

  /// After a write to (`init`) or a move out of element `offset` of heap
  /// memory.
  void markInitialized(const Allocation &a, const std::string &offset,
                       bool init, State &state) {
    markRange(a, offset, bvConst(1, 64), init, state);
  }

  /// Whether no element of heap memory is left initialized: the window
  /// is empty and no stray element was written (or, element by element,
  /// `initv` says so); or the pointer was handed to a function, which may
  /// have destroyed them (nothing is known then).
  std::string destroyedOf(const Allocation &a, State &state) {
    Sort i64{false, 64, true};
    Windows w = windowsOf(a, state);
    const std::string &from = w.from, &upto = w.upto;
    std::string stray = load(slot(a, "/stray"), state, i64);
    std::string handed = load(slot(a, "/handed"), state, i64);
    std::string version =
        load(slot(a, "/initv"), state, Sort{false, 64, false});
    std::string zero = bvConst(0, 64);
    // Nothing was initialized at allocation: the frame axioms of the
    // writes and destructions since build on this.
    std::string base = a.initv0.empty()
                           ? "true"
                           : "(forall ((x (_ BitVec 64))) (! (not " +
                                 initvOf(a.initv0, "x") +
                                 ") :pattern ((initv " + a.initv0 + " x))))";
    return define({true, 1, false},
                  "(=> " + base + " (or (not (= " + handed + " " + zero +
                      ")) (and (bvsle " + upto + " " + from + ") (bvsle " +
                      w.upto2 + " " + w.from2 + ") (or (= " + stray + " " +
                      zero + ") (forall ((x (_ BitVec 64))) (! (not " +
                      initvOf(version, "x") + ") :pattern ((initv " + version +
                      " x))))))))");
  }

  /// `_initialized(p, lo, hi)` (or, `uninit`, `_uninitialized`): the
  /// elements from `lo` to `hi` of the pointer are in the window of
  /// elements written in order (or no stray element was written, and the
  /// window lies below `lo` or is empty). An empty range is initialized.
  std::string initializedWindow(const Allocation &a, const std::string &lo,
                                const std::string &hi, bool uninit,
                                State &state) {
    Sort i64{false, 64, true};
    Windows w = windowsOf(a, state);
    std::string first = define(i64, "(bvadd " + a.offset + " " + lo + ")");
    std::string last = define(i64, "(bvadd " + a.offset + " " + hi + ")");
    std::string empty = "(bvsle " + hi + " " + lo + ")";
    if (!uninit)
      return define({true, 1, false},
                    "(or " + empty + " " + within(first, last, w.from, w.upto) +
                        " " + within(first, last, w.from2, w.upto2) + ")");
    // No stray element, even for an empty range: `_uninitialized(p, n,
    // p._extent())` of memory that is full says the `n` are all there is.
    // The windows lie below the range (not above it: a write below a
    // window is a stray element, since the window grows in order).
    std::string stray = load(slot(a, "/stray"), state, i64);
    return define({true, 1, false},
                  "(and (= " + stray + " " + bvConst(0, 64) + ") (or " + empty +
                      " (and (or (= " + w.from + " " + w.upto + ") (bvsle " +
                      w.upto + " " + first + ")) (or (= " + w.from2 + " " +
                      w.upto2 + ") (bvsle " + w.upto2 + " " + first + ")))))");
  }

  /// The memory behind `a` holds an unknown state: at entry for a declared
  /// argument, after a call to a function whose clauses declare what it
  /// does to it (which are then assumed of this state). With `alive`,
  /// whether it is allocated is unknown too.
  void unknownMemoryState(const Allocation &a, bool alive, State &state) {
    Sort i64{false, 64, true};
    std::string from = declare(i64, "m"), upto = declare(i64, "m");
    facts.push_back("(bvsle " + bvConst(0, 64) + " " + from + ")");
    facts.push_back("(bvsle " + from + " " + upto + ")");
    facts.push_back("(bvsle " + upto + " " + extentOf(a.base) + ")");
    // An empty window is at 0 (where it is makes no difference to what is
    // stated; at 0, a loop that then fills the memory finds its invariant).
    facts.push_back("(=> (= " + from + " " + upto + ") (= " + from + " " +
                    bvConst(0, 64) + "))");
    store(slot(a, "/from"), state, from);
    store(slot(a, "/upto"), state, upto);
    store(slot(a, "/from2"), state, upto);
    store(slot(a, "/upto2"), state, upto);
    // The initialized elements are the window, with none astray: a caller
    // proves that of memory it hands to a function whose clauses name it,
    // and a function proves it of what it leaves (`proveMemoryFrame`).
    store(slot(a, "/stray"), state, bvConst(0, 64));
    store(slot(a, "/initv"), state, declare({false, 64, false}, "iv"));
    store(slot(a, "/valv"), state, declare({false, 64, false}, "vv"));
    if (alive)
      store(slot(a, "/alive"), state, declare({true, 1, false}, "al"));
  }

  /// What the clauses of `fn` state about memory: the pointers they name
  /// in `_allocated`, `_initialized` or `_uninitialized` (an argument, or
  /// a field of one: `self._storage.unsafe_ptr()` of a list, `self._data`
  /// of a span), and whether a postcondition says whether the memory is
  /// still allocated (otherwise the function does not free it).
  struct ClausePlace {
    /// The function's argument (or its named result).
    Value formal;
    /// The field path of the pointer in it (empty: the argument is it).
    std::string path;
    /// Named only by the struct's invariant.
    bool invariantOnly = true;
  };
  struct MemoryClauses {
    SmallVector<ClausePlace> places;
    bool allocated = false;
  };
  DenseMap<Operation *, MemoryClauses> memoryClausesOf;
  const MemoryClauses &memoryClauses(LIT::FnOp fn) {
    auto [it, inserted] = memoryClausesOf.try_emplace(fn.getOperation());
    if (!inserted)
      return it->second;
    MemoryClauses &found = it->second;
    auto clause = [&](Region &body, OperandRange args, bool ensures,
                      bool invariant) {
      body.walk([&](LIT::CallOp call) {
        std::optional<CalleeName> n = calleeName(call.getCallee());
        if (!n || call.getNumOperands() == 0)
          return;
        StringRef path(n->path);
        if (!path.consume_front("std::builtin::_verification::"))
          return;
        if (path.starts_with("_allocated["))
          found.allocated |= ensures;
        else if (!path.starts_with("_initialized[") &&
                 !path.starts_with("_uninitialized["))
          return;
        // Through the casts that keep the pointer (the implicit
        // conversion to the immutable pointer the predicates take), and
        // down the fields it is read from.
        Value pointer = call.getOperands()[0];
        std::string field;
        while (Operation *def = pointer.getDefiningOp()) {
          if (auto cast = dyn_cast<LIT::CallOp>(def)) {
            std::optional<CalleeName> c = calleeName(cast.getCallee());
            StringRef castPath = c ? StringRef(c->path) : StringRef();
            if (cast.getNumOperands() != 1)
              return;
            if (castPath.starts_with(
                    "std::memory::alloc::Allocation::unsafe_ptr["))
              field = "/_alloc/_ptr" + field;
            else if (!castPath.consume_front(
                         "std::memory::pointer::Pointer::") ||
                     !isSamePointerCast(castPath))
              return;
          } else if (auto gep = dyn_cast<LIT::RefStructGEROp>(def)) {
            auto name = gep->getAttrOfType<StringAttr>("field");
            if (!name)
              return;
            field = "/" + name.getValue().str() + field;
          } else if (auto extract = dyn_cast<LIT::StructExtractOp>(def)) {
            auto name = def->getAttrOfType<StringAttr>("field");
            if (!name)
              return;
            field = "/" + name.getValue().str() + field;
          } else if (isa<LIT::VarDeclOp>(def)) {
            // The clause's own local, which holds an argument passed by
            // value.
            Value held;
            for (Operation *user : pointer.getUsers())
              if (isa<LIT::RefStoreOp>(user) &&
                  user->getOperand(1) == pointer) {
                if (held)
                  return;
                held = user->getOperand(0);
              }
            if (!held)
              return;
            pointer = held;
            continue;
          } else if (!isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp,
                          LIT::RefLoadOp>(def))
            return;
          pointer = def->getOperand(0);
        }
        auto arg = dyn_cast<BlockArgument>(pointer);
        if (!arg || arg.getParentRegion() != &body ||
            arg.getArgNumber() >= args.size())
          return;
        Value actual = args[arg.getArgNumber()];
        for (ClausePlace &place : found.places)
          if (place.formal == actual && place.path == field) {
            place.invariantOnly &= invariant;
            return;
          }
        found.places.push_back({actual, field, invariant});
      });
    };
    if (!fn.getFunctionBody().empty()) {
      for (Operation &op : fn.getFunctionBody().front())
        if (auto req = dyn_cast<RequiresOp>(&op))
          clause(req.getBody(), req.getArgs(), false,
                 req.getInvariant().has_value());
      fn.getFunctionBody().walk([&](EnsuresOp ens) {
        clause(ens.getBody(), ens.getArgs(), true,
               ens.getInvariant().has_value());
      });
    }
    return found;
  }

  /// The pointer a clause place names, for `actual` (an argument of this
  /// function, or at a call its operand or result): the argument itself,
  /// or the field of the place it refers to, or of its value.
  MaybeTerm clausePointer(Value actual, StringRef path, State &state) {
    Sort handle{false, 64, false};
    if (isa<LIT::RefType>(actual.getType())) {
      std::optional<Loc> loc = placeOf(actual);
      if (!loc)
        return std::nullopt;
      return load(Loc{loc->root, loc->path + path.str()}, state, handle);
    }
    if (path.empty())
      return isPointerType(actual.getType()) ? MaybeTerm(term(actual, state))
                                             : std::nullopt;
    return fieldOf(term(actual, state), path.str(), handle);
  }

  /// Tracks the memory behind `pointer` from here on, in an unknown state
  /// (which clauses then constrain): at entry for a place the function's
  /// own clauses name, after a call for one the callee's name. Its state
  /// is kept at a place of its own under `root` (unknown again where
  /// `root` is: a mutable `self` a call may write).
  Allocation &trackPointer(const std::string &pointer, Value root, bool alive,
                           State &state) {
    Loc place{root, "/.m" + std::to_string(allocationPlaces.size())};
    pointerBases[pointer] = {place, bvConst(0, 64), "", pointer, false, ""};
    Allocation &a = pointerBases[pointer];
    allocationPlaces.push_back(place);
    store(slot(a, "/handed"), state, bvConst(0, 64));
    if (!alive)
      store(slot(a, "/alive"), state, "true");
    unknownMemoryState(a, alive, state);
    return a;
  }

  /// A place the function's own clauses name: the memory behind it is
  /// tracked from entry, in an unknown state the preconditions then
  /// constrain, so that the postconditions about it can be proven.
  const Allocation *trackPlace(const ClausePlace &place, State &state) {
    MaybeTerm pointer = clausePointer(place.formal, place.path, state);
    if (!pointer || pointerBases.count(*pointer))
      return nullptr;
    return &trackPointer(*pointer, place.formal, /*alive=*/true, state);
  }

  /// The place as the clauses write it: `self._storage.unsafe_ptr()`.
  std::string placeName(const ClausePlace &place) {
    std::string name = quotedOriginName(place.formal); // `"self`2x"`
    name = name.size() > 2 ? name.substr(1, name.find('`', 1) - 1) : "";
    if (name.empty())
      name = isa<LIT::RefType>(place.formal.getType()) ? "self" : "the pointer";
    std::string path = place.path;
    size_t ptr = path.rfind("/_alloc/_ptr");
    if (ptr != std::string::npos && ptr + 12 == path.size())
      path = path.substr(0, ptr) + ".unsafe_ptr()";
    for (char &c : path)
      if (c == '/')
        c = '.';
    return "'" + name + path + "'";
  }

  /// Where the function returns: of the memory its clauses name, which a
  /// caller follows after the call, the initialized elements are the
  /// window (none astray: `_uninitialized` is said of the rest), and of
  /// memory tracked from entry, no element outside the hull of what the
  /// preconditions name was written or destroyed (a caller keeps what it
  /// knew of the others). Not of memory the function consumes.
  /// Whether the initialized elements of heap memory are contiguous: one
  /// window (the other empty), none astray.
  std::string contiguousOf(const Allocation &a, State &state) {
    Sort i64{false, 64, true};
    std::string stray = load(slot(a, "/stray"), state, i64);
    Windows w = windowsOf(a, state);
    if (stray == bvConst(0, 64) && w.from2 == w.upto2)
      return "true";
    return define({true, 1, false}, "(and (= " + stray + " " + bvConst(0, 64) +
                                        ") (or (= " + w.from2 + " " + w.upto2 +
                                        ") (= " + w.from + " " + w.upto +
                                        ")))");
  }

  /// The window of heap memory whose elements are contiguous: the first,
  /// or the second where the first is empty.
  std::pair<std::string, std::string> theWindow(const Allocation &a,
                                                State &state) {
    Sort i64{false, 64, true};
    Windows w = windowsOf(a, state);
    if (w.from2 == w.upto2)
      return {w.from, w.upto};
    std::string empty1 = "(= " + w.from + " " + w.upto + ")";
    return {define(i64, "(ite " + empty1 + " " + w.from2 + " " + w.from + ")"),
            define(i64, "(ite " + empty1 + " " + w.upto2 + " " + w.upto + ")")};
  }

  void proveMemoryFrame(Operation *ret, State &state) {
    ArrayRef<ArgConvention> conventions =
        fn.getFuncTypeGenerator().getArgConventions();
    Sort i64{false, 64, true};
    std::string zero = bvConst(0, 64);
    for (const ClausePlace &place : memoryClauses(fn).places) {
      if (auto formal = dyn_cast<BlockArgument>(place.formal))
        if (formal.getArgNumber() < conventions.size() &&
            (conventions[formal.getArgNumber()] == ArgConvention::OwnedMem ||
             isDeinitArgument(conventions[formal.getArgNumber()]) ||
             isOwnedRegisterArgument(conventions[formal.getArgNumber()])))
          continue;
      MaybeTerm pointer = clausePointer(place.formal, place.path, state);
      if (!pointer)
        continue;
      auto it = pointerBases.find(*pointer);
      if (it == pointerBases.end() || !it->second.storage.empty())
        continue;
      const Allocation &a = it->second;
      if (std::string contiguous = contiguousOf(a, state); contiguous != "true")
        checkClaim(ret->getLoc(), displayName(fn),
                   "that the elements of " + placeName(place) +
                       " left initialized are contiguous",
                   contiguous, state);
      if (!hulls.count(a.base))
        continue;
      std::string outside = load(slot(a, "/outside"), state, i64);
      if (outside != zero)
        checkClaim(ret->getLoc(), displayName(fn),
                   "that only elements of " + placeName(place) +
                       " its preconditions name are written or destroyed",
                   define({true, 1, false}, "(= " + outside + " " + zero + ")"),
                   state);
    }
  }

  /// After a call to a function whose clauses name places of its
  /// operands (or its result): the memory behind each is in a state its
  /// postconditions describe (assumed after this), unknown otherwise. A
  /// place named only by the callee's struct invariant is followed where
  /// it was tracked before the call (in a method of the struct), not
  /// where the caller never looked at the memory.
  void retrackClausePlaces(LIT::CallOp call, LIT::FnOp callee, State &before,
                           ArrayRef<ClauseRange> ranges, State &state) {
    const MemoryClauses &declared = memoryClauses(callee);
    if (declared.places.empty())
      return;
    Block &entry = callee.getFunctionBody().front();
    for (const ClausePlace &place : declared.places) {
      Value actual;
      if (auto formal = dyn_cast<BlockArgument>(place.formal)) {
        if (formal.getOwner() != &entry ||
            formal.getArgNumber() >= call.getNumOperands())
          continue;
        // Through an immutable reference (`capacity(self)`) the callee
        // changes nothing of the memory.
        if (auto ref = dyn_cast<LIT::RefType>(formal.getType());
            ref && ref.isMutableKnown(false))
          continue;
        actual = call.getOperands()[formal.getArgNumber()];
      } else if (isNamedResult(callee, place.formal) &&
                 call->getNumResults() == 1) {
        actual = call->getResult(0);
      } else {
        continue;
      }
      MaybeTerm now = clausePointer(actual, place.path, state);
      if (!now)
        continue;
      auto it = pointerBases.find(*now);
      if (it != pointerBases.end()) {
        if (it->second.storage.empty())
          frameOfCall(call, callee, it->second, declared.allocated, before,
                      ranges, state);
        continue;
      }
      // The pointer the operand held before the call, where the call
      // left it unknown (`self._storage` of a `mut self`).
      MaybeTerm was = isa<LIT::RefType>(actual.getType())
                          ? clausePointer(actual, place.path, before)
                          : std::nullopt;
      bool tracked =
          was && pointerBases.count(*was) && pointerBases[*was].storage.empty();
      if (place.invariantOnly && !tracked)
        continue;
      Value root = actual;
      if (isa<LIT::RefType>(actual.getType()))
        if (std::optional<Loc> loc = placeOf(actual))
          root = loc->root;
      trackPointer(*now, root, /*alive=*/!tracked || declared.allocated, state);
      if (tracked && !declared.allocated)
        store(slot(pointerBases[*now], "/alive"), state,
              load(slot(pointerBases[*was], "/alive"), before,
                   Sort{true, 1, false}));
    }
  }

  /// After a call to a function whose clauses name the memory behind `a`
  /// (and that leaves it where it was): the callee was handed it with no
  /// element astray (its clauses are read so), and leaves it so. It
  /// touched no element outside the hull of the ranges its preconditions
  /// name (`proveMemoryFrame`), so what lay outside is as it was: the
  /// window after, `[from', upto')`, keeps what was initialized outside
  /// the hull and stays within what was initialized or named. With no
  /// range named, nothing changes.
  void frameOfCall(LIT::CallOp call, LIT::FnOp callee, const Allocation &a,
                   bool allocated, State &before, ArrayRef<ClauseRange> ranges,
                   State &state) {
    Sort i64{false, 64, true};
    std::string zero = bvConst(0, 64);
    if (std::string contiguous = contiguousOf(a, before); contiguous != "true")
      checkClaim(call.getLoc(), displayName(callee),
                 "that the initialized elements of the memory handed over "
                 "are contiguous",
                 contiguous, state);
    auto [from0, upto0] = theWindow(a, before);
    Sort handle{false, 64, false};
    std::string values0 = load(slot(a, "/valv"), before, handle);
    unknownMemoryState(a, allocated, state);
    std::string from = load(slot(a, "/from"), state, i64);
    std::string upto = load(slot(a, "/upto"), state, i64);
    std::string values = load(slot(a, "/valv"), state, handle);
    std::optional<std::pair<std::string, std::string>> hull =
        hullOf(a.base, ranges);
    if (!hull) {
      facts.push_back("(= " + from + " " + from0 + ")");
      facts.push_back("(= " + upto + " " + upto0 + ")");
      facts.push_back("(= " + values + " " + values0 + ")");
      return;
    }
    const std::string &lo = hull->first, &hi = hull->second;
    // The values outside the hull are kept.
    facts.push_back("(forall ((x (_ BitVec 64))) (! (=> (not (and (bvsle " +
                    lo + " x) (bvslt x " + hi + "))) (= " + hvOf(values, "x") +
                    " " + hvOf(values0, "x") + ")) :pattern ((hv " + values +
                    " x))))");
    std::string empty = "(= " + from + " " + upto + ")";
    std::string minFrom =
        "(ite (bvslt " + from0 + " " + lo + ") " + from0 + " " + lo + ")";
    std::string maxUpto =
        "(ite (bvsgt " + upto0 + " " + hi + ") " + upto0 + " " + hi + ")";
    std::string belowHull =
        "(ite (bvslt " + upto0 + " " + lo + ") " + upto0 + " " + lo + ")";
    std::string aboveHull =
        "(ite (bvsgt " + from0 + " " + hi + ") " + from0 + " " + hi + ")";
    // Nothing was initialized below the window and the hull, or at or
    // above both: still nothing.
    facts.push_back("(or " + empty + " (bvsle " + minFrom + " " + from + "))");
    facts.push_back("(or " + empty + " (bvsle " + upto + " " + maxUpto + "))");
    // What was initialized below the hull, or above it, still is.
    facts.push_back("(=> (bvslt " + from0 + " " + belowHull + ") (and (bvsle " +
                    from + " " + from0 + ") (bvsle " + belowHull + " " + upto +
                    ")))");
    facts.push_back("(=> (bvslt " + aboveHull + " " + upto0 + ") (and (bvsle " +
                    from + " " + aboveHull + ") (bvsle " + upto0 + " " + upto +
                    ")))");
  }

  /// At `free` or `dealloc` of memory whose elements have a destructor to
  /// run: every element must have been destroyed or moved out.
  void checkDestroyed(Location at, StringRef callee, const Allocation &a,
                      Type element, State &state) {
    if (!a.storage.empty() || a.stack || !needsDestroy(element))
      return;
    checkClaim(at, callee,
               "that every element the pointer points into was destroyed "
               "or moved out",
               destroyedOf(a, state), state);
  }

  /// Whether values of `type` have a destructor that does something: a
  /// struct whose `__deinit__` is written out (not synthesized), or one
  /// with a field of such a type. A type that cannot be looked at (a
  /// parameter) is taken to have one.
  bool needsDestroy(Type type, unsigned depth = 0) {
    if (!type)
      return true; // Not resolved: as unknown.
    auto st = structTypeOf(type);
    if (!st)
      return false; // A builtin (`!pop.simd`, a raw pointer).
    auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
        symbols.lookupSymbolIn(module, st.getSymbol()));
    if (!decl)
      return true;
    if (decl.isRegisterPassableTrivial())
      return false;
    for (auto fn : decl.getBody()->getOps<LIT::FnOp>()) {
      std::optional<StringRef> name = fn.getSymName();
      if (name &&
          (name->starts_with("__deinit__(") || name->starts_with("__del__(")) &&
          !fn.isSynthetic())
        return true;
    }
    if (depth >= 6)
      return true;
    for (Region &region : decl->getRegions())
      for (Block &block : region)
        for (auto field : block.getOps<LIT::StructFieldOp>()) {
          Type fieldType = field.getType();
          if (structTypeOf(fieldType)
                  ? needsDestroy(fieldType, depth + 1)
                  : StringRef(printed(fieldType)).contains("param.decl.ref"))
            return true;
        }
    return false;
  }

  /// Whether moving a value of `type` may give another value: a struct
  /// whose move constructor is written out (one that counts its moves), or
  /// one that holds such a type, in a field or among its parameters (the
  /// elements of an `Array`). Assumption: those of the standard library
  /// and of `layout` keep the value, but for what their elements' moves do;
  /// the collections on the heap move their pointer only.
  bool changedByMove(Type type) {
    return hasWrittenOut(type, {"__init__(move:"}, /*onHeap=*/false);
  }

  /// Whether copying, moving or destroying a value of `type` may run code
  /// from outside the standard library.
  bool runsOwnCode(Type type) {
    return hasWrittenOut(type,
                         {"__init__(move:", "__init__(copy:", "__deinit__("},
                         /*onHeap=*/true);
  }

  /// Whether the struct `type`, or one it holds, has one of `methods`
  /// written out: not synthesized, nor the standard library's or
  /// `layout`'s. With `onHeap`, also one of the elements of a collection
  /// that keeps them behind a pointer.
  bool hasWrittenOut(Type type, ArrayRef<StringRef> methods, bool onHeap,
                     unsigned depth = 0) {
    auto st = type ? structTypeOf(type) : LIT::StructType();
    if (!st)
      return false; // A builtin, or a parameter, whose value is opaque.
    auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
        symbols.lookupSymbolIn(module, st.getSymbol()));
    if (!decl || decl.isRegisterPassableTrivial())
      return false;
    if (depth >= 6)
      return true;
    std::string name = printed(st);
    StringRef path(name);
    bool library = path.consume_front("!lit.struct<@std::@");
    // What these refer to is not theirs.
    if (path.starts_with("memory::@pointer::@Pointer<") ||
        path.starts_with("collections::@span::@Span<"))
      return false;
    if (!onHeap)
      for (const char *heap :
           {"collections::@list::@List<", "collections::@deque::@Deque<",
            "collections::@dict::@Dict<", "collections::@set::@Set<",
            "collections::@linked_list::@LinkedList<",
            "memory::@owned_pointer::@OwnedPointer<",
            "memory::@arc_pointer::@ArcPointer<"})
        if (path.starts_with(heap))
          return false;
    // (A tuple's are in a list.)
    bool has = false;
    for (TypedAttr param : st.getParamValues())
      unwrapValue(resolveParam(param)).walk([&](LIT::StructType inner) {
        has = has || hasWrittenOut(inner, methods, onHeap, depth + 1);
        return has ? WalkResult::interrupt() : WalkResult::skip();
      });
    if (has)
      return true;
    if (library || path.starts_with("!lit.struct<@layout::"))
      return false;
    for (auto fn : decl.getBody()->getOps<LIT::FnOp>())
      if (std::optional<StringRef> method = fn.getSymName();
          method && !fn.isSynthetic() &&
          llvm::any_of(methods,
                       [&](StringRef m) { return method->starts_with(m); }))
        return true;
    for (auto field : decl.getBody()->getOps<LIT::StructFieldOp>())
      if (hasWrittenOut(field.getType(), methods, onHeap, depth + 1))
        return true;
    return false;
  }

  /// The type parameter `index` of a struct type (`T` of `Pointer`, at 2;
  /// of `Allocation`, at 0), if it resolves to a type.
  Type typeParamOf(Type type, unsigned index) {
    auto st = structTypeOf(type);
    if (!st || st.getParamValues().size() <= index)
      return {};
    auto param = dyn_cast<TypeParamAttr>(
        unwrapValue(resolveParam(st.getParamValues()[index])));
    return param ? param.getTypeValue() : Type();
  }

  /// The allocation a pointer value (or the pointer a reference holds)
  /// points into, if this function allocated it or took it from a list.
  std::optional<Allocation> allocationOf(Value pointer, State &state) {
    std::string t = isa<LIT::RefType>(pointer.getType())
                        ? valueThrough(pointer, state)
                        : term(pointer, state);
    auto it = pointerBases.find(t);
    if (it == pointerBases.end())
      return std::nullopt;
    return it->second;
  }

  /// An `Indexer` operand (`p[unsafe_offset=i]`, `p + 2`): an `Int`, by
  /// value or by reference, or a literal, whose value is in its type.
  MaybeTerm indexOperand(Value v, State &state) {
    static llvm::Regex literalRe("int_literal (-?[0-9]+)|"
                                 "#pop<int_literal (-?[0-9]+)>");
    auto literal = [&](Type type) -> MaybeTerm {
      SmallVector<StringRef> m;
      int64_t n;
      if (literalRe.match(printed(type), &m) &&
          !(m[1].empty() ? m[2] : m[1]).getAsInteger(10, n))
        return bvConst(n, 64);
      return std::nullopt;
    };
    if (auto ref = dyn_cast<LIT::RefType>(v.getType()))
      return isInt(ref.getElementType()) ? MaybeTerm(valueThrough(v, state))
                                         : literal(ref.getElementType());
    Sort sort = sortOf(v.getType());
    if (!sort.isBool && sort.width == 64 &&
        !StringRef(printed(v.getType())).contains("IntLiteral"))
      return term(v, state);
    return literal(v.getType());
  }

  /// An `Allocation`, `ManagedAllocation` or `ThinAllocation`.
  static bool isAllocationHandle(Type type) {
    std::string t = printed(type);
    return t.starts_with("!lit.struct<@std::@memory::@alloc::@Allocation<") ||
           t.starts_with(
               "!lit.struct<@std::@memory::@alloc::@ManagedAllocation<") ||
           t.starts_with("!lit.struct<@std::@memory::@alloc::@ThinAllocation<");
  }

  static bool isPointerType(Type type) {
    return StringRef(printed(type))
        .starts_with("!lit.struct<@std::@memory::@pointer::@Pointer<");
  }

  /// The pointee `ref` refers to, through rebinding, immutable views and
  /// upcasts of it.
  std::optional<Allocation> pointeeOf(Value ref, bool throughFields = false) {
    while (true) {
      if (auto it = pointeeRefs.find(ref); it != pointeeRefs.end())
        return it->second;
      Operation *def = ref.getDefiningOp();
      // With `throughFields`, also the element a field of which `ref` is
      // (`p[i].count`): what is read of it is read of the element.
      if (!def || !(isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp>(def) ||
                    (throughFields && isa<LIT::RefStructGEROp>(def))))
        return std::nullopt;
      ref = def->getOperand(0);
    }
  }

  /// The number of elements of a `SIMD` type (1 for anything else).
  static int64_t simdWidth(Type type) {
    std::string text = printed(type);
    StringRef t(text);
    if (!t.starts_with("!lit.struct<@std::@simd::@SIMD<"))
      return 1;
    t = t.drop_until([](char c) { return c == 'L'; }); // `SIMDLength`
    static llvm::Regex widthRe("\\{([0-9]+)\\}|_mlir_value = ([0-9]+)\\}");
    SmallVector<StringRef> m;
    int64_t n;
    if (widthRe.match(t, &m) &&
        !(m[1].empty() ? m[2] : m[1]).getAsInteger(10, n))
      return n;
    return 1;
  }

  void checkClaim(Location at, StringRef callee, StringRef claim,
                  const std::string &cond, State &state) {
    if (inContract)
      return;
    Obligation ob{state.pc, cond, at, at, callee.str()};
    ob.claim = claim.str();
    noteCondition(cond);
    addObligation(ob);
  }

  void checkAlive(Location at, StringRef callee, const Allocation &a,
                  State &state) {
    checkClaim(at, callee,
               a.storage.empty()
                   ? "that the memory the pointer points into has not been "
                     "freed"
                   : "that the list the pointer points into has not been "
                     "reallocated since 'unsafe_ptr()'",
               aliveOf(a, state), state);
  }

  void checkInitialized(Location at, StringRef callee, const Allocation &a,
                        const std::string &offset, int64_t width,
                        State &state) {
    if (!a.storage.empty())
      return;
    checkClaim(at, callee, "that the element read is initialized",
               initializedRange(a, offset, width, state), state);
  }

  /// A call about an allocation of this function: `p[]`,
  /// `p[unsafe_offset=i]`, `load`, `store`, `unsafe_write`, `take_pointee`,
  /// `free`, ... check that the memory is allocated (and what they read
  /// initialized) and record what they write or free. Any other function
  /// handed such a pointer may initialize all of it (which is then as much
  /// as is known). A list method that may reallocate retires the pointers
  /// taken from the list.
  void checkPointerCall(LIT::CallOp call, const CalleeName &name,
                        LIT::FnOp contract, State &state) {
    StringRef path = name.path;
    ValueRange ops = call.getOperands();
    Location at = call.getLoc();
    Sort i64{false, 64, true};
    if (path.consume_front("std::collections::list::List::")) {
      for (const char *method :
           {"append(", "insert(", "extend(", "extend[", "reserve(", "resize(",
            "resize[", "__iadd__(", "shrink(", "_realloc(", "steal_data(",
            "__deinit__("})
        if (path.starts_with(method) && !ops.empty())
          if (std::optional<Loc> self = placeOf(ops[0]);
              self && (state.storage.count(*self) || entryStorage.count(*self)))
            state.storage[*self] = declare({false, 64, false}, "sv");
      return;
    }
    // `MaybeUninit` methods on an element: a write initializes it, a
    // read or a move out needs it initialized (and a move out or a
    // destruction leaves it uninitialized).
    if (path.consume_front("std::memory::maybe_uninit::MaybeUninit::")) {
      std::optional<Allocation> pointee =
          ops.empty() ? std::nullopt : pointeeOf(ops[0]);
      if (!pointee)
        return;
      if (path.starts_with("unsafe_write(")) {
        checkAlive(at, "MaybeUninit.unsafe_write", *pointee, state);
        markInitialized(*pointee, pointee->offset, true, state);
      } else if (path.starts_with("unsafe_assume_init(") ||
                 path.starts_with("unsafe_deinit(")) {
        std::string callee = path.starts_with("unsafe_deinit(")
                                 ? "MaybeUninit.unsafe_deinit"
                                 : "MaybeUninit.unsafe_assume_init";
        checkAlive(at, callee, *pointee, state);
        checkInitialized(at, callee, *pointee, pointee->offset, 1, state);
        // `deinit self` (`$)`) moves the value out; `ref self` reads it.
        if (path.contains("$)"))
          markInitialized(*pointee, pointee->offset, false, state);
      }
      return;
    }
    // `unsafe_uninit_move_n(dest, src, count)` and `unsafe_uninit_copy_n`
    // of memory this function tracks: the `count` elements at `src` must
    // be initialized; they are then at `dest`, and moved, no longer at
    // `src` (of the same memory, the elements of `src` not under `dest`:
    // a shift leaves a window at the other end).
    if ((path.starts_with("std::memory::memory::unsafe_uninit_move_n[") ||
         path.starts_with("std::memory::memory::unsafe_uninit_copy_n[")) &&
        ops.size() == 3 && !inContract) {
      std::optional<Allocation> dest = allocationOf(ops[0], state);
      std::optional<Allocation> src = allocationOf(ops[1], state);
      MaybeTerm count = indexOperand(ops[2], state);
      if (dest && src && count && dest->storage.empty() &&
          src->storage.empty()) {
        bool move = path.contains("move_n");
        StringRef callee =
            move ? "unsafe_uninit_move_n" : "unsafe_uninit_copy_n";
        checkAlive(at, callee, *src, state);
        checkAlive(at, callee, *dest, state);
        checkClaim(
            at, callee,
            move ? "that the elements moved are initialized"
                 : "that the elements copied are initialized",
            initializedWindow(*src, bvConst(0, 64), *count, false, state),
            state);
        std::string values =
            load(slot(*src, "/valv"), state, Sort{false, 64, false});
        if (move)
          markRange(*src, src->offset, *count, false, state);
        markRange(*dest, dest->offset, *count, true, state,
                  std::make_pair(values, src->offset));
        return;
      }
    }
    if (!path.starts_with("std::memory::pointer::Pointer::"))
      for (Value operand : ops)
        if (isa<LIT::RefType>(operand.getType()))
          // A pointee reference read by the callee (`len(p[])`).
          if (std::optional<Allocation> pointee = pointeeOf(operand))
            checkInitialized(at, "Pointer.__getitem__", *pointee,
                             pointee->offset, 1, state);
    if (path.starts_with("std::builtin::"))
      return;
    // The `Allocation` family: the pointer is a field of the handle.
    auto handlePointer = [&](const char *field) -> std::optional<Allocation> {
      if (ops.empty())
        return std::nullopt;
      MaybeTerm pointer = clausePointer(ops[0], field, state);
      if (!pointer)
        return std::nullopt;
      auto it = pointerBases.find(*pointer);
      if (it == pointerBases.end())
        return std::nullopt;
      return it->second;
    };
    if (path.starts_with("std::memory::alloc::dealloc[") ||
        path.starts_with(
            "std::memory::alloc::ManagedAllocation::__deinit__(")) {
      if (std::optional<Allocation> a =
              handlePointer(path.starts_with("std::memory::alloc::dealloc[")
                                ? "/_alloc/_ptr"
                                : "/_alloc/_alloc/_ptr")) {
        checkAlive(at, "dealloc", *a, state);
        // The handle's type (a field's, `self._storage`, is not its
        // place's root's).
        Type handle = ops[0].getType();
        if (auto ref = dyn_cast<LIT::RefType>(handle))
          handle = ref.getElementType();
        checkDestroyed(at, "dealloc", *a, typeParamOf(handle, 0), state);
        store(slot(*a, "/alive"), state, "false");
      }
      return;
    }
    if (!path.consume_front("std::memory::pointer::Pointer::")) {
      // The sanitizer's annotations read nothing and write nothing; a
      // span's constructor keeps the pointer (`evalBuiltin`), and its
      // accessors hand out references to the elements
      // (`followPointerResults`), through which the elements are then
      // written or read.
      if (path.starts_with("std::collections::_asan_annotations::"))
        return;
      if (path.consume_front("std::collections::span::Span::") &&
          (path.starts_with("__init__(unsafe_ptr:") ||
           path.starts_with("_unchecked_get(") ||
           path.starts_with("_unchecked_subspan(") ||
           path.starts_with("__getitem__(") ||
           path.starts_with("__getitem__[") || path.starts_with("unsafe_ptr(")))
        return;
      // A callee whose clauses declare what it does to the memory leaves
      // it in a state they describe (`retrackClausePlaces`, after the
      // call); one handed a pointer without them may do anything.
      const MemoryClauses *declared =
          contract && !contract.getFunctionBody().empty()
              ? &memoryClauses(contract)
              : nullptr;
      for (auto [index, operand] : llvm::enumerate(ops)) {
        // A pointer, or a span over tracked memory, given by value.
        if (isa<LIT::RefType>(operand.getType()))
          continue;
        bool span = !isPointerType(operand.getType());
        MaybeTerm pointer = span ? trackedPointerOf(operand, state)
                                 : MaybeTerm(term(operand, state));
        if (!pointer)
          continue;
        if (declared && llvm::any_of(declared->places, [&](auto &place) {
              auto formal = dyn_cast<BlockArgument>(place.formal);
              return formal && formal.getArgNumber() == index &&
                     place.path == (span ? "/_data" : "");
            }))
          continue;
        auto found = pointerBases.find(*pointer);
        std::optional<Allocation> a = found == pointerBases.end()
                                          ? std::nullopt
                                          : std::optional(found->second);
        if (a && a->storage.empty()) {
          Loc handed = slot(*a, "/handed");
          noteCondition(
              define({true, 1, false}, "(= " + load(handed, state, i64) + " " +
                                           bvConst(0, 64) + ")"));
          std::string extent = define(i64, extentOf(a->base));
          store(slot(*a, "/from"), state, bvConst(0, 64));
          store(slot(*a, "/upto"), state, extent);
          store(slot(*a, "/from2"), state, extent);
          store(slot(*a, "/upto2"), state, extent);
          store(slot(*a, "/valv"), state, declare({false, 64, false}, "vv"));
          store(handed, state, bvConst(1, 64));
        }
      }
      return;
    }
    if (ops.empty())
      return;
    std::optional<Allocation> a = allocationOf(ops[0], state);
    if (!a)
      return;
    // The offset of the element operand `index` names, from the start of
    // the memory; the pointer's own if there is none.
    auto offsetAt = [&](unsigned index) -> MaybeTerm {
      if (ops.size() <= index)
        return a->offset;
      MaybeTerm k = indexOperand(ops[index], state);
      if (!k)
        return std::nullopt;
      return define(i64, "(bvadd " + a->offset + " " + *k + ")");
    };
    auto mark = [&](const std::string &offset, int64_t width, bool init) {
      if (width > 16)
        return;
      for (int64_t k = 0; k < width; ++k)
        markInitialized(
            *a, define(i64, "(bvadd " + offset + " " + bvConst(k, 64) + ")"),
            init, state);
    };
    if (path.starts_with("__getitem__(") || path.starts_with("__getitem__[")) {
      checkAlive(at, "Pointer.__getitem__", *a, state);
    } else if (path.starts_with("unsafe_write(") ||
               path.starts_with("unsafe_write[") ||
               path.starts_with("unsafe_write_move_from")) {
      checkAlive(at, "Pointer.unsafe_write", *a, state);
      // The source of a move is left uninitialized.
      if (path.starts_with("unsafe_write_move_from") && ops.size() >= 2)
        if (std::optional<Allocation> src = allocationOf(ops[1], state);
            src && src->storage.empty()) {
          checkInitialized(at, "Pointer.unsafe_write_move_from", *src,
                           src->offset, 1, state);
          markInitialized(*src, src->offset, false, state);
        }
      mark(a->offset, 1, true);
    } else if (path.starts_with("take_pointee(") ||
               path.starts_with("unsafe_take_pointee(") ||
               path.starts_with("unsafe_deinit_pointee(") ||
               path.starts_with("unsafe_deinit_pointee_with(")) {
      std::string callee = path.contains("deinit")
                               ? "Pointer.unsafe_deinit_pointee"
                               : "Pointer.take_pointee";
      checkAlive(at, callee, *a, state);
      checkInitialized(at, callee, *a, a->offset, 1, state);
      mark(a->offset, 1, false);
    } else if (path.starts_with("free(") || path.starts_with("free[") ||
               path.starts_with("unsafe_free(") ||
               path.starts_with("unsafe_free[")) {
      if (a->stack) {
        checkClaim(at, "Pointer.free",
                   "that the memory the pointer points into was allocated "
                   "on the heap",
                   "false", state);
        return;
      }
      checkAlive(at, "Pointer.free", *a, state);
      checkDestroyed(at, "Pointer.free", *a, typeParamOf(ops[0].getType(), 2),
                     state);
      if (a->storage.empty())
        store(slot(*a, "/alive"), state, "false");
    } else if (path.starts_with("load[") || path.starts_with("unsafe_load[")) {
      std::string callee =
          path.starts_with("load[") ? "Pointer.load" : "Pointer.unsafe_load";
      checkAlive(at, callee, *a, state);
      if (MaybeTerm offset = offsetAt(1); offset && call->getNumResults() == 1)
        checkInitialized(at, callee, *a, *offset,
                         simdWidth(call->getResult(0).getType()), state);
    } else if (path.starts_with("store[") ||
               path.starts_with("unsafe_store[")) {
      checkAlive(at,
                 path.starts_with("store[") ? "Pointer.store"
                                            : "Pointer.unsafe_store",
                 *a, state);
      if (MaybeTerm offset = offsetAt(ops.size() == 3 ? 1 : 99))
        mark(*offset, simdWidth(ops.back().getType()), true);
    } else if (path.starts_with("swap_pointees[")) {
      checkAlive(at, "Pointer.swap_pointees", *a, state);
    }
  }

  /// After a call: the allocation a result points into (`unsafe_alloc`, a
  /// pointer moved by `p + k` or `p.unsafe_offset(k)`) and the pointee a
  /// reference it returns refers to (`p[]`, `p[unsafe_offset=i]`).
  void followPointerResults(LIT::CallOp call, const CalleeName &name,
                            State &before, State &state) {
    StringRef path = name.path;
    ValueRange ops = call.getOperands();
    if (call->getNumResults() != 1)
      return;
    Value result = call->getResult(0);
    Sort i64{false, 64, true}, handle{false, 64, false};
    // New memory: `unsafe_alloc`, `alloc` (a pointer, or an `Allocation`
    // whose pointer is a field, as long as its layout) and
    // `stack_allocation`.
    auto allocated = [&](const std::string &pointer, bool stack) {
      Loc place{result, ""};
      std::string version = declare(handle, "iv");
      storeFields(place, state,
                  {{"/alive", "true"},
                   {"/from", bvConst(0, 64)},
                   {"/upto", bvConst(0, 64)},
                   {"/from2", bvConst(0, 64)},
                   {"/upto2", bvConst(0, 64)},
                   {"/stray", bvConst(0, 64)},
                   {"/handed", bvConst(0, 64)},
                   {"/initv", version},
                   {"/valv", declare(handle, "vv")}});
      pointerBases[pointer] = {place,   bvConst(0, 64), "",
                               pointer, stack,          version};
      allocationPlaces.push_back(place);
    };
    if (path.starts_with("std::memory::alloc::unsafe_alloc[") ||
        (path.starts_with("std::memory::alloc::alloc[") &&
         isPointerType(result.getType()))) {
      allocated(term(result, state), false);
      return;
    }
    if (path.starts_with("std::memory::stack_allocation::stack_allocation[")) {
      allocated(term(result, state), true);
      return;
    }
    if (path.starts_with("std::memory::alloc::alloc[") && ops.size() == 1) {
      std::string r = term(result, state);
      std::string pointer = fieldOf(r, "/_alloc/_ptr", handle);
      std::string n = fieldOf(term(ops[0], state), "/_length", i64);
      // (More elements than an extent counts have no size: no more memory
      // could be allocated.)
      facts.push_back("(or (bvsgt " + n + " " +
                      bvConst((int64_t(1) << 62) - 1, 64) + ") (= " +
                      extentOf(pointer) + " " + n + "))");
      fieldValues[{r, "/_layout/_length"}] = n;
      allocated(pointer, false);
      return;
    }
    // `Layout(length=n)`: its length; a copy or move keeps it.
    if (path.starts_with("std::memory::alloc::Layout::__init__(") &&
        ops.size() == 1) {
      std::string n = isa<LIT::RefType>(ops[0].getType())
                          ? valueThrough(ops[0], state)
                          : term(ops[0], state);
      if (path.contains("(copy:") || path.contains("(move:"))
        n = fieldOf(n, "/_length", i64);
      if (!sortOfTerm(n).isBool && sortOfTerm(n).width == 64)
        fieldValues[{term(result, state), "/_length"}] = n;
      return;
    }
    if (path.starts_with("std::memory::alloc::Layout::single(")) {
      fieldValues[{term(result, state), "/_length"}] = bvConst(1, 64);
      return;
    }
    // The handle's pointer, through the handles made from it.
    auto fieldBefore = [&](const char *field) -> MaybeTerm {
      if (ops.empty())
        return std::nullopt;
      return clausePointer(ops[0], field, before);
    };
    if (path.starts_with("std::memory::alloc::Allocation::into_managed(")) {
      if (MaybeTerm pointer = fieldBefore("/_alloc/_ptr"))
        fieldValues[{term(result, state), "/_alloc/_alloc/_ptr"}] = *pointer;
      return;
    }
    if (path.starts_with("std::memory::alloc::Allocation::into_thin(")) {
      if (MaybeTerm pointer = fieldBefore("/_alloc/_ptr"))
        fieldValues[{term(result, state), "/_ptr"}] = *pointer;
      return;
    }
    if (path.starts_with("std::memory::alloc::Allocation::unsafe_leak(") ||
        path.starts_with("std::memory::alloc::ThinAllocation::unsafe_leak(") ||
        path.starts_with("std::memory::alloc::ThinAllocation::unsafe_ptr[") ||
        path.starts_with(
            "std::memory::alloc::ManagedAllocation::unsafe_ptr[")) {
      const char *field = path.contains("Managed") ? "/_alloc/_alloc/_ptr"
                          : path.contains("Thin")  ? "/_ptr"
                                                   : "/_alloc/_ptr";
      if (MaybeTerm pointer = fieldBefore(field))
        values[result] = *pointer;
      return;
    }
    // A dangling pointer: memory that is not allocated, of no extent.
    if (path.starts_with("std::memory::pointer::Pointer::unsafe_dangling(")) {
      std::string pointer = term(result, state);
      allocated(pointer, false);
      store(Loc{result, "/alive"}, state, "false");
      facts.push_back("(= " + extentOf(pointer) + " " + bvConst(0, 64) + ")");
      return;
    }
    // A thin handle built from a pointer, and the allocation it is given
    // a layout with.
    if (path.starts_with(
            "std::memory::alloc::ThinAllocation::__init__(unsafe_owned_ptr:") &&
        ops.size() == 1 && !isa<LIT::RefType>(ops[0].getType())) {
      fieldValues[{term(result, state), "/_ptr"}] = term(ops[0], state);
      return;
    }
    if (path.starts_with(
            "std::memory::alloc::ThinAllocation::unsafe_with_layout[") &&
        ops.size() == 2 && !isa<LIT::RefType>(ops[1].getType())) {
      std::string r = term(result, state);
      if (MaybeTerm pointer = fieldBefore("/_ptr"))
        fieldValues[{r, "/_alloc/_ptr"}] = *pointer;
      fieldValues[{r, "/_layout/_length"}] =
          fieldOf(term(ops[1], state), "/_length", i64);
      return;
    }
    // An element of a span over tracked memory (`s[i]`, a reference).
    if ((path.starts_with("std::collections::span::Span::_unchecked_get(") ||
         path.starts_with("std::collections::span::Span::__getitem__(") ||
         path.starts_with("std::collections::span::Span::__getitem__[")) &&
        ops.size() == 2 && isa<LIT::RefType>(result.getType())) {
      if (MaybeTerm data = trackedPointerOf(ops[0], state)) {
        const Allocation &span = pointerBases[*data];
        if (MaybeTerm k = indexOperand(ops[1], state)) {
          Allocation at = span;
          at.offset = define(i64, "(bvadd " + span.offset + " " + *k + ")");
          pointeeRefs[result] = at;
        }
      }
      return;
    }
    // `MaybeUninit.unsafe_ptr()` of an element: a pointer to it.
    if (path.starts_with(
            "std::memory::maybe_uninit::MaybeUninit::unsafe_ptr[") &&
        ops.size() == 1) {
      if (std::optional<Allocation> pointee = pointeeOf(ops[0]))
        pointerBases[term(result, state)] = *pointee;
      return;
    }
    if (!path.consume_front("std::memory::pointer::Pointer::") || ops.empty())
      return;
    std::optional<Allocation> a = allocationOf(ops[0], state);
    if (!a)
      return;
    auto moved = [&](Value index) -> std::optional<Allocation> {
      MaybeTerm k = indexOperand(index, state);
      if (!k)
        return std::nullopt;
      Allocation at = *a;
      at.offset = define(i64, "(bvadd " + a->offset + " " + *k + ")");
      return at;
    };
    if ((path.starts_with("unsafe_offset(") ||
         path.starts_with("unsafe_offset[")) &&
        ops.size() == 2) {
      if (std::optional<Allocation> at = moved(ops[1]))
        pointerBases[term(result, state)] = *at;
    } else if ((path.starts_with("bitcast[") ||
                path.starts_with("unsafe_bitcast[")) &&
               ops.size() == 1) {
      // The same memory (elements of the same size: `MaybeUninit[T]`).
      pointerBases[term(result, state)] = *a;
    } else if (path.starts_with("__getitem__(") && ops.size() == 1) {
      pointeeRefs[result] = *a;
    } else if ((path.starts_with("__getitem__(") ||
                path.starts_with("__getitem__[")) &&
               ops.size() == 2) {
      if (std::optional<Allocation> at = moved(ops[1]))
        pointeeRefs[result] = *at;
    }
  }

  /// Whether code may change the state of this function's allocations: a
  /// write through a pointee reference, a pointer method that writes, frees
  /// or moves out, an allocation, or another function handed a pointer.
  bool mayTouchAllocations(Operation *root) {
    bool touches = false;
    root->walk([&](Operation *op) {
      if (touches)
        return;
      if (Value dest = writtenRef(op)) {
        if (auto call = dest.getDefiningOp<LIT::CallOp>())
          if (std::optional<CalleeName> n = calleeName(call.getCallee());
              n && StringRef(n->path).starts_with(
                       "std::memory::pointer::Pointer::__getitem__"))
            touches = true;
        return;
      }
      auto call = dyn_cast<LIT::CallOp>(op);
      if (!call)
        return;
      std::optional<CalleeName> n = calleeName(call.getCallee());
      StringRef path = n ? StringRef(n->path) : StringRef();
      if (path.starts_with("std::memory::alloc::") ||
          path.starts_with("std::memory::stack_allocation::")) {
        touches = true;
        return;
      }
      if (path.starts_with("std::builtin::"))
        return;
      if (path.consume_front("std::memory::pointer::Pointer::")) {
        for (const char *writer : {"unsafe_write", "store", "take_pointee",
                                   "deinit_pointee", "free", "swap_pointees"})
          if (path.contains(writer))
            touches = true;
        return;
      }
      for (Value operand : call.getOperands())
        if (!isa<LIT::RefType>(operand.getType()) &&
            isPointerType(operand.getType()))
          touches = true;
    });
    return touches;
  }

  /// Whether `root` hands a pointer by value to a function other than
  /// the pointer's own methods.
  bool handsPointersIn(Operation *root) {
    bool hands = false;
    root->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> n = calleeName(call.getCallee());
      StringRef path = n ? StringRef(n->path) : StringRef();
      if (path.starts_with("std::memory::pointer::Pointer::") ||
          path.starts_with("std::builtin::"))
        return;
      for (Value operand : call.getOperands())
        if (!isa<LIT::RefType>(operand.getType()) &&
            isPointerType(operand.getType()))
          hands = true;
    });
    return hands;
  }

  /// Whether `root` destroys or moves out an element through a pointer.
  bool destroysIn(Operation *root) {
    bool destroys = false;
    root->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> n = calleeName(call.getCallee());
      if (!n)
        return;
      StringRef path(n->path);
      if (path.starts_with("std::memory::memory::unsafe_uninit_move_n[") ||
          (path.consume_front("std::memory::pointer::Pointer::") &&
           (path.contains("take_pointee") || path.contains("deinit_pointee") ||
            path.contains("swap_pointees") ||
            path.starts_with("unsafe_write_move_from"))))
        destroys = true;
    });
    return destroys;
  }

  /// Whether `root` writes an element through a pointer: by its writing
  /// methods, or by a store through the reference `__getitem__` returns.
  bool writesElementsIn(Operation *root) {
    bool writes = false;
    root->walk([&](Operation *op) {
      if (auto call = dyn_cast<LIT::CallOp>(op)) {
        std::optional<CalleeName> n = calleeName(call.getCallee());
        if (!n)
          return;
        StringRef path(n->path);
        if (path.starts_with("std::memory::memory::unsafe_uninit_move_n[") ||
            path.starts_with("std::memory::memory::unsafe_uninit_copy_n[") ||
            (path.consume_front("std::memory::pointer::Pointer::") &&
             (path.contains("unsafe_write") || path.starts_with("store") ||
              path.starts_with("unsafe_store") ||
              path.contains("swap_pointees"))))
          writes = true;
        return;
      }
      if (Value dest = writtenRef(op)) {
        while (Operation *def = dest.getDefiningOp()) {
          if (auto call = dyn_cast<LIT::CallOp>(def)) {
            std::optional<CalleeName> n = calleeName(call.getCallee());
            if (n && StringRef(n->path).starts_with(
                         "std::memory::pointer::Pointer::__getitem__"))
              writes = true;
            return;
          }
          if (!isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp>(def))
            return;
          dest = def->getOperand(0);
        }
      }
    });
    return writes;
  }

  bool freesIn(Operation *root) {
    bool frees = false;
    root->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> n = calleeName(call.getCallee());
      if (!n)
        return;
      StringRef path(n->path);
      if ((path.consume_front("std::memory::pointer::Pointer::") &&
           path.contains("free")) ||
          path.starts_with("std::memory::alloc::dealloc[") ||
          path.starts_with(
              "std::memory::alloc::ManagedAllocation::__deinit__("))
        frees = true;
    });
    return frees;
  }

  bool reallocatesIn(Operation *root, const Loc &list) {
    bool reallocates = false;
    root->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> n = calleeName(call.getCallee());
      if (!n || call.getNumOperands() == 0)
        return;
      StringRef path(n->path);
      if (!path.consume_front("std::collections::list::List::"))
        return;
      for (const char *method :
           {"append(", "insert(", "extend(", "extend[", "reserve(", "resize(",
            "resize[", "__iadd__(", "shrink(", "_realloc(", "steal_data(",
            "__deinit__("})
        if (path.starts_with(method))
          if (std::optional<Loc> self = placeOf(call.getOperands()[0]);
              self && *self == list)
            reallocates = true;
    });
    return reallocates;
  }

  /// At a loop head: an allocation stays allocated unless the loop frees
  /// (the invariant search is about integers, which a flag is not); a
  /// list's storage keeps its version unless the loop may reallocate it.
  void keepAllocationState(Operation *loop, State &before, State &head) {
    bool frees = freesIn(loop), hands = handsPointersIn(loop),
         destroys = destroysIn(loop), writes = writesElementsIn(loop);
    for (const Loc &place : allocationPlaces) {
      // What the loop cannot change holds its value from before it (a
      // field of the allocation's value, where a loop before left it).
      auto keep = [&](const char *field, bool changed, Sort sort) {
        Loc loc{place.root, place.path + field};
        if (!changed && !head.env.count(loc) && before.env.count(place))
          head.env[loc] = load(loc, before, sort);
      };
      Sort i64{false, 64, true};
      keep("/alive", frees, {true, 1, false});
      // The window's start moves at a destruction (and a function handed
      // the pointer resets it); a stray element comes from a write; a
      // pointer is handed out by a call.
      keep("/from", destroys || hands || writes, i64);
      keep("/from2", destroys || hands || writes, i64);
      keep("/upto2", destroys || hands || writes, i64);
      keep("/stray", destroys || hands || writes, i64);
      keep("/valv", hands || writes, {false, 64, false});
      keep("/handed", hands, i64);
    }
    for (auto &[list, version] : before.storage)
      head.storage[list] = reallocatesIn(loop, list)
                               ? declare({false, 64, false}, "sv")
                               : version;
  }

  //===--------------------------------------------------------------------===//
  // Merging paths
  //===--------------------------------------------------------------------===//

  /// The state after paths `states` join: values are `ite`s on their path
  /// conditions. Returns a dead state if none is alive.
  State merge(ArrayRef<State> states, SmallVector<std::string> *yields = {}) {
    SmallVector<const State *> live;
    for (const State &s : states)
      if (s.alive)
        live.push_back(&s);
    State out;
    if (live.empty()) {
      out.alive = false;
      return out;
    }
    if (live.size() == 1) {
      out = *live.front();
      if (yields)
        *yields = out.yields;
      out.yields.clear();
      return out;
    }
    // With `type-invariants`: a value open on some of the paths only is
    // closed on those (each proves what it left). One open on every path
    // stays open.
    if (typeInvariants) {
      for (const State *path : live) {
        State &s = const_cast<State &>(*path);
        if (s.open.empty())
          continue;
        closeOpenIf(s, [&](const OpenValue &open) {
          std::string key = open.identity + '\x01' + open.path;
          return llvm::any_of(live, [&](const State *other) {
            return !other->open.count(key);
          });
        });
      }
    }
    for (const State *s : live)
      out.epoch = std::max(out.epoch, s->epoch);
    // The memory behind pointers: the version every path left it in, or
    // a new one in which each element known on a path holds what its path
    // left there (on a path that knows nothing of it, what that path
    // would read).
    out.heap = live.front()->heap;
    if (llvm::any_of(live,
                     [&](const State *s) { return s->heap != out.heap; })) {
      // (Read when it is asked for, `readCell`: giving every known
      // element its value at every join took 3 to 8% more time.)
      out.heap = ++heapVersions;
      auto &paths = heapJoins[out.heap];
      for (const State *s : live)
        paths.push_back({s->pc, s->heap});
    }
    // A value open on a path is open after the join.
    for (const State *s : live)
      for (auto &[key, value] : s->open)
        out.open.insert({key, value});
    std::set<Loc> places;
    for (const State *s : live)
      for (auto &[loc, _] : s->env)
        places.insert(loc);
    for (const Loc &loc : places) {
      // The sort of the place, from any path that knows its value.
      Sort sort{false, 64, false};
      for (const State *s : live)
        if (auto it = s->env.find(loc); it != s->env.end()) {
          sort = sortOfTerm(it->second);
          break;
        }
      SmallVector<std::string> vals;
      for (const State *s : live)
        vals.push_back(load(loc, const_cast<State &>(*s), sort));
      out.env[loc] = ite(live, vals, sort);
    }
    // A `ref` local refers to the same place on every path, or to none.
    for (auto &[loc, target] : live.front()->refs)
      if (llvm::all_of(live, [&](const State *s) {
            auto it = s->refs.find(loc);
            return it != s->refs.end() && it->second == target;
          }))
        out.refs[loc] = target;
    std::set<Loc> lists;
    for (const State *s : live)
      for (auto &[list, _] : s->storage)
        lists.insert(list);
    for (const Loc &list : lists) {
      SmallVector<std::string> vals;
      for (const State *s : live)
        vals.push_back(storageOf(list, const_cast<State &>(*s)));
      out.storage[list] = ite(live, vals, Sort{false, 64, false});
    }
    std::string pc = "(or";
    for (const State *s : live)
      pc += " " + s->pc;
    out.pc = define({true, 1, false}, pc + ")", "r");
    if (yields) {
      yields->clear();
      size_t n = live.front()->yields.size();
      for (size_t i = 0; i < n; ++i) {
        SmallVector<std::string> vals;
        for (const State *s : live)
          vals.push_back(i < s->yields.size() ? s->yields[i] : "");
        if (llvm::is_contained(vals, "")) {
          yields->push_back(declare(sortOfTerm(live.front()->yields[i])));
          continue;
        }
        yields->push_back(ite(live, vals, sortOfTerm(vals.front())));
      }
    }
    return out;
  }

  std::string ite(ArrayRef<const State *> live, ArrayRef<std::string> vals,
                  Sort sort) {
    if (llvm::all_equal(vals))
      return vals.front();
    std::string acc = vals.back();
    for (size_t i = vals.size() - 1; i-- > 0;)
      acc = "(ite " + live[i]->pc + " " + vals[i] + " " + acc + ")";
    return define(sort, acc);
  }

  //===--------------------------------------------------------------------===//
  // Walking
  //===--------------------------------------------------------------------===//

  /// Numbers the values of `block` and its operations (in order, with
  /// their regions) not numbered yet: the body of a callee or a closure the
  /// pass walks joins the function's order where its walk starts. Before,
  /// such values took their positions when first compared, in the order of
  /// a hash set (the roots a loop writes), so the unknowns of their places
  /// were named differently from one run to the next, which the answer
  /// cache then missed.
  void numberValues(Block &block) {
    if (!numbered.insert(&block).second)
      return;
    for (BlockArgument arg : block.getArguments())
      order.try_emplace(arg, order.size());
    for (Operation &op : block)
      op.walk<mlir::WalkOrder::PreOrder>([&](Operation *nested) {
        for (Region &region : nested->getRegions())
          for (Block &inner : region)
            for (BlockArgument arg : inner.getArguments())
              order.try_emplace(arg, order.size());
        for (Value result : nested->getResults())
          order.try_emplace(result, order.size());
      });
  }

  void walkBlock(Block &block, State &state) {
    numberValues(block);
    for (Operation &op : block) {
      if (!state.alive)
        return;
      unsigned heapBefore = state.heap;
      if (typeInvariants && !state.open.empty())
        closeBefore(&op, state);
      walkOp(&op, state);
      if (state.alive)
        noteHeap(&op, state, heapBefore);
      if (typeInvariants)
        applyTypeInvariants(&op, state);
    }
  }

  static StringRef labelOf(Operation *op) {
    if (auto label = op->getAttrOfType<StringAttr>("label"))
      return label.getValue();
    return "";
  }

  template <typename Frame>
  Frame *findFrame(SmallVectorImpl<Frame *> &frames, StringRef label) {
    for (Frame *frame : llvm::reverse(frames))
      if (label.empty() || frame->label == label)
        return frame;
    return nullptr;
  }

  /// The innermost runtime loop (`comptime` false) or `comptime for` with
  /// `label` (any, if empty).
  LoopFrame *findLoop(StringRef label, bool comptime) {
    for (LoopFrame *frame : llvm::reverse(loops))
      if (frame->comptime == comptime &&
          (label.empty() || frame->label == label))
        return frame;
    return nullptr;
  }

  void walkOp(Operation *op, State &state) {
    if (isa<RequiresOp>(op))
      return; // Assumed at entry.
    if (isa<ContractEntryOp>(op)) {
      if (!inContract)
        entryState = state;
      return;
    }
    if (auto ensures = dyn_cast<EnsuresOp>(op)) {
      if (!inContract)
        proveEnsures(ensures, state);
      return;
    }
    if (auto old = dyn_cast<OldOp>(op)) {
      evalOld(old, state);
      return;
    }
    if (auto forall = dyn_cast<ForallOp>(op)) {
      evalForall(forall, state);
      return;
    }
    if (isa<LIT::FnOp>(op))
      return; // A local closure's definition: walked where it is called.
    if (op->getName().getStringRef() == "lit.error_return") {
      if (!closureExits.empty())
        closureExits.back()->push_back(state); // Raises out of the closure.
      state.alive = false; // Raises out of the function.
      return;
    }
    // `comptime assert c`: the compiler checks `c` when it elaborates this
    // code (for each instantiation and target), so it holds from here on.
    // Nonlinear ones are not assumed (sound: assuming less): products of
    // unknown parameters in every query's path made a MAX kernel's
    // verification take 18 s instead of 3, with the same results.
    if (auto assertion = dyn_cast<ParamAssertOp>(op)) {
      // `comptime assert n == 64 or n == 128`: a parameter with a few
      // values, which the queries are asked for one by one (as for the
      // SIMD widths): with `n` a constant, quotients and remainders by it
      // are linear.
      {
        std::string unknown;
        SmallVector<int64_t> choices;
        if (finiteChoice(assertion.getCond(), unknown, choices) &&
            choices.size() >= 2 && choices.size() <= 8 &&
            !finiteDomains.count(unknown))
          finiteDomains[unknown] = choices;
      }
      std::string cond = paramTerm(assertion.getCond(), {true, 1, false});
      // A nonlinear one that only bounds values by constants (`stage_cnt <=
      // 65536`, where an instantiation computes `stage_cnt` by a division
      // of unknowns) is assumed too: it adds no product to a query that
      // does not already read the value.
      if (!nonlinear(cond) || boundsOnly(cond))
        state.pc = define({true, 1, false},
                          "(and " + state.pc + " " + cond + ")", "r");
      return;
    }
    if (isa<HLCF::ReturnOp>(op)) {
      if (!closureExits.empty()) {
        closureExits.back()->push_back(state); // Returns from the closure.
        state.alive = false;
        return;
      }
      if (refines && !inContract)
        proveTraitEnsures(op, state);
      if (!inContract)
        proveMemoryFrame(op, state);
      state.alive = false;
      return;
    }
    if (isa<HLCF::YieldOp, ContractYieldOp, LIT::TryYieldOp>(op)) {
      state.yields.clear();
      for (Value operand : op->getOperands())
        state.yields.push_back(term(operand, state));
      return;
    }
    StringRef opName = op->getName().getStringRef();
    if (opName == "hlcf.comptime.for.continue" ||
        opName == "hlcf.comptime.for.break") {
      LoopFrame *frame = findLoop("", /*comptime=*/true);
      if (!frame) {
        notAnalyzed(op, state);
        state.alive = false;
        return;
      }
      (opName.ends_with("continue") ? frame->continues : frame->breaks)
          .push_back(state);
      state.alive = false;
      return;
    }
    if (opName == "hlcf.unreachable") {
      state.alive = false;
      return;
    }
    if (opName == "hlcf.comptime.yield" || isa<LIT::AccessYieldOp>(op)) {
      state.yields.clear();
      for (Value operand : op->getOperands())
        state.yields.push_back(term(operand, state));
      return;
    }
    if (opName == "hlcf.comptime.if") {
      walkComptimeIf(op, state);
      return;
    }
    if (opName == "hlcf.comptime.for") {
      walkComptimeFor(op, state);
      return;
    }
    if (isa<HLCF::ContinueOp, HLCF::BreakOp>(op)) {
      LoopFrame *frame = findLoop(labelOf(op), /*comptime=*/false);
      if (!frame || op->getNumOperands()) {
        notAnalyzed(op, state);
        state.alive = false;
        return;
      }
      (isa<HLCF::ContinueOp>(op) ? frame->continues : frame->breaks)
          .push_back(state);
      state.alive = false;
      return;
    }
    if (isa<HLCF::MatchNextOp, HLCF::MatchCompleteOp>(op)) {
      // The nearest match with the op in one of its cases (in a match's
      // `else` region the op is an enclosing match's).
      MatchFrame *frame = nullptr;
      for (MatchFrame *candidate : llvm::reverse(matches))
        if (cast<HLCF::MatchOp>(candidate->match).containsInCaseRegion(op)) {
          frame = candidate;
          break;
        }
      if (!frame) {
        notAnalyzed(op, state);
        state.alive = false;
        return;
      }
      if (isa<HLCF::MatchNextOp>(op)) {
        frame->nexts.push_back(state);
      } else {
        state.yields.clear();
        for (Value operand : op->getOperands())
          state.yields.push_back(term(operand, state));
        frame->completes.push_back(state);
      }
      state.alive = false;
      return;
    }
    if (auto matchOp = dyn_cast<HLCF::MatchOp>(op)) {
      walkMatch(matchOp, state);
      return;
    }
    if (auto raise = dyn_cast<LIT::TryRaiseOp>(op)) {
      TryFrame *frame = findFrame(tries, labelOf(op));
      if (!frame) {
        state.alive = false; // Raised out of the function.
        return;
      }
      frame->raises[raise.getHandlerIndex()].push_back(state);
      state.alive = false;
      return;
    }
    if (auto ifOp = dyn_cast<HLCF::IfOp>(op)) {
      // A contract's run-time check is the contract again, as code: the
      // contract ops are what is proven, so the check is not analyzed.
      if (isContractCheck(ifOp))
        return;
      walkIf(ifOp, state);
      return;
    }
    if (auto loop = dyn_cast<HLCF::LoopOp>(op)) {
      walkLoop(loop, state);
      return;
    }
    if (auto tryOp = dyn_cast<LIT::TryOp>(op)) {
      walkTry(tryOp, state);
      return;
    }
    if (auto scope = dyn_cast<LIT::AccessScopeOp>(op)) {
      walkAccessScope(scope, state);
      return;
    }
    if (op->getNumRegions()) {
      notAnalyzed(op, state);
      return;
    }
    evalOp(op, state);
  }

  /// Whether `ifOp` is the run-time check of a contract clause the parser
  /// emits: `if _contract_checks_enabled(): _check_contract(...)`. Its
  /// condition is that call's result, through a few conversions.
  static bool isContractCheck(HLCF::IfOp ifOp) {
    if (ifOp->hasAttr(kContractCheckAttrName) ||
        ifOp->hasAttr(kContractAssumeAttrName))
      return true;
    Value value = ifOp.getCond();
    for (int depth = 0; value && depth < 6; ++depth) {
      Operation *def = value.getDefiningOp();
      if (!def)
        return false;
      if (auto call = dyn_cast<LIT::CallOp>(def)) {
        SymbolRefAttr callee = call.getDirectCallee();
        if (!callee)
          return false;
        StringRef name = callee.getLeafReference().getValue();
        if (name.starts_with("_contract_checks_enabled"))
          return true;
        // `Bool.__mlir_bool__`, from the `Bool` the guard returns.
        if (!name.starts_with("__mlir_bool__") || call->getNumOperands() != 1)
          return false;
      }
      value = def->getNumOperands() ? def->getOperand(0) : Value();
    }
    return false;
  }


  /// `hlcf.match`: its case regions in order, each holding the tests and the
  /// body of a case as ordinary ops. A path leaves a case for the next one
  /// with `hlcf.match.next` (after the last case, for the `else` region) or
  /// leaves the match with `hlcf.match.complete`; the `else` region ends in
  /// a `hlcf.yield`. The state after the match is what those leaving paths
  /// join to, and its results the values they give.
  void walkMatch(HLCF::MatchOp matchOp, State &state) {
    MatchFrame frame{matchOp, {}, {}};
    matches.push_back(&frame);
    State entering = state;
    entering.yields.clear();
    for (Region &region : matchOp.getCaseRegions()) {
      if (!entering.alive)
        break;
      frame.nexts.clear();
      walkBlock(region.front(), entering);
      // A case's block ends in `hlcf.unreachable`: only the paths that
      // asked for the next case reach it.
      entering = merge(frame.nexts);
    }
    matches.pop_back();
    SmallVector<State> exits = std::move(frame.completes);
    if (entering.alive) {
      entering.yields.clear();
      walkBlock(matchOp.getElseRegion().front(), entering);
      if (entering.alive)
        exits.push_back(std::move(entering));
    }
    SmallVector<std::string> results;
    State joined = merge(exits, &results);
    if (!joined.alive) {
      state.alive = false;
      return;
    }
    if (results.size() == matchOp->getNumResults())
      bindResults(matchOp, results);
    else
      setResultsUnknown(matchOp);
    joined.yields = state.yields;
    state = std::move(joined);
  }

  /// `hlcf.if`, with `elif` arms: those are pairs of regions, a condition
  /// (ending in `hlcf.if.elifcond.yield`) evaluated where every earlier
  /// condition was false, and its arm.
  void walkIf(HLCF::IfOp ifOp, State &state) {
    auto elifs = ifOp.getElifRegions();
    if (elifs.size() % 2) {
      notAnalyzed(ifOp, state);
      return;
    }
    SmallVector<State> arms;
    // Each arm's own condition, relative to the path before the `if`.
    SmallVector<std::string> local;
    std::string none = "true"; // No condition so far held.
    // Whether every arm ends where it started: alive, with no fact added to
    // its path condition.
    bool plain = true;
    auto arm = [&](Block &block, const State &from, StringRef cond) {
      State taken = from;
      taken.pc = ("(and " + from.pc + " " + cond + ")").str();
      std::string entry = taken.pc;
      taken.yields.clear();
      walkBlock(block, taken);
      plain &= taken.alive && taken.pc == entry;
      arms.push_back(std::move(taken));
      local.push_back(("(and " + none + " " + cond + ")").str());
      none = ("(and " + none + " (not " + cond + "))").str();
    };
    std::string cond = term(ifOp.getCond(), state);
    noteCondition(cond);
    recordCondition(ifOp, 0, state, cond);
    arm(ifOp.getThenBlock(), state, cond);
    // Where no condition so far held.
    State rest = state;
    rest.pc = "(and " + state.pc + " (not " + cond + "))";
    rest.yields.clear();
    for (size_t i = 0; i < elifs.size(); i += 2) {
      Block &condBlock = elifs[i].front();
      for (Operation &op : condBlock.without_terminator()) {
        if (!rest.alive)
          break;
        walkOp(&op, rest);
      }
      auto yield = dyn_cast<HLCF::IfElifCondYieldOp>(condBlock.getTerminator());
      if (!rest.alive || !yield || yield->getNumOperands() != 1) {
        notAnalyzed(ifOp, state);
        return;
      }
      std::string elifCond = term(yield->getOperand(0), rest);
      noteCondition(elifCond);
      recordCondition(ifOp, i / 2 + 1, rest, elifCond);
      arm(elifs[i + 1].front(), rest, elifCond);
      rest.pc = "(and " + rest.pc + " (not " + elifCond + "))";
    }
    arm(ifOp.getElseBlock(), rest, "true");
    // Values are chosen by the arms' own conditions rather than their whole
    // paths, so the same choice made in two places is the same term. That is
    // sound: the path after the `if` excludes the arms that did not reach it.
    SmallVector<std::string> paths;
    for (auto [taken, cond] : llvm::zip(arms, local)) {
      paths.push_back(taken.pc);
      taken.pc = cond;
    }
    SmallVector<std::string> results;
    State joined = merge(arms, &results);
    bindResults(ifOp, results);
    // The arms' conditions cover every case, so where no arm added a fact
    // (a value chosen by a condition, `x if c else y`), the path condition
    // after the `if` is the one before it. Keeping it so keeps later facts
    // out of needless disjunctions.
    if (plain) {
      joined.pc = state.pc;
    } else {
      std::string pc = "(or";
      for (auto [taken, path] : llvm::zip(arms, paths))
        if (taken.alive)
          pc += " " + path;
      // No arm reaches the end (each raises or returns): nothing after the
      // `if` is reached. (`(or)` is not a term.)
      joined.pc = define({true, 1, false}, pc == "(or" ? "false" : pc + ")",
                         "r");
    }
    joined.yields = state.yields;
    state = std::move(joined);
  }

  /// `lit.access.scope`: its body runs once, and what it yields are its
  /// results. The restriction on accesses is the lifetime checker's.
  void walkAccessScope(LIT::AccessScopeOp scope, State &state) {
    SmallVector<std::string> outer = state.yields;
    state.yields.clear();
    walkBlock(scope.getBody().front(), state);
    SmallVector<std::string> results = state.yields;
    if (scope->getNumResults()) {
      // A body that does not reach its yield gives unknowns.
      if (results.size() != scope->getNumResults())
        results.clear();
      bindResults(scope, results);
    }
    state.yields = std::move(outer);
  }

  /// `hlcf.comptime.if`: elaboration keeps the first arm whose condition (a
  /// parameter expression in `conds`) is true, or the else arm (the last
  /// region). Conditions are evaluated with `paramTerm`, so a literal or an
  /// expression over the function's parameters decides or constrains the
  /// arm; the same expression in two places is the same choice. As an
  /// expression (`x if comptime (c) else y`) its results are what the taken
  /// arm yields.
  void walkComptimeIf(Operation *op, State &state) {
    auto ifOp = dyn_cast<HLCF::ComptimeIfOp>(op);
    if (!ifOp || op->getNumRegions() != ifOp.getConds().size() + 1) {
      notAnalyzed(op, state);
      return;
    }
    SmallVector<State> arms;
    std::string none = "true"; // No earlier condition held.
    bool taken = false;        // An earlier condition is true by constants.
    for (auto [i, condAttr] : llvm::enumerate(ifOp.getConds())) {
      auto typed = dyn_cast<TypedAttr>(condAttr);
      std::string cond = typed ? paramTerm(typed, {true, 1, false})
                               : declare({true, 1, false}, "p");
      State arm = state;
      arm.yields.clear();
      arm.pc = "(and " + state.pc + " " + none + " " + cond + ")";
      // An arm whose condition is false by constants alone (a launched
      // instantiation's `comptime if unroll_factor == 1`) is not compiled.
      // It is still walked, so that its obligations have an answer in
      // every instantiation, but as unreachable: no invariants are
      // searched for its loops (`findInvariants`).
      std::optional<bool> known =
          taken ? std::optional<bool>(false) : decided(cond);
      if (known && !*known)
        arm.pc = "false";
      if (!op->getRegion(i).empty())
        walkBlock(op->getRegion(i).front(), arm);
      arms.push_back(std::move(arm));
      taken = taken || (known && *known);
      none = "(and " + none + " (not " + cond + "))";
    }
    State elseArm = state;
    elseArm.yields.clear();
    elseArm.pc = "(and " + state.pc + " " + none + ")";
    Region &elseRegion = op->getRegion(op->getNumRegions() - 1);
    if (taken)
      elseArm.pc = "false";
    if (!elseRegion.empty())
      walkBlock(elseRegion.front(), elseArm);
    arms.push_back(std::move(elseArm));
    SmallVector<std::string> results;
    State joined = merge(arms, &results);
    if (op->getNumResults()) {
      // An arm that yields fewer values than the results gives unknowns.
      if (results.size() != op->getNumResults())
        results.clear();
      bindResults(op, results);
    }
    joined.yields = state.yields;
    state = std::move(joined);
  }

  /// The scope of the printed parameter expression `expr` read in `frame`:
  /// the frame's, or inside local closures their caller's, since a closure's
  /// body names its caller's parameters. An expression that names a
  /// closure's own parameter (a body refers to parameters by name, printed
  /// quoted) is that call's alone.
  static std::string scopeKey(ParamFrame *frame, StringRef expr) {
    std::string own;
    for (; frame && frame->transparent; frame = frame->parent)
      if (llvm::any_of(frame->values, [&](const auto &entry) {
            return expr.contains(("\"" + entry.first() + "\"").str());
          }))
        own += frame->scope + "|";
    return (frame ? frame->scope + "|" : std::string()) + own;
  }

  /// The value of a parameter expression (printed): one unknown per
  /// expression in the function.
  std::string parameterValue(const std::string &expr, Sort sort) {
    std::string scope = scopeKey(params, expr);
    // The value of a `comptime for`'s iteration is one unknown per loop:
    // its uses print the same iterator with its element type as `Int` or
    // as the range's `Element` alias.
    std::string key = expr;
    static llvm::Regex iterRe("^#kgen\\.param\\.expr<apply_result_slot, .*"
                              "paramfor_next_value.*"
                              "#kgen\\.param\\.decl\\.ref<(\"iter[^\"]*\")>");
    SmallVector<StringRef> m;
    if (iterRe.match(expr, &m)) {
      // Unrolled: this iteration's value.
      if (auto it = comptimeIterations.find(m[1].str());
          it != comptimeIterations.end() && !sort.isBool && sort.width == 64)
        return it->second;
      key = "paramfor_next_value|" + m[1].str();
    } else if (!comptimeIterations.empty()) {
      // An unrolled iteration has a next value; any other expression of
      // its iterator is that iteration's alone.
      static llvm::Regex hasNextRe(
          "^#kgen\\.param\\.expr<apply, .*paramfor_has_next.*"
          "#kgen\\.param\\.decl\\.ref<(\"iter[^\"]*\")>");
      SmallVector<StringRef> h;
      if (sort.isBool && hasNextRe.match(expr, &h) &&
          comptimeIterations.count(h[1].str()))
        return "true";
      for (auto &[iter, value] : comptimeIterations)
        if (StringRef(expr).contains(iter))
          key += "|" + iter + "=" + value;
    }
    auto [it, inserted] =
        parameterValues.try_emplace(scope + key + "|" + sort.str(), "");
    if (inserted) {
      it->second = declare(sort, "p");
      if (key != expr)
        iterationTerms.insert(it->second);
      // Name it in the script, for `dump-dir` debugging.
      prelude += "; " + it->second + ": " +
                 StringRef(expr).take_front(300).str() + "\n";
      // An iteration over `range(end)` is in `[0, end)`, also where it is
      // read inside a larger parameter expression (`jj * tile_n`).
      if (m.size() > 1 && !sort.isBool && sort.width == 64)
        if (auto end = comptimeRangeEnds.find("#kgen.param.decl.ref<" +
                                              m[1].str() + ">");
            end != comptimeRangeEnds.end())
          facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + it->second +
                          ") (bvslt " + it->second + " " + end->second + "))");
    }
    return it->second;
  }

  /// Parameter values that are one iteration's of a `comptime for`.
  std::set<std::string> iterationTerms;

  void walkTry(LIT::TryOp tryOp, State &state) {
    // (A `finally` is gone by now: lowering copied it to where it runs.)
    if (tryOp.hasFinally() || tryOp->getNumResults()) {
      notAnalyzed(tryOp, state);
      return;
    }
    TryFrame frame{labelOf(tryOp), {}};
    frame.raises.resize(tryOp.getExceptRegions().size());
    tries.push_back(&frame);
    State body = state;
    walkBlock(tryOp.getTryRegion().front(), body);
    tries.pop_back();
    SmallVector<State> after;
    // The paths that raised run the `except` region they raise into.
    for (auto [region, raises] :
         llvm::zip_equal(tryOp.getExceptRegions(), frame.raises)) {
      State raised = merge(raises);
      if (!raised.alive)
        continue;
      walkBlock(region.front(), raised);
      after.push_back(std::move(raised));
    }
    // The paths that completed run the `else` region.
    if (body.alive) {
      walkBlock(tryOp.getElseRegion().front(), body);
      after.push_back(std::move(body));
    }
    State joined = merge(after);
    joined.yields = state.yields;
    state = std::move(joined);
  }

  /// The fields of its `index`th argument, a mutable reference, that
  /// `callee` may write: the paths it stores to and the paths it passes on
  /// as mutable references, and `/*` for memory reached through a pointer
  /// held by value (what the argument owns). Null where it may write the
  /// whole argument, or memory in the default address space through a
  /// reference that is neither that argument's nor a local variable's
  /// (which may then be the argument under another name).
  const std::set<std::string> *writtenFields(LIT::FnOp callee, size_t index,
                                             size_t operands) {
    if (!callee || callee.getFunctionBody().empty())
      return nullptr;
    Block &entry = callee.getFunctionBody().front();
    if (entry.getNumArguments() != operands || index >= operands)
      return nullptr;
    auto [it, inserted] = calleeWrites.try_emplace(
        {callee.getOperation(), index}, std::nullopt);
    if (!inserted)
      return it->second ? &*it->second : nullptr;
    Value formal = entry.getArgument(index);
    // 0: the argument's place (its path in `path`), 1: a local variable's
    // or another argument's, 3: memory a pointer held by value leads to
    // (`p[]`, the elements a collection owns), 2: anything else.
    std::function<int(Value, std::string &)> rooted =
        [&](Value ref, std::string &path) -> int {
      if (ref == formal)
        return 0;
      if (isa<BlockArgument>(ref))
        return ref.getParentRegion() == &callee.getFunctionBody() ? 1 : 2;
      Operation *def = ref.getDefiningOp();
      if (!def)
        return 2;
      if (isa<LIT::VarDeclOp>(def))
        return 1;
      if (isa<LIT::RefImmutOp, RebindOp, LIT::RefUpcastOp>(def))
        return rooted(def->getOperand(0), path);
      if (auto gep = dyn_cast<LIT::RefStructGEROp>(def)) {
        int kind = rooted(gep->getOperand(0), path);
        if (auto field = gep->getAttrOfType<StringAttr>("field"))
          path += "/" + field.getValue().str();
        else
          path += "/" + printed(gep->getAttrDictionary());
        return kind;
      }
      // A reference a call returns (`self.offsets[v]`, an element of an
      // array field) is into what its reference arguments lead to: into
      // the argument's field if one of them is, a local's if all are;
      // with none (`p[]` of a pointer held by value), into memory a
      // pointer leads to.
      if (auto inner = dyn_cast<LIT::CallOp>(def)) {
        int kind = 3;
        bool any = false;
        for (Value operand : inner.getOperands()) {
          if (!isa<LIT::RefType>(operand.getType()))
            continue;
          std::string sub;
          int k = rooted(operand, sub);
          if (k == 2)
            return 2;
          if (k == 0 && (!any || kind != 0)) {
            kind = 0;
            path = sub;
          } else if (!any || kind == 3) {
            kind = k;
          }
          any = true;
        }
        return kind;
      }
      return 2;
    };
    std::set<std::string> fields;
    bool whole = false;
    // `inner`, with `index` the operand, when `ref` is passed on to a call:
    // what that callee writes of it, if that is known.
    auto written = [&](Value ref, LIT::CallOp inner = {}, size_t index = 0) {
      auto type = dyn_cast<LIT::RefType>(ref.getType());
      std::string path;
      int kind = rooted(ref, path);
      if (kind == 0) {
        // Passed on whole to a callee that writes only some of its fields
        // (`self._find_ref(key)` in `Dict.__getitem__`, which writes none):
        // those fields. A callee being analyzed (a recursion) or unknown
        // writes it whole, and so does a call through a trait (`T`'s move
        // constructor filling the result of `List.pop`): its body is the
        // implementation's, not that of the declaration looked up here.
        if (inner && path.empty() && depthOfWrites < 8 &&
            !isa<GetWitnessAttr>(inner.getCallee())) {
          ++depthOfWrites;
          const std::set<std::string> *sub =
              writtenFields(lookup(inner), index, inner.getNumOperands());
          --depthOfWrites;
          if (sub) {
            fields.insert(sub->begin(), sub->end());
            return;
          }
        }
        if (path.empty())
          whole = true;
        fields.insert(path);
      } else if (kind == 3) {
        // Memory a pointer leads to: what the argument owns (a list's
        // elements, a table's slots), not its own fields. The caller makes
        // the argument a new value with the same length.
        fields.insert("/*");
      } else if (kind == 2 && !(type && otherSpace(type))) {
        whole = true;
      }
    };
    // Whether a value is a pointer (or holds one) taken from the argument:
    // loaded from one of its fields, or computed by a call from such a
    // value (`self._data.unsafe_offset(i)`). A call given one may write
    // through it what the argument owns.
    std::function<bool(Value, int)> fromArg = [&](Value v, int depth) {
      if (depth > 6)
        return true;
      Operation *def = v.getDefiningOp();
      if (!def)
        return false;
      if (isa<LIT::RefLoadOp>(def) ||
          def->getName().getStringRef() == "lit.load.consume") {
        std::string path;
        return rooted(def->getOperand(0), path) == 0;
      }
      if (auto extract = dyn_cast<LIT::StructExtractOp>(def))
        return fromArg(extract.getContainer(), depth + 1);
      if (auto inner = dyn_cast<LIT::CallOp>(def)) {
        for (Value operand : inner.getOperands()) {
          if (isa<LIT::RefType>(operand.getType())) {
            std::string path;
            if (rooted(operand, path) == 0)
              return true;
          } else if (fromArg(operand, depth + 1)) {
            return true;
          }
        }
      }
      return false;
    };
    auto isPointer = [](Type type) {
      return StringRef(printed(type))
          .starts_with("!lit.struct<@std::@memory::@pointer::@Pointer<");
    };
    // Whether a call may write through a pointer it is given by value: a
    // `Pointer` method that initializes, writes, moves, takes or destroys
    // its pointee, or any function outside the builtins and `Pointer`
    // (its body is not read here). Reading methods (`p[]`, `load`,
    // `unsafe_offset`, conversions) do not.
    auto mayWriteThrough = [&](LIT::CallOp inner) {
      std::optional<CalleeName> name = calleeName(inner.getCallee());
      if (!name)
        return true;
      StringRef path(name->path);
      if (path.starts_with("std::builtin::") ||
          path.starts_with("std::collections::span::Span::__init__("))
        return false;
      if (!path.consume_front("std::memory::pointer::Pointer::"))
        return true;
      for (const char *writer :
           {"init_pointee", "write", "store", "take", "move", "destroy",
            "deinit", "__setitem__", "swap", "memcpy", "memset", "copy"})
        if (path.contains(writer))
          return true;
      return false;
    };
    callee.walk([&](Operation *op) {
      // A clause writes nothing (`self.offsets[v]` read through `mut self`).
      if (op->getParentOfType<RequiresOp>() ||
          op->getParentOfType<EnsuresOp>())
        return;
      if (Value dest = writtenRef(op)) {
        written(dest);
      } else if (auto inner = dyn_cast<LIT::CallOp>(op)) {
        for (auto [index, operand] : llvm::enumerate(inner.getOperands()))
          if (auto ref = dyn_cast<LIT::RefType>(operand.getType());
              ref && !ref.isMutableKnown(false))
            written(operand, inner, index);
          else if (!ref && isPointer(operand.getType()) &&
                   mayWriteThrough(inner) && fromArg(operand, 0))
            fields.insert("/*");
      }
    });
    if (!whole)
      it->second = std::move(fields);
    return it->second ? &*it->second : nullptr;
  }
  unsigned depthOfWrites = 0;
  std::map<std::pair<Operation *, size_t>,
           std::optional<std::set<std::string>>>
      calleeWrites;

  /// Whether a call may write through the implicit origin it is given, as
  /// printed: not an immutable one, nor a mutable one lent immutably
  /// (`muttoimm`, for a callee's `imm` reference).
  static bool mutableOrigin(StringRef origin) {
    return !origin.ends_with(": !lit.origin<false>") &&
           !origin.starts_with("muttoimm ");
  }

  /// Whether a root is memory in the default address space: a local
  /// variable or an argument, not a reference into shared or global memory
  /// (`ref[AddressSpace.SHARED] self`, a `ref` local bound to such memory).
  /// The address space of a reference, where it is a number (also under
  /// sugar, as `AddressSpace.SHARED` prints).
  static std::optional<uint64_t> addressSpace(LIT::RefType ref) {
    Attribute space = ref.getAddressSpace();
    while (auto sugar = dyn_cast_or_null<SugarAttr>(space))
      space = sugar.getCanonical();
    if (auto number = dyn_cast_or_null<IntegerAttr>(space))
      return number.getValue().getZExtValue();
    return std::nullopt;
  }

  static bool genericRoot(Value root) {
    auto generic = [](Type type) {
      auto ref = dyn_cast<LIT::RefType>(type);
      if (!ref)
        return false;
      std::optional<uint64_t> space = addressSpace(ref);
      return space && *space == 0;
    };
    if (!generic(root.getType()))
      return false;
    Type element = cast<LIT::RefType>(root.getType()).getElementType();
    return !isa<LIT::RefType>(element) || generic(element);
  }

  /// Whether a reference is into another address space than the default.
  static bool otherSpace(LIT::RefType ref) {
    std::optional<uint64_t> space = addressSpace(ref);
    return space && *space != 0;
  }

  /// Whether what `call` may write through an origin that names no variable
  /// is confined to other address spaces than the default one: its only
  /// arguments that can be written through are pointers into shared or
  /// global memory (`async_copy(src, dst)`, a barrier's `arrive`). Such a
  /// pointer does not lead to a local variable or an argument.
  bool confinedWrites(LIT::CallOp call) {
    static llvm::Regex spaceRe("\\{([0-9]+)\\}\\}\\)?>>$");
    bool any = false;
    for (Value operand : call.getOperands()) {
      Type type = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type)) {
        if (ref.isMutableKnown(false))
          continue;
        // A mutable reference into shared or global memory (`ptr[]`).
        if (!otherSpace(ref))
          return false;
        any = true;
        continue;
      }
      std::string text = printed(type);
      StringRef t(text);
      if (!t.consume_front("!lit.struct<@std::@memory::@pointer::@Pointer<")) {
        if (!isScalar(type))
          return false;
        continue;
      }
      // Immutable: nothing is written through it.
      if (t.starts_with(
              ":!lit.struct<@std::@builtin::@bool::@Bool> {:scalar<bool> false}"))
        continue;
      SmallVector<StringRef> m;
      int64_t space;
      if (!spaceRe.match(text, &m) || m[1].getAsInteger(10, space) || !space)
        return false;
      any = true;
    }
    return any;
  }

  /// The list whose element `ref` is, when `ref` is what `List.__getitem__`
  /// returns for a list at a known place.
  std::optional<Loc> listElementOf(Value ref) {
    auto access = ref.getDefiningOp<LIT::CallOp>();
    if (!access || access.getNumOperands() < 1 || access->getNumResults() != 1)
      return std::nullopt;
    std::optional<CalleeName> name = calleeName(access.getCallee());
    if (!name ||
        !StringRef(name->path)
             .starts_with("std::collections::list::List::__getitem__["))
      return std::nullopt;
    return placeOf(access.getOperands()[0]);
  }

  /// What `call` may write through the pointers its operands hold, which
  /// the call names only in their types (a struct with a `Pointer` to a
  /// local list, whose method or destructor appends to it): the origins of
  /// those pointers, printed, and for an operand that is a pointer or a
  /// span itself, the type it points to. Also the immutable ones, which
  /// `unsafe_mut_cast` writes through: not those of a pack of arguments,
  /// nor those of an argument this function only reads, which are taken to
  /// be read only as an `imm` argument is. Nothing for a call that writes
  /// no memory behind a pointer.
  ///
  /// `reached` are the variables a pointer of an `AnyOrigin` among them may
  /// refer to: those whose address is let out. For a pointer, a span or a
  /// tensor, whose elements' type is known, not a scalar of another type (a
  /// loop's counter, for a tensor of floats), nor a tensor, which holds none
  /// of its elements.
  SmallVector<std::pair<std::string, Type>>
  originsBehind(LIT::CallOp call, SmallVectorImpl<Value> &reached) {
    SmallVector<std::pair<std::string, Type>> behind;
    // The iterator of a collection of the standard library reads what it
    // iterates over, and advances only itself; an assertion of
    // `std.testing` reads its operands (assumptions).
    if (std::optional<CalleeName> name = calleeName(call.getCallee());
        name &&
        ((StringRef(name->path).starts_with("std::collections::") &&
          StringRef(name->path).contains("::__next__(")) ||
         StringRef(name->path)
             .starts_with("std::testing::testing::assert_")) &&
        llvm::none_of(call.getOperands(), [&](Value operand) {
          auto ref = dyn_cast<LIT::RefType>(operand.getType());
          return runsOwnCode(ref ? ref.getElementType() : operand.getType());
        }))
      return behind;
    for (Value operand : call.getOperands()) {
      Type type = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      Type pointee;
      if (isPointerType(type))
        pointee = typeParamOf(type, 2);
      else if (StringRef(printed(type))
                   .starts_with(
                       "!lit.struct<@std::@collections::@span::@Span<"))
        pointee = typeParamOf(type, 0);
      constexpr StringLiteral tensor =
          "!lit.struct<@layout::@tile_tensor::@TileTensor<";
      std::string elements =
          StringRef(printed(type)).starts_with(tensor)
              ? printed(cast<LIT::StructType>(type).getParamValues()[0])
              : "";
      bool pack = StringRef(printed(type))
                      .starts_with("!lit.struct<@std::@builtin::@variadics::");
      type.walk<mlir::WalkOrder::PreOrder>([&](Attribute attr) {
        auto typed = dyn_cast<TypedAttr>(attr);
        if (!typed || !isa<LIT::OriginType>(typed.getType()))
          return WalkResult::advance();
        std::string origin = printed(typed);
        // One that names nothing of this function (a parameter's, that of
        // the static constants, one bound in a function type) reaches no
        // variable of it.
        bool immutable = StringRef(origin).ends_with(": !lit.origin<false>");
        std::optional<SmallVector<Value>> named = rootsNamedBy(origin);
        if (!named && !pack && StringRef(origin).starts_with("#lit.any.origin"))
          for (Value root : roots) {
            Type held = placeType(Loc{root, ""});
            if (privateLocal(root) || llvm::is_contained(reached, root))
              continue;
            std::string name = printed(held);
            bool apart = false;
            if (pointee || !elements.empty())
              apart = StringRef(name).starts_with(tensor) ||
                      (isScalar(held) && held != pointee &&
                       (elements.empty() ||
                        !StringRef(name).contains(elements)));
            if (!apart)
              reached.push_back(root);
          }
        bool reaches = named && !named->empty();
        if (reaches && immutable)
          reaches = !pack && !llvm::all_of(*named, [](Value root) {
            auto ref = dyn_cast<LIT::RefType>(root.getType());
            return isa<BlockArgument>(root) && ref &&
                   ref.isMutableKnown(false);
          });
        if (reaches &&
            llvm::none_of(behind, [&](const auto &b) {
              return b.first == origin && b.second == pointee;
            }))
          behind.push_back({origin, pointee});
        return WalkResult::skip();
      });
    }
    if ((!behind.empty() || !reached.empty()) && !callWritesHeap(call)) {
      behind.clear();
      reached.clear();
    }
    return behind;
  }

  /// The roots code may write; nullopt if it may write any of them.
  std::optional<llvm::DenseSet<Value>> writtenRoots(Operation *root) {
    llvm::DenseSet<Value> written;
    bool all = false;
    // Whether the origin being added is of a call with `confinedWrites`.
    bool confined = false;
    auto addOrigin = [&](StringRef origin) {
      if (std::optional<SmallVector<Value>> named = rootsNamedBy(origin)) {
        written.insert(named->begin(), named->end());
      } else if (confined) {
        for (Value r : roots)
          if (!genericRoot(r))
            written.insert(r);
      } else {
        all = true;
      }
    };
    storedPaths.clear();
    auto addRef = [&](Value ref) {
      if (std::optional<Loc> loc = placeOf(ref)) {
        written.insert(loc->root);
        storedPaths[loc->root].insert(loc->path);
      } else if (auto type = dyn_cast<LIT::RefType>(ref.getType()))
        addOrigin(printed(type.getOrigin()));
      else
        all = true;
    };
    // The code, and the bodies of the local closures it calls: they are
    // walked at their calls and write the variables they capture.
    SmallVector<Operation *> work{root};
    llvm::SmallPtrSet<Operation *, 4> seen{root};
    while (!work.empty())
      work.pop_back_val()->walk([&](Operation *op) {
        if (Value dest = writtenRef(op)) {
          auto ref = dyn_cast<LIT::RefType>(dest.getType());
          confined = ref && otherSpace(ref);
          addRef(dest);
          confined = false;
        } else if (auto call = dyn_cast<LIT::CallOp>(op)) {
          if (LIT::FnOp member = closureMember(call);
              member && seen.insert(member.getOperation()).second)
            work.push_back(member.getOperation());
          // An array element that is only read (`self.offsets[v]` through
          // `mut self`: the reference is mutable, its uses are not): the
          // array is not written, and keeps its value around the loop.
          if (std::optional<CalleeName> name = calleeName(call.getCallee());
              name && call->getNumResults() == 1 &&
              StringRef(name->path)
                  .starts_with("std::collections::array::Array::__getitem") &&
              isa<LIT::RefType>(call->getResult(0).getType()) &&
              !writtenThrough(call->getResult(0)))
            return;
          confined = confinedWrites(call);
          // A destructor in the code (of a value the code is the last to
          // use, on a path that may leave it, such as a raise) does not
          // change the value for a later iteration: after it, the value is
          // not read again. Neither its argument nor its origin, which
          // names only that value, is written.
          std::optional<CalleeName> callee = calleeName(call.getCallee());
          std::optional<Loc> destroyed;
          if (callee && StringRef(callee->path).contains("::__deinit__(") &&
              call.getNumOperands() >= 1)
            destroyed = placeOf(call.getOperands()[0]);
          for (auto [index, operand] : llvm::enumerate(call.getOperands())) {
            auto ref = dyn_cast<LIT::RefType>(operand.getType());
            if (!ref || ref.isMutableKnown(false) || (destroyed && index == 0))
              continue;
            // An element of a list, reached through `xs[i]` (the mutable
            // reference `__getitem__` returns): the callee writes the
            // element, which lives in the list's storage, not the list's
            // own fields (`xs[i].append(0)` keeps `xs._len`). The loop
            // then keeps the fields and forgets the elements, as a call
            // that writes what its argument owns does.
            if (std::optional<Loc> list = listElementOf(operand)) {
              written.insert(list->root);
              storedPaths[list->root].insert(list->path + "/*");
              continue;
            }
            addRef(operand);
          }
          // Keep the printed list alive while its elements are used.
          std::string origins = printed(call.getImplicitOriginsAttr());
          for (StringRef origin : topLevelElements(origins)) {
            if (!mutableOrigin(origin))
              continue;
            if (destroyed)
              if (std::optional<SmallVector<Value>> named =
                      rootsNamedBy(origin);
                  named && named->size() == 1 &&
                  named->front() == destroyed->root)
                continue;
            addOrigin(origin);
          }
          SmallVector<Value> reached;
          for (const auto &[origin, pointee] : originsBehind(call, reached))
            addOrigin(origin);
          written.insert(reached.begin(), reached.end());
          // The captures a local closure handed to the callee writes.
          for (Value operand : call.getOperands())
            if (LIT::StructType closure = closureTypeOfValue(operand))
              for (TypedAttr param : closure.getParamValues())
                if (std::string origin = printed(param); mutableCapture(origin))
                  addOrigin(origin);
          confined = false;
        } else if (op->getNumRegions() && !seen.count(op) &&
                   !isa<HLCF::IfOp, HLCF::LoopOp, LIT::TryOp,
                        LIT::AccessScopeOp, RequiresOp, EnsuresOp, OldOp,
                        ForallOp>(op) &&
                   op->getName().getStringRef() != "hlcf.comptime.if" &&
                   op->getName().getStringRef() != "hlcf.comptime.for") {
          all = true;
        }
      });
    // Locals declared in the code are written before they are read.
    root->walk([&](LIT::VarDeclOp decl) { written.insert(decl->getResult(0)); });
    storedRoots = written;
    if (all)
      return std::nullopt;
    return written;
  }

  /// A struct's invariant (a `requires` of this function with the
  /// `invariant` attribute, about an argument) holds again at a loop's
  /// head when the loop changes the argument only as a whole, through
  /// calls (the struct's methods ensure it, so does any other function
  /// given it `mut`), or in its elements: not one a field of which the
  /// loop writes (`xs._len = 0`), which may break it.
  void assumeInvariantsAtHead(State &head,
                              const llvm::DenseSet<Value> &written) {
    for (Operation &op : fn.getFunctionBody().front()) {
      auto req = dyn_cast<RequiresOp>(&op);
      if (!req || !req.getInvariant() ||
          !mayAssumeInvariant(req.getInvariant()))
        continue;
      bool changed = false, safe = true;
      for (Value arg : req.getArgs()) {
        if (!written.count(arg))
          continue;
        changed = true;
        if (auto paths = storedPaths.find(arg); paths != storedPaths.end())
          for (const std::string &path : paths->second)
            if (!path.empty() && path != "/*")
              safe = false;
      }
      if (!changed || !safe)
        continue;
      if (MaybeTerm cond = instantiate(req.getBody(), req.getArgs(), head, {},
                                       {}, nullptr, /*assumed=*/true))
        facts.push_back(*cond);
    }
  }

  void walkLoop(HLCF::LoopOp loop, State &state) {
    if (loop->getNumResults() || loop->getNumOperands() ||
        loop.getBody().front().getNumArguments()) {
      notAnalyzed(loop, state);
      return;
    }
    if (unrollRangeLoop(loop, state))
      return;
    walkLoopBody(loop, loop.getBody().front(), /*comptime=*/false, state);
  }

  /// Whether `loop` appends lists to a list. Each such append leaves a
  /// quantified fact that the earlier elements are unchanged, and every
  /// later query instantiates the chain of them: unrolling two loops of 10
  /// such iterations, `test_shuffle` of the standard library took over 8
  /// minutes instead of half a minute.
  bool appendsLists(HLCF::LoopOp loop) {
    return loop
        .walk([&](LIT::CallOp call) {
          std::optional<CalleeName> name = calleeName(call.getCallee());
          if (!name || call.getNumOperands() < 2 ||
              !StringRef(name->path)
                   .starts_with("std::collections::list::List::append"))
            return WalkResult::advance();
          Type type = call.getOperands()[1].getType();
          if (auto ref = dyn_cast<LIT::RefType>(type))
            type = ref.getElementType();
          LIT::StructType element = structTypeOf(type);
          return element &&
                         StringRef(printed(element))
                             .starts_with("!lit.struct<@std::@collections::"
                                          "@list::@List<")
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        })
        .wasInterrupted();
  }

  /// A loop over `range(n)`, `range(a, b)` or `range(a, b, step)` whose
  /// bounds are known constants (`for i in range(2)`): its body walked once
  /// per iteration, as `unrollComptimeFor` walks a `comptime for`. The
  /// invariant search keeps only what holds of an arbitrary iteration,
  /// which loses what is known of each element a loop appends (a row built
  /// and appended per iteration: its length) and of each key it inserts.
  /// Only a loop that changes a variable from outside it other than its
  /// range; at most 16 iterations, and 16 bodies through nested loops. At
  /// most 8 for a loop that appends lists to a list (`appendsLists`).
  bool unrollRangeLoop(HLCF::LoopOp loop, State &state) {
    Block &body = loop.getBody().front();
    // The range the loop advances: `self` of the body's `__next__`.
    Value root;
    body.walk([&](LIT::CallOp call) {
      if (root || call.getNumOperands() != 3)
        return;
      std::optional<CalleeName> name = calleeName(call.getCallee());
      if (!name ||
          !StringRef(name->path).starts_with("std::builtin::range::") ||
          !StringRef(name->path).contains("::__next__"))
        return;
      std::optional<Loc> self = placeOf(call.getOperands()[0]);
      if (self && self->path.empty())
        root = self->root;
    });
    if (!root || !root.getDefiningOp<LIT::VarDeclOp>() ||
        loop->isAncestor(root.getDefiningOp()) || !onlyAdvanced(loop, root))
      return false;
    // The iterations: of `range(end)` and `range(start, end)`, `end -
    // curr`; of `range(start, end, step)` the steps from `start` before
    // `end` in the step's direction.
    auto constantField = [&](const char *field) -> std::optional<int64_t> {
      auto it = state.env.find(Loc{root, field});
      return it == state.env.end() ? std::nullopt : constantInt(it->second);
    };
    std::optional<int64_t> c = constantField("/curr"),
                           e = constantField("/end");
    uint64_t n;
    if (c && e) {
      if (*e < *c || *e - *c > 16)
        return false;
      n = *e - *c;
    } else if (std::optional<int64_t> s = constantField("/start"),
               st = constantField("/step"), i = constantField("/idx");
               s && e && st && i && *i == 0 && *st != 0) {
      int64_t span = *st > 0 ? *e - *s : *s - *e, step = *st > 0 ? *st : -*st;
      if (span < 0)
        span = 0;
      if (span > 16 * step)
        return false;
      n = (span + step - 1) / step;
    } else {
      return false;
    }
    if (n > 16 || unrolledBodies * std::max<uint64_t>(n, 1) > 16)
      return false;
    if (n > 8 && appendsLists(loop))
      return false;
    std::optional<llvm::DenseSet<Value>> written = writtenRoots(loop);
    if (!written || llvm::none_of(*written, [&](Value other) {
          Operation *def = other.getDefiningOp();
          return other != root && def && !loop->isAncestor(def) &&
                 def->getParentOfType<LIT::FnOp>() == fn;
        }))
      return false;
    uint64_t outer = unrolledBodies;
    unrolledBodies *= std::max<uint64_t>(n, 1);
    SmallVector<State> exits;
    State current = state;
    current.yields.clear();
    for (uint64_t k = 0; k < n && current.alive; ++k) {
      LoopFrame frame{labelOf(loop), false, {}, {}, {}, {}, {}};
      loops.push_back(&frame);
      State iteration = current;
      ++countedWalks;
      walkBlock(body, iteration);
      --countedWalks;
      loops.pop_back();
      if (iteration.alive)
        frame.continues.push_back(iteration);
      // The `__next__` of an iteration within the count does not raise:
      // the `break` it leads to is not a path.
      for (State &exit : frame.breaks)
        if (decided(exit.pc) != false)
          exits.push_back(std::move(exit));
      current = merge(frame.continues);
    }
    unrolledBodies = outer;
    // After the last iteration `__next__` raises, which ends the loop.
    if (current.alive)
      exits.push_back(current);
    State exit = merge(exits);
    exit.yields = state.yields;
    state = std::move(exit);
    return true;
  }

  /// `hlcf.comptime.for`: its body (region 0) runs once per value of the
  /// comptime iterator, which elaboration unrolls. It is analyzed as a loop,
  /// once, for an arbitrary iteration: what the body computes from the
  /// iteration's parameter values is unknown, so what is proven holds for
  /// every one of them.
  void walkComptimeFor(Operation *loop, State &state) {
    // Over `range(end)`: each iteration's value is in `[0, end)`. Over
    // `reversed(range(end))` too, but in another order (`iterator` and
    // `count` stay empty). Any other iterator made of one
    // (`product(range(2), range(3))`) has values and a count of its own.
    Attribute decl = loop->getAttr("paramDecl");
    Attribute initial = loop->getAttr("initial");
    std::string iterator, count;
    if (decl && initial) {
      std::optional<std::string> end;
      // The functions applied, from the outermost, whose symbols are
      // printed first.
      std::string applied = printed(initial);
      SmallVector<StringRef> functions;
      StringRef(applied).split(functions, "#kgen.func.symbol<@std::@builtin::");
      auto applies = [&](size_t i, StringRef name) {
        return functions.size() > i && functions[i].starts_with(name) &&
               !functions[i - 1].contains("#kgen.func.symbol<");
      };
      bool plain = applies(1, "@range::@_ZeroStartingRange::@\"__iter__");
      bool backward = applies(1, "@range::@_StridedRange::@\"__iter__") &&
                      applies(2, "@reversed::@\"reversed");
      if (plain || backward)
        initial.walk([&](ParamOperatorAttr apply) {
        ArrayRef<TypedAttr> ops = apply.getOperands();
        if (end || apply.getOpcode() != POC::Apply || ops.size() != 2)
          return;
        FuncSymbolGenerator fn = FuncSymbolGenerator::dynCast(ops[0]);
        if (!fn ||
            printed(fn.getSymbol()) !=
                "@std::@builtin::@range::@\"range[::DType](::SIMD[$0, 1])\"")
          return;
        if (std::string e = paramTerm(ops[1], Sort{false, 64, true});
            !sortOfTerm(e).isBool && sortOfTerm(e).width == 64)
          end = e;
      });
      // Its uses name it `#kgen.param.decl.ref<"iter`30">`.
      static llvm::Regex nameRe("param.decl \\*(\"[^\"]*\")");
      SmallVector<StringRef> m;
      std::string declText = printed(decl);
      if (end && nameRe.match(declText, &m)) {
        comptimeRangeEnds["#kgen.param.decl.ref<" + m[1].str() + ">"] = *end;
        if (plain) {
          iterator = m[1].str();
          count = *end;
        }
      }
    }
    if (loop->getNumResults() || loop->getNumRegions() < 1 ||
        loop->getRegion(0).empty() ||
        loop->getRegion(0).front().getNumArguments()) {
      notAnalyzed(loop, state);
      return;
    }
    if (unrollComptimeFor(loop, iterator, count, state))
      return;
    if (fillComptimeFor(loop, iterator, count, state))
      return;
    walkLoopBody(loop, loop->getRegion(0).front(), /*comptime=*/true, state);
  }

  /// Whether the place `ref` refers to may be written through it: stored
  /// to, or passed on other than as an immutable view.
  bool writtenThrough(Value ref, int depth = 0) {
    for (OpOperand &use : ref.getUses()) {
      Operation *user = use.getOwner();
      if (isa<LIT::RefImmutOp>(user) ||
          user->getName().getStringRef() == "lit.ref.load")
        continue;
      if (isa<LIT::RefStoreOp, LIT::MemcpyOp>(user)) {
        if (use.getOperandNumber() == 1)
          return true;
        continue;
      }
      if (isa<RebindOp, LIT::RefUpcastOp>(user) && depth < 4 &&
          user->getNumResults() == 1) {
        if (writtenThrough(user->getResult(0), depth + 1))
          return true;
        continue;
      }
      // Passed to a callee that takes it immutably (a pointer offset).
      if (auto call = dyn_cast<LIT::CallOp>(user))
        if (LIT::FnOp callee = lookup(call);
            callee && !callee.getFunctionBody().empty()) {
          Block &entry = callee.getFunctionBody().front();
          unsigned at = use.getOperandNumber();
          if (entry.getNumArguments() == call.getNumOperands() &&
              at < entry.getNumArguments())
            if (auto formal =
                    dyn_cast<LIT::RefType>(entry.getArgument(at).getType());
                formal && formal.isMutableKnown(false))
              continue;
        }
      return true;
    }
    return false;
  }
  /// While `fillComptimeFor` walks a loop's body.
  bool fillProbe = false;

  /// A `comptime for v in range(count)` that fills arrays: all its body
  /// changes outside itself is element `v` of some arrays, which it does
  /// not read (`self.offsets[v] = f(v)` in a `prepare`). Every iteration
  /// then starts from the state before the loop, so its body is walked
  /// once from that state for an arbitrary `v`, and after the loop each
  /// array holds, at every index in the range, the element that iteration
  /// stored, as a quantified fact: with the body's path condition (what
  /// its calls ensure about the values they return), and with each
  /// unknown the body made (a call's result) as a function of the index.
  /// Its other elements are as before.
  bool fillComptimeFor(Operation *loop, const std::string &iterator,
                       const std::string &count, State &state) {
    if (iterator.empty() || count.empty() ||
        comptimeIterations.count(iterator))
      return false;
    // Only a loop that writes an element chosen by a comptime index.
    bool candidate = false;
    loop->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> name = calleeName(call.getCallee());
      if (!name || call->getNumResults() != 1 ||
          !StringRef(name->path)
               .starts_with("std::collections::array::Array::"
                            "__getitem_param__["))
        return;
      auto ref = dyn_cast<LIT::RefType>(call->getResult(0).getType());
      auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
      // At the loop's own index (`xs[v]`, not `xs[base + v]`).
      auto index =
          symbol && boundParamValues(symbol).size() >= 3
              ? dyn_cast<ParamOperatorAttr>(boundParamValues(symbol).back())
              : ParamOperatorAttr();
      candidate = candidate ||
                  (ref && !ref.isMutableKnown(false) && index &&
                   index.getOpcode() == POC::ApplyResultSlot &&
                   StringRef(printed(index)).contains(iterator));
    });
    // The body is walked here and, if it is not such a loop, again as any
    // loop is: not one with loops of its own, whose invariants would be
    // searched for twice.
    loop->walk([&](Operation *op) {
      if (op != loop && (isa<HLCF::LoopOp>(op) ||
                         op->getName().getStringRef() == "hlcf.comptime.for"))
        candidate = false;
    });
    if (!candidate)
      return false;
    size_t recorded = obligations.size(),
           recordedConditions = conditions.size();
    unsigned firstName = counter;
    Sort index{false, 64, true};
    std::string k = declare(index, "k");
    comptimeIterations[iterator] = k;
    auto forgetConstants = [&] {
      loop->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
    };
    forgetConstants();
    LoopFrame frame{labelOf(loop), true, {}, {}, {}, {}, {}};
    loops.push_back(&frame);
    State body = state;
    body.yields.clear();
    bool outer = fillProbe;
    fillProbe = true;
    walkBlock(loop->getRegion(0).front(), body);
    fillProbe = outer;
    loops.pop_back();
    comptimeIterations.erase(iterator);
    forgetConstants();
    auto fail = [&] {
      obligations.truncate(recorded);
      conditions.truncate(recordedConditions);
      return false;
    };
    // The `break` of the iterator's end is on an arm that is not taken
    // here; any other leaves iterations out.
    llvm::erase_if(frame.breaks,
                   [](const State &exit) { return exit.pc == "false"; });
    llvm::erase_if(frame.continues,
                   [](const State &exit) { return exit.pc == "false"; });
    if (!frame.breaks.empty() || body.alive == !frame.continues.empty() ||
        frame.continues.size() > 1)
      return fail();
    State &end = body.alive ? body : frame.continues.front();
    if (end.epoch != state.epoch)
      return fail();
    // What changed: locals of the body, and one element of each array.
    SmallVector<std::pair<Loc, ElementStore>> filled;
    SmallVector<std::pair<Loc, std::string>> holders;
    for (auto &[loc, value] : end.env) {
      Operation *def = loc.root.getDefiningOp();
      if (def && loop->isAncestor(def))
        continue;
      if (auto was = state.env.find(loc);
          was != state.env.end() && was->second == value)
        continue;
      auto stored = elementStores.find(value);
      if (stored == elementStores.end()) {
        // A struct holding such an array: checked below.
        if (updates.count(value)) {
          holders.push_back({loc, value});
          continue;
        }
        return fail();
      }
      if (stored->second.index != k)
        return fail();
      State entry = state;
      if (load(loc, entry, placeType(loc)) != stored->second.old)
        return fail();
      filled.push_back({loc, stored->second});
    }
    for (auto &[loc, value] : state.env)
      if (!end.env.count(loc))
        return fail();
    if (filled.empty())
      return fail();
    // A struct's new value differs from its value before the loop in those
    // array fields only.
    for (auto &[loc, value] : holders) {
      State entry = state;
      std::string was = load(loc, entry, Sort{false, 64, false});
      std::string current = value;
      for (int steps = 0; current != was; ++steps) {
        auto update = updates.find(current);
        if (update == updates.end() || steps > 16)
          return fail();
        Loc field{loc.root, loc.path + update->second.second};
        if (llvm::none_of(filled,
                          [&](auto &entry) { return !(entry.first < field) &&
                                                    !(field < entry.first); }))
          return fail();
        current = update->second.first;
      }
    }
    // Which terms are one iteration's: the index, an unknown the body
    // made, and what is defined from those. A field read for the first
    // time (of a value that is not) and a parameter are not.
    std::map<std::string, bool> variesMemo;
    std::function<bool(const std::string &)> varies =
        [&](const std::string &name) -> bool {
      if (name == k)
        return true;
      if (auto it = variesMemo.find(name); it != variesMemo.end())
        return it->second;
      variesMemo[name] = false;
      bool result = false;
      if (definitions.count(name)) {
        if (auto it = deps.find(name); it != deps.end())
          for (const std::string &dep : it->second)
            result = result || varies(dep);
      } else if (unsigned id; name.size() > 1 && llvm::isLower(name[0]) &&
                              !StringRef(name).drop_front().getAsInteger(10,
                                                                         id) &&
                              id >= firstName && sorts.count(name)) {
        if (name[0] == 'f') {
          auto owner = fieldOwners.find(name);
          result = owner == fieldOwners.end() || varies(owner->second.first);
        } else if (name[0] == 'p') {
          result = iterationTerms.count(name) != 0;
        } else {
          result = name[0] != 'e' && name[0] != 'a';
        }
      }
      variesMemo[name] = result;
      return result;
    };
    // The arrays must not be read, whole, in part, or as a part of the
    // struct holding them: an iteration would see what the ones before it
    // stored, not the value before the loop.
    for (Loc read : frame.reads) {
      if (auto element = elements.find(read.root); element != elements.end())
        read = element->second.first;
      for (auto &[loc, st] : filled)
        if (read.root == loc.root &&
            (StringRef(loc.path).starts_with(read.path) ||
             StringRef(read.path).starts_with(loc.path)))
          return fail();
    }
    // `term` over the bound index: definitions that vary inlined, and each
    // unknown that varies as a function of the index.
    std::map<std::string, std::string> memo;
    std::function<std::string(StringRef)> over = [&](StringRef term) {
      std::string out;
      for (size_t i = 0; i < term.size();) {
        if (llvm::isAlpha(term[i]) &&
            (i == 0 || (!llvm::isAlnum(term[i - 1]) && term[i - 1] != '#'))) {
          size_t j = i + 1;
          while (j < term.size() && llvm::isAlnum(term[j]))
            ++j;
          std::string name = term.slice(i, j).str();
          if (name != k && varies(name)) {
            auto [it, inserted] = memo.try_emplace(name, "");
            if (inserted) {
              if (auto def = definitions.find(name); def != definitions.end()) {
                it->second = over(def->second);
              } else {
                std::string fn = "sk" + std::to_string(counter++);
                prelude += "(declare-fun " + fn + " (" + index.str() + ") " +
                           sorts[name].str() + ")\n";
                it->second = "(" + fn + " " + k + ")";
              }
            }
            out += memo[name];
          } else {
            out += name;
          }
          i = j;
          continue;
        }
        out += term[i++];
      }
      return out;
    };
    std::string range = "(and (bvsle " + bvConst(0, 64) + " " + k +
                        ") (bvslt " + k + " " + count + "))";
    std::string all = over(end.pc);
    State after = state;
    for (auto &[loc, st] : filled) {
      Sort sort = sortOfTerm(st.value);
      std::string fn = "elem" + std::to_string(sort.isBool ? 1 : sort.width) +
                       (sort.isBool ? "b" : "");
      std::string updated = declare({false, 64, false}, "h");
      elem(updated, k, sort); // Declares the function.
      facts.push_back("(= " + lenOf(updated) + " " + lenOf(st.old) + ")");
      facts.push_back("(forall ((j (_ BitVec 64))) (! (=> (not (and (bvsle " +
                      bvConst(0, 64) + " j) (bvslt j " + count + "))) (= (" +
                      fn + " " + updated + " j) (" + fn + " " + st.old +
                      " j))) :pattern ((" + fn + " " + updated + " j))))");
      all = "(and " + all + " (= (" + fn + " " + updated + " " + k + ") " +
            over(st.value) + "))";
      store(loc, after, updated);
    }
    after.pc = define({true, 1, false},
                      "(and " + state.pc + " (forall ((" + k + " " +
                          index.str() + ")) (=> " + range + " " + all + ")))",
                      "r");
    after.yields = state.yields;
    state = std::move(after);
    return true;
  }

  /// A `comptime for` over `range(count)` with a small constant count: its
  /// body, walked once per iteration with the iteration's value, as
  /// elaboration unrolls it. What the iterations do adds up exactly (a
  /// counter the body increments), where the loop abstraction keeps only
  /// what holds for an arbitrary iteration. Only a loop that changes an
  /// integer variable from outside it (directly or in a closure it calls):
  /// for any other the abstraction loses nothing, and unrolling every short
  /// loop more than doubled the solver's work on the kernels. At most 8
  /// iterations, and 16 bodies through nested loops.
  bool unrollComptimeFor(Operation *loop, const std::string &iterator,
                         const std::string &count, State &state) {
    static llvm::Regex constRe("^\\(_ bv([0-9]+) 64\\)$");
    SmallVector<StringRef> m;
    uint64_t n;
    if (iterator.empty() || !constRe.match(count, &m) ||
        m[1].getAsInteger(10, n) || n > 8 ||
        unrolledBodies * std::max<uint64_t>(n, 1) > 16 ||
        comptimeIterations.count(iterator))
      return false;
    std::optional<llvm::DenseSet<Value>> written = writtenRoots(loop);
    if (!written || llvm::none_of(*written, [&](Value root) {
          Operation *def = root.getDefiningOp();
          if (def && (loop->isAncestor(def) ||
                      def->getParentOfType<LIT::FnOp>() != fn))
            return false; // The loop's own local, or a closure's.
          return isIntPlace(placeType(Loc{root, ""}));
        }))
      return false;
    uint64_t outer = unrolledBodies;
    unrolledBodies *= std::max<uint64_t>(n, 1);
    Block &body = loop->getRegion(0).front();
    SmallVector<State> exits;
    State current = state;
    current.yields.clear();
    for (uint64_t k = 0; k < n && current.alive; ++k) {
      comptimeIterations[iterator] = bvConst(k, 64);
      // The body's parameter constants are this iteration's.
      loop->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
      LoopFrame frame{labelOf(loop), true, {}, {}, {}, {}, {}};
      loops.push_back(&frame);
      State iteration = current;
      walkBlock(body, iteration);
      loops.pop_back();
      // Falling off the body, or `continue`, starts the next iteration.
      if (iteration.alive)
        frame.continues.push_back(iteration);
      llvm::append_range(exits, frame.breaks);
      current = merge(frame.continues);
    }
    comptimeIterations.erase(iterator);
    loop->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
    unrolledBodies = outer;
    if (current.alive)
      exits.push_back(current);
    State exit = merge(exits);
    exit.yields = state.yields;
    state = std::move(exit);
    return true;
  }

  /// Whether all that `loop` (and the local closures it calls) does to the
  /// variable `root`, a range or a collection's iterator, is to call
  /// `__next__` on it: no store to it, and no other call that may write it.
  bool onlyAdvanced(Operation *loop, Value root) {
    bool only = true;
    SmallVector<Operation *> work{loop};
    llvm::SmallPtrSet<Operation *, 4> seen{loop};
    auto names = [&](Value ref) {
      std::optional<Loc> loc = placeOf(ref);
      return !loc || loc->root == root;
    };
    while (only && !work.empty())
      work.pop_back_val()->walk([&](Operation *op) {
        if (!only)
          return;
        if (Value dest = writtenRef(op)) {
          only = !names(dest);
        } else if (auto call = dyn_cast<LIT::CallOp>(op)) {
          if (LIT::FnOp member = closureMember(call);
              member && seen.insert(member.getOperation()).second)
            work.push_back(member.getOperation());
          bool takes = false;
          for (Value operand : call.getOperands())
            if (auto ref = dyn_cast<LIT::RefType>(operand.getType());
                ref && !ref.isMutableKnown(false) && names(operand))
              takes = true;
          // The error and result slots of `__next__` are other variables;
          // a reference that names no known place may be this one.
          if (takes) {
            std::optional<CalleeName> name = calleeName(call.getCallee());
            std::optional<Loc> self = call.getNumOperands()
                                          ? placeOf(call.getOperands()[0])
                                          : std::nullopt;
            only =
                name && self && self->root == root &&
                (StringRef(name->path).starts_with("std::builtin::range::") ||
                 StringRef(name->path).starts_with("std::collections::") ||
                 StringRef(name->path)
                     .starts_with("std::iter::__init__::_Enumerate::")) &&
                StringRef(name->path).contains("::__next__") &&
                llvm::all_of(call.getOperands().drop_front(),
                             [&](Value operand) {
                               std::optional<Loc> loc = placeOf(operand);
                               return loc && loc->root != root;
                             });
          }
        }
      });
    return only;
  }

  void walkLoopBody(Operation *loop, Block &bodyBlock, bool comptime,
                    State &state) {
    // The loop head: what the loop may write holds an unknown there, bound
    // by the invariants found below.
    std::optional<llvm::DenseSet<Value>> written = writtenRoots(loop);
    DenseMap<Value, std::set<std::string>> fields = storedPaths;
    // The allocations the loop may write, free or move out of hold unknown
    // states at the head (`keepAllocationState` keeps what it cannot
    // change).
    if (written && mayTouchAllocations(loop))
      for (const Loc &place : allocationPlaces)
        if (state.env.count(Loc{place.root, place.path + "/alive"}))
          written->insert(place.root);
    // Locals declared in the loop are written whole.
    loop->walk([&](LIT::VarDeclOp decl) { fields.erase(decl->getResult(0)); });
    State before = state;
    before.yields.clear();
    State head = before;
    head.pc = define({true, 1, false}, before.pc, "r");
    std::string headReach = head.pc;
    if (written) {
      // In the function's order, so the unknowns are named the same each run.
      SmallVector<Value> sorted(written->begin(), written->end());
      llvm::sort(sorted, [&](Value a, Value b) {
        return order.lookup(a) < order.lookup(b);
      });
      for (Value root : sorted) {
        Loc loc{root, ""};
        // Only fields of it are written (`self.stage = next`): the others
        // keep their values.
        if (auto paths = fields.find(root);
            paths != fields.end() && !paths->second.empty() &&
            !paths->second.count("")) {
          for (const std::string &path : paths->second)
            forget(Loc{root, path}, head);
          continue;
        }
        head.env[loc] = declare(sortOf(placeType(loc)), "l");
        for (auto it = head.env.begin(); it != head.env.end();)
          it = it->first.root == root && !it->first.path.empty()
                   ? head.env.erase(it)
                   : std::next(it);
        head.refs.erase(loc);
        // A range the loop only advances keeps its end and its step, and
        // an iterator the length it started with: they are not candidates
        // for the invariant search, which the two more unknowns per strided
        // loop made several times larger (and which, with many loops
        // before, did not always find the length again).
        for (const char *field : {"/end", "/step", "/length", "/_inner/length"})
          if (auto it = before.env.find(Loc{root, field});
              it != before.env.end() && onlyAdvanced(loop, root))
            head.env[Loc{root, field}] = it->second;
      }
      keepAllocationState(loop, before, head);
    } else {
      // Anything a reference leads to: not a variable that is never
      // borrowed and that the loop does not write, nor the end and step of
      // such a range that it only advances.
      pinBorrowed(head);
      std::map<Loc, std::string> kept;
      for (auto &[loc, value] : head.env) {
        if (!unborrowed.count(loc.root))
          continue;
        if (!storedRoots.count(loc.root) ||
            ((loc.path == "/end" || loc.path == "/step" ||
              loc.path == "/length" || loc.path == "/_inner/length") &&
             onlyAdvanced(loop, loc.root)))
          kept.insert({loc, value});
      }
      // What such a `ref` local refers to does not change either.
      std::map<Loc, Loc> keptRefs;
      for (auto &[loc, target] : head.refs)
        if (unborrowed.count(loc.root) && !storedRoots.count(loc.root))
          keptRefs.insert({loc, target});
      havocAll(head);
      head.env = std::move(kept);
      head.refs = std::move(keptRefs);
      keepAllocationState(loop, before, head);
    }
    // An iteration starts with the memory behind pointers as the ones
    // before it left it.
    if (head.heap == before.heap && codeWritesHeap(loop))
      freshHeap(head);
    if (written)
      assumeInvariantsAtHead(head, *written);
    State headAtEntry = head;
    LoopFrame frame{labelOf(loop), comptime, {}, {}, {}, {}, {}};
    loops.push_back(&frame);
    State body = head;
    walkBlock(bodyBlock, body);
    loops.pop_back();
    if (typeInvariants) {
      closeOpenedInLoop(head.open, body);
      for (State &next : frame.continues)
        closeOpenedInLoop(head.open, next);
    }
    if (body.alive) // Falling off the body starts the next iteration.
      frame.continues.push_back(body);
    ++loopsAnalyzed;
    invariantLoop = loop;
    findInvariants(frame, before, headAtEntry, headReach, written);
    State exit = merge(frame.breaks);
    exit.yields = state.yields;
    state = std::move(exit);
  }

  /// Houdini: keep the candidate invariants that hold on entry and are kept
  /// by every iteration, assuming all kept candidates; assert them at the
  /// loop head (under its reachability).
  /// The loop whose invariants are searched for.
  Operation *invariantLoop = nullptr;
  /// What the loop adds to the integer variable at `place` in each
  /// iteration, when that is one `place += c` with a comptime `c`.
  MaybeTerm incrementOf(Operation *loop, const Loc &place) {
    MaybeTerm amount;
    unsigned found = 0;
    if (!loop)
      return std::nullopt;
    loop->walk([&](LIT::CallOp call) {
      std::optional<CalleeName> name = calleeName(call.getCallee());
      if (!name || call.getNumOperands() != 2 ||
          !StringRef(name->path).starts_with("std::simd::SIMD::__iadd__("))
        return;
      std::optional<Loc> target = placeOf(call.getOperands()[0]);
      if (!target || !(*target == place))
        return;
      ++found;
      if (auto cst = call.getOperands()[1].getDefiningOp<ParamConstantOp>()) {
        std::string c = paramTerm(cst.getValue(), Sort{false, 64, true});
        if (!sortOfTerm(c).isBool && sortOfTerm(c).width == 64)
          amount = c;
      }
    });
    return found == 1 ? amount : std::nullopt;
  }

  void findInvariants(const LoopFrame &frame, State &before, State &head,
                      StringRef headReach,
                      const std::optional<llvm::DenseSet<Value>> &written) {
    // An unreachable loop (in a `comptime if` arm that is not compiled)
    // needs none.
    if (std::optional<bool> reachable = decided(before.pc);
        reachable && !*reachable)
      return;
    // Integer places the body reads and may change, and that its conditions
    // depend on.
    llvm::StringSet<> relevant = closure(frame.conditions);
    SmallVector<Loc> places, handles;
    SmallVector<std::string> keptTerms;
    for (const Loc &loc : frame.loaded) {
      if (written && !written->count(loc.root))
        continue;
      std::string h = load(loc, head, Sort{false, 64, false});
      Sort sort = sortOfTerm(h);
      if (sort.isBool || sort.width != 64)
        continue;
      // What the loop head kept from before the loop (a range's end) needs
      // no invariant.
      if (auto kept = before.env.find(loc);
          kept != before.env.end() && kept->second == h) {
        keptTerms.push_back(h); // Still a bound to compare the others with.
        continue;
      }
      if (!relevant.contains(h))
        continue;
      // A whole variable of another type (a list, whose length the
      // conditions read) is a handle, not an integer: only whether it still
      // holds its value on entry means something, not its bounds. (A
      // field's type is not tracked; fields are kept.)
      if (loc.path.empty() && !isScalar(placeType(loc))) {
        handles.push_back(loc);
        continue;
      }
      places.push_back(loc);
    }
    if (places.empty() && handles.empty() && frame.lengths.empty())
      return;
    // Terms that do not change in the loop: values before it, and lengths
    // of lists it does not change.
    std::set<std::string> headNames;
    for (const Loc &loc : places)
      headNames.insert(load(loc, head, Sort{false, 64, true}));
    SmallVector<std::string> fixed(keptTerms.begin(), keptTerms.end());
    for (const Loc &loc : places)
      fixed.push_back(load(loc, before, Sort{false, 64, true}));
    for (const std::string &length : frame.lengths)
      if (llvm::none_of(headNames, [&](const std::string &name) {
            return llvm::is_contained(namesIn(length), name);
          }) &&
          llvm::any_of(namesIn(length), [&](const std::string &name) {
            return relevant.contains(name);
          }))
        fixed.push_back(length);
    // The integer parameters the loop's conditions depend on (`stage_cnt`
    // in `raw_next == Self.stage_cnt`): bounds as good as a value from
    // before the loop.
    for (const auto &[key, name] : parameterValues)
      if (relevant.contains(name))
        if (auto it = sorts.find(name);
            it != sorts.end() && !it->second.isBool && it->second.width == 64)
          fixed.push_back(name);
    std::sort(fixed.begin(), fixed.end());
    fixed.erase(std::unique(fixed.begin(), fixed.end()), fixed.end());
    // Lists the loop changes and whose lengths it reads: their lengths are
    // candidates too, against the same terms and the integer variables.
    SmallVector<Loc> lists;
    for (const Loc &loc : frame.loaded) {
      if ((written && !written->count(loc.root)) || !loc.path.empty())
        continue;
      std::string h = load(loc, head, Sort{false, 64, false});
      if (llvm::any_of(frame.lengths, [&](const std::string &length) {
            return llvm::is_contained(namesIn(length), h);
          }))
        lists.push_back(loc);
    }
    for (const Loc &loc : lists) {
      std::string before0 = load(loc, before, Sort{false, 64, false});
      fixed.push_back(lenOf(before0));
    }
    std::sort(fixed.begin(), fixed.end());
    fixed.erase(std::unique(fixed.begin(), fixed.end()), fixed.end());
    // Whether an iteration may change the value at `loc`: some end of the
    // body holds another term for it than the loop head.
    auto changes = [&](const Loc &loc) {
      std::string h = load(loc, head, Sort{false, 64, false});
      return llvm::any_of(frame.continues, [&](const State &end) {
        return load(loc, const_cast<State &>(end), Sort{false, 64, false}) !=
               h;
      });
    };
    SmallVector<Candidate> candidates;
    for (const Loc &loc : handles)
      candidates.push_back(
          {loc, "=", std::nullopt, load(loc, before, Sort{false, 64, true})});
    for (const Loc &loc : lists) {
      bool resized = changes(loc);
      std::string own = lenOf(load(loc, before, Sort{false, 64, false}));
      candidates.push_back({loc, "bvsge", std::nullopt, bvConst(0, 64), true});
      for (const std::string &t : fixed) {
        // Not against another list's length: a list the loop changes is
        // bounded by its own length on entry and by the loop's variables.
        if (StringRef(t).starts_with("(len ") && t != own)
          continue;
        for (const char *op : {"bvsle", "bvsge"})
          candidates.push_back({loc, op, std::nullopt, t, true});
      }
      for (const Loc &other : places) {
        for (const char *op : {"bvsle", "bvslt", "bvsge"})
          candidates.push_back({loc, op, other, "", true});
        // Only a list and a variable the iteration both change: against
        // one it does not (an iterator's end, a bound), the template
        // restates a bound on the length.
        if (resized && changes(other))
          for (const char *combine : {"bvadd", "bvsub"})
            candidates.push_back({loc, "=", other, "", true, combine});
      }
    }
    for (const Loc &loc : places) {
      // The cursor of a strided range (`evalStridedRange`), by its step.
      if (StringRef(loc.path).ends_with("/start")) {
        Loc step{loc.root,
                 StringRef(loc.path).drop_back(strlen("/start")).str() +
                     "/step"};
        if (before.env.count(step)) {
          candidates.push_back({loc, "=", step, "", false, "", true});
          for (const Loc &other : places)
            if (!(other == loc) && other.root != loc.root && changes(other))
              candidates.push_back(
                  {loc, "=", step, "", false, "", true, other});
        }
      }
      // A variable the body adds a comptime amount to, beside a unit
      // range: that amount times the iterations so far.
      if (StringRef(loc.path).ends_with("/curr"))
        for (const Loc &other : places)
          if (other.root != loc.root && other.path.empty() && changes(other))
            // By a constant amount only: by a parameter the relation is a
            // product of unknowns, and sending every obligation about the
            // variable through the exact integer retry took a kernel's
            // loaders from 80 s to over an hour.
            if (MaybeTerm amount = incrementOf(invariantLoop, other);
                amount && StringRef(*amount).starts_with("(_ bv"))
              candidates.push_back(
                  {other, "=", loc, "", false, "", false, std::nullopt,
                   *amount});
      candidates.push_back({loc, "bvsge", std::nullopt, bvConst(0, 64)});
      for (const std::string &t : fixed)
        for (const char *op : {"bvsle", "bvslt", "bvsge"})
          candidates.push_back({loc, op, std::nullopt, t});
      for (const Loc &other : places)
        if (!(other == loc))
          for (const char *op : {"bvsle", "bvslt"})
            candidates.push_back({loc, op, other, ""});
      // A counter the body steps beside a loop's cursor (`i += 1` in `for
      // el in xs`, or in `for j in range(n)`): equal to the cursor, or
      // with it what the two were on entry (`i -= 1`).
      if (loc.path.empty() && changes(loc))
        for (const Loc &other : places)
          if (other.root != loc.root && changes(other) &&
              (StringRef(other.path).ends_with("/index") ||
               StringRef(other.path).ends_with("/seen") ||
               StringRef(other.path).ends_with("/curr"))) {
            candidates.push_back({loc, "=", other, ""});
            candidates.push_back({loc, "=", other, "", false, "bvadd"});
          }
    }
    auto render = [&](const Candidate &c, State &at) {
      if (!c.scale.empty()) {
        Sort i64{false, 64, true};
        std::string start = load(*c.rhsLoc, before, i64);
        // `(cursor - start) * scale`, with the cursor's step multiplied
        // out (`(i + 1) * c` as `i * c + c`): the product of two unknowns
        // is then the same term before and after an iteration, and the
        // solver need not multiply.
        std::function<std::string(const std::string &, int)> scaled =
            [&](const std::string &cursor, int depth) -> std::string {
          if (auto def = definitions.find(cursor);
              def != definitions.end() && depth < 4)
            if (std::optional<std::vector<SExpr>> parsed =
                    parseSExprs(def->second);
                parsed && parsed->size() == 1) {
              const SExpr &e = (*parsed)[0];
              auto atom = [](const SExpr &x) { return x.list.empty(); };
              auto constant = [](const SExpr &x) {
                return x.list.size() == 3 && x.list[0].atom == "_";
              };
              if (e.list.size() == 4 && e.list[0].atom == "ite" &&
                  atom(e.list[1]) && atom(e.list[2]) && atom(e.list[3]))
                return "(ite " + e.list[1].atom + " " +
                       scaled(e.list[2].atom, depth + 1) + " " +
                       scaled(e.list[3].atom, depth + 1) + ")";
              if (e.list.size() == 3 && e.list[0].atom == "bvadd" &&
                  atom(e.list[1]) && constant(e.list[2]))
                return "(bvadd " + scaled(e.list[1].atom, depth + 1) +
                       " (bvmul (_ " + e.list[2].list[1].atom + " 64) " +
                       c.scale + "))";
            }
          // A term of its own: the exact integer retry looks for the
          // products the script defines.
          return define(i64, "(bvmul " +
                                 define(i64, "(bvsub " + cursor + " " + start +
                                                 ")") +
                                 " " + c.scale + ")");
        };
        return "(= (bvsub " + load(c.lhs, at, i64) + " " +
               load(c.lhs, before, i64) + ") " +
               scaled(load(*c.rhsLoc, at, i64), 0) + ")";
      }
      if (c.stride) {
        std::string start0 = load(c.lhs, before, Sort{false, 64, true});
        std::string step0 = load(*c.rhsLoc, before, Sort{false, 64, true});
        if (c.counter)
          return "(= (bvsub " + load(c.lhs, at, Sort{false, 64, true}) + " " +
                 start0 + ") (bvmul (bvsub " +
                 load(*c.counter, at, Sort{false, 64, true}) + " " +
                 load(*c.counter, before, Sort{false, 64, true}) + ") " +
                 step0 + "))";
        return "(= (bvsrem (bvsub " + load(c.lhs, at, Sort{false, 64, true}) +
               " " + start0 + ") " + step0 + ") " + bvConst(0, 64) + ")";
      }
      if (!c.combine.empty()) {
        auto value = [&](State &in) {
          std::string lhs = load(c.lhs, in, Sort{false, 64, true});
          if (c.length)
            lhs = lenOf(lhs);
          return "(" + c.combine + " " + lhs + " " +
                 load(*c.rhsLoc, in, Sort{false, 64, true}) + ")";
        };
        return "(= " + value(at) + " " + value(before) + ")";
      }
      std::string lhs = load(c.lhs, at, Sort{false, 64, true});
      if (c.length)
        lhs = lenOf(lhs);
      std::string rhs =
          c.rhsLoc ? load(*c.rhsLoc, at, Sort{false, 64, true}) : c.rhsTerm;
      return "(" + c.op + " " + lhs + " " + rhs + ")";
    };
    SmallVector<State *> ends;
    for (const State &s : frame.continues)
      ends.push_back(const_cast<State *>(&s));
    auto houdini = [&](ArrayRef<Candidate> set) {
      std::vector<bool> kept(set.size(), true);
      // Whether a candidate holds on entry does not depend on the others:
      // decided once, by models, before the rounds, which then ask only
      // whether an iteration keeps the candidates. Asked one by one, the
      // candidates that fail on entry each cost a search for a model of
      // the whole prelude (a test with many `List` calls: 6.7 s for 402
      // candidates, 0.1 s by models). When the solver cannot decide them
      // by models, the rounds ask entry as well, candidate by candidate.
      bool entry = true;
      {
        SmallVector<std::string> goals;
        for (const Candidate &c : set)
          goals.push_back(render(c, before));
        ModelSearch search = refuteByModels(
            {before.pc}, goals, houdiniLimit(),
            dumpPrefix + ".entry" + std::to_string(houdiniRuns++) + "-");
        for (size_t i = 0; i < set.size(); ++i)
          if (search.refuted[i])
            kept[i] = false;
        entry = !search.decided;
      }
      const size_t per = (entry ? 1 : 0) + ends.size();
      // A round over the kept candidates in `only` (all of them without
      // it), candidate by candidate; returns whether any was dropped.
      auto perCandidate = [&](const std::vector<bool> *only) {
        // The queries, in the order `rebuild` emits them.
        SmallVector<size_t> asked;
        for (size_t i = 0; i < set.size(); ++i)
          if (kept[i] && (!only || (*only)[i]))
            asked.append(per, i);
        if (asked.empty())
          return false;
        std::string text =
            rebuild(set, kept, before, head, ends, render, entry, only);
        std::string run = dumpPrefix + ".houdini" + std::to_string(houdiniRuns++);
        std::optional<SmallVector<Answer>> answers =
            runZ3(solver, text, run, liveSolver());
        if (answers)
          runCases(text, *answers, run);
        // With `invariant-retry`: a candidate left undecided, and not
        // refuted, is asked once more alone with four times the limit.
        // After a large body (a kernel's unrolled iterations) the
        // invariants that relate a counter to the next loop's cursor need
        // slightly more than the limit (1.2M to 2M against 1M), on entry
        // or to be kept, and which ones changes with the script. Off by
        // default: the invariants it keeps turn obligations a kernel
        // without clauses fails quickly into ones asked up to the full
        // limit (gemv: 1380M of work without it, 2020M with it).
        std::vector<bool> open(set.size(), false), refuted(set.size(), false);
        if (answers)
          for (auto [k, i] : llvm::enumerate(asked))
            if (k < answers->size()) {
              if ((*answers)[k] == Answer::Unknown)
                open[i] = true;
              else if ((*answers)[k] != Answer::Proven)
                refuted[i] = true;
            }
        unsigned undecided = 0;
        for (size_t i = 0; i < set.size(); ++i) {
          open[i] = open[i] && !refuted[i];
          undecided += open[i];
        }
        // Without it: a round's few undecided candidates (at most 8) are
        // asked once more with twice the limit. A query at the edge of the
        // limit otherwise flips with any change in the script (the number
        // of constants declared), taking proofs with it, and the cost is
        // bounded; a kernel's rounds, with many undecided, pay nothing.
        if (undecided && (solver.invariantRetry || undecided <= 8)) {
          SmallVector<size_t> again;
          for (size_t i = 0; i < set.size(); ++i)
            if (kept[i] && open[i])
              again.append(per, i);
          std::string retry =
              rebuild(set, kept, before, head, ends, render, entry, &open,
                      solver.invariantRetry ? 4 : 2);
          std::string name =
              dumpPrefix + ".houdini" + std::to_string(houdiniRuns++);
          std::optional<SmallVector<Answer>> more =
              runZ3(solver, retry, name, liveSolver());
          std::vector<bool> failed(set.size(), false);
          for (auto [k, i] : llvm::enumerate(again))
            if (!more || k >= more->size() || (*more)[k] != Answer::Proven)
              failed[i] = true;
          for (auto [k, i] : llvm::enumerate(asked))
            if (open[i] && !failed[i] && k < answers->size() &&
                (*answers)[k] == Answer::Unknown)
              (*answers)[k] = Answer::Proven;
        }
        bool changed = false;
        for (auto [k, i] : llvm::enumerate(asked)) {
          bool proven = answers && k < answers->size() &&
                        (*answers)[k] == Answer::Proven;
          if (!proven && kept[i]) {
            kept[i] = false;
            changed = true;
          }
        }
        return changed;
      };
      // A round by models (`refuteByModels`), of the candidates not
      // relating a length to a loop variable (`combine`: assumed only in
      // their own queries, see `rebuild`): at each end of the body, whether
      // the kept candidates, assumed at the head, all hold there. Returns
      // whether any was dropped, or nothing when the solver could not
      // decide, which a round candidate by candidate then does.
      auto byModels = [&]() -> std::optional<bool> {
        bool changed = false;
        SmallVector<std::string> premises;
        for (size_t i = 0; i < set.size(); ++i)
          if (kept[i] && set[i].combine.empty())
            premises.push_back(render(set[i], head));
        for (State *end : ends) {
          SmallVector<std::string> goals;
          SmallVector<size_t> which;
          for (size_t i = 0; i < set.size(); ++i)
            if (kept[i] && set[i].combine.empty()) {
              goals.push_back(render(set[i], *end));
              which.push_back(i);
            }
          if (goals.empty())
            break;
          SmallVector<std::string> assumptions{end->pc};
          assumptions.append(premises.begin(), premises.end());
          ModelSearch search = refuteByModels(
              assumptions, goals, houdiniLimit(),
              dumpPrefix + ".keep" + std::to_string(houdiniRuns++) + "-");
          for (auto [k, i] : llvm::enumerate(which))
            if (search.refuted[k]) {
              kept[i] = false;
              changed = true;
            }
          if (!search.decided)
            return std::nullopt;
        }
        return changed;
      };
      // The rounds, until none drops a candidate: what is kept then holds
      // on entry and is kept by an iteration under itself. The candidates
      // kept by a round that still dropped some were shown kept only under
      // the dropped ones: not invariants.
      bool converged = per == 0;
      for (unsigned round = 0; round < 16 && per; ++round) {
        bool changed;
        if (std::optional<bool> dropped = entry ? std::nullopt : byModels()) {
          std::vector<bool> combine(set.size(), false);
          for (size_t i = 0; i < set.size(); ++i)
            combine[i] = kept[i] && !set[i].combine.empty();
          bool more = perCandidate(&combine);
          changed = *dropped || more;
        } else {
          changed = perCandidate(nullptr);
        }
        if (!changed) {
          converged = true;
          break;
        }
      }
      if (!converged)
        kept.assign(set.size(), false);
      for (size_t i = 0; i < set.size(); ++i)
        if (kept[i]) {
          facts.push_back(
              ("(=> " + headReach + " " + render(set[i], head) + ")")
                  .str());
          ++invariantsFound;
        }
    };
    // The same candidate from two templates (`len(xs) >= 0` from the bound
    // against 0 and from a fixed 0) is asked once.
    {
      std::set<std::string> seen;
      llvm::erase_if(candidates, [&](const Candidate &c) {
        return !seen.insert(render(c, head)).second;
      });
    }
    // The templates relating a length to a loop variable last, so that
    // `rebuild` can keep them out of the others' assumptions.
    std::stable_partition(candidates.begin(), candidates.end(),
                          [](const Candidate &c) { return c.combine.empty(); });
    houdini(candidates);
  }

  /// The work limit of a loop-invariant candidate's query, `scale` times
  /// the usual one: a twentieth of the function's budget (its own, where
  /// it has one: a launched kernel's generic proof), capped by
  /// `houdini-rlimit`, and never above the budget. A candidate the solver
  /// cannot decide within it is dropped, which is sound: it is only not
  /// assumed.
  unsigned houdiniLimit(unsigned scale = 1) const {
    unsigned budget = queryRlimit ? queryRlimit : solver.rlimit;
    unsigned limit = std::max(1u, budget / 20);
    if (solver.houdiniRlimit)
      limit = std::min(limit, solver.houdiniRlimit);
    if (scale > 1)
      limit = std::min<uint64_t>(uint64_t(limit) * scale, budget);
    return limit;
  }

  /// What `refuteByModels` found: the goals a model refuted, and whether
  /// the others were seen to hold (`decided`); when not, nothing is known
  /// of them.
  struct ModelSearch {
    std::vector<bool> refuted;
    bool decided = false;
  };

  /// Which of `goals` hold under `assumptions`, found by models: one query
  /// asks whether all the goals still standing hold, and a model of its
  /// failure refutes every goal false in it, so a few queries decide what
  /// asking each goal alone takes hundreds. A query has the work limit of
  /// the queries it stands for (`limit` for each goal standing), within
  /// the function's budget. Stops, undecided, at the solver's `unknown` or
  /// at a model refuting nothing. The scripts are dumped as `dumpName`
  /// followed by the query's number.
  ModelSearch refuteByModels(ArrayRef<std::string> assumptions,
                             ArrayRef<std::string> goals, unsigned limit,
                             const Twine &dumpName) {
    ModelSearch search{std::vector<bool>(goals.size(), false), false};
    for (unsigned n = 0; n < 64; ++n) {
      SmallVector<size_t> standing;
      for (size_t i = 0; i < goals.size(); ++i)
        if (!search.refuted[i])
          standing.push_back(i);
      if (standing.empty()) {
        search.decided = true;
        return search;
      }
      std::string text = header() + "(echo \"@@\")\n(push 1)\n";
      for (const std::string &a : assumptions)
        text += "(assert " + a + ")\n";
      std::string all;
      if (standing.size() == 1) {
        all = goals[standing[0]];
      } else {
        all = "(and";
        for (size_t i : standing)
          all += " " + goals[i];
        all += ")";
      }
      uint64_t budget = queryRlimit ? queryRlimit : solver.rlimit;
      uint64_t batch = std::min(uint64_t(limit) * standing.size(), budget);
      text += "(assert (not " + all + "))\n(set-option :rlimit " +
              std::to_string(batch) +
              ")\n(check-sat)\n(set-option :rlimit 0)\n(get-value (";
      for (size_t i : standing)
        text += " " + goals[i];
      text += "))\n(pop 1)\n";
      std::optional<ModelAnswer> answer =
          runModelScript(solver, text, (dumpName + Twine(n)).str(),
                         standing.size(), liveSolver());
      if (!answer || answer->answer == Answer::Unknown)
        return search;
      if (answer->answer == Answer::Proven) {
        search.decided = true;
        return search;
      }
      bool any = false;
      for (auto [k, i] : llvm::enumerate(standing))
        if (!answer->values[k]) {
          search.refuted[i] = true;
          any = true;
        }
      if (!any)
        return search;
    }
    return search;
  }

  /// The Houdini script for the kept candidates: rendering first (which may
  /// add definitions to the prelude), then the header, then the queries
  /// (whether a candidate holds on entry only with `entry`); of the
  /// candidates in `only` alone (all kept ones are assumed), with `scale`
  /// times the limit, when asking again what was left undecided.
  template <typename Render>
  std::string rebuild(ArrayRef<Candidate> candidates,
                      const std::vector<bool> &kept, State &before, State &head,
                      ArrayRef<State *> ends, Render &render, bool entry,
                      const std::vector<bool> *only = nullptr,
                      unsigned scale = 1) {
    // The templates relating a length to a loop variable (`combine`, last)
    // are assumed only in their own queries: assumed in every query, they
    // made z3 much slower on the whole script, although each query alone
    // stayed quick.
    SmallVector<std::string> assumed;
    size_t plain = 0;
    for (size_t i = 0; i < candidates.size(); ++i)
      if (kept[i]) {
        assumed.push_back(render(candidates[i], head));
        if (candidates[i].combine.empty())
          plain = assumed.size();
      }
    std::string queries;
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (!kept[i] || (only && !(*only)[i]))
        continue;
      ArrayRef<std::string> premises(assumed);
      if (candidates[i].combine.empty())
        premises = premises.take_front(plain);
      unsigned limit = houdiniLimit(scale);
      if (entry)
        queries += query({before.pc}, render(candidates[i], before), limit);
      for (State *end : ends) {
        SmallVector<std::string> assumptions{end->pc};
        assumptions.append(premises.begin(), premises.end());
        queries += query(assumptions, render(candidates[i], *end), limit);
      }
    }
    return header() + queries;
  }

  /// The value loaded through `ref`, a result of a `comptime if` whose
  /// arms each yield a reference to a known place: the value of the place
  /// of the first arm whose condition holds (the conditions as
  /// `walkComptimeIf` evaluates them, so the same choice).
  MaybeTerm loadChosen(Value ref, State &state, Sort sort) {
    while (auto rebind = ref.getDefiningOp<RebindOp>())
      ref = rebind->getOperand(0);
    Operation *op = ref.getDefiningOp();
    auto ifOp = op ? dyn_cast<HLCF::ComptimeIfOp>(op) : HLCF::ComptimeIfOp();
    if (!ifOp || op->getNumRegions() != ifOp.getConds().size() + 1)
      return std::nullopt;
    unsigned index = cast<OpResult>(ref).getResultNumber();
    SmallVector<std::string> loaded;
    for (Region &region : op->getRegions()) {
      if (region.empty() || region.front().empty())
        return std::nullopt;
      Operation *yield = region.front().getTerminator();
      if (!yield || index >= yield->getNumOperands())
        return std::nullopt;
      std::optional<Loc> loc = placeOf(yield->getOperand(index));
      if (!loc)
        return std::nullopt;
      loaded.push_back(load(*loc, state, sort));
    }
    std::string value = loaded.back();
    for (size_t i = ifOp.getConds().size(); i-- > 0;) {
      auto typed = dyn_cast<TypedAttr>(ifOp.getConds()[i]);
      if (!typed)
        return std::nullopt;
      value = "(ite " + paramTerm(typed, {true, 1, false}) + " " + loaded[i] +
              " " + value + ")";
    }
    return define(sort, value);
  }

  void bindResults(Operation *op, ArrayRef<std::string> terms) {
    for (auto [i, result] : llvm::enumerate(op->getResults()))
      values[result] = i < terms.size() ? terms[i]
                                        : declare(sortOf(result.getType()));
  }

  /// Whether a clause that is the invariant of struct `invariant` (none: an
  /// ordinary clause) may be assumed. In a build, only one of the standard
  /// library: code outside a struct can write its fields, which nothing
  /// checks, so a proof that removes a check must not rest on it.
  bool mayAssumeInvariant(std::optional<StringRef> invariant) const {
    return !invariant || solver.checkedClauses.empty() ||
           solver.trustedInvariants.contains(*invariant);
  }

  /// The function's own postcondition, where it returns.
  void proveEnsures(EnsuresOp ensures, State &state) {
    // Reported at the return the clauses are checked for: the `return`
    // statement (the ops between them, such as the load of an unnamed
    // result, are at the function's location), or the function where it
    // ends without one.
    Operation *next = ensures->getNextNode();
    while (next && isa<EnsuresOp>(next))
      next = next->getNextNode();
    Operation *ret = next;
    while (ret && !isa<HLCF::ReturnOp>(ret))
      ret = ret->getNextNode();
    Location at = ret    ? ret->getLoc()
                  : next ? next->getLoc()
                         : ensures.getLoc();
    Obligation ob{state.pc, "false", at, ensures.getLoc(), displayName(fn)};
    ob.postcondition = true;
    if (std::optional<StringRef> invariant = ensures.getInvariant())
      ob.invariant = invariant->str();
    State *old = entryState ? &*entryState : nullptr;
    if (MaybeTerm cond = instantiate(ensures.getBody(), ensures.getArgs(),
                                     state, {}, {}, old, /*assumed=*/false))
      ob.cond = *cond;
    else
      ob.analyzed = false;
    addObligation(ob);
  }

  /// Where the implementation returns, the trait method's postcondition, on
  /// its arguments and the returned value (for a named result).
  void proveTraitEnsures(Operation *ret, State &state) {
    Block &entry = fn.getFunctionBody().front();
    callResult = ret->getNumOperands() == 1 ? ret->getOperand(0) : Value();
    State *old = entryState ? &*entryState : nullptr;
    for (EnsuresOp ensures : postconditionClauses(refines)) {
      Obligation ob{state.pc, "false", ret->getLoc(), ensures.getLoc(),
                    displayName(refines)};
      ob.postcondition = true;
      ob.implementation = displayName(fn);
      if (MaybeTerm cond =
              instantiate(ensures.getBody(), ensures.getArgs(), state,
                          entry.getArguments(), refines, old, false))
        ob.cond = *cond;
      else
        ob.analyzed = false;
      addObligation(ob);
    }
    callResult = {};
  }

  /// Code the encoder does not follow: memory is unknown after it, and its
  /// obligations are not analyzed.
  void notAnalyzed(Operation *op, State &state) {
    incomplete = true;
    op->walk([&](LIT::CallOp call) {
      if (inContract)
        return;
      if (LIT::FnOp callee = lookup(call))
        if (!callee.getFunctionBody().empty())
          for (Operation &calleeOp : callee.getFunctionBody().front())
            if (auto req = dyn_cast<RequiresOp>(&calleeOp);
                req && !req.getInvariant())
              addObligation({state.pc, "true", call.getLoc(), req.getLoc(),
                             displayName(callee),
                             /*analyzed=*/false});
    });
    havocAll(state);
    setResultsUnknown(op);
  }

  LIT::FnOp lookup(LIT::CallOp call) {
    if (auto witness = dyn_cast<GetWitnessAttr>(call.getCallee())) {
      if (LIT::FnOp impl = selfImpl(witness))
        return impl;
      return traitMethod(witness.getTraitSymbol().getSymbol(),
                         witness.getWitnessName());
    }
    SymbolRefAttr callee = call.getDirectCallee();
    if (!callee)
      return {};
    // Symbols are absolute (`@std::@collections::...`): resolve them from the
    // module, since a `lit.fn` is a symbol table of its own.
    return behindWrapper(
        dyn_cast_or_null<LIT::FnOp>(symbols.lookupSymbolIn(module, callee)));
  }

  /// The call a struct's wrapper for an inherited trait default
  /// (`defaultFnRef`) forwards its arguments to, in order; null for any
  /// other function.
  static LIT::CallOp forwardedCall(LIT::FnOp fn) {
    if (!fn || !fn.getDefaultFnRefAttr() || fn.getFunctionBody().empty())
      return {};
    Block &entry = fn.getFunctionBody().front();
    LIT::CallOp call;
    for (auto op : entry.getOps<LIT::CallOp>()) {
      if (call)
        return {};
      call = op;
    }
    if (!call || call.getOperands() != ValueRange(entry.getArguments()))
      return {};
    return call;
  }

  /// When refining for a struct, a call of a trait method on `Self` (in the
  /// trait's clauses): the struct's own implementation, whose clauses then
  /// hold.
  LIT::FnOp selfImpl(GetWitnessAttr witness) {
    if (selfStruct.empty())
      return {};
    auto ref = dyn_cast<ParamDeclRefAttr>(resolveParam(witness.getTypeValue()));
    if (!ref || !ref.getName().getValue().starts_with("_Self"))
      return {};
    auto it = impls.byKey.find(implKey(witness.getTraitSymbol(),
                                       witness.getWitnessName(), selfStruct));
    return it == impls.byKey.end() ? LIT::FnOp() : it->second;
  }

  /// A generic call (`#kgen.get_witness<T, @Trait, "m($0)">`): the method's
  /// declaration in `trait` or the traits it refines, whose clauses every
  /// implementation provides.
  LIT::FnOp traitMethod(SymbolRefAttr trait, StringAttr method) {
    auto decl = dyn_cast_or_null<LIT::TraitDeclOp>(
        symbols.lookupSymbolIn(module, trait));
    if (!decl)
      return {};
    if (auto fn =
            dyn_cast_or_null<LIT::FnOp>(symbols.lookupSymbolIn(decl, method)))
      return fn;
    for (TraitSymbolAttr parent : decl.getImmediateParents())
      if (LIT::FnOp fn = traitMethod(parent.getSymbol(), method))
        return fn;
    return {};
  }

  //===--------------------------------------------------------------------===//
  // Operations
  //===--------------------------------------------------------------------===//

  void evalOp(Operation *op, State &state) {
    if (auto cst = dyn_cast<ParamConstantOp>(op)) {
      evalConstant(cst);
      return;
    }
    // A parameter's value at run time (`fill` in a clause). An `Optional`
    // parameter built from a value, or from `None` (its default), holds
    // one or not.
    if (auto materialized = dyn_cast<ParamMaterializeOp>(op);
        materialized) {
      Value result = materialized->getResult(0);
      std::string value =
          paramTerm(materialized.getValue(), sortOf(result.getType()));
      values[result] = value;
      auto built = dyn_cast<ParamOperatorAttr>(
          resolveParam(materialized.getValue()));
      if (!built || built.getOpcode() != POC::ApplyResultSlot ||
          built.getOperands().empty())
        return;
      TypedAttr callee = built.getOperands()[0];
      for (auto rebind = dyn_cast<ParamOperatorAttr>(callee);
           rebind && rebind.getOpcode() == POC::Rebind &&
           rebind.getOperands().size() == 1;
           rebind = dyn_cast<ParamOperatorAttr>(callee))
        callee = rebind.getOperands()[0];
      std::optional<CalleeName> name = calleeName(callee);
      StringRef path = name ? StringRef(name->path) : StringRef();
      if (path.consume_front("std::collections::optional::Optional::")) {
        if (path.starts_with("__init__(None)"))
          fieldValues.try_emplace({value, "/has"}, "false");
        else if (path.starts_with("__init__($0$)"))
          fieldValues.try_emplace({value, "/has"}, "true");
      }
      return;
    }
    if (isa<RebindOp>(op)) {
      Value input = op->getOperand(0), result = op->getResult(0);
      values[result] = term(input, state);
      if (auto it = records.find(input); it != records.end())
        records[result] = it->second;
      if (auto it = elements.find(input); it != elements.end())
        elements[result] = it->second;
      return;
    }
    if (auto storeOp = dyn_cast<LIT::RefStoreOp>(op)) {
      Value value = storeOp->getOperand(0), dest = storeOp->getOperand(1);
      // `p[] = v`, `p[unsafe_offset=i] = v`: the element is initialized.
      if (std::optional<Allocation> pointee = pointeeOf(dest))
        markInitialized(*pointee, pointee->offset, true, state);
      if (auto it = elements.find(dest); it != elements.end()) {
        auto [list, index] = it->second;
        storeElement(list, index, term(value, state), state);
        return;
      }
      if (std::optional<Loc> loc = placeOf(dest)) {
        store(*loc, state, term(value, state), value);
      } else if (auto ref = dyn_cast<LIT::RefType>(dest.getType())) {
        // A store through a reference into shared or global memory
        // (`smem_ptr[i] = v`) writes that memory only; one into a part of
        // a variable (an element of a list, through a span of it) keeps
        // the variable's length.
        unsigned heap = state.heap;
        havocOrigin(printed(ref.getOrigin()), state, otherSpace(ref),
                    ref.getElementType());
        // The element behind the pointer holds the value: of the memory
        // behind pointers, this is the write (what else the pointer may
        // refer to, the variables, is unknown by the line above).
        if (std::optional<Loc> cell = cellPlaceOf(dest)) {
          state.heap = heap;
          store(*cell, state, term(value, state), value);
        }
      } else {
        havocAll(state);
      }
      return;
    }
    // A whole value copied over another (`n = other` and `r.lo = n` of a
    // trivially copyable struct): the destination holds the source's
    // value, with what is known of its fields, and no longer its own.
    if (isa<LIT::MemcpyOp>(op)) {
      Value from = op->getOperand(0), to = op->getOperand(1);
      auto ref = dyn_cast<LIT::RefType>(to.getType());
      if (std::optional<Allocation> pointee = pointeeOf(from, true))
        checkInitialized(op->getLoc(), "Pointer.__getitem__", *pointee,
                         pointee->offset, 1, state);
      if (std::optional<Allocation> pointee = pointeeOf(to))
        markInitialized(*pointee, pointee->offset, true, state);
      std::optional<Loc> dst = placeOf(to);
      bool cell = false;
      if (!dst) {
        unsigned heap = state.heap;
        if (ref)
          havocOrigin(printed(ref.getOrigin()), state, otherSpace(ref),
                      ref.getElementType());
        else
          havocAll(state);
        // An element behind a pointer holds the value (as for a store).
        dst = ref ? cellPlaceOf(to) : std::nullopt;
        if (!dst)
          return;
        cell = true;
        state.heap = heap;
      }
      Sort sort = ref ? sortOf(ref.getElementType()) : Sort{false, 64, false};
      std::optional<Loc> src = placeOf(from);
      if (!src)
        src = cellPlaceOf(from);
      if (!src || src->root == dst->root) {
        store(*dst, state, declare(sort, "h"));
        return;
      }
      std::string whole = load(*src, state, sort);
      SmallVector<std::pair<std::string, std::string>> fields;
      for (auto &[loc, value] : state.env)
        if (loc.root == src->root &&
            StringRef(loc.path).starts_with(src->path + "/"))
          fields.push_back({loc.path.substr(src->path.size()), value});
      store(*dst, state, whole);
      for (auto &[field, value] : fields) {
        Loc at{dst->root, dst->path + field};
        // (A cell keeps no values of its own: each is written to it.)
        if (cell)
          store(at, state, value);
        else
          state.env[at] = value;
      }
      return;
    }
    // The field of an integer wrapper value is the value itself.
    if (auto extract = dyn_cast<LIT::StructExtractOp>(op);
        extract && intWrapper(extract.getContainer().getType())) {
      values[extract.getResult()] = term(extract.getContainer(), state);
      return;
    }
    // A field of a struct value (`self.ptr` of a struct passed by value):
    // the field the value was loaded with, else that field of the value,
    // the same wherever it is read from the same value.
    if (auto extract = dyn_cast<LIT::StructExtractOp>(op))
      if (auto field = op->getAttrOfType<StringAttr>("field")) {
        Value container = extract.getContainer(), result = extract.getResult();
        std::string path = "/" + field.getValue().str();
        Sort sort = sortOf(result.getType());
        std::map<std::string, std::string> inner;
        std::string known;
        if (auto it = records.find(container); it != records.end())
          for (auto &[name, term] : it->second) {
            if (name == path)
              known = term;
            else if (StringRef(name).starts_with(path + "/"))
              inner[name.substr(path.size())] = term;
          }
        std::string container_ = term(container, state);
        // A span's `_len`, when nothing determines it, is its `len`.
        if (known.empty() && path == "/_len" && !sort.isBool &&
            sort.width == 64 && isSpanType(container.getType()) &&
            !sortOfTerm(container_).isBool &&
            sortOfTerm(container_).width == 64) {
          known = fieldOf(container_, path, sort, /*declare=*/false);
          if (known.empty())
            known = define(sort, lenOf(container_));
        }
        if (known.empty() && !sortOfTerm(container_).isBool &&
            sortOfTerm(container_).width == 64)
          known = fieldOf(container_, path, sort);
        if (!known.empty() && sortOfTerm(known).isBool == sort.isBool &&
            (sort.isBool || sortOfTerm(known).width == sort.width)) {
          values[result] = known;
          if (!inner.empty())
            records[result] = std::move(inner);
          return;
        }
      }
    if (isa<LIT::RefLoadOp>(op) ||
        op->getName().getStringRef() == "lit.load.consume") {
      Operation *loadOp = op;
      Value ref = loadOp->getOperand(0), result = loadOp->getResult(0);
      // A read of `p[]`, `p[unsafe_offset=i]`, or of a field of one: of an
      // initialized element.
      if (std::optional<Allocation> pointee = pointeeOf(ref, true))
        checkInitialized(op->getLoc(), "Pointer.__getitem__", *pointee,
                         pointee->offset, 1, state);
      if (auto it = elements.find(ref); it != elements.end()) {
        auto [list, index] = it->second;
        values[result] = elem(load(list, state, placeType(list)), index,
                              sortOf(result.getType()));
        return;
      }
      std::optional<Loc> loc = placeOf(ref);
      if (!loc)
        loc = cellPlaceOf(ref);
      if (!loc) {
        // A reference a `comptime if` chose (`self.m if Self.swap else
        // self.n`): what the chosen place holds.
        if (MaybeTerm chosen = loadChosen(ref, state, sortOf(result.getType())))
          values[result] = *chosen;
        else
          setResultsUnknown(op);
        return;
      }
      values[result] = load(*loc, state, result.getType());
      // Loading a `ref` local gives a reference to what it refers to.
      if (auto it = state.refs.find(*loc); it != state.refs.end())
        derivedPlaces[result] = it->second;
      // Loading a struct whose fields are known gives a value with them.
      std::map<std::string, std::string> fields;
      for (auto &[place, term] : state.env)
        if (place.root == loc->root &&
            StringRef(place.path).starts_with(loc->path + "/"))
          fields[place.path.substr(loc->path.size())] = term;
      if (!fields.empty())
        records[result] = std::move(fields);
      return;
    }
    if (auto call = dyn_cast<LIT::CallOp>(op)) {
      evalCall(call, state);
      return;
    }
    if (isa<LIT::RefImmutOp>(op))
      if (auto it = elements.find(op->getOperand(0)); it != elements.end()) {
        auto element = it->second;
        elements[op->getResult(0)] = element;
      }
    if (isa<LIT::RefFromPointerOp>(op))
      if (auto toPointer = dyn_cast_or_null<LIT::RefToPointerOp>(
              op->getOperand(0).getDefiningOp()))
        if (auto it = elements.find(toPointer->getOperand(0));
            it != elements.end()) {
          auto element = it->second;
          elements[op->getResult(0)] = element;
        }
    // Declarations, lifetimes, debug info, and ops producing values not
    // modelled: results are unknown, memory unchanged.
    setResultsUnknown(op);
  }

  void evalConstant(ParamConstantOp cst) {
    Value result = cst->getResult(0);
    std::string text = printed(cst.getValue());
    Sort sort = sortOf(result.getType());
    // `Int` and `Bool` literals: `#lit.struct<{_mlir_value: scalar<index> =
    // 0}>` (possibly under a `rebind` to an alias), or `#kgen<simd true>`.
    static llvm::Regex structRe("^(#kgen.param.expr<rebind, )?#lit.struct<\\{"
                                "_mlir_value: scalar<[a-z0-9]+> = "
                                "(-?[0-9]+|true|false)\\}>");
    static llvm::Regex simdRe("^#kgen<simd (-?[0-9]+|true|false)>");
    SmallVector<StringRef> m;
    StringRef literal;
    if (structRe.match(text, &m))
      literal = m[2];
    else if (simdRe.match(text, &m))
      literal = m[1];
    if (sort.isBool && (literal == "true" || literal == "false")) {
      values[result] = literal.str();
    } else if (!sort.isBool && !literal.empty()) {
      int64_t v;
      if (!literal.getAsInteger(10, v))
        values[result] = bvConst(v, sort.width);
    }
    // An `IntLiteral`: its value is in its type.
    if (!values.count(result)) {
      static llvm::Regex intLiteralRe("IntLiteral ?<:!pop.int_literal (-?[0-9]+)>");
      std::string type = printed(result.getType());
      int64_t v;
      if (intLiteralRe.match(type, &m) && !m[1].getAsInteger(10, v))
        values[result] = bvConst(v, 64);
    }
    // An integer literal as a scalar of a dtype that is the function's
    // parameter (`s > 0` for `s: Scalar[a.dtype]`), where a call binds that
    // dtype to an integer one.
    if (!values.count(result) && !sort.isBool) {
      static llvm::Regex genericRe(
          "__init__\\[!pop\\.int_literal\\]\\(::IntLiteral\\[\\$2\\]\\)\"<"
          ":!lit\\.struct<@std::@builtin::@dtype::@DType> \\*\"([^\"]*)\", "
          ":!lit\\.struct<@std::@builtin::@simd_length::@SIMDLength> \\{1\\}, "
          ":!pop\\.int_literal (-?[0-9]+)>");
      int64_t v;
      if (genericRe.match(text, &m) && !m[2].getAsInteger(10, v)) {
        StringRef dtype = m[1];
        TypedAttr bound;
        for (ParamFrame *frame = params; frame; frame = frame->parent) {
          auto it = frame->values.find(dtype);
          if (it == frame->values.end())
            continue;
          bound = it->second;
          auto ref = dyn_cast<ParamDeclRefAttr>(bound);
          if (!ref)
            break;
          dtype = ref.getName().getValue();
          bound = TypedAttr();
        }
        if (bound)
          if (std::optional<Sort> scalar = dtypeSort(printed(bound));
              scalar && scalar->width == sort.width)
            values[result] = bvConst(v, sort.width);
      }
    }
    // A parameter expression.
    if (!values.count(result))
      values[result] = paramTerm(cst.getValue(), sort);
    // The value of an iteration of a `comptime for` over `range(end)`.
    if (!sort.isBool && sort.width == 64 && !comptimeRangeEnds.empty()) {
      std::string text = printed(cst.getValue());
      if (StringRef(text).contains("paramfor_next_value"))
        for (auto &[name, end] : comptimeRangeEnds)
          if (StringRef(text).contains(name)) {
            const std::string &v = values[result];
            facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + v +
                            ") (bvslt " + v + " " + end + "))");
            break;
          }
    }
  }

  /// `value << amount` or `value >> amount` (`pop.shl`, `pop.shr`): the
  /// shift for an amount below the width, an unknown value for any other.
  std::string shiftTerm(bool left, Sort sort, const std::string &value,
                        const std::string &amount) {
    std::string op = left ? "bvshl" : sort.isSigned ? "bvashr" : "bvlshr";
    std::string other = declare(sort);
    return define(sort, "(ite (bvult " + amount + " " +
                            bvConst(sort.width, sort.width) + ") (" + op +
                            " " + value + " " + amount + ") " + other + ")");
  }

  /// An integer or Boolean `SIMD` operator on terms, as its SMT expression.
  static MaybeTerm simdOperator(StringRef method, Sort sort,
                                ArrayRef<std::string> args, Sort &resultSort) {
    bool s = sort.isSigned;
    static const std::pair<const char *, const char *> binary[] = {
        {"__add__", "bvadd"}, {"__sub__", "bvsub"}, {"__mul__", "bvmul"},
        {"__and__", "bvand"}, {"__or__", "bvor"},   {"__xor__", "bvxor"},
    };
    const std::pair<const char *, const char *> compare[] = {
        {"__lt__", s ? "bvslt" : "bvult"}, {"__le__", s ? "bvsle" : "bvule"},
        {"__gt__", s ? "bvsgt" : "bvugt"}, {"__ge__", s ? "bvsge" : "bvuge"},
    };
    if (args.size() == 2) {
      for (auto &[m, smt] : binary)
        if (method == m) {
          resultSort = sort;
          return "(" + std::string(smt) + " " + args[0] + " " + args[1] + ")";
        }
      for (auto &[m, smt] : compare)
        if (method == m) {
          resultSort = {true, 1, false};
          return "(" + std::string(smt) + " " + args[0] + " " + args[1] + ")";
        }
      if (method == "__eq__" || method == "__ne__") {
        resultSort = {true, 1, false};
        std::string eq = "(= " + args[0] + " " + args[1] + ")";
        return method == "__eq__" ? eq : "(not " + eq + ")";
      }
    }
    if (args.size() == 2 && (method == "__floordiv__" || method == "__mod__")) {
      resultSort = sort;
      return floorDivision(method == "__mod__", sort, args[0], args[1]);
    }
    if (args.size() == 2 && method == "__ceildiv__") {
      resultSort = sort;
      return ceilDivision(sort, args[0], args[1]);
    }
    if (args.size() == 1 && method == "__neg__") {
      resultSort = sort;
      return "(bvneg " + args[0] + ")";
    }
    if (args.size() == 1 && method == "__invert__" && !sort.isBool) {
      resultSort = sort;
      return "(bvnot " + args[0] + ")";
    }
    return std::nullopt;
  }

  /// With `check-conversions`, a conversion at `call` of the integer
  /// `value` of sort `from` to an integer of sort `to` must keep the number:
  /// integer `cast` truncates, and reads the bits by the new signedness.
  /// With `claim`, that is what the obligation says; with `variant`, it is
  /// one of those of `parametricConversion`.
  void checkConversion(LIT::CallOp call, StringRef value, Sort from, Sort to,
                       State &state, StringRef claim = "",
                       StringRef variant = "") {
    if (!checkConversions || inContract || predicateDepth || from.isBool ||
        to.isBool)
      return;
    bool narrows = to.width < from.width;
    // A signed value may be negative, an unsigned one may not fit the
    // signed type of its width.
    bool signChanges = from.isSigned != to.isSigned &&
                       (from.isSigned || to.width == from.width);
    if (!narrows && !(checkConversions > 1 && signChanges))
      return;
    std::string v = value.str();
    std::string keeps;
    if (narrows)
      keeps = "(= ((_ " + std::string(to.isSigned ? "sign" : "zero") +
              "_extend " + std::to_string(from.width - to.width) +
              ") ((_ extract " + std::to_string(to.width - 1) + " 0) " + v +
              ")) " + v + ")";
    else
      keeps = "(= ((_ extract " + std::to_string(from.width - 1) + " " +
              std::to_string(from.width - 1) + ") " + v + ") #b0)";
    Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                  "conversion"};
    ob.claim = claim.empty() ? "that this conversion to " + sortName(to) +
                                   " keeps the value"
                             : claim.str();
    ob.conversion = variant.empty() ? nullptr : call.getOperation();
    ob.variant = variant.str();
    ob.cond = define({true, 1, false}, keeps);
    ob.operands.push_back({"the value", v});
    noteCondition(ob.cond);
    addObligation(ob);
  }

  /// With `check-conversions`, a conversion at `call` of `value` (of sort
  /// `from`) to a type that is not known here, as a parameter of the
  /// function gives it: what it may lose depends on that parameter. One
  /// obligation, open here, stands for it; it is followed by one for each
  /// integer type the conversion could lose something to (`variant`),
  /// proven or not for every value of the parameters. Each instantiation
  /// the module has is answered by the one of its type
  /// (`conversionTarget`).
  ///
  /// `dtype` is the type as far as it is known. `_get_index_type` of
  /// `layout` gives `int32` or `int64`, by the layout's size and the
  /// address space, which are not evaluated here: the value has to fit the
  /// narrower one.
  void parametricConversion(LIT::CallOp call, StringRef value, Sort from,
                            StringRef dtype, State &state) {
    if (!checkConversions || inContract || predicateDepth || from.isBool)
      return;
    if (dtype.contains(kLayoutIndexType) && !isParametricConversion(call)) {
      checkConversion(call, value, from, Sort{false, 32, true}, state,
                      "that this conversion keeps the value where the "
                      "layout's index type is 32-bit (a layout of known "
                      "size, or in shared memory)");
      return;
    }
    if (!isParametricConversion(call)) {
      // A type computed at compile time that is not evaluated here
      // (`FastUInt`): said, where a narrower type would lose something.
      // Not a dtype that is known and no integer (`Float32(n)`).
      if ((checkConversions < 2 && from.width <= 8) ||
          !(dtype.contains("#kgen.param.") || dtype.contains("apply(")))
        return;
      Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                    "conversion"};
      ob.claim = std::string(kUnevaluatedConversion);
      ob.analyzed = false;
      addObligation(ob);
      return;
    }
    Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                  "conversion"};
    ob.claim = std::string(kParametricConversion);
    ob.analyzed = false;
    ob.conversion = call.getOperation();
    addObligation(ob);
    for (unsigned width : {8u, 16u, 32u, 64u})
      for (bool isSigned : {true, false})
        checkConversion(call, value, from, Sort{false, width, isSigned}, state,
                        "", variantName({false, width, isSigned}));
  }

  /// With `check-division`, a division at `call` by `divisor` must not
  /// divide by 0. Mojo's integer `//` and `%` return 0 then (undocumented;
  /// `SIMD` masks the result), which is almost always a bug.
  void checkDivisor(LIT::CallOp call, StringRef divisor, State &state) {
    if (!checkDivision || inContract || isNonzeroLiteral(divisor) ||
        sortOfTerm(divisor).isBool)
      return;
    Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(), "division"};
    ob.claim = "that the divisor is not 0";
    ob.cond = define({true, 1, false}, "(not (= " + divisor.str() + " " +
                                           bvConst(0, sortOfTerm(divisor).width) +
                                           "))");
    noteCondition(ob.cond);
    addObligation(ob);
  }

  /// A partial tile (or a view of one) passed to a function other than the
  /// `TileTensor` methods whose clauses check `_valid_dim`: that function
  /// was verified for a tensor every element of which is backed, so the
  /// tile must not be partial here (its valid extents its `dim`s).
  void checkPartialTiles(LIT::CallOp call, const CalleeName &name,
                         State &state) {
    StringRef path = name.path;
    if (path.consume_front("layout::tile_tensor::TileTensor::"))
      for (const char *method :
           {"tile[", "vectorize[", "dim[", "_valid_dim[", "__getitem__",
            "__setitem__", "load[", "store[", "_indices_in_bounds",
            "_access_in_bounds", "_vectorize_in_bounds", "_tile_in_bounds",
            "_tile_coords_in_bounds", "_tile_shape_in_bounds",
            // (A copy is the same tile: see `evalTileTensor`; dropping one
            // reads no element.)
            "__init__(copy:", "__init__(move:", "__deinit__("})
        if (path.starts_with(method))
          return;
    for (Value operand : call.getOperands()) {
      Type type = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      auto st = structTypeOf(type);
      if (!st || printed(st.getSymbol()) != "@layout::@tile_tensor::@TileTensor")
        continue;
      auto it = partialValid.find(tensorTerm(operand, state));
      if (it == partialValid.end())
        continue;
      std::string all = "true";
      for (auto [k, valid] : llvm::enumerate(it->second)) {
        MaybeTerm d = tensorDim(st.getParamValues(), operand, k, state);
        if (!d)
          return;
        all = "(and " + all + " (= " + valid + " " + *d + "))";
      }
      LIT::FnOp callee = lookup(call);
      Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                    callee ? displayName(callee) : name.path};
      ob.claim = "that the tile passed is not partial (every element backed)";
      ob.cond = define({true, 1, false}, all);
      noteCondition(ob.cond);
      addObligation(ob);
    }
  }

  /// Whether `term` is a bit-vector literal other than 0 (`(_ bv4 64)`).
  static bool isNonzeroLiteral(StringRef term) {
    return term.starts_with("(_ bv") && !term.starts_with("(_ bv0 ");
  }

  /// `a // b` or `a % b` as Mojo defines them for integers: rounding towards
  /// negative infinity, so the remainder has the divisor's sign. SMT-LIB's
  /// signed division truncates, so a nonzero remainder of the other sign is
  /// corrected. Both are 0 for `b == 0`, as `SIMD` defines them (SMT-LIB's
  /// are not: an unsigned quotient of all ones, for one).
  static std::string floorDivision(bool remainder, Sort sort, StringRef a,
                                   StringRef b) {
    std::string w = std::to_string(sort.width);
    std::string zero = "(_ bv0 " + w + ")";
    std::string result;
    if (!sort.isSigned) {
      result = ("(" + Twine(remainder ? "bvurem" : "bvudiv") + " " + a + " " +
                b + ")")
                   .str();
    } else {
      std::string q = ("(bvsdiv " + a + " " + b + ")").str();
      std::string r = ("(bvsrem " + a + " " + b + ")").str();
      std::string adjust =
          ("(and (not (= " + r + " " + zero + ")) (not (= (bvslt " + a + " " +
           zero + ") (bvslt " + b + " " + zero + "))))")
              .str();
      result = remainder ? "(ite " + adjust + " (bvadd " + r + " " + b.str() +
                               ") " + r + ")"
                         : "(ite " + adjust + " (bvsub " + q + " (_ bv1 " + w +
                               ")) " + q + ")";
    }
    // The zero case only where the divisor may be 0: an `ite` on every
    // division made a MAX kernel's verification 5x slower (145 s against 27).
    if (isNonzeroLiteral(b))
      return result;
    return "(ite (= " + b.str() + " " + zero + ") " + zero + " " + result + ")";
  }

  /// `a.__ceildiv__(b)` as `SIMD` defines it: `-(a // -b)` when signed, the
  /// quotient plus one for a nonzero remainder when unsigned.
  static std::string ceilDivision(Sort sort, StringRef a, StringRef b) {
    if (sort.isSigned)
      return "(bvneg " +
             floorDivision(false, sort, a, ("(bvneg " + b + ")").str()) + ")";
    std::string w = std::to_string(sort.width);
    return "(bvadd " + floorDivision(false, sort, a, b) +
           " (ite (= " + floorDivision(true, sort, a, b) + " (_ bv0 " + w +
           ")) (_ bv0 " + w + ") (_ bv1 " + w + ")))";
  }

  /// The compilation target, as `std.sys.info` describes it: the triple is
  /// NVIDIA's, AMD's or Apple's GPU (at most one; on the host none), RDNA
  /// is an AMD GPU, and the build's accelerator (`--target-accelerator`,
  /// `_accelerator_arch()`) is absent or of one vendor. `is_gpu()`,
  /// `has_*_accelerator()`, `has_accelerator()` and `_resolve_warp_size()`
  /// (`WARP_SIZE`) are what their bodies make of these; the warp size of an
  /// accelerator the host only names is an unknown.
  MaybeTerm targetPredicate(StringRef path, Sort sort) {
    auto declared = [&](StringRef name) {
      std::string symbol = ("target_" + name).str();
      if (gpuIds.insert(symbol).second) {
        prelude += "(declare-const " + symbol + " Bool)\n";
        sorts[symbol] = Sort{true, 1, false};
      }
      return symbol;
    };
    // In the device view (a kernel's assertions at its launch) the GPU
    // triple is the build's accelerator's.
    auto flag = [&](StringRef name) {
      if (deviceView) {
        if (name == "nvidia_gpu")
          return declared("accelerator_nvidia");
        if (name == "amd_gpu")
          return declared("accelerator_amd");
        if (name == "apple_gpu")
          return declared("accelerator_apple");
        if (name == "amd_rdna")
          return declared("accelerator_amd_rdna");
      }
      return declared(name);
    };
    if (!targetDeclared) {
      targetDeclared = true;
      std::string nv = declared("nvidia_gpu"), amd = declared("amd_gpu"),
                  apple = declared("apple_gpu"), rdna = declared("amd_rdna");
      std::string accNv = declared("accelerator_nvidia"),
                  accAmd = declared("accelerator_amd"),
                  accApple = declared("accelerator_apple"),
                  accRdna = declared("accelerator_amd_rdna"),
                  acc = declared("accelerator");
      facts.push_back("(=> " + accRdna + " " + accAmd + ")");
      facts.push_back("(and (not (and " + nv + " " + amd + ")) (not (and " +
                      nv + " " + apple + ")) (not (and " + amd + " " + apple +
                      ")))");
      facts.push_back("(=> " + rdna + " " + amd + ")");
      facts.push_back("(and (not (and " + accNv + " " + accAmd +
                      ")) (not (and " + accNv + " " + accApple +
                      ")) (not (and " + accAmd + " " + accApple + ")))");
      facts.push_back("(=> (or " + accNv + " " + accAmd + " " + accApple +
                      ") " + acc + ")");
    }
    std::string gpu = "(or " + flag("nvidia_gpu") + " " + flag("amd_gpu") +
                      " " + flag("apple_gpu") + ")";
    StringRef info = "std::sys::info::";
    if (path.consume_front(info)) {
      if (!sort.isBool)
        return std::nullopt;
      if (path == "is_nvidia_gpu()")
        return flag("nvidia_gpu");
      if (path == "is_amd_gpu()")
        return flag("amd_gpu");
      if (path == "is_apple_gpu()")
        return flag("apple_gpu");
      if (path == "_is_amd_rdna()")
        return flag("amd_rdna");
      if (path == "is_gpu()")
        return define(sort, gpu);
      if (path == "has_nvidia_gpu_accelerator()")
        return define(sort, "(or " + flag("nvidia_gpu") + " " +
                                flag("accelerator_nvidia") + ")");
      if (path == "has_amd_gpu_accelerator()")
        return define(sort, "(or " + flag("amd_gpu") + " " +
                                flag("accelerator_amd") + ")");
      if (path == "has_apple_gpu_accelerator()")
        return define(sort, "(or " + flag("apple_gpu") + " " +
                                flag("accelerator_apple") + ")");
      if (path == "has_accelerator()")
        return define(sort, "(or " + gpu + " " + flag("accelerator") + ")");
      // The build's accelerator (`default_accelerator()`), by vendor.
      if (path == "default_accelerator().is_nvidia_gpu()")
        return declared("accelerator_nvidia");
      if (path == "default_accelerator().is_amd_gpu()")
        return declared("accelerator_amd");
      if (path == "default_accelerator().is_apple_gpu()")
        return declared("accelerator_apple");
      if (path == "default_accelerator().is_gpu()")
        return define(sort, "(or " + declared("accelerator_nvidia") + " " +
                                declared("accelerator_amd") + " " +
                                declared("accelerator_apple") + ")");
      return std::nullopt;
    }
    if (path == "std::_gpu::globals::_resolve_warp_size()" && !sort.isBool &&
        sort.width == 64) {
      // One unknown: every `WARP_SIZE` of the function is the same.
      std::string other = "target_accelerator_warp_size";
      if (gpuIds.insert(other).second) {
        prelude += "(declare-const " + other + " (_ BitVec 64))\n";
        sorts[other] = sort;
        // Every `GPUInfo` the stdlib names says 32 or 64 (assumed).
        facts.push_back("(or (= " + other + " " + bvConst(32, 64) + ") (= " +
                        other + " " + bvConst(64, 64) + "))");
      }
      // One constant per view, so case splitting (`runCases`) can give it
      // each of its values.
      std::string w = deviceView ? "target_device_warp_size" : "target_warp_size";
      if (gpuIds.insert(w).second) {
        prelude += "(declare-const " + w + " (_ BitVec 64))\n";
        sorts[w] = sort;
        auto c = [&](int64_t v) { return bvConst(v, 64); };
        facts.push_back("(= " + w + " (ite " + flag("nvidia_gpu") + " " +
                        c(32) + " (ite " + flag("amd_rdna") + " " + c(32) +
                        " (ite " + flag("amd_gpu") + " " + c(64) + " (ite " +
                        flag("apple_gpu") + " " + c(32) + " (ite (not " +
                        flag("accelerator") + ") " + c(0) + " " + other +
                        "))))))");
        finiteDomains[w] = {0, 32, 64};
      }
      return w;
    }
    return std::nullopt;
  }

  /// A parameter expression's value: literals, and the integer and Boolean
  /// operators of parameter expressions (`add`, `lt`, `cond`, ...) and of
  /// `SIMD` (`apply` of `__ge__`, ...) over them. Anything else (a parameter,
  /// a value computed at comptime) is one unknown per expression, so the same
  /// expression in two places has the same value.
  /// `name`'s path without its parameter list where its sub-architecture
  /// parameter is the default (`is_nvidia_gpu[subarch = _ANY]()`; the
  /// other parameters, a method's target, name no string): the predicate
  /// of the vendor alone, as `targetPredicate` names it.
  static std::string anySubarch(const CalleeName &name) {
    StringRef path = name.path;
    size_t open = path.find('['), close = StringRef::npos;
    for (size_t i = open, depth = 0; i < path.size(); ++i) {
      if (path[i] == '[')
        ++depth;
      else if (path[i] == ']' && --depth == 0) {
        close = i;
        break;
      }
    }
    bool any = false;
    for (const std::string &param : name.params) {
      if (StringRef(param).contains("\"<any>\""))
        any = true;
      else if (StringRef(param).contains(":string \""))
        return name.path;
    }
    if (open == StringRef::npos || close == StringRef::npos || close < open ||
        !any)
      return name.path;
    return (path.take_front(open) + path.drop_front(close + 1)).str();
  }

  /// `target.is_nvidia_gpu()`, `is_amd_gpu()`, `is_apple_gpu()` and
  /// `is_gpu()` of a `CompilationTarget` value (`self`), for any
  /// sub-architecture: of the current target, `std.sys.info`'s predicate;
  /// of the build's accelerator (`default_accelerator()`), its vendor.
  MaybeTerm targetMethod(const CalleeName &name, TypedAttr self, Sort sort) {
    std::string stripped = anySubarch(name);
    StringRef path = stripped;
    if (!path.consume_front("std::sys::info::CompilationTarget::"))
      return std::nullopt;
    StringRef method = path.take_until([](char c) { return c == '('; });
    if (method != "is_nvidia_gpu" && method != "is_amd_gpu" &&
        method != "is_apple_gpu" && method != "is_gpu")
      return std::nullopt;
    std::string target = printed(resolveParam(self));
    if (StringRef(target).contains("\"_current_target()\""))
      return targetPredicate(("std::sys::info::" + method + "()").str(), sort);
    if (StringRef(target).contains("\"_accelerator_arch()\"") &&
        StringRef(target).contains("_gpu_mlir_target["))
      return targetPredicate(
          ("std::sys::info::default_accelerator()." + method + "()").str(),
          sort);
    return std::nullopt;
  }

  std::string paramTerm(TypedAttr attr, Sort sort, unsigned depth = 0) {
    if (depth > 32)
      return parameterValue(printed(attr), sort);
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      return paramTerm(sugar.getCanonical(), sort, depth + 1);
    // A layout's rank and flat rank (`t.rank`, the `rank` witness of its
    // layout type): one term per layout, for `num_elements()` and
    // `static_shape`.
    // `is_tuple` of a mode of a concrete layout's shape: false for an
    // integer mode.
    if (auto witness = dyn_cast<GetWitnessAttr>(attr);
        witness && sort.isBool && witness.getWitnessName() == "is_tuple")
      if (TypedAttr element = shapeElement(witness.getTypeValue(), nullptr))
        if (auto mode = dyn_cast<TypeParamAttr>(unwrapValue(element)))
          if (auto st = structTypeOf(mode.getTypeValue())) {
            std::string symbol = printed(st.getSymbol());
            if (symbol == "@std::@utils::@coord::@ComptimeInt" ||
                symbol == "@std::@simd::@SIMD")
              return "false";
          }
    if (auto witness = dyn_cast<GetWitnessAttr>(attr);
        witness && !sort.isBool && sort.width == 64 &&
        (witness.getWitnessName() == "rank" ||
         witness.getWitnessName() == "flat_rank"))
      return layoutWitness(witness.getWitnessName(),
                           layoutKey(witness.getTypeValue()));
    // `TileTensor.flat_rank`: `_Flattened[*Self.LayoutType._shape_types]
    // .length`, the size of the list a `type_tree.rec` folds the layout's
    // `_shape_types` witness into, which is what the layout's `flat_rank`
    // witness counts: the same term, so `comptime assert t.flat_rank == 2`
    // reaches a clause on `t.LayoutType.flat_rank`.
    if (auto size = dyn_cast<ParamListSizeAttr>(attr);
        size && !sort.isBool && sort.width == 64 &&
        isa<TypeTreeRecAttr>(unwrapValue(size.getParamList()))) {
      std::optional<std::string> layout;
      bool other = false;
      attr.walk([&](GetWitnessAttr witness) {
        StringRef name = witness.getWitnessName();
        // What the fold asks of each mode: a tuple's leaves are its
        // elements', any other mode is one leaf.
        if (name == "is_tuple")
          return;
        if (name != "_shape_types" && name != "__shape_types") {
          other = true;
          return;
        }
        std::string key = layoutKey(witness.getTypeValue());
        if (layout && *layout != key)
          other = true;
        layout = key;
      });
      if (layout && !other)
        return layoutWitness("flat_rank", *layout);
    }
    // `static_shape[k]` of a layout type: its `k`th flat extent, or -1 where
    // that is known only at run time.
    if (auto bind = dyn_cast<BindParamsAttr>(attr);
        bind && !sort.isBool && sort.width == 64 &&
        bind.getParams().isFullyBound() && bind.getParams().size() == 1)
      if (auto witness = dyn_cast<GetWitnessAttr>(bind.getGenerator());
          witness && witness.getWitnessName() == "static_shape") {
        std::string k =
            paramTerm(bind.getParams().getBoundValues()[0], sort, depth + 1);
        static llvm::Regex constRe("^\\(_ bv([0-9]+) 64\\)$");
        SmallVector<StringRef> m;
        int64_t index;
        if (constRe.match(k, &m) && !m[1].getAsInteger(10, index)) {
          std::string term = parameterValue(printed(attr), sort);
          std::pair<std::string, int64_t> at{layoutKey(witness.getTypeValue()),
                                             index};
          auto &terms = staticShapeTerms[at];
          if (!llvm::is_contained(terms, term))
            terms.push_back(term);
          relateStaticShape(at);
          return term;
        }
      }
    // `static_stride[k]` of a layout type: its `k`th flat stride, or -1
    // where that is known only at run time. One term per layout and `k`,
    // which `_access_in_bounds` of a tile of the layout reads too.
    if (auto bind = dyn_cast<BindParamsAttr>(attr);
        bind && !sort.isBool && sort.width == 64 &&
        bind.getParams().isFullyBound() && bind.getParams().size() == 1)
      if (auto witness = dyn_cast<GetWitnessAttr>(bind.getGenerator());
          witness && witness.getWitnessName() == "static_stride") {
        std::string k =
            paramTerm(bind.getParams().getBoundValues()[0], sort, depth + 1);
        static llvm::Regex constRe("^\\(_ bv([0-9]+) 64\\)$");
        SmallVector<StringRef> m;
        int64_t index;
        if (constRe.match(k, &m) && !m[1].getAsInteger(10, index)) {
          auto [it, inserted] = staticStrideTerms.try_emplace(
              {layoutKey(witness.getTypeValue()), index}, "");
          if (inserted)
            it->second = parameterValue(printed(attr), sort);
          return it->second;
        }
      }
    if (auto index = dyn_cast<ParamIndexRefAttr>(attr);
        index && positionalParams && index.getDepth() == 0 &&
        index.getIndex() < positionalParams->size())
      return paramTerm(
          ParamDeclRefAttr::get((*positionalParams)[index.getIndex()]), sort,
          depth + 1);
    // A callee's parameter: the call's value for it, in the caller.
    if (auto ref = dyn_cast<ParamDeclRefAttr>(attr))
      for (ParamFrame *frame = params; frame;
           frame = frame->transparent ? frame->parent : nullptr)
        if (auto it = frame->values.find(ref.getName());
            it != frame->values.end()) {
          ParamFrame *callee = params;
          params = frame->parent;
          std::string t = paramTerm(it->second, sort, depth + 1);
          params = callee;
          return t;
        }
    if (auto simd = dyn_cast<SIMDAttr>(attr)) {
      ArrayRef<DTypeValue> vals = simd.getValues();
      if (vals.size() == 1) {
        if (sort.isBool)
          return vals[0].getBoolVal() ? "true" : "false";
        if (vals[0].getData().getBitWidth() == sort.width)
          return "(_ bv" +
                 llvm::toString(vals[0].getData(), 10, /*Signed=*/false) +
                 " " + std::to_string(sort.width) + ")";
      }
    }
    if (auto integer = dyn_cast<IntegerAttr>(attr)) {
      if (sort.isBool)
        return integer.getValue().isZero() ? "false" : "true";
      if (integer.getValue().getBitWidth() <= sort.width)
        return bvConst(integer.getValue().getSExtValue(), sort.width);
    }
    if (auto value = dyn_cast<LIT::LITStructAttr>(attr);
        value && value.getValues().size() == 1 &&
        std::get<0>(value.getValues()[0]).getValue() == "_mlir_value")
      return paramTerm(std::get<1>(value.getValues()[0]), sort, depth + 1);
    if (auto extract = dyn_cast<LIT::StructExtractAttr>(attr);
        extract && extract.getField().getValue() == "_mlir_value")
      return paramTerm(extract.getStructValue(), sort, depth + 1);
    // A field of a struct value that is not a literal (what a comptime call
    // returned): the field a read of that value at run time has.
    if (auto extract = dyn_cast<LIT::StructExtractAttr>(attr);
        extract && depth < 16 &&
        !isa<LIT::LITStructAttr>(extract.getStructValue()) &&
        structTypeOf(extract.getStructValue().getType()) &&
        !isScalar(extract.getStructValue().getType())) {
      TypedAttr base = extract.getStructValue();
      return fieldOf(paramTerm(base, sortOf(base.getType()), depth + 1),
                     "/" + extract.getField().getValue().str(), sort);
    }
    // A dtype's code (`DType.__eq__` compares these).
    if (auto code = dyn_cast<POP::DTypeToUI8Attr>(attr);
        code && !sort.isBool && sort.width == 8)
      if (auto extract = dyn_cast<LIT::StructExtractAttr>(code.getValue());
          extract && extract.getField().getValue() == "_mlir_value") {
        std::string t = dtypeCode(extract.getStructValue());
        if (!t.empty())
          return t;
      }
    // A builtin value as a `SIMD` scalar (`Int(width)` of a `SIMDLength`).
    if (auto cast = dyn_cast<CastFromBuiltinAttr>(attr))
      return paramTerm(cast.getArg(), sort, depth + 1);
    // And back: the builtin value of an `Int` (`SIMDLength(W)` holds
    // `W._mlir_value`) is the `Int`.
    if (auto cast = dyn_cast<CastToBuiltinAttr>(attr); cast && depth < 16)
      if (auto extract = dyn_cast<LIT::StructExtractAttr>(cast.getArg());
          extract && extract.getField().getValue() == "_mlir_value" &&
          !sort.isBool && sort.width == 64 &&
          isScalar(extract.getStructValue().getType()) &&
          sortOf(extract.getStructValue().getType()).width == 64)
        return paramTerm(extract.getStructValue(), sort, depth + 1);
    // `a and b` and `a or b` of a constraint.
    if (auto chain = dyn_cast<PropositionChainAttr>(attr);
        chain && sort.isBool && chain.getNumOperands() != 0) {
      std::string all =
          chain.getKind() == PropositionChainKind::And ? "(and" : "(or";
      for (TypedAttr op : chain.getOperands())
        all += " " + paramTerm(op, sort, depth + 1);
      return define(sort, all + ")");
    }
    // "All operands denote the same value": for integers and Booleans,
    // equality; anything else (types, structs) stays unknown.
    if (auto identical = dyn_cast<ParamIdenticalAttr>(attr);
        identical && sort.isBool && identical.getOperands().size() >= 2 &&
        llvm::all_of(identical.getOperands(), [](TypedAttr op) {
          return isScalar(op.getType());
        })) {
      ArrayRef<TypedAttr> ops = identical.getOperands();
      Sort operand = sortOf(ops[0].getType());
      std::string first = paramTerm(ops[0], operand, depth + 1);
      std::string all = "true";
      for (TypedAttr op : ops.drop_front())
        all = "(and " + all + " (= " + first + " " +
              paramTerm(op, operand, depth + 1) + "))";
      return define({true, 1, false}, all);
    }
    // `WARP_SIZE`: the `warp_size` of the target's MAX plugin
    // (`CurrentMaxPlugin`, a `MaxPluginHooks` witness), what the targets'
    // plugins and the host's accelerator make of it.
    if (auto witness = dyn_cast<GetWitnessAttr>(attr);
        witness && !sort.isBool && sort.width == 64 &&
        witness.getWitnessName() == "warp_size" &&
        StringRef(printed(witness.getTraitSymbol())).contains("MaxPluginHooks"))
      if (MaybeTerm w =
              targetPredicate("std::_gpu::globals::_resolve_warp_size()", sort))
        return *w;
    if (auto expr = dyn_cast<ParamOperatorAttr>(attr)) {
      ArrayRef<TypedAttr> ops = expr.getOperands();
      auto sub = [&](size_t i, Sort s) {
        return paramTerm(ops[i], s, depth + 1);
      };
      Sort operand = ops.empty() ? sort : sortOf(ops[0].getType());
      auto fold = [&](StringRef smt, Sort s) -> std::string {
        std::string acc = sub(0, s);
        for (size_t i = 1; i < ops.size(); ++i)
          acc = ("(" + smt + " " + acc + " " + sub(i, s) + ")").str();
        return acc;
      };
      switch (expr.getOpcode()) {
      case POC::Add:
        if (!sort.isBool && !ops.empty())
          return define(sort, fold("bvadd", sort));
        break;
      case POC::Mul:
        if (!sort.isBool && !ops.empty())
          return define(sort, fold("bvmul", sort));
        break;
      case POC::And:
      case POC::Or:
      case POC::Xor:
        if (!ops.empty()) {
          bool b = sort.isBool;
          StringRef smt = expr.getOpcode() == POC::And  ? (b ? "and" : "bvand")
                          : expr.getOpcode() == POC::Or ? (b ? "or" : "bvor")
                                                        : (b ? "xor" : "bvxor");
          return define(sort, fold(smt, sort));
        }
        break;
      case POC::Shl:
      case POC::Shr:
        if (ops.size() == 2 && !sort.isBool)
          return shiftTerm(expr.getOpcode() == POC::Shl, sort, sub(0, sort),
                           sub(1, sort));
        break;
      case POC::EQ:
        if (ops.size() == 2)
          return define({true, 1, false}, "(= " + sub(0, operand) + " " +
                                               sub(1, operand) + ")");
        break;
      case POC::LT:
      case POC::LE:
        if (ops.size() == 2 && !operand.isBool)
          return define({true, 1, false},
                        "(" +
                            std::string(expr.getOpcode() == POC::LT ? "bvslt"
                                                                    : "bvsle") +
                            " " + sub(0, operand) + " " + sub(1, operand) + ")");
        break;
      case POC::Cond:
        if (ops.size() == 3)
          return define(sort, "(ite " + sub(0, {true, 1, false}) + " " +
                                  sub(1, sort) + " " + sub(2, sort) + ")");
        break;
      case POC::Rebind:
        if (ops.size() == 1)
          return sub(0, sort);
        break;
      case POC::Apply:
        if (ops.size() == 1)
          if (std::optional<CalleeName> name = calleeName(ops[0]))
            if (MaybeTerm t = targetPredicate(anySubarch(*name), sort))
              return *t;
        if (ops.size() == 2 && sort.isBool)
          if (std::optional<CalleeName> name = calleeName(ops[0]))
            if (MaybeTerm t = targetMethod(*name, ops[1], sort))
              return *t;
        if (ops.size() == 3 && sort.isBool)
          if (MaybeTerm t = dtypeMembership(ops))
            return *t;
        if (ops.size() == 1 && !sort.isBool && sort.width == 64)
          if (auto symbol = FuncSymbolGenerator::dynCast(ops[0]))
            if (MaybeTerm w = simdWidth(symbol))
              return *w;
        if (ops.size() == 1 && !sort.isBool && sort.width == 64)
          if (auto symbol = FuncSymbolGenerator::dynCast(ops[0]))
            if (MaybeTerm bytes = dtypeSize(symbol))
              return *bytes;
        if (ops.size() == 1 && !sort.isBool && sort.width == 64)
          if (auto symbol = FuncSymbolGenerator::dynCast(ops[0]))
            if (MaybeTerm bytes = typeSize(symbol))
              return *bytes;
        // `Wrapper(n)` of an integer wrapper (`GEMVAlgorithm.GEMV_KERNEL`
        // is `GEMVAlgorithm(0)`): `n`.
        if (ops.size() == 2 && !sort.isBool)
          if (auto symbol = FuncSymbolGenerator::dynCast(ops[0]))
            if (auto init = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                    symbols.lookupSymbolIn(module, symbol.getSymbol())));
                init && isFieldInit(init))
              return paramTerm(ops[1], sort, depth + 1);
        // `max_or_inf[dtype]()` and `min_or_neg_inf[dtype]()` of an integer
        // dtype (`Int.MAX`, `UInt8.MIN`): its bounds.
        if (ops.size() == 1)
          if (std::optional<CalleeName> name = calleeName(ops[0]);
              name && name->params.size() == 1)
            if (std::optional<Sort> intSort = dtypeSort(name->params[0]);
                intSort && !sort.isBool && intSort->width == sort.width) {
              StringRef path = name->path;
              bool max = path.starts_with("std::utils::numerics::max_or_inf[");
              if (max ||
                  path.starts_with("std::utils::numerics::min_or_neg_inf[")) {
                unsigned w = intSort->width;
                APInt bound = intSort->isSigned
                                  ? (max ? APInt::getSignedMaxValue(w)
                                         : APInt::getSignedMinValue(w))
                                  : (max ? APInt::getMaxValue(w)
                                         : APInt::getMinValue(w));
                return "(_ bv" + llvm::toString(bound, 10, /*Signed=*/false) +
                       " " + std::to_string(w) + ")";
              }
            }
        if (ops.size() >= 2)
          if (std::optional<CalleeName> name = calleeName(ops[0]);
              name && name->params.size() >= 2 &&
              StringRef(name->path).starts_with("std::simd::SIMD::__"))
            if (std::optional<Sort> simdSort = dtypeSort(name->params[0]);
                simdSort && isWidthOne(name->params[1])) {
              SmallVector<std::string> args;
              for (size_t i = 1; i < ops.size(); ++i)
                args.push_back(sub(i, *simdSort));
              StringRef method = StringRef(name->path)
                                     .drop_front(strlen("std::simd::SIMD::"))
                                     .take_until([](char c) { return c == '('; });
              Sort resultSort;
              if (args.size() == 2 && !simdSort->isBool && !sort.isBool &&
                  sort.width == simdSort->width &&
                  (method == "__lshift__" || method == "__rshift__"))
                return shiftTerm(method == "__lshift__", *simdSort, args[0],
                                 args[1]);
              if (MaybeTerm t = simdOperator(method, *simdSort, args, resultSort);
                  t && resultSort.isBool == sort.isBool &&
                  (sort.isBool || resultSort.width == sort.width))
                return define(sort, *t);
            }
        break;
      default:
        break;
      }
    }
    return parameterValue(printed(attr), sort);
  }

  /// A parameter value without its sugar and its `store_to_mem` wrappers
  /// (how values are passed by reference in parameter expressions).
  static TypedAttr unwrapValue(TypedAttr a) {
    while (true) {
      if (auto mem = dyn_cast<StoreToMemAttr>(a))
        a = mem.getValue();
      else if (auto sugar = dyn_cast<SugarAttr>(a))
        a = sugar.getCanonical();
      else
        return a;
    }
  }

  /// The code of a dtype literal (`{:dtype f32}`).
  static std::optional<uint64_t> dtypeLiteral(TypedAttr a) {
    a = unwrapValue(a);
    if (auto value = dyn_cast<LIT::LITStructAttr>(a);
        value && value.getValues().size() == 1)
      a = std::get<1>(value.getValues()[0]);
    if (auto constant = dyn_cast<DTypeConstantAttr>(a))
      return constant.getDType().getValue();
    return std::nullopt;
  }

  /// `simd_width_of[dtype, target]()` (the `DType` overload), as a
  /// parameter expression or a call (a clause calls it): the target's SIMD
  /// bit width (128 on every GPU target, at most 512 on CPUs, 0 for no
  /// target) divided by the dtype's (8 times its size, a power of two): 0 or
  /// a power of two, at most 256 (assumed). One term per dtype and target
  /// (resolved through call frames), so a clause's call and a body's
  /// `comptime` are the same width. As cases, not `w & (w - 1) == 0`: each
  /// case makes the width a constant; with the bit trick six of gemv's
  /// `vectorize` preconditions ran to the solver's limit.
  MaybeTerm simdWidth(FuncSymbolGenerator symbol) {
    std::optional<CalleeName> name = calleeName(symbol);
    ArrayRef<TypedAttr> ps = boundParamValues(symbol);
    if (!name || ps.size() < 2 ||
        !StringRef(name->path)
             .starts_with("std::sys::info::simd_width_of[!kgen.target,::DType,"))
      return std::nullopt;
    std::string key = "simd_width_of|" + layoutKey(unwrapValue(ps[1])) + "|" +
                      layoutKey(unwrapValue(ps[0]));
    auto [it, inserted] = simdWidths.try_emplace(key, "");
    if (!inserted)
      return it->second;
    std::string w = declare(Sort{false, 64, true}, "p");
    prelude += "; " + w + ": " + StringRef(key).take_front(300).str() + "\n";
    std::string fact = "(or (= " + w + " " + bvConst(0, 64) + ")";
    for (int64_t v = 1; v <= 256; v *= 2)
      fact += " (= " + w + " " + bvConst(v, 64) + ")";
    facts.push_back(fact + ")");
    finiteDomains[w] = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256};
    it->second = w;
    // On the accelerator's target (`get_gpu_target()`): every GPU target
    // the stdlib lists has 128-bit vectors, so the width is 16 over the
    // dtype's size in bytes, and 0 only for a 256-bit dtype.
    if (std::string target = printed(ps[0]);
        StringRef(target).contains("accelerator_arch"))
      if (MaybeTerm bytes = dtypeBytes(ps[1])) {
        std::string cases = "(or";
        for (int64_t b = 1; b <= 32; b *= 2)
          cases += " (and (= " + *bytes + " " + bvConst(b, 64) + ") (= " + w +
                   " " + bvConst(16 / b, 64) + "))";
        facts.push_back(cases + ")");
        finiteDomains[w] = {0, 1, 2, 4, 8, 16};
      }
    return w;
  }

  /// `size_of[dtype]()` (the `DType` overload) as a parameter expression or
  /// a call (a clause calls it): the dtype's size in bytes, on every target.
  /// A literal's is in its name (`f32`, `bf16`, `si8`; `bool` is one byte,
  /// `index` eight); any other dtype's is a power of two up to 32 (`uint256`
  /// is the widest), one term per dtype expression.
  MaybeTerm dtypeSize(FuncSymbolGenerator symbol) {
    std::optional<CalleeName> name = calleeName(symbol);
    ArrayRef<TypedAttr> ps = boundParamValues(symbol);
    if (!name || ps.size() < 2 ||
        !StringRef(name->path)
             .starts_with("std::sys::info::size_of[!kgen.target,::DType,"))
      return std::nullopt;
    return dtypeBytes(ps[1]);
  }

  /// `size_of[T]()` of a type that is not a dtype (a struct): one unknown
  /// per type, not negative, as a parameter expression or a call. So a
  /// clause's `size_of[Smem]()` is the launcher's.
  MaybeTerm typeSize(FuncSymbolGenerator symbol) {
    std::optional<CalleeName> name = calleeName(symbol);
    ArrayRef<TypedAttr> ps = boundParamValues(symbol);
    if (!name || ps.size() < 2 ||
        !StringRef(name->path)
             .starts_with("std::sys::info::size_of[!kgen.target,::AnyType,"))
      return std::nullopt;
    return typeBytes(ps[1]);
  }

  /// The size in bytes of the type a parameter value names (see `typeSize`).
  std::string typeBytes(TypedAttr type) {
    // The type with the parameters inside it resolved (a kernel's
    // `Smem[a_type, tile_k]` at its launch is the launcher's
    // `Smem[DType.bfloat16, 128]`).
    std::function<std::string(TypedAttr, unsigned)> resolved =
        [&](TypedAttr attr, unsigned depth) -> std::string {
      // What a parameter resolves to is an expression of the frame that
      // bound it (a kernel's `a_type` is its launcher's `act.dtype`): it
      // is read, and keyed, there.
      ParamFrame *scope = nullptr;
      attr = unwrapValue(resolveParam(unwrapValue(attr), &scope));
      ParamFrame *saved = params;
      params = scope;
      std::string text;
      auto typed = dyn_cast<TypeParamAttr>(attr);
      auto structType = typed && depth < 6 ? structTypeOf(typed.getTypeValue())
                                           : LIT::StructType();
      if (structType) {
        text = printed(structType.getSymbol()) + "<";
        for (TypedAttr param : structType.getParamValues())
          text += resolved(param, depth + 1) + ",";
        text += ">";
      } else {
        text = layoutKey(attr);
      }
      params = saved;
      return text;
    };
    std::string key = "size_of_type|" + resolved(type, 0);
    auto [it, inserted] = simdWidths.try_emplace(key, "");
    if (!inserted)
      return it->second;
    std::string bytes = declare(Sort{false, 64, true}, "p");
    prelude += "; " + bytes + ": " + StringRef(key).take_front(300).str() + "\n";
    facts.push_back("(bvsge " + bytes + " " + bvConst(0, 64) + ")");
    it->second = bytes;
    return bytes;
  }

  /// The size in bytes of the dtype a parameter value names (see
  /// `dtypeSize`).
  MaybeTerm dtypeBytes(TypedAttr param) {
    TypedAttr dtype = unwrapValue(resolveParam(unwrapValue(param)));
    std::string text = printed(dtype);
    // `{:dtype f32}` or `{_mlir_value: dtype = f32}`.
    static llvm::Regex literalRe("dtype (= )?([a-z]+)([0-9]*)[a-z0-9]*\\}");
    SmallVector<StringRef> m;
    if (literalRe.match(text, &m)) {
      unsigned bits;
      if (m[2] == "bool")
        return bvConst(1, 64);
      if (m[2] == "index" || m[2] == "uindex")
        return bvConst(8, 64);
      if (!m[3].getAsInteger(10, bits) && bits >= 8 && bits <= 256 &&
          llvm::isPowerOf2_32(bits))
        return bvConst(bits / 8, 64);
      return std::nullopt;
    }
    std::string key = "size_of|" + layoutKey(unwrapValue(param));
    auto [it, inserted] = simdWidths.try_emplace(key, "");
    if (!inserted)
      return it->second;
    std::string bytes = declare(Sort{false, 64, true}, "p");
    prelude +=
        "; " + bytes + ": " + StringRef(key).take_front(300).str() + "\n";
    std::string fact = "(or";
    for (int64_t v = 1; v <= 32; v *= 2)
      fact += " (= " + bytes + " " + bvConst(v, 64) + ")";
    facts.push_back(fact + ")");
    it->second = bytes;
    return bytes;
  }

  /// `dtype in (DType.float32, DType.bfloat16, ...)` as a parameter
  /// expression (`apply` of `Tuple.__contains__` to the tuple and the
  /// dtype): `dtype` is one of them. Only for tuples of dtype literals; the
  /// dtypes are compared as `DType.__eq__` does, by their `ui8` codes.
  MaybeTerm dtypeMembership(ArrayRef<TypedAttr> ops) {
    TypedAttr callee = ops[0];
    while (auto expr = dyn_cast<ParamOperatorAttr>(callee))
      if (expr.getOpcode() == POC::Rebind && expr.getOperands().size() == 1)
        callee = expr.getOperands()[0];
      else
        break;
    std::optional<CalleeName> name = calleeName(callee);
    if (!name ||
        !StringRef(name->path)
             .starts_with("std::builtin::tuple::Tuple::__contains__[") ||
        name->params.empty())
      return std::nullopt;
    // The tuple is built from a pack (`VariadicPack.__init__` applied to
    // the elements): every element must be a dtype literal.
    SmallVector<uint64_t> codes;
    bool found = false, literal = true;
    Attribute tuple = ops[1];
    tuple.walk([&](ParamOperatorAttr expr) {
      if (found || expr.getOpcode() != POC::Apply ||
          expr.getOperands().size() != 2)
        return;
      std::optional<CalleeName> init = calleeName(expr.getOperands()[0]);
      if (!init ||
          !StringRef(init->path)
               .starts_with("std::builtin::variadics::VariadicPack::__init__("))
        return;
      found = true;
      auto pack = dyn_cast<LIT::RefPackAttr>(expr.getOperands()[1]);
      if (!pack) {
        literal = false;
        return;
      }
      for (TypedAttr element : pack.getValues())
        if (std::optional<uint64_t> c = dtypeLiteral(element))
          codes.push_back(*c);
        else
          literal = false;
    });
    if (!found || !literal || codes.empty())
      return std::nullopt;
    std::string v = dtypeCode(ops[2]);
    if (v.empty())
      return std::nullopt;
    std::string any = "(or";
    for (uint64_t c : codes)
      any += " (= " + v + " " + bvConst(c, 8) + ")";
    return define({true, 1, false}, any + ")");
  }

  /// The `ui8` code of a `DType` value, as `DType.__eq__` compares dtypes:
  /// a literal's code, otherwise one unknown per dtype, the same for a
  /// callee's dtype parameter and the caller's value for it. Empty if the
  /// value is not a dtype.
  std::string dtypeCode(TypedAttr value) {
    ParamFrame *scope = nullptr;
    value = unwrapValue(resolveParam(unwrapValue(value), &scope));
    if (std::optional<uint64_t> c = dtypeLiteral(value))
      return bvConst(*c, 8);
    auto type = structTypeOf(value.getType());
    if (!type || printed(type.getSymbol()) != "@std::@builtin::@dtype::@DType")
      return "";
    MLIRContext *ctx = value.getContext();
    TypedAttr code = POP::DTypeToUI8Attr::get(
        ctx,
        LIT::StructExtractAttr::get(value, StringAttr::get(ctx, "_mlir_value"),
                                    DTypeType::get(ctx)));
    ParamFrame *saved = params;
    params = scope;
    std::string term = parameterValue(printed(code), Sort{false, 8, false});
    params = saved;
    return term;
  }

  /// The member of a local closure's struct (`closureStructOf`) a call
  /// runs, when it has a body: the capture constructor, the `__call__`
  /// wrapper, or the body itself. Null for any other callee.
  LIT::FnOp closureMember(LIT::CallOp call) {
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol)
      return {};
    ArrayRef<FlatSymbolRefAttr> nested =
        symbol.getSymbol().getNestedReferences();
    if (nested.size() < 2 ||
        !nested[nested.size() - 2].getValue().starts_with("closure$"))
      return {};
    LIT::FnOp fn = lookup(call);
    if (!fn || fn.getFunctionBody().empty() || !closureStructOf(fn))
      return {};
    return fn;
  }

  /// Whether `op` is in the file of the function being verified: the
  /// local closures handed to library functions there are its code, whose
  /// obligations are reported; the library's are not.
  bool userCode(Operation *op) {
    if (!op)
      return false;
    std::optional<StringRef> file = fileOf(op->getLoc());
    return file && file == fileOf(fn->getLoc());
  }

  /// Whether a closure's storage struct is this file's (the struct, or a
  /// member of it, is located here).
  bool userClosure(LIT::StructDeclOp decl) {
    if (!decl)
      return false;
    if (userCode(decl))
      return true;
    for (auto member : decl.getBody()->getOps<LIT::FnOp>())
      if (userCode(member))
        return true;
    return false;
  }

  /// The local variables declared in `scope` (the function, or a body
  /// walked inline at a call of it) are roots; those only ever read, stored
  /// and borrowed immutably are `unborrowed`.
  DenseSet<Operation *> localsRegistered;
  void registerLocals(Operation *scope) {
    if (!localsRegistered.insert(scope).second)
      return;
    scope->walk([&](Operation *op) {
      if (!isa<LIT::RefFromPointerOp, LIT::RefAssumeReferentLifetimeOp>(op))
        return;
      if (std::string name = quotedOriginName(op->getResult(0)); !name.empty())
        freshOrigins.push_back({name, op->getResult(0)});
    });
    scope->walk([&](LIT::VarDeclOp decl) {
      Value root = decl->getResult(0);
      roots.push_back(root);
      // Only ever loaded from, stored to and borrowed immutably (and its
      // lifetime marked), or passed to a range's own methods, which keep no
      // reference: nothing else writes it. That an immutable borrow is not
      // turned into a pointer that is written through is assumed.
      // A `kgen.rebind` of the reference is the same reference under
      // another type: its uses count too.
      std::function<bool(Value)> plain = [&](Value ref) {
        return llvm::all_of(ref.getUses(), [&](OpOperand &use) {
          Operation *user = use.getOwner();
          StringRef op = user->getName().getStringRef();
          if (auto call = dyn_cast<LIT::CallOp>(user)) {
            std::optional<CalleeName> name = calleeName(call.getCallee());
            return name &&
                   StringRef(name->path).starts_with("std::builtin::range::");
          }
          if (isa<RebindOp>(user))
            return plain(user->getResult(0));
          return isa<LIT::RefLoadOp>(user) || op == "lit.load.consume" ||
                 op == "lit.ref.immut" || op.starts_with("lit.var.lifetime.") ||
                 op.starts_with("lit.ownership.") ||
                 // A package's functions carry debug info, which names
                 // the variable and does nothing with it.
                 op.starts_with("debuginfo.") ||
                 (isa<LIT::RefStoreOp>(user) && use.getOperandNumber() == 1);
        });
      };
      if (plain(root))
        unborrowed.insert(root);
    });
  }

  /// The storage struct type of the local closure `value` is or refers to,
  /// its type resolved in the current frame (`func: F` in a library body,
  /// `F` bound to the closure's type by the call being walked); null for
  /// any other value.
  LIT::StructType closureTypeOfValue(Value value) {
    Type type = value.getType();
    if (auto ref = dyn_cast<LIT::RefType>(type))
      type = ref.getElementType();
    if (LIT::StructType closure = closureTypeOf(type))
      return closure;
    auto param = dyn_cast<KGEN::ParamType>(type);
    if (!param)
      return {};
    auto typed = dyn_cast_or_null<TypeParamAttr>(
        unwrapValue(resolveParam(param.getParam())));
    return typed ? closureTypeOf(typed.getTypeValue()) : LIT::StructType();
  }

  /// How many bodies are walked inline at once, at most: a chain of
  /// library calls handing a closure down (`Dict.deinit_with` reaches the
  /// closure through five), or closures calling closures.
  static constexpr size_t maxInlineDepth = 10;

  /// `callee`'s body, walked at `call` with the caller's state: its
  /// arguments the call's operands, its parameters `frame`. What its
  /// returns and raises leave is merged; its results are unknown. False
  /// when the arguments do not line up.
  bool inlineBody(LIT::CallOp call, LIT::FnOp callee, ParamFrame &frame,
                  State &state) {
    Block &entry = callee.getFunctionBody().front();
    if (entry.getNumArguments() != call.getNumOperands())
      return false;
    registerLocals(callee);
    size_t boundArgs = inlinedArgs.size();
    ArrayRef<ArgConvention> conventions =
        callee.getFuncTypeGenerator().getArgConventions();
    for (auto [index, arg, operand] :
         llvm::enumerate(entry.getArguments(), call.getOperands())) {
      auto ref = dyn_cast<LIT::RefType>(arg.getType());
      if (!ref) {
        // A closure that takes its argument by value, called through a trait
        // whose functions take a reference to it (`def(var T)`).
        std::optional<Loc> from =
            isa<LIT::RefType>(operand.getType()) ? placeOf(operand)
                                                 : std::nullopt;
        if (from)
          values[arg] = load(*from, state, arg.getType());
        else if (isa<LIT::RefType>(operand.getType()))
          values[arg] = declare(sortOf(arg.getType()), "a");
        else
          values[arg] = term(operand, state);
        continue;
      }
      refArgs.erase(arg);
      std::optional<Loc> loc = placeOf(operand);
      if (loc)
        refArgs[arg] = *loc;
      if (std::string name = quotedOriginName(arg); !name.empty()) {
        InlinedArg bound{name, loc ? loc->root : Value()};
        bound.owned = index < conventions.size() &&
                      (conventions[index] == ArgConvention::OwnedMem ||
                       conventions[index] == ArgConvention::DeinitMem);
        if (auto from = dyn_cast<LIT::RefType>(operand.getType()))
          bound.origin = printed(from.getOrigin());
        inlinedArgs.push_back(std::move(bound));
      }
    }
    ParamFrame *saved = params;
    params = &frame;
    // Its parameter expressions are this call's: not what an earlier call
    // of it left.
    callee->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
    SmallVector<State> exits;
    closureExits.push_back(&exits);
    State body = state;
    body.yields.clear();
    walkBlock(entry, body);
    closureExits.pop_back();
    inlinedArgs.truncate(boundArgs);
    params = saved;
    if (body.alive)
      exits.push_back(std::move(body));
    State joined = merge(exits);
    joined.yields = state.yields;
    state = std::move(joined);
    setResultsUnknown(call);
    return true;
  }

  /// A closure member's body, walked at its call. A closure of this file
  /// is this function's code, so its obligations are reported even inside
  /// a library body walked inline (`trusted`).
  bool inlineMember(LIT::CallOp call, LIT::FnOp member, ParamFrame &frame,
                    State &state) {
    unsigned savedTrusted = trusted;
    if (userCode(member))
      trusted = 0;
    bool done = inlineBody(call, member, frame, state);
    trusted = savedTrusted;
    if (LIT::StructDeclOp closure = closureStructOf(member); closure && done)
      ++closureWalks[closure.getOperation()];
    return done;
  }

  /// A call of a local closure's member: its body, walked here with the
  /// caller's state. The constructor stores the captures into the closure's
  /// variable (a `mut` capture as a reference to the caller's variable, so
  /// the body's writes through it are writes of that variable); the wrapper
  /// calls the body, which is walked the same way, its arguments the call's
  /// operands, its parameters (the struct's, and `f[4]()`'s own) the call's
  /// values. What its returns and raises leave is merged; its results are
  /// unknown.
  bool inlineClosure(LIT::CallOp call, State &state) {
    LIT::FnOp member = closureMember(call);
    if (!member || closureExits.size() >= maxInlineDepth)
      return false;
    ParamFrame frame = paramFrame(call, member);
    return inlineMember(call, member, frame, state);
  }

  /// A call of a local closure through its trait (`func(i)` in `map`'s
  /// body, `func` a parameter of the closure's type, bound by the call of
  /// `map` being walked): the closure's `__call__` wrapper, walked as a
  /// direct call of it. Its parameters are its storage struct's (the
  /// captures' origins, from the type) and the wrapper's own
  /// (`closure[simd_width](i)`), from the call.
  bool inlineClosureWitness(LIT::CallOp call, State &state) {
    if (inContract || closureExits.size() >= maxInlineDepth)
      return false;
    Attribute callee = call.getCallee();
    ArrayRef<TypedAttr> own;
    if (auto bind = dyn_cast<BindParamsAttr>(callee)) {
      if (!bind.getParams().isFullyBound())
        return false;
      own = bind.getParams().getBoundValues();
      callee = bind.getGenerator();
    }
    auto witness = dyn_cast<GetWitnessAttr>(callee);
    if (!witness || witness.getWitnessName() != "__call__")
      return false;
    auto typed = dyn_cast_or_null<TypeParamAttr>(
        unwrapValue(resolveParam(witness.getTypeValue())));
    LIT::StructType closure =
        typed ? closureTypeOf(typed.getTypeValue()) : LIT::StructType();
    auto decl = closure
                    ? dyn_cast_or_null<LIT::StructDeclOp>(
                          symbols.lookupSymbolIn(module, closure.getSymbol()))
                    : LIT::StructDeclOp();
    if (!decl)
      return false;
    LIT::FnOp impl;
    for (auto conformance : decl.getBody()->getOps<ConformanceOp>()) {
      if (!llvm::is_contained(closureTraits, conformance.getTraitSymbol()
                                                 .getSymbol()
                                                 .getLeafReference()
                                                 .getValue()))
        continue;
      for (auto member : conformance.getBody().getOps<WitnessOp>())
        if (member.getSymName() == "__call__")
          if (auto value = FuncSymbolGenerator::dynCast(member.getValue()))
            impl = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                symbols.lookupSymbolIn(module, value.getSymbol())));
    }
    if (!impl || impl.getFunctionBody().empty())
      return false;
    ParamFrame frame;
    frame.parent = params;
    frame.fn = impl;
    frame.scope = printed(closure) + "|" + (params ? params->scope : "");
    SmallVector<ParamDeclAttr> decls(decl.getParams());
    ArrayRef<ParamDeclAttr> implParams = impl.getParams();
    // The closure's own implicit origins, not the call's: one that takes by
    // value what the trait's function takes by reference has fewer.
    size_t implicit = impl.getFuncTypeGenerator().getNumImplicitOriginDecls();
    if (implicit > implParams.size())
      return false;
    llvm::append_range(decls, implParams.drop_back(implicit));
    SmallVector<TypedAttr> bound(closure.getParamValues());
    llvm::append_range(bound, own);
    if (decls.size() != bound.size())
      return false;
    for (auto [param, value] : llvm::zip(decls, bound))
      frame.values[param.getName()] = value;
    return inlineMember(call, impl, frame, state);
  }

  /// A local closure handed to the callee (`map(n, f)`, not walked here):
  /// the callee may call it, which writes what it captures mutably (the
  /// origins in its type).
  void havocCaptures(LIT::CallOp call, State &state, bool confined) {
    for (Value operand : call.getOperands())
      if (LIT::StructType closure = closureTypeOfValue(operand))
        for (TypedAttr param : closure.getParamValues())
          if (std::string origin = printed(param); mutableCapture(origin))
            havocOrigin(origin, state, confined);
    // A function to call whose closure is not known here may be any of
    // those handed to the bodies being walked.
    if (handedCaptures.empty() ||
        llvm::none_of(call.getOperands(), [&](Value operand) {
          return namesClosureTrait(operand.getType()) &&
                 !closureTypeOfValue(operand);
        }))
      return;
    for (const std::string &origin : handedCaptures)
      havocOrigin(origin, state, confined);
  }

  /// The origins the closures handed to the bodies being walked write.
  SmallVector<std::string> handedCaptures;

  /// An `Optional` method that takes a closure and is modelled by the pass
  /// (`Optional(init_with=f)`, `o^.map(f)`): what it returns is known
  /// without walking its body, which is `Variant`'s.
  static bool modelledHigherOrder(const CalleeName &name) {
    StringRef path = name.path;
    const char *optional = "std::collections::optional::Optional::";
    if (!path.starts_with(optional))
      return false;
    StringRef method = path.drop_front(strlen(optional));
    return method.starts_with("map[") ||
           (method.starts_with("__init__[") && method.contains("](init_with:"));
  }

  /// A call that hands a local closure of this file to a function with a
  /// body (`map(n, f)`, `vectorize[4](n, g)`, `xs^.deinit_with(f)`): the
  /// body is walked here, so that the closure's is walked where the body
  /// calls it, with what the body knows there (`i < n`) and this caller's
  /// captures. The body's own obligations are the library's, not this
  /// function's: they are not reported. Beyond `maxInlineDepth` bodies the
  /// closure is not walked at all, which is reported.
  bool inlineHigherOrder(LIT::CallOp call, LIT::FnOp callee, ParamFrame &frame,
                         State &state) {
    if (inContract || !callee || callee.getFunctionBody().empty() ||
        !FuncSymbolGenerator::dynCast(call.getCallee()) ||
        closureStructOf(callee))
      return false;
    if (std::optional<CalleeName> name = calleeName(call.getCallee());
        name && modelledHigherOrder(*name))
      return false;
    // The closures handed, with how often each was walked so far.
    SmallVector<std::pair<Operation *, unsigned>, 2> handed;
    for (auto [index, operand] : llvm::enumerate(call.getOperands()))
      if (LIT::StructType closure = closureTypeOfValue(operand))
        if (auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
                symbols.lookupSymbolIn(module, closure.getSymbol()));
            closureParam(callee, index) && userClosure(decl))
          handed.push_back(
              {decl.getOperation(), closureWalks.lookup(decl.getOperation())});
    if (handed.empty())
      return false;
    // One the body's walk never calls is verified on its own.
    llvm::scope_exit note([&] {
      if (!unreached)
        return;
      for (auto [closure, walks] : handed)
        if (closureWalks.lookup(closure) == walks) {
          std::lock_guard<std::mutex> lock(unreached->mutex);
          unreached->closures.insert(closure);
        }
    });
    if (closureExits.size() >= maxInlineDepth) {
      Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                    displayName(callee)};
      ob.analyzed = false;
      ob.claim = "that the closure handed to '" + displayName(callee) +
                 "' meets its obligations (the call is nested too deeply "
                 "to walk its body)";
      obligations.push_back(ob);
      return false;
    }
    size_t outerCaptures = handedCaptures.size();
    for (Value operand : call.getOperands())
      if (LIT::StructType closure = closureTypeOfValue(operand))
        for (TypedAttr param : closure.getParamValues())
          if (std::string origin = printed(param); mutableCapture(origin))
            handedCaptures.push_back(std::move(origin));
    State before = state;
    ++trusted;
    bool done = inlineBody(call, callee, frame, state);
    --trusted;
    handedCaptures.truncate(outerCaptures);
    // One the body's walk never came to a call of (it is behind memory the
    // walk does not follow: a set's entries, a variant's storage) may have
    // been called all the same.
    for (auto [closure, walks] : handed)
      if (closureWalks.lookup(closure) == walks) {
        havocCaptures(call, state, confinedWrites(call));
        break;
      }
    // A body the walk cannot follow to a return (a `while case` loop,
    // `hlcf.match`, leaves no exit): its effects are any call's.
    if (done && before.alive && !state.alive) {
      state = std::move(before);
      return false;
    }
    return done;
  }

  /// Whether `fn` is a helper that only computes a value: no clauses, no
  /// loop, nothing raised, and one `return`, the last operation of its
  /// body (`def shiftr(a, s): return a >> s if s > 0 else a << -s`).
  bool isExpression(LIT::FnOp fn) {
    auto [it, inserted] = expressionFns.try_emplace(fn, false);
    if (!inserted)
      return it->second;
    Block &entry = fn.getFunctionBody().front();
    if (entry.empty() || !isa<HLCF::ReturnOp>(entry.back()) ||
        entry.back().getNumOperands() != 1)
      return false;
    unsigned count = 0, returns = 0;
    bool plain = true;
    fn->walk([&](Operation *op) {
      if (op == fn.getOperation())
        return;
      ++count;
      returns += isa<HLCF::ReturnOp>(op);
      StringRef opName = op->getName().getStringRef();
      // Arithmetic only: a call of anything but an integer or Boolean
      // operator (a load through a pointer, another helper) is not worth
      // evaluating here (measured: more solver work, nothing proven).
      if (auto call = dyn_cast<LIT::CallOp>(op)) {
        std::optional<CalleeName> callee = calleeName(call.getCallee());
        if (!callee ||
            !(StringRef(callee->path).starts_with("std::simd::SIMD::__") ||
              StringRef(callee->path).starts_with("std::builtin::bool::Bool::__")))
          plain = false;
      }
      if (isa<RequiresOp, EnsuresOp, HLCF::LoopOp, LIT::FnOp, ParamAssertOp>(
              op) ||
          opName == "lit.error_return" || opName.contains("for") ||
          opName.contains("while") || opName.contains("try"))
        plain = false;
    });
    bool result = plain && returns == 1 && count <= 64;
    expressionFns[fn] = result;
    return result;
  }
  DenseMap<Operation *, bool> expressionFns;
  unsigned transparentDepth = 0;

  /// A call of such a helper, outside the standard library, that is given
  /// nothing it could write and returns an integer or a Boolean: the value
  /// its body computes from the arguments here. Its body's own obligations
  /// are its own (it is verified on its own); only the value is taken.
  bool evalTransparent(LIT::CallOp call, const CalleeName &name,
                       LIT::FnOp callee, ParamFrame &frame, State &state) {
    if (inContract || transparentDepth >= 3 || call->getNumResults() != 1 ||
        !isScalar(call->getResult(0).getType()) ||
        !FuncSymbolGenerator::dynCast(call.getCallee()) ||
        StringRef(name.path).starts_with("std::") ||
        StringRef(printed(call.getCallee().getType())).contains(" throws") ||
        !isExpression(callee))
      return false;
    Block &entry = callee.getFunctionBody().front();
    if (entry.getNumArguments() != call.getNumOperands())
      return false;
    for (Value operand : call.getOperands())
      if (auto ref = dyn_cast<LIT::RefType>(operand.getType());
          ref && !ref.isMutableKnown(false))
        return false;
    std::string origins = printed(call.getImplicitOriginsAttr());
    for (StringRef origin : topLevelElements(origins))
      if (mutableOrigin(origin))
        return false;
    for (auto [arg, operand] :
         llvm::zip(entry.getArguments(), call.getOperands())) {
      if (isa<LIT::RefType>(arg.getType())) {
        refArgs.erase(arg);
        if (std::optional<Loc> loc = placeOf(operand))
          refArgs[arg] = *loc;
      } else {
        values[arg] = term(operand, state);
      }
    }
    // Its parameter expressions are this call's.
    callee->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
    size_t recorded = obligations.size();
    ParamFrame *saved = params;
    params = &frame;
    SmallVector<State> exits;
    closureExits.push_back(&exits);
    ++transparentDepth;
    State body = state;
    body.yields.clear();
    walkBlock(entry, body);
    --transparentDepth;
    closureExits.pop_back();
    params = saved;
    obligations.truncate(recorded);
    if (exits.size() != 1)
      return false;
    Value result = call->getResult(0);
    std::string value = term(entry.back().getOperand(0), exits[0]);
    Sort sort = sortOf(result.getType()), got = sortOfTerm(value);
    if (sort.isBool != got.isBool || (!sort.isBool && sort.width != got.width))
      return false;
    values[result] = value;
    return true;
  }

  /// The depth of `__invariant__` bodies being walked: a clause of a method
  /// the predicate calls (`len(self)` in `Deque`'s) calls the predicate
  /// again, which is not followed.
  unsigned predicateDepth = 0;

  /// A call of a struct's `__invariant__` predicate, the conjunction of its
  /// `invariant` clauses, which the parser synthesizes for the functions
  /// outside the struct that take its values (their clauses call it): the
  /// value its body computes from the argument here, as `evalTransparent`
  /// takes an expression helper's. The clauses are then read as they are in
  /// the struct's own methods, except for the memory they state
  /// (`_initialized` of the list's storage), which `memoryClauses` reads
  /// from clause bodies only: outside the struct it is not checked.
  bool evalInvariantPredicate(LIT::CallOp call, const CalleeName &name,
                              LIT::FnOp callee, ParamFrame &frame,
                              State &state) {
    if (predicateDepth || !callee || callee.getFunctionBody().empty() ||
        call->getNumResults() != 1 || call.getNumOperands() != 1 ||
        !StringRef(name.path).contains("::__invariant__"))
      return false;
    Block &entry = callee.getFunctionBody().front();
    if (entry.getNumArguments() != 1 || entry.empty() ||
        entry.back().getNumOperands() != 1)
      return false;
    BlockArgument arg = entry.getArgument(0);
    Value operand = call.getOperand(0);
    if (isa<LIT::RefType>(arg.getType())) {
      refArgs.erase(arg);
      if (std::optional<Loc> loc = placeOf(operand))
        refArgs[arg] = *loc;
      else if (std::optional<Loc> cell = cellPlaceOf(operand))
        refArgs[arg] = *cell;
    } else {
      values[arg] = term(operand, state);
    }
    MaybeTerm value = predicateValue(callee, frame, state);
    if (!value)
      return false;
    values[call->getResult(0)] = *value;
    return true;
  }

  /// What the body of the predicate `callee` computes, its argument bound
  /// and its parameters read in `frame`.
  MaybeTerm predicateValue(LIT::FnOp callee, ParamFrame &frame, State &state) {
    Block &entry = callee.getFunctionBody().front();
    // Its parameter expressions are this use's.
    callee->walk([&](ParamConstantOp cst) { values.erase(cst->getResult(0)); });
    size_t recorded = obligations.size();
    ParamFrame *saved = params;
    params = &frame;
    SmallVector<State> exits;
    closureExits.push_back(&exits);
    ++predicateDepth;
    State body = state;
    body.yields.clear();
    walkBlock(entry, body);
    --predicateDepth;
    closureExits.pop_back();
    params = saved;
    obligations.truncate(recorded);
    if (exits.size() != 1)
      return std::nullopt;
    std::string value = term(entry.back().getOperand(0), exits[0]);
    if (!sortOfTerm(value).isBool)
      return std::nullopt;
    return value;
  }

  /// The `__invariant__` predicate of each struct that has one.
  DenseMap<Operation *, LIT::FnOp> invariantPredicates;

  /// With `type-invariants`: the `__invariant__` predicate of the struct
  /// `st` that `ref` refers to a value of, for code at `at`; none if the
  /// struct states no invariant, or if `at` is in one of its own methods,
  /// which may break it until they return.
  LIT::FnOp foreignPredicate(Value ref, Operation *at, LIT::StructType &st) {
    auto type = dyn_cast<LIT::RefType>(ref.getType());
    st = type ? structTypeOf(type.getElementType()) : LIT::StructType();
    if (!st)
      return {};
    auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
        symbols.lookupSymbolIn(module, st.getSymbol()));
    if (!decl)
      return {};
    for (Operation *in : {at, fn.getOperation()})
      for (Operation *parent = in; parent; parent = parent->getParentOp())
        if (parent == decl.getOperation())
          return {};
    auto [it, inserted] = invariantPredicates.try_emplace(decl.getOperation());
    if (inserted)
      for (auto method : decl.getBody()->getOps<LIT::FnOp>())
        if (method.getSymName() &&
            method.getSymName()->starts_with("__invariant__(") &&
            !method.getFunctionBody().empty()) {
          it->second = method;
          break;
        }
    return it->second;
  }

  /// The invariant (see `foreignPredicate`) for the value at `loc`.
  MaybeTerm typeInvariantAt(LIT::FnOp predicate, LIT::StructType st,
                            const Loc &loc, State &state) {
    auto decl = predicate->getParentOfType<LIT::StructDeclOp>();
    Block &entry = predicate.getFunctionBody().front();
    ArrayRef<ParamDeclAttr> decls = decl.getParams();
    ArrayRef<TypedAttr> bound = st.getParamValues();
    if (entry.getNumArguments() != 1 || entry.empty() ||
        entry.back().getNumOperands() != 1 ||
        !isa<LIT::RefType>(entry.getArgument(0).getType()) ||
        decls.size() != bound.size())
      return std::nullopt;
    refArgs[entry.getArgument(0)] = loc;
    ParamFrame frame;
    frame.parent = params;
    frame.scope = printed(st);
    frame.fn = predicate;
    for (auto [param, value] : llvm::zip(decls, bound))
      frame.values[param.getName()] = value;
    return predicateValue(predicate, frame, state);
  }

  /// The place `ref` refers to: a tracked one, or an element behind a
  /// pointer.
  std::optional<Loc> anyPlaceOf(Value ref) {
    std::optional<Loc> loc = placeOf(ref);
    return loc ? loc : cellPlaceOf(ref);
  }

  /// What a place is, to tell whether two references may be to the same
  /// value: for an element of a collection or behind a pointer (`heap`),
  /// which one (`identity`: the collection and the index, as terms); else
  /// the variable. An empty identity: a place not known here, which may be
  /// any.
  struct PlaceKey {
    std::string identity, path;
    bool heap = false;
    std::string key() const { return identity + '\x01' + path; }
  };
  PlaceKey placeKey(const Loc &loc) {
    PlaceKey key;
    key.path = loc.path;
    if (auto cell = cells.find(loc.root); cell != cells.end()) {
      key.heap = true;
      key.identity = "c|" + cell->second.key();
    } else if (auto element = elements.find(loc.root);
               element != elements.end()) {
      const Loc &list = element->second.first;
      key.heap = true;
      key.identity =
          "e|" +
          std::to_string(
              order.try_emplace(list.root, order.size()).first->second) +
          list.path + "|" + element->second.second;
    } else {
      key.identity =
          "p|" + std::to_string(
                     order.try_emplace(loc.root, order.size()).first->second);
    }
    return key;
  }

  /// Whether a use of the place `key` may see the open value `open`: it
  /// is the value or what the value is a part of (not a part of it, which
  /// is a value of its own); or, for elements, another reference that may
  /// be to the same element.
  static bool maySee(const PlaceKey &key, const OpenValue &open) {
    if (key.identity.empty())
      return true;
    if (key.identity == open.identity)
      return key.path == open.path ||
             (StringRef(open.path).starts_with(key.path) &&
              open.path[key.path.size()] == '/');
    return key.heap && open.heap;
  }

  /// The invariant of an open value must hold again: an obligation at its
  /// last write, and a fact from there.
  void closeOpen(const OpenValue &open, State &state) {
    LIT::StructType st;
    LIT::FnOp predicate = foreignPredicate(open.ref, open.write, st);
    if (!predicate)
      return;
    MaybeTerm holds =
        typeInvariantAt(predicate, st, Loc{open.root, open.path}, state);
    Obligation ob{state.pc, holds ? *holds : "false", open.write->getLoc(),
                  open.write->getLoc(),
                  st.getSymbol().getLeafReference().getValue().str()};
    ob.claim =
        "that the invariant of '" + ob.callee + "' holds after this write";
    ob.analyzed = holds.has_value();
    if (holds)
      noteCondition(ob.cond);
    addObligation(ob);
    if (holds)
      state.pc = define({true, 1, false},
                        "(and " + state.pc + " " + *holds + ")", "r");
  }

  /// Closes the open values `which` holds for.
  void closeOpenIf(State &state,
                   llvm::function_ref<bool(const OpenValue &)> which) {
    SmallVector<OpenValue> closing;
    for (auto it = state.open.begin(); it != state.open.end();)
      if (which(it->second)) {
        closing.push_back(it->second);
        it = state.open.erase(it);
      } else {
        ++it;
      }
    for (const OpenValue &open : closing)
      closeOpen(open, state);
  }

  /// With `type-invariants`, before `op`: the open values it may see are
  /// closed. A value is seen by a call that is given a reference to it or
  /// that may read memory where it is, and by a copy of it or a read of it
  /// whole. Leaving the function closes them all. A value stays open
  /// through branches, where paths join if it is open on each of them
  /// (`merge` closes the others), and through a loop that was entered
  /// with it open; one that an iteration opens is closed where the
  /// iteration ends (`closeOpenedInLoop`).
  void closeBefore(Operation *op, State &state) {
    if (inContract || predicateDepth)
      return;
    auto sees = [&](Value ref) -> std::optional<PlaceKey> {
      if (!isa<LIT::RefType>(ref.getType()))
        return std::nullopt;
      std::optional<Loc> loc = anyPlaceOf(ref);
      // A reference to no place known here: to anything.
      return loc ? placeKey(*loc) : PlaceKey{"", "", true};
    };
    if (auto call = dyn_cast<LIT::CallOp>(op)) {
      SmallVector<PlaceKey> given;
      for (Value operand : call.getOperands())
        if (std::optional<PlaceKey> key = sees(operand))
          given.push_back(*key);
      bool touches = false, asked = false;
      closeOpenIf(state, [&](const OpenValue &open) {
        for (const PlaceKey &key : given)
          if (maySee(key, open))
            return true;
        if (!open.reachable)
          return false;
        if (!asked) {
          asked = true;
          touches = callTouchesHeap(call);
        }
        return touches;
      });
    } else if (isa<LIT::MemcpyOp>(op) || isa<LIT::RefLoadOp>(op) ||
               op->getName().getStringRef() == "lit.load.consume") {
      // A copy of the value, or a read of it whole (not of a number in
      // it).
      bool whole =
          isa<LIT::MemcpyOp>(op) || !isScalar(op->getResult(0).getType());
      if (std::optional<PlaceKey> key =
              whole ? sees(op->getOperand(0)) : std::nullopt)
        closeOpenIf(state,
                    [&](const OpenValue &open) { return maySee(*key, open); });
    }
    // Leaving the function: by a `return` or a raise, or at its end;
    // and before its postconditions are proven there (an open argument's
    // invariant is one of them, which is then not reported twice).
    StringRef name = op->getName().getStringRef();
    bool leaves = (name == "hlcf.return" || name == "lit.error_return" ||
                   isa<EnsuresOp>(op)) &&
                  op->getParentOfType<LIT::FnOp>() == fn;
    if (leaves ||
        (!op->getNextNode() && op->getBlock() == &fn.getFunctionBody().front()))
      closeOpenIf(state, [](const OpenValue &) { return true; });
  }

  /// Where an iteration of a loop ends (`end`, from a head where the
  /// values in `atHead` were open): the values it opened are closed, since
  /// the next iteration starts from a head at which they are not open.
  void closeOpenedInLoop(const std::map<std::string, OpenValue> &atHead,
                         State &end) {
    if (!end.alive || end.open.empty())
      return;
    SmallVector<OpenValue> closing;
    for (auto it = end.open.begin(); it != end.open.end();)
      if (!atHead.count(it->first)) {
        closing.push_back(it->second);
        it = end.open.erase(it);
      } else {
        ++it;
      }
    for (const OpenValue &open : closing)
      closeOpen(open, end);
  }

  /// A write through `ref` (at `write`) may break the invariant of each
  /// struct the written place is a part of: they are open from here.
  void openEnclosing(Value ref, Operation *write, State &state) {
    while (Operation *def = ref.getDefiningOp()) {
      if (isa<RebindOp, LIT::RefImmutOp, LIT::RefUpcastOp>(def)) {
        ref = def->getOperand(0);
        continue;
      }
      if (!isa<LIT::RefStructGEROp>(def))
        return;
      ref = def->getOperand(0);
      LIT::StructType st;
      std::optional<Loc> loc = anyPlaceOf(ref);
      if (!foreignPredicate(ref, write, st))
        continue;
      if (!loc) {
        // A struct with an invariant at no place known here: what was
        // written cannot be checked.
        Obligation ob{state.pc, "false", write->getLoc(), write->getLoc(),
                      st.getSymbol().getLeafReference().getValue().str()};
        ob.claim =
            "that the invariant of '" + ob.callee + "' holds after this write";
        ob.analyzed = false;
        addObligation(ob);
        continue;
      }
      PlaceKey key = placeKey(*loc);
      state.open[key.key()] = {ref,
                               loc->root,
                               loc->path,
                               write,
                               key.heap,
                               key.identity,
                               key.heap || !privateLocal(loc->root)};
    }
  }

  /// With `type-invariants`, after `op`: a struct's invariant holds of a
  /// value whose field is taken and of one a call returns a reference to
  /// (an element behind a pointer too: its read is checked to be of
  /// initialized memory). A write into such a value opens it: its
  /// invariant is not assumed, and must hold again before anything can
  /// see the value (`closeBefore`), so an update in several steps is
  /// checked once, after its last step.
  void applyTypeInvariants(Operation *op, State &state) {
    if (inContract || predicateDepth || !state.alive)
      return;
    auto assume = [&](Value ref) {
      LIT::StructType st;
      LIT::FnOp predicate = foreignPredicate(ref, op, st);
      std::optional<Loc> loc = predicate ? anyPlaceOf(ref) : std::nullopt;
      if (!loc)
        return;
      PlaceKey key = placeKey(*loc);
      // Not of an open value; and another reference that may be to an
      // open element sees it.
      if (state.open.count(key.key()))
        return;
      if (key.heap)
        closeOpenIf(state, [&](const OpenValue &open) {
          return open.heap && open.identity != key.identity;
        });
      if (MaybeTerm holds = typeInvariantAt(predicate, st, *loc, state))
        state.pc = define({true, 1, false},
                          "(and " + state.pc + " " + *holds + ")", "r");
    };
    if (auto gep = dyn_cast<LIT::RefStructGEROp>(op))
      return assume(gep->getOperand(0));
    if (auto call = dyn_cast<LIT::CallOp>(op)) {
      for (Value result : op->getResults())
        assume(result);
      // What the call may have written of a part of a struct (a method
      // called on a field) opens the struct.
      ParamFrame frame;
      bool contextual = false;
      LIT::FnOp target = calleeIn(call, frame, contextual);
      for (auto [index, operand] : llvm::enumerate(call.getOperands()))
        if (operandWritten(target, operand, index))
          openEnclosing(operand, op, state);
      return;
    }
    if (Value dest = writtenRef(op))
      openEnclosing(dest, op, state);
  }

  void evalCall(LIT::CallOp call, State &state) {
    effectsOf = nullptr;
    evalCallAsModelled(call, state);
    if (effectsOf == call.getOperation() || inContract || !state.alive)
      return;
    // What the pass knows of a function of the standard library
    // (`Optional(x)`, `p.unsafe_deinit_pointee()`) leaves out what the
    // values it moves, copies or destroys do then.
    for (Value operand : call.getOperands()) {
      Type type = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      if (isPointerType(type))
        type = typeParamOf(type, 2);
      if (runsOwnCode(type)) {
        havocBehind(call, state, confinedWrites(call));
        return;
      }
    }
  }
  /// The call whose effects `evalCallAsModelled` applied last as those of
  /// any call, not by what the pass knows of the callee.
  Operation *effectsOf = nullptr;

  /// What `call` may write through the pointers its operands hold becomes
  /// unknown (`originsBehind`).
  void havocBehind(LIT::CallOp call, State &state, bool confined) {
    SmallVector<Value> reached;
    for (const auto &[origin, pointee] : originsBehind(call, reached))
      havocOrigin(origin, state, confined, pointee);
    for (Value root : reached)
      if (!confined || !genericRoot(root))
        havoc(Loc{root, ""}, state, placeType(Loc{root, ""}));
  }

  void evalCallAsModelled(LIT::CallOp call, State &state) {
    if (inlineClosure(call, state) || inlineClosureWitness(call, state))
      return;
    std::optional<CalleeName> name = calleeName(call.getCallee());
    LIT::FnOp callee = lookup(call);
    ParamFrame frame = paramFrame(call, callee);
    // A struct's wrapper for an inherited default method has the default's
    // contract, its parameters bound by the wrapper's forwarding call.
    LIT::FnOp contract = callee;
    ParamFrame *contractFrame = &frame;
    ParamFrame forwarded;
    if (LIT::CallOp inner = forwardedCall(callee))
      if (LIT::FnOp target = lookup(inner)) {
        params = &frame;
        forwarded = paramFrame(inner, target);
        params = frame.parent;
        contract = target;
        contractFrame = &forwarded;
      }
    bool hasBody = contract && !contract.getFunctionBody().empty();
    // A call to a function with preconditions: they are obligations here,
    // except for a struct's invariant, which holds for every value of it.
    // The ranges of memory they name (the invariant's too) bound what
    // the call changes (`retrackClausePlaces`).
    SmallVector<ClauseRange> callRanges;
    if (hasBody && !inContract) {
      rangeSink = &callRanges;
      for (Operation &calleeOp : contract.getFunctionBody().front()) {
        auto req = dyn_cast<RequiresOp>(&calleeOp);
        if (!req)
          continue;
        params = contractFrame;
        ClauseDetail detail;
        clauseSink = &detail;
        MaybeTerm cond =
            instantiate(req.getBody(), req.getArgs(), state, call.getOperands(),
                        contract, nullptr, false);
        clauseSink = nullptr;
        params = frame.parent;
        if (req.getInvariant())
          continue;
        Obligation ob{state.pc, "false", call.getLoc(), req.getLoc(),
                      displayName(contract)};
        ob.holds = std::move(detail.holds);
        ob.operands = std::move(detail.operands);
        ob.call = call.getOperation();
        if (contract == callee && call.getDirectCallee())
          ob.checkedCallee = callee.getOperation();
        if (cond) {
          ob.cond = *cond;
          noteCondition(ob.cond);
        } else {
          ob.analyzed = false;
        }
        addObligation(ob);
      }
      rangeSink = nullptr;
    }
    // The call's preconditions read the memory behind pointers as it was;
    // what is said of it from here (the postconditions) is of what the
    // call left there.
    if (callWritesHeap(call))
      freshHeap(state);
    if (name && !inContract && !trusted) {
      checkLaunch(call, *name, state);
      checkDereference(call, *name, callee, state);
      checkPartialTiles(call, *name, state);
    }
    if (name && !inContract)
      checkPointerCall(call, *name, contract, state);
    if (evalShapeMode(call))
      return;
    if (name && evalInvariantPredicate(call, *name, callee, frame, state))
      return;
    if (inlineHigherOrder(call, callee, frame, state))
      return;
    if (name && evalReversedRange(call, *name, state))
      return;
    if (name && evalDim(call, *name, state))
      return;
    if (name && evalDivmod(call, *name, state))
      return;
    if (name && evalUnsignedDivision(call, *name, state))
      return;
    if (name && evalMinMax(call, *name, state))
      return;
    if (name && evalCeildiv(call, *name, state))
      return;
    if (callee && evalIntWrapperCall(call, callee, state))
      return;
    if (name && evalPointer(call, *name, state))
      return;
    if (name && evalElementWrite(call, *name, state))
      return;
    if (name && evalTupleLiteral(call, *name, state))
      return;
    if (name && evalListFromIterator(call, *name, state))
      return;
    if (name && evalTileTensor(call, *name, state))
      return;
    if (name && evalWarpShuffle(call, *name, state))
      return;
    if (name && evalGpuId(call, *name))
      return;
    if (name && evalExternalMemory(call, *name, state))
      return;
    if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
        symbol && call.getNumOperands() == 0 && call->getNumResults() == 1)
      if (sortOf(call->getResult(0).getType()).width == 64) {
        MaybeTerm w = simdWidth(symbol);
        if (!w)
          w = dtypeSize(symbol);
        if (!w)
          w = typeSize(symbol);
        if (w) {
          values[call->getResult(0)] = *w;
          return;
        }
      }
    if (name && callee && evalIteration(call, *name, callee, state))
      return;
    if (name && evalBuiltin(call, *name, state))
      return;
    if (name && evalElementAccess(call, *name, state))
      return;
    if (name && hasBody && contract == callee &&
        evalTransparent(call, *name, callee, frame, state))
      return;
    // The call's effects: its results are unknown, and so is memory it may
    // write: through its mutable reference arguments, and through the
    // mutable origins it is given (e.g. inside a struct passed by value).
    State before = state;
    before.yields.clear();
    setResultsUnknown(call);
    // Origins first: a mutable element reference argument (`xs[0]` in
    // `xs[0].append(v)`, given origin `xs["element"]`) then writes its new
    // value back into the collection as the origin left it.
    // Keep the printed list alive while its elements are used.
    std::string origins = printed(call.getImplicitOriginsAttr());
    // The origin of a mutable reference argument whose place is known is
    // covered by that argument's own havoc below: what the callee reaches
    // through a reference to one element (or field) is that element, not
    // its neighbours.
    std::set<std::string> covered;
    for (Value operand : call.getOperands())
      if (auto ref = dyn_cast<LIT::RefType>(operand.getType());
          ref && !ref.isMutableKnown(false) && placeOf(operand))
        covered.insert(printed(ref.getOrigin()));
    bool confined = confinedWrites(call);
    SmallVector<std::pair<std::string, Type>> via = pointeesVia(call);
    for (StringRef origin : topLevelElements(origins))
      if (mutableOrigin(origin) &&
          !covered.count(origin.str()))
        havocOrigin(origin, state, confined, {}, via);
    effectsOf = call;
    havocBehind(call, state, confined);
    havocCaptures(call, state, confined);
    for (auto [index, operand] : llvm::enumerate(call.getOperands())) {
      auto ref = dyn_cast<LIT::RefType>(operand.getType());
      if (!ref || ref.isMutableKnown(false))
        continue;
      if (std::optional<Loc> loc = placeOf(operand)) {
        // A destructor's argument is dead after the call: what it writes
        // (the elements, through pointers) is read by nothing.
        if (name && StringRef(name->path).contains("::__deinit__("))
          continue;
        // A callee that writes only some fields of the argument (a method
        // that advances `self.stage`) leaves the others as they are.
        // Not a call through a trait: its body is the implementation's,
        // which is not the declaration looked up here.
        if (const std::set<std::string> *fields =
                isa<GetWitnessAttr>(call.getCallee())
                    ? nullptr
                    : writtenFields(callee, index, call.getNumOperands())) {
          if (fields->count("/*")) {
            // What the argument owns is written (a table's slots through
            // its pointer) and no field of its own: a new value, as long
            // as before (`len` is a field's, `_len`, which is kept). With
            // a field written too (`List.pop`: `_len` and the elements),
            // the whole argument is unknown.
            if (fields->size() == 1) {
              std::string old = load(*loc, state, placeType(*loc));
              std::string fresh = declare({false, 64, false}, "h");
              facts.push_back("(= " + lenOf(fresh) + " " + lenOf(old) + ")");
              store(*loc, state, fresh);
              continue;
            }
            havoc(*loc, state, ref.getElementType());
            continue;
          }
          for (const std::string &field : *fields)
            forget(Loc{loc->root, loc->path + field}, state);
          continue;
        }
        havoc(*loc, state, ref.getElementType());
      } else {
        havocOrigin(printed(ref.getOrigin()), state, confined);
      }
    }
    evalTraitQuery(call, callee, state);
    if (hasBody) {
      params = contractFrame;
      if (!inContract)
        retrackClausePlaces(call, contract, before, callRanges, state);
      assumeEnsures(call, contract, before, state);
      params = frame.parent;
    }
    assumeAssertion(call, name, state);
    // Their operands as they were before the call (a reference argument it
    // may write is unknown after it).
    if (name) {
      recordTile(call, *name, before);
      recordIndexList(call, *name, before);
      recordRowMajor(call, *name, before);
      checkReshape(call, *name, before);
    }
    recordLayoutExtent(call, before);
    recordLayoutCall(call, before, state);
    assumeListLiteral(call, name, before, state);
    if (callee)
      assumeCopy(call, callee, before, state);
    if (name)
      assumeMove(call, *name, before, state);
    // `String(literal)`: as long as the literal. Its own contract cannot say
    // so: naming `String.byte_length()` there makes the declaration depend
    // on itself (through a `String` default argument in `SIMD.cast`).
    if (name &&
        StringRef(name->path)
            .starts_with("std::collections::string::string::String::__init__["
                         "!kgen.string](::StringLiteral[") &&
        call.getNumOperands() == 2 &&
        isa<LIT::RefType>(call.getOperands()[1].getType()))
      if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          symbol && boundParamValues(symbol).size() == 1)
        if (std::optional<int64_t> n =
                stringLength(resolveParam(boundParamValues(symbol)[0]))) {
          std::string string = valueThrough(call.getOperands()[1], state);
          state.pc = define({true, 1, false},
                            "(and " + state.pc + " (= " + lenOf(string) + " " +
                                bvConst(*n, 64) + "))",
                            "r");
        }
    if (name)
      followPointerResults(call, *name, before, state);
  }

  /// A call of a trait method that only reads its arguments and returns an
  /// integer or a Boolean (`t.count()` on a generic `t`, or a struct's own
  /// implementation): a function of the arguments' values, one per method
  /// and type, so that equal arguments give equal results and the trait's
  /// clauses about it connect with the implementation's. Assumption: an
  /// implementation's result depends only on the values it is given, as
  /// `len(x)` is assumed to.
  void evalTraitQuery(LIT::CallOp call, LIT::FnOp callee, State &state) {
    if (call->getNumResults() != 1 || !isScalar(call->getResult(0).getType()) ||
        StringRef(printed(call.getCallee().getType())).contains(" throws"))
      return;
    std::string key;
    if (auto witness = dyn_cast<GetWitnessAttr>(call.getCallee()))
      key = selfImpl(witness)
                ? implKey(witness.getTraitSymbol(), witness.getWitnessName(),
                          selfStruct)
                : implKey(witness.getTraitSymbol(), witness.getWitnessName(),
                          printed(resolveParam(witness.getTypeValue())));
    else if (auto it = callee ? impls.keyOf.find(callee) : impls.keyOf.end();
             it != impls.keyOf.end())
      key = it->second;
    else
      return;
    SmallVector<std::string> args;
    for (Value operand : call.getOperands()) {
      auto ref = dyn_cast<LIT::RefType>(operand.getType());
      if (ref && !ref.isMutableKnown(false))
        return;
      args.push_back(ref ? valueThrough(operand, state) : term(operand, state));
      key += "|" + sortOfTerm(args.back()).str();
    }
    Sort sort = sortOf(call->getResult(0).getType());
    // `Sized.__len__` is `len`: `x.__len__()` and `len(x)` agree.
    if (StringRef(key).starts_with(
            "#kgen.trait_symbol<@std::@builtin::@len::@Sized>|__len__(") &&
        args.size() == 1 && sort.width == 64 && !sort.isBool) {
      values[call->getResult(0)] = define(sort, lenOf(args[0]));
      return;
    }
    key += "|" + sort.str();
    auto [it, inserted] = traitQueries.try_emplace(key, "");
    if (inserted) {
      it->second = "w" + std::to_string(counter++);
      prelude += "(declare-fun " + it->second + " (";
      for (const std::string &arg : args)
        prelude += sortOfTerm(arg).str() + " ";
      prelude += ") " + sort.str() + ")\n; " + it->second + ": " +
                 StringRef(key).take_front(300).str() + "\n";
    }
    std::string application = "(" + it->second;
    for (const std::string &arg : args)
      application += " " + arg;
    values[call->getResult(0)] =
        args.empty() ? it->second : define(sort, application + ")");
  }

  /// After `assert_true(c)`, `assert_false(c)`, `assert_equal(a, b)` or
  /// `assert_not_equal(a, b)` from `std.testing`, what it checked holds
  /// where it did not raise (each raises exactly when its check fails).
  /// Only for `Bool` conditions and for `Int`, `Bool` and integer scalar
  /// operands, whose equality is the terms': a type's own `__eq__` is not
  /// equality of its value.
  void assumeAssertion(LIT::CallOp call, const std::optional<CalleeName> &name,
                       State &state) {
    const char *prefix = "std::testing::testing::assert_";
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!name || !StringRef(name->path).starts_with(prefix) || !symbol ||
        boundParamValues(symbol).empty() || call->getNumResults() < 1 ||
        !sortOf(call->getResult(0).getType()).isBool)
      return;
    StringRef kind =
        StringRef(name->path).drop_front(strlen(prefix)).take_until([](char c) {
          return c == '[' || c == '(';
        });
    TypedAttr type = resolveParam(boundParamValues(symbol)[0]);
    auto value = [&](Value v) {
      return isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                            : term(v, state);
    };
    std::string fact;
    ValueRange ops = call.getOperands();
    if ((kind == "true" || kind == "false") && isBoolType(type) &&
        ops.size() >= 1) {
      std::string v = value(ops[0]);
      if (!sortOfTerm(v).isBool)
        return;
      fact = kind == "true" ? v : "(not " + v + ")";
    } else if ((kind == "true" || kind == "false") && isOptionalType(type) &&
               ops.size() >= 1) {
      // `assert_true(o)` of an `Optional`: it holds a value.
      std::optional<Loc> opt = placeOf(ops[0]);
      if (!opt)
        return;
      std::string has =
          load(Loc{opt->root, opt->path + "/has"}, state, {true, 1, false});
      fact = kind == "true" ? has : "(not " + has + ")";
    } else if ((kind == "equal" || kind == "not_equal") &&
               (isIntType(type) || isBoolType(type) || isIntegerScalar(type)) &&
               ops.size() >= 2) {
      std::string a = value(ops[0]), b = value(ops[1]);
      // A place whose value is unknown loads as a 64-bit term whatever its
      // type; terms of different sorts say nothing to each other.
      Sort sa = sortOfTerm(a), sb = sortOfTerm(b);
      if (sa.isBool != sb.isBool || sa.width != sb.width)
        return;
      std::string eq = "(= " + a + " " + b + ")";
      fact = kind == "equal" ? eq : "(not " + eq + ")";
    }
    if (fact.empty() && kind == "equal")
      fact = equalityContract(call, state);
    if (fact.empty())
      return;
    state.pc = define({true, 1, false},
                      "(and " + state.pc + " (=> (not " +
                          values[call->getResult(0)] + ") " + fact + "))",
                      "r");
  }

  /// `assert_equal(a, b)` of a struct whose `__eq__` states what equality
  /// implies (`List`'s: equal lengths): that postcondition, with `a` and
  /// `b` for `self` and `other` and `True` for the result. Empty if there
  /// is none.
  std::string equalityContract(LIT::CallOp call, State &state) {
    ValueRange ops = call.getOperands();
    if (ops.size() < 2 || call->getNumResults() < 1)
      return "";
    auto ref = dyn_cast<LIT::RefType>(ops[0].getType());
    auto st = ref ? structTypeOf(ref.getElementType()) : LIT::StructType();
    auto other = dyn_cast<LIT::RefType>(ops[1].getType());
    if (!st || !other || other.getElementType() != ref.getElementType())
      return "";
    auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
        symbols.lookupSymbolIn(module, st.getSymbol()));
    if (!decl)
      return "";
    for (auto eq : decl.getBody()->getOps<LIT::FnOp>()) {
      if (!eq.getSymName() || !eq.getSymName()->starts_with("__eq__(") ||
          eq.getFunctionBody().empty() ||
          eq.getFunctionBody().front().getNumArguments() != 2)
        continue;
      SmallVector<EnsuresOp> clauses = postconditionClauses(eq);
      if (clauses.empty())
        return "";
      // The result is `True`: the call's raised flag stands for it while
      // the clauses are instantiated.
      Value flag = call->getResult(0);
      std::string raised = values[flag];
      values[flag] = "true";
      callResult = flag;
      std::string holds = "true";
      for (EnsuresOp ensures : clauses)
        if (MaybeTerm cond =
                instantiate(ensures.getBody(), ensures.getArgs(), state,
                            ops.take_front(2), eq, nullptr, /*assumed=*/true))
          holds = "(and " + holds + " " + *cond + ")";
      callResult = {};
      values[flag] = raised;
      state.env.erase(Loc{flag, ""});
      return holds;
    }
    return "";
  }

  /// `x.copy()` through `Copyable`'s default (`Self(copy=self)`, a call
  /// through the trait the pass cannot follow): what the struct's own copy
  /// constructor states. Its arguments (`copy`, `out self`) are laid out as
  /// the wrapper's (`self`, `out result`).
  void assumeCopy(LIT::CallOp call, LIT::FnOp callee, State &before,
                  State &state) {
    auto fallback = callee->getAttrOfType<SymbolRefAttr>("defaultFnRef");
    if (!fallback ||
        !StringRef(printed(fallback))
             .starts_with("@std::@traits::@copyable::@Copyable::@\"copy("))
      return;
    auto parent = callee->getParentOfType<LIT::StructDeclOp>();
    if (!parent)
      return;
    for (auto ctor : parent.getBody()->getOps<LIT::FnOp>()) {
      if (!ctor.getSymName() ||
          !ctor.getSymName()->starts_with("__init__(copy:") ||
          ctor.getFunctionBody().empty() ||
          ctor.getFunctionBody().front().getNumArguments() !=
              call.getNumOperands())
        continue;
      ParamFrame frame = paramFrame(call, ctor);
      params = &frame;
      assumeEnsures(call, ctor, before, state);
      params = frame.parent;
      return;
    }
  }

  /// A move (`var p = q^`, the synthesized `__init__(move: q, p)`): the new
  /// value is the old one (unless `changedByMove`), with its fields as
  /// they were before the call,
  /// so what was known of it (a list's length and elements, a struct's
  /// fields and the invariant they keep) holds for the new one.
  void assumeMove(LIT::CallOp call, const CalleeName &name, State &before,
                  State &state) {
    if (!StringRef(name.path).contains("::__init__(move:") ||
        call.getNumOperands() != 2)
      return;
    std::optional<Loc> src = placeOf(call.getOperands()[0]);
    std::optional<Loc> dst = placeOf(call.getOperands()[1]);
    if (!src || !dst || src->root == dst->root)
      return;
    if (changedByMove(
            cast<LIT::RefType>(call.getOperands()[1].getType())
                .getElementType()))
      return;
    // The whole value, so that its length is the same term.
    load(*src, before, placeType(*src));
    forget(*dst, state);
    for (auto &[loc, value] : before.env)
      if (loc.root == src->root &&
          (loc.path == src->path ||
           StringRef(loc.path).starts_with(src->path + "/")))
        state.env[Loc{dst->root,
                      dst->path + loc.path.substr(src->path.size())}] = value;
  }

  /// A list or array literal (`[a, b, c]`): its elements are the values it is given,
  /// as they were before the call (the stdlib moves them in, in order). Its
  /// contract states only its length; a generic element type has no `==`
  /// for a contract to state more with.
  void assumeListLiteral(LIT::CallOp call,
                         const std::optional<CalleeName> &name, State &before,
                         State &state) {
    if (!name ||
        !(StringRef(name->path)
              .starts_with("std::collections::list::List::__init__[") ||
          StringRef(name->path)
              .starts_with("std::collections::array::Array::__init__[")) ||
        !StringRef(name->path).contains("__list_literal__") ||
        call.getNumOperands() < 2)
      return;
    std::optional<Loc> packPlace = placeOf(call.getOperands()[0]);
    std::optional<Loc> out = placeOf(call.getOperands().back());
    if (!packPlace || !out)
      return;
    auto it = packRefs.find(load(*packPlace, before, placeType(*packPlace)));
    if (it == packRefs.end())
      return;
    std::string list = load(*out, state, placeType(*out));
    std::string holds = "true";
    for (auto [k, ref] : llvm::enumerate(it->second)) {
      std::optional<Loc> place = placeOf(ref);
      if (!place)
        return;
      if (changedByMove(placeType(*place)))
        return;
      std::string value = load(*place, before, placeType(*place));
      holds = "(and " + holds +
              " (= " + elem(list, bvConst(k, 64), sortOfTerm(value)) + " " +
              value + "))";
    }
    state.pc =
        define({true, 1, false}, "(and " + state.pc + " " + holds + ")", "r");
  }

  /// Whether a type parameter's value is `Bool`.
  static bool isBoolType(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    auto type = dyn_cast<TypeParamAttr>(attr);
    return type && printed(type.getTypeValue()) ==
                       "!lit.struct<@std::@builtin::@bool::@Bool>";
  }

  /// Whether a type parameter's value is an `Optional`.
  static bool isOptionalType(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    auto type = dyn_cast<TypeParamAttr>(attr);
    return type && StringRef(printed(type.getTypeValue()))
                       .starts_with("!lit.struct<@std::@collections::"
                                    "@optional::@Optional<");
  }

  /// Whether a type parameter's value is a width-1 integer `SIMD`
  /// (`UInt8`, `Int32`, ...).
  static bool isIntegerScalar(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    auto type = dyn_cast<TypeParamAttr>(attr);
    if (!type)
      return false;
    std::string text = printed(type.getTypeValue());
    return StringRef(text).starts_with("!lit.struct<@std::@simd::@SIMD<") &&
           isWidthOne(text) && dtypeSort(text).has_value();
  }

  /// The parameters `call` binds for `callee`: the callee's struct's
  /// parameters, then its own but its implicit origins, in order. None when
  /// they do not line up.
  ParamFrame paramFrame(LIT::CallOp call, LIT::FnOp callee) {
    ParamFrame frame;
    frame.parent = params;
    // A trait method: its trait's `Self` is the type the call is made on.
    if (auto witness = dyn_cast<GetWitnessAttr>(call.getCallee())) {
      auto trait = callee ? callee->getParentOfType<LIT::TraitDeclOp>()
                          : LIT::TraitDeclOp();
      if (!trait)
        return frame;
      frame.scope = printed(witness);
      for (ParamDeclAttr decl : trait.getParams())
        if (decl.getName().getValue().starts_with("_Self"))
          frame.values[decl.getName()] = witness.getTypeValue();
      return frame;
    }
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!callee || !symbol)
      return frame;
    frame.fn = callee;
    return paramFrame(symbol, callee, call.getImplicitOrigins().size(),
                      std::move(frame));
  }

  /// The frame the parameters in the type of a place are read in: the
  /// function's own for a place of the function (a callee's contract binds
  /// its arguments to the caller's places, and is read in the callee's
  /// frame), the member's for a variable of an inlined closure member.
  ParamFrame *frameOfPlace(const Loc &loc) {
    Operation *owner =
        isa<BlockArgument>(loc.root)
            ? cast<BlockArgument>(loc.root).getOwner()->getParentOp()
            : loc.root.getDefiningOp();
    LIT::FnOp in = owner ? dyn_cast<LIT::FnOp>(owner) : LIT::FnOp();
    if (!in && owner)
      in = owner->getParentOfType<LIT::FnOp>();
    if (!in)
      return params;
    if (in == fn)
      return rootParams;
    for (ParamFrame *frame = params; frame; frame = frame->parent)
      if (frame->fn == in)
        return frame;
    return params;
  }

  /// The parameters `symbol` binds of `callee`, whose last `implicit`
  /// parameters (implicit origins) it does not.
  ParamFrame paramFrame(FuncSymbolGenerator symbol, LIT::FnOp callee,
                        size_t implicit, ParamFrame frame) {
    frame.scope = printed(symbol.getSymbol());
    SmallVector<ParamDeclAttr> decls;
    if (auto parent = callee->getParentOfType<LIT::StructDeclOp>())
      llvm::append_range(decls, parent.getParams());
    else if (auto trait = callee->getParentOfType<LIT::TraitDeclOp>())
      llvm::append_range(decls, trait.getParams());
    // The callee's implicit origin parameters come last; the call binds
    // them apart (`lit.call @f[mut *"x"]`).
    ArrayRef<ParamDeclAttr> own = callee.getParams();
    if (implicit <= own.size())
      llvm::append_range(decls, own.drop_back(implicit));
    ArrayRef<TypedAttr> values = boundParamValues(symbol);
    if (decls.size() == values.size())
      for (auto [decl, value] : llvm::zip(decls, values))
        frame.values[decl.getName()] = value;
    // What the callee's body computes from its parameters is this binding's:
    // `reflect[T].is_struct()` in `f[Int]` is not that in `f[Float32]`.
    for (TypedAttr value : values) {
      ParamFrame *scope = nullptr;
      std::string text = printed(resolveParam(value, &scope));
      if (StringRef(text).contains("param.decl.ref") ||
          StringRef(text).contains("param.index.ref"))
        text += "@" + scopeKey(scope, text);
      frame.scope += "|" + text;
    }
    return frame;
  }

  /// After a call, the callee's postcondition: its arguments as they are
  /// now, its `old`s as they were before the call. A raising callee's holds
  /// only where it did not raise (its first result is the raised flag).
  void assumeEnsures(LIT::CallOp call, LIT::FnOp callee, State &before,
                     State &state) {
    SmallVector<EnsuresOp> clauses = postconditionClauses(callee);
    llvm::erase_if(clauses, [&](EnsuresOp ensures) {
      return !mayAssumeInvariant(ensures.getInvariant());
    });
    if (clauses.empty())
      return;
    assumedCallees.insert(callee.getOperation());
    callResult = call->getNumResults() == 1 ? call->getResult(0) : Value();
    std::string holds = "true";
    for (EnsuresOp ensures : clauses)
      if (MaybeTerm cond = instantiate(ensures.getBody(), ensures.getArgs(),
                                       state, call.getOperands(), callee,
                                       &before, /*assumed=*/true))
        holds = "(and " + holds + " " + *cond + ")";
    callResult = {};
    std::string type = printed(call.getCallee().getType());
    if (StringRef(type).contains(" throws") && call->getNumResults() >= 1 &&
        sortOf(call->getResult(0).getType()).isBool)
      holds = "(=> (not " + values[call->getResult(0)] + ") " + holds + ")";
    state.pc = define({true, 1, false}, "(and " + state.pc + " " + holds + ")",
                      "r");
  }

  /// `_same_elements(a._storage.unsafe_ptr(), b._storage.unsafe_ptr(), n)`
  /// for lists `a` and `b` (`a._data` where a collection still has that
  /// field): their first `n` elements are equal, for every element sort
  /// read so far. Anything else is unknown (nothing when assumed, false to
  /// prove).
  std::string sameElements(const std::string &dst, const std::string &src,
                           const std::string &count, State &state) {
    // Pointers into memory the function tracks, in a postcondition: the
    // bits of the elements, as the call left them and as they were at
    // entry.
    auto dstA = pointerBases.find(dst), srcA = pointerBases.find(src);
    if (oldState && dstA != pointerBases.end() && srcA != pointerBases.end() &&
        dstA->second.storage.empty() && srcA->second.storage.empty()) {
      Sort i64{false, 64, true}, handle{false, 64, false};
      std::string now = load(slot(dstA->second, "/valv"), state, handle);
      std::string then = load(slot(srcA->second, "/valv"), *oldState, handle);
      std::string k = declare(i64, "k");
      std::string equal =
          "(= " + hvOf(now, "(bvadd " + dstA->second.offset + " " + k + ")") +
          " " + hvOf(then, "(bvadd " + srcA->second.offset + " " + k + ")") +
          ")";
      std::string range = "(and (bvsle " + bvConst(0, 64) + " " + k +
                          ") (bvslt " + k + " " + count + "))";
      if (!assuming)
        return define({true, 1, false}, "(=> " + range + " " + equal + ")");
      return define({true, 1, false}, "(forall ((" + k +
                                          " (_ BitVec 64))) (=> " + range +
                                          " " + equal + "))");
    }
    auto dstField = fieldOwners.find(dst), srcField = fieldOwners.find(src);
    if (dstField == fieldOwners.end() || srcField == fieldOwners.end() ||
        !(StringRef(dstField->second.second).contains("_data") ||
          StringRef(dstField->second.second).contains("/_storage")) ||
        dstField->second.second != srcField->second.second)
      return assuming ? "true" : "false";
    return sameElementsOf(dstField->second.first, srcField->second.first,
                          count);
  }

  /// `_elements_kept(xs, n)`: the first `n` elements of the collection `xs`
  /// as the call left it are those it had at entry (`oldState`). Unknown
  /// outside a postcondition.
  std::string elementsKept(Value collection, State &state,
                           const std::string &count) {
    if (!oldState || !isa<LIT::RefType>(collection.getType()) ||
        !placeOf(collection))
      return assuming ? "true" : "false";
    return sameElementsOf(valueThrough(collection, state),
                          valueThrough(collection, *oldState), count);
  }

  /// `_element_is(xs, i, v)`: element `i` of the collection `xs` is `v`.
  /// A `v` given by reference (a `var` argument, which the body consumed)
  /// is read as it was at entry (`oldState`): it is the value stored.
  /// Stated only: nothing proves it (the body writes elements through
  /// pointers the model does not read as elements).
  std::string elementIs(Value collection, State &state,
                        const std::string &index, Value v) {
    if (!assuming)
      return "false";
    std::string handle = isa<LIT::RefType>(collection.getType())
                             ? valueThrough(collection, state)
                             : term(collection, state);
    std::string value = isa<LIT::RefType>(v.getType())
                            ? valueThrough(v, oldState ? *oldState : state)
                            : term(v, state);
    Sort sort = sortOfTerm(handle);
    if (sort.isBool || sort.width != 64 || sortOfTerm(index).isBool ||
        sortOfTerm(index).width != 64)
      return "true";
    return define({true, 1, false},
                  "(= " + elem(handle, index, sortOfTerm(value)) + " " + value +
                      ")");
  }

  /// `haskey` for keys of `width` bits: whether a collection (a `Dict`,
  /// by its value) holds a key. Declared once, with the axiom that a
  /// collection holding a key is not empty (so a new, empty one holds
  /// none).
  std::string hasKeyFn(unsigned width) {
    std::string fn = "haskey" + std::to_string(width);
    if (hasKeyFunctions.insert(fn).second) {
      std::string k = "(_ BitVec " + std::to_string(width) + ")";
      prelude += "(declare-fun " + fn + " ((_ BitVec 64) " + k + ") Bool)\n";
      lenOf(bvConst(0, 64)); // Declares `len`.
      facts.push_back("(forall ((h (_ BitVec 64)) (k " + k + ")) (! (=> (" +
                      fn + " h k) (bvsgt (len h) " + bvConst(0, 64) +
                      ")) :pattern ((" + fn + " h k))))");
    }
    return fn;
  }
  std::set<std::string> hasKeyFunctions;

  /// The collection's value and the key's term for `_has_key(d, k)` and
  /// `_other_keys_kept(d, k)`: a key given by reference (a `var` argument
  /// of `__setitem__`, which the body consumed) as it was at entry.
  std::optional<std::pair<std::string, std::string>>
  collectionAndKey(Value collection, Value key, State &state) {
    std::string handle = isa<LIT::RefType>(collection.getType())
                             ? valueThrough(collection, state)
                             : term(collection, state);
    std::string k = isa<LIT::RefType>(key.getType())
                        ? valueThrough(key, oldState ? *oldState : state)
                        : term(key, state);
    Sort hs = sortOfTerm(handle), ks = sortOfTerm(k);
    if (hs.isBool || hs.width != 64 || ks.isBool)
      return std::nullopt;
    return std::make_pair(handle, k);
  }

  /// `_has_key(d, k)`: `haskey` of the collection's value and the key.
  std::string hasKey(Value collection, Value key, State &state) {
    std::optional<std::pair<std::string, std::string>> at =
        collectionAndKey(collection, key, state);
    if (!at)
      return declare({true, 1, false});
    return define({true, 1, false},
                  "(" + hasKeyFn(sortOfTerm(at->second).width) + " " +
                      at->first + " " + at->second + ")");
  }

  /// `_other_keys_kept(d, k)`: every key but `k` is held by the collection
  /// as the call left it iff it was at entry (`oldState`).
  std::string otherKeysKept(Value collection, Value key, State &state) {
    if (!oldState || !isa<LIT::RefType>(collection.getType()) ||
        !placeOf(collection))
      return assuming ? "true" : "false";
    std::optional<std::pair<std::string, std::string>> at =
        collectionAndKey(collection, key, state);
    if (!at)
      return assuming ? "true" : "false";
    std::string old = valueThrough(collection, *oldState);
    Sort ks = sortOfTerm(at->second);
    std::string fn = hasKeyFn(ks.width);
    std::string j = declare(ks, "k");
    std::string equal = "(= (" + fn + " " + at->first + " " + j + ") (" + fn +
                        " " + old + " " + j + "))";
    std::string other = "(not (= " + j + " " + at->second + "))";
    if (!assuming)
      return define({true, 1, false}, "(=> " + other + " " + equal + ")");
    return define({true, 1, false}, "(forall ((" + j + " " + ks.str() +
                                        ")) (! (=> " + other + " " + equal +
                                        ") :pattern ((" + fn + " " + at->first +
                                        " " + j + "))))");
  }

  /// The first `count` elements of the collections `a` and `b` are equal,
  /// for every element sort read so far.
  std::string sameElementsOf(const std::string &a, const std::string &b,
                             const std::string &count) {
    elem(a, bvConst(0, 64), {false, 64, true}); // At least `Int` elements.
    std::string k = declare({false, 64, true}, "k");
    std::string equal = "true";
    for (const std::string &fn : elementFunctions)
      equal = "(and " + equal + " (= (" + fn + " " + a + " " + k + ") (" + fn +
              " " + b + " " + k + ")))";
    std::string range = "(and (bvsle " + bvConst(0, 64) + " " + k +
                        ") (bvslt " + k + " " + count + "))";
    if (!assuming)
      return define({true, 1, false}, "(=> " + range + " " + equal + ")");
    return define({true, 1, false}, "(forall ((" + k +
                                        " (_ BitVec 64))) (=> " + range + " " +
                                        equal + "))");
  }

  /// Element access that returns a reference to an element (`List`'s,
  /// `Deque`'s and `Array`'s `__getitem__`, `LinkedList.get_nth`): the
  /// collection's place and an index. Reading it reads `elem(xs, index)`;
  /// writing it makes a new collection with the same length and the other
  /// elements unchanged. These take `ref self` but do not write it, so the
  /// collection is kept.
  bool evalElementAccess(LIT::CallOp call, const CalleeName &name,
                         State &state) {
    StringRef path = name.path;
    if (!(path.starts_with("std::collections::list::List::__getitem__[") ||
          path.starts_with("std::collections::list::List::unsafe_get") ||
          path.starts_with("std::collections::deque::Deque::__getitem__") ||
          path.starts_with("std::collections::array::Array::__getitem__") ||
          path.starts_with(
              "std::collections::array::Array::__getitem_param__[") ||
          path.starts_with(
              "std::collections::linked_list::LinkedList::get_nth[")) ||
        call->getNumResults() != 1 || call.getNumOperands() < 1 ||
        !isa<LIT::RefType>(call->getResult(0).getType()))
      return false;
    std::optional<Loc> list = placeOf(call.getOperands()[0]);
    if (!list)
      return false;
    std::string index;
    // `xs[v]` with a comptime `v` (`__getitem_param__[v]`): the index is the
    // method's last parameter, after the array's two and its reference's
    // origin and address space.
    if (path.contains("::__getitem_param__[")) {
      auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
      if (!symbol || boundParamValues(symbol).size() < 3 ||
          call.getNumOperands() != 1)
        return false;
      index =
          paramTerm(boundParamValues(symbol).back(), Sort{false, 64, true});
      if (sortOfTerm(index).isBool || sortOfTerm(index).width != 64)
        return false;
      Value result = call->getResult(0);
      // An element that is written is modelled only where a loop is tried
      // as one that fills its arrays (`fillComptimeFor`): in any other
      // loop the store's quantified facts cost the invariant search far
      // more than they prove (measured on the MAX kernels), and the call
      // makes the array unknown as before.
      if (!fillProbe && writtenThrough(result))
        return false;
      values[result] = declare({false, 64, false}, "g");
      elements[result] = {*list, index};
      return true;
    }
    // `xs[0]`: the index is a parameter, `!pop.int_literal`.
    static llvm::Regex literalRe("int_literal (-?[0-9]+)|"
                                 "#pop<int_literal (-?[0-9]+)>");
    SmallVector<StringRef> m;
    auto literal = [&](Type type) {
      // The literal's value is in the index's type (`IntLiteral[0]`).
      int64_t v;
      if (literalRe.match(printed(type), &m) &&
          !(m[1].empty() ? m[2] : m[1]).getAsInteger(10, v))
        index = bvConst(v, 64);
    };
    if (call.getNumOperands() == 2 &&
        isa<LIT::RefType>(call.getOperands()[1].getType())) {
      // `get_nth[I: Indexer]`: an `Int` index, or a literal, by reference.
      auto ref = cast<LIT::RefType>(call.getOperands()[1].getType());
      if (isInt(ref.getElementType()))
        index = valueThrough(call.getOperands()[1], state);
      else
        literal(ref.getElementType());
    } else if (call.getNumOperands() == 2 &&
               sortOf(call.getOperands()[1].getType()).width == 64 &&
               !sortOf(call.getOperands()[1].getType()).isBool &&
               !path.contains("IntLiteral")) {
      index = term(call.getOperands()[1], state);
    } else if (call.getNumOperands() == 2) {
      literal(call.getOperands()[1].getType());
    }
    if (index.empty())
      return false;
    Value result = call->getResult(0);
    values[result] = declare({false, 64, false}, "g");
    elements[result] = {*list, index};
    return true;
  }

  /// Iterating a `List`, `Span`, `Array` or `Deque` forward, directly or
  /// through `enumerate`, as their iterators define it: an iterator holds a
  /// cursor (`/index`, from 0) and the collection's length when it was made
  /// (`/length`); `__next__` raises when the cursor reaches the length, and
  /// otherwise advances it (the element it yields is unknown). `enumerate`
  /// wraps one (`/_inner`) with a count (`/_count`, from `start`), and
  /// yields a tuple whose field `/0` is the count; a tuple's
  /// `__getitem_param__[k]` refers to its field `/k`.
  bool evalIteration(LIT::CallOp call, const CalleeName &name, LIT::FnOp callee,
                     State &state) {
    StringRef path = name.path;
    Sort sort{false, 64, true};
    static const char *collections[] = {
        "std::collections::list::List::__iter__[",
        "std::collections::span::Span::__iter__[",
        "std::collections::array::Array::__iter__[",
        "std::collections::deque::Deque::__iter__[",
        // Owned iteration (`for x in xs^`, a literal).
        "std::collections::list::List::__iter__(::List[$0]$)",
        "std::collections::array::Array::__iter__(::Array[$0, $1]$)",
        // A dictionary's keys, values and entries: its iterators count the
        // entries they have seen up to its length, skipping removed ones.
        "std::collections::dict::Dict::__iter__[",
        "std::collections::dict::Dict::keys[",
        "std::collections::dict::Dict::values[",
        "std::collections::dict::Dict::items[",
        "std::collections::dict::Dict::__reversed__[",
        // A linked list's nodes, from the head or (reversed) the tail.
        "std::collections::linked_list::LinkedList::__iter__[",
        "std::collections::linked_list::LinkedList::__iter__(::LinkedList[$0]$"
        ")",
        "std::collections::linked_list::LinkedList::__reversed__[",
        // A deque's elements from the back.
        "std::collections::deque::Deque::__reversed__[",
        // A list's, span's or array's elements from the back: the iterator's
        // own `index` counts down from the length, so the model counts what
        // it has yielded in a field of its own (`/seen`), not in `/index`.
        "std::collections::list::List::__reversed__[",
        "std::collections::span::Span::__reversed__[",
        "std::collections::array::Array::__reversed__["};
    static const char *collectionTypes[] = {
        "@std::@collections::@list::@List<",
        "@std::@collections::@span::@Span<",
        "@std::@collections::@array::@Array<",
        "@std::@collections::@deque::@Deque<",
        "@std::@collections::@linked_list::@LinkedList<"};
    static const char *iterators[] = {
        "std::collections::list::_ListIter::",
        "std::collections::span::_SpanIter::",
        "std::collections::array::_ArrayIter::",
        "std::collections::deque::_DequeIter::",
        "std::collections::list::_ListIterOwned::",
        "std::collections::array::_ArrayIterOwned::",
        "std::collections::dict::_DictKeyIter::",
        "std::collections::dict::_DictValueIter::",
        "std::collections::dict::_DictEntryIter::",
        "std::collections::linked_list::_LinkedListIter::",
        "std::collections::linked_list::_LinkedListIterOwned::"};
    // The length of the collection at `v`, a reference, or `v` itself (a
    // span's `__reversed__` takes `self` by value).
    auto lengthOf = [&](Value v) -> MaybeTerm {
      if (!isa<LIT::RefType>(v.getType())) {
        std::string value = term(v, state);
        if (sortOfTerm(value).isBool || sortOfTerm(value).width != 64)
          return std::nullopt;
        return define(sort, lenOf(value));
      }
      std::optional<Loc> loc = placeOf(v);
      if (!loc)
        return std::nullopt;
      if (MaybeTerm n = loc->path.empty() ? arrayLength(*loc) : std::nullopt)
        return n;
      return define(sort, lenOf(load(*loc, state, placeType(*loc))));
    };
    // Whether the iteration counts what it has yielded in `/seen` (see
    // `collections`): backward over a list, span or array.
    auto countsSeen = [](StringRef p) {
      return p.contains("::__reversed__[") &&
             (p.starts_with("std::collections::list::") ||
              p.starts_with("std::collections::span::") ||
              p.starts_with("std::collections::array::"));
    };
    // The result of a call: its register result or its `out` slot.
    auto produce = [&](std::map<std::string, std::string> fields) {
      if (call->getNumResults() == 1 &&
          !sortOf(call->getResult(0).getType()).isBool &&
          printed(call->getResult(0).getType()) != "!kgen.none") {
        values[call->getResult(0)] = declare({false, 64, false}, "g");
        records[call->getResult(0)] = std::move(fields);
        return true;
      }
      std::optional<Loc> out = placeOf(call.getOperands().back());
      if (!out)
        return false;
      storeFields(*out, state,
                  SmallVector<std::pair<std::string, std::string>>(
                      fields.begin(), fields.end()));
      setResultsUnknown(call);
      return true;
    };
    for (const char *prefix : collections)
      if (path.starts_with(prefix) && call.getNumOperands() >= 1 &&
          (isa<LIT::RefType>(call.getOperands()[0].getType()) ||
           path.contains("::__reversed__[")) &&
          (call->getNumResults() == 1 || call.getNumOperands() == 2))
        if (MaybeTerm n = lengthOf(call.getOperands()[0])) {
          // The iterator's elements are the collection's (see `__next__`);
          // a dictionary's keys and values are not indexed, so stay unknown.
          if (call.getNumOperands() == 2 &&
              !path.starts_with("std::collections::dict::"))
            if (std::optional<Loc> src = placeOf(call.getOperands()[0]))
              if (std::optional<Loc> out = placeOf(call.getOperands()[1]))
                iterSources[out->root] = *src;
          return produce(
              {{countsSeen(path) ? "/seen" : "/index", bvConst(0, 64)},
               {"/length", *n}});
        }
    // `reversed(q)` of a deque, list, span or array: its elements from the
    // back, as many as it has.
    if (path.starts_with("std::builtin::reversed::reversed[") &&
        call.getNumOperands() >= 1) {
      std::string type = printed(call.getOperands()[0].getType());
      bool isDeque =
          StringRef(type).contains("@std::@collections::@deque::@Deque<");
      if (isDeque ||
          StringRef(type).contains("@std::@collections::@list::@List<") ||
          StringRef(type).contains("@std::@collections::@span::@Span<") ||
          StringRef(type).contains("@std::@collections::@array::@Array<"))
        if (MaybeTerm n = lengthOf(call.getOperands()[0]))
          return produce({{isDeque ? "/index" : "/seen", bvConst(0, 64)},
                          {"/length", *n}});
    }
    // `reversed(d)`, `reversed(d.values())`, `reversed(d.items())`: a new
    // count over the same dictionary, from no entries seen.
    if (path.starts_with("std::builtin::reversed::reversed[") &&
        call.getNumOperands() >= 1 &&
        StringRef(printed(call.getOperands()[0].getType()))
            .contains("@std::@collections::@dict::@"))
      if (std::optional<Loc> arg = placeOf(call.getOperands()[0])) {
        Loc length{arg->root, arg->path + "/length"};
        MaybeTerm n = state.env.count(length)
                          ? MaybeTerm(load(length, state, sort))
                          : StringRef(printed(call.getOperands()[0].getType()))
                                    .contains("@std::@collections::@dict::@Dict<")
                                ? lengthOf(call.getOperands()[0])
                                : std::nullopt;
        if (n)
          return produce({{"/index", bvConst(0, 64)}, {"/length", *n}});
      }
    // `enumerate(xs, start=)` of such a collection.
    if (path.starts_with("std::iter::__init__::enumerate[") &&
        call.getNumOperands() >= 2 && !name.params.empty() &&
        llvm::any_of(collectionTypes, [&](const char *type) {
          return StringRef(name.params[0]).contains(type);
        }))
      if (MaybeTerm n = lengthOf(call.getOperands()[0]))
        return produce({{"/_inner/index", bvConst(0, 64)},
                        {"/_inner/length", *n},
                        {"/_count", term(call.getOperands()[1], state)}});
    // An iterator's next element, forward only.
    bool isIterator = llvm::any_of(iterators, [&](const char *prefix) {
      return path.starts_with(prefix);
    });
    bool isEnumerate = path.starts_with("std::iter::__init__::_Enumerate::");
    if (!isIterator && !isEnumerate)
      return tupleField(call, name, state);
    // The method, after its struct's name (its mangled signature may itself
    // contain `::`).
    StringRef method = path;
    for (const char *prefix : iterators)
      if (path.starts_with(prefix))
        method = path.drop_front(strlen(prefix));
    if (isEnumerate)
      method = path.drop_front(strlen("std::iter::__init__::_Enumerate::"));
    std::optional<Loc> self =
        call.getNumOperands() ? placeOf(call.getOperands()[0]) : std::nullopt;
    if (!self)
      return false;
    std::string inner = isEnumerate ? "/_inner" : "";
    // An owned iterator (`_ListIterOwned`) only goes forward; a dictionary's
    // counts the entries it has seen in either direction.
    bool owned = path.contains("IterOwned::");
    bool dict = path.starts_with("std::collections::dict::");
    // A linked list's walks its nodes, from the tail when reversed: it
    // yields `len(l)` elements as long as its nodes are as many as its
    // size, which its methods keep (an assumption about the stdlib).
    bool linked = path.starts_with("std::collections::linked_list::");
    // A deque's counts down from its length; counted up here, it yields as
    // many elements, from the back.
    bool deque = path.starts_with("std::collections::deque::");
    // So does a list's, span's or array's, in `/seen` (its `index` is the
    // real field, counting down).
    bool backward = false;
    if (isIterator && !owned && !dict) {
      ParamFrame frame = paramFrame(call, callee);
      auto forward = frame.values.find("forward");
      if (forward == frame.values.end())
        return false;
      backward = !StringRef(printed(forward->second)).contains("true");
    } else if (isEnumerate && !llvm::any_of(iterators, [&](const char *prefix) {
                 StringRef type = StringRef(prefix).drop_back(2);
                 return !name.params.empty() &&
                        StringRef(name.params[0])
                            .contains(type.rsplit("::").second);
               })) {
      return false;
    }
    std::string cursor = backward && !linked && !deque ? "/seen" : "/index";
    Loc index{self->root, self->path + inner + cursor},
        length{self->root, self->path + inner + "/length"},
        count{self->root, self->path + "/_count"};
    if (method.starts_with("__iter__")) {
      std::map<std::string, std::string> fields = {
          {inner + cursor, load(index, state, sort)},
          {inner + "/length", load(length, state, sort)}};
      if (isEnumerate)
        fields["/_count"] = load(count, state, sort);
      return produce(std::move(fields));
    }
    if (!method.starts_with("__next__") || call.getNumOperands() != 3 ||
        call->getNumResults() != 1)
      return false;
    std::optional<Loc> error = placeOf(call.getOperands()[1]);
    std::optional<Loc> out = placeOf(call.getOperands()[2]);
    if (!error || !out)
      return false;
    std::string i = load(index, state, sort), n = load(length, state, sort);
    std::string raised =
        define({true, 1, false}, "(bvsge " + i + " " + n + ")");
    noteCondition(raised);
    auto step = [&](const Loc &loc, const std::string &value) {
      store(loc, state,
            define(sort, "(ite " + raised + " " + value + " (bvadd " + value +
                             " " + bvConst(1, 64) + "))"));
    };
    std::string c = isEnumerate ? load(count, state, sort) : "";
    step(index, i);
    state.env[length] = n;
    auto source = iterSources.find(self->root);
    // The element at the cursor, counted from the end when going backward.
    std::string position =
        backward ? define(sort, "(bvsub (bvsub " + n + " " + bvConst(1, 64) +
                                    ") " + i + ")")
                 : i;
    if (isEnumerate) {
      step(count, c);
      storeFields(*out, state, {{"/0", c}});
    } else if (source != iterSources.end() && owned) {
      // An owned iterator yields element `i` itself...
      std::string collection =
          load(source->second, state, placeType(source->second));
      store(*out, state, elem(collection, position, sortOf(placeType(*out))));
    } else if (auto ref = dyn_cast<LIT::RefType>(placeType(*out));
               ref && source != iterSources.end()) {
      // ... a borrowing one a reference to it, the element's place (named
      // by the call, with the element's type).
      havoc(*out, state, placeType(*out));
      Value element = call->getResult(0);
      elements[element] = {source->second, position};
      elementTypes[element] = ref.getElementType();
      state.refs[*out] = Loc{element, ""};
    } else {
      havoc(*out, state, placeType(*out));
    }
    havoc(*error, state, placeType(*error));
    values[call->getResult(0)] = raised;
    return true;
  }

  /// `List(iterator)` of an iterator the pass models: as long as the
  /// iterator has elements left (`length - index`). The elements are
  /// unknown.
  bool evalListFromIterator(LIT::CallOp call, const CalleeName &name,
                            State &state) {
    if (!StringRef(name.path).starts_with(
            "std::collections::list::List::__init__[::Iterable & ") ||
        call.getNumOperands() != 2)
      return false;
    std::optional<Loc> it = placeOf(call.getOperands()[0]);
    std::optional<Loc> out = placeOf(call.getOperands()[1]);
    if (!it || !out)
      return false;
    Loc length{it->root, it->path + "/length"}, index{it->root, it->path + "/index"};
    if (!state.env.count(length) || !state.env.count(index))
      return false;
    Sort sort{false, 64, true};
    std::string remaining = define(
        sort, "(bvsub " + load(length, state, sort) + " " +
                  load(index, state, sort) + ")");
    std::string list = declare({false, 64, false}, "g");
    store(*out, state, list);
    state.pc = define({true, 1, false},
                      "(and " + state.pc + " (= " + lenOf(list) + " " +
                          remaining + "))",
                      "r");
    setResultsUnknown(call);
    return true;
  }

  /// `tuple[k]` (`Tuple.__getitem_param__[k]`): a reference to field `/k` of
  /// the tuple's place.
  bool tupleField(LIT::CallOp call, const CalleeName &name, State &state) {
    if (!StringRef(name.path).starts_with(
            "std::builtin::tuple::Tuple::__getitem_param__[") ||
        call.getNumOperands() != 1 || call->getNumResults() != 1 ||
        !isa<LIT::RefType>(call->getResult(0).getType()))
      return false;
    std::optional<Loc> tuple = placeOf(call.getOperands()[0]);
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!tuple || !symbol)
      return false;
    // The index is the callee's own first parameter, after the tuple's.
    std::optional<int64_t> k;
    for (TypedAttr param : boundParamValues(symbol)) {
      static llvm::Regex indexRe("^#lit.struct<\\{_mlir_value: scalar<index> "
                                 "= ([0-9]+)\\}>");
      SmallVector<StringRef> m;
      int64_t v;
      if (indexRe.match(printed(param), &m) && !m[1].getAsInteger(10, v)) {
        k = v;
        break;
      }
    }
    if (!k)
      return false;
    Value result = call->getResult(0);
    values[result] = declare({false, 64, false}, "g");
    derivedPlaces[result] =
        Loc{tuple->root, tuple->path + "/" + std::to_string(*k)};
    return true;
  }

  /// `Tuple(*pack)`, as a tuple literal builds it (`(n, None)`): field `/k`
  /// is the value the pack's `k`th reference refers to.
  bool evalTupleLiteral(LIT::CallOp call, const CalleeName &name,
                        State &state) {
    if (!StringRef(name.path).starts_with("std::builtin::tuple::Tuple::__init__[") ||
        !StringRef(name.path).contains("](*$0)") || call.getNumOperands() != 2)
      return false;
    std::optional<Loc> packPlace = placeOf(call.getOperands()[0]);
    std::optional<Loc> out = placeOf(call.getOperands()[1]);
    if (!packPlace || !out)
      return false;
    auto it = packRefs.find(load(*packPlace, state, placeType(*packPlace)));
    if (it == packRefs.end())
      return false;
    SmallVector<std::pair<std::string, std::string>> fields;
    for (auto [k, ref] : llvm::enumerate(it->second)) {
      std::optional<Loc> place = placeOf(ref);
      if (!place)
        return false;
      fields.push_back({"/" + std::to_string(k),
                        load(*place, state, placeType(*place))});
    }
    storeFields(*out, state, fields);
    if (out->path.empty())
      tupleRefs[out->root] = it->second;
    setResultsUnknown(call);
    return true;
  }

  /// `index(pack[k])` of a parameter pack, as a term.
  std::string packIndex(StringRef pack, StringRef k) {
    if (!packIndexDeclared) {
      prelude += "(declare-fun pidx ((_ BitVec 64) (_ BitVec 64)) "
                 "(_ BitVec 64))\n";
      packIndexDeclared = true;
    }
    return ("(pidx " + pack + " " + k + ")").str();
  }

  /// `t._indices_in_bounds(*items)` for a pack that is a parameter of the
  /// function (the clause of `__setitem__`, assumed in its body): true for
  /// a nested layout, else every `index(items[k])` in `[0, dim[k]())`, as
  /// the predicate's loop says, for a `k` that is not known: quantified,
  /// over `pidx` and `tdim`. A static extent is `tdim`'s value there.
  MaybeTerm packIndicesInBounds(ArrayRef<TypedAttr> params, Value tensor,
                                StringRef pack, State &state) {
    if (params.size() < 9)
      return std::nullopt;
    Sort sort{false, 64, true};
    std::string value = isa<LIT::RefType>(tensor.getType())
                            ? valueThrough(tensor, state)
                            : term(tensor, state);
    if (sortOfTerm(value).width != 64 || sortOfTerm(value).isBool ||
        sortOfTerm(pack).width != 64 || sortOfTerm(pack).isBool)
      return std::nullopt;
    // As the function's own `IndexTypes.length` is spelled: the same term.
    std::string count = paramTerm(ParamListSizeAttr::get(params[8]), sort);
    if (sortOfTerm(count).width != 64 || sortOfTerm(count).isBool)
      return std::nullopt;
    if (!tensorDimDeclared) {
      prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                 "(_ BitVec 64))\n";
      tensorDimDeclared = true;
    }
    std::string layout = layoutText(resolveParam(params[3]));
    for (auto [k, element] : llvm::enumerate(layoutList(layout, 0)))
      if (std::optional<int64_t> n = comptimeIntValue(element)) {
        std::string fact = "(= (tdim " + value + " " + bvConst(k, 64) + ") " +
                           bvConst(*n, 64) + ")";
        if (addedFacts.insert(fact).second)
          facts.push_back(fact);
      }
    std::string key = layoutKey(params[3]);
    std::string nested = "(not (= " + layoutWitness("flat_rank", key) + " " +
                         layoutWitness("rank", key) + "))";
    std::string element = packIndex(pack, "k");
    return define({true, 1, false},
                  "(or " + nested +
                      " (forall ((k (_ BitVec 64))) (=> (and (bvsle " +
                      bvConst(0, 64) + " k) (bvslt k " + count +
                      ")) (and (bvsle " + bvConst(0, 64) + " " + element +
                      ") (bvslt " + element + " (tdim " + value + " k))))))");
  }

  /// Dimension `k` of the `TileTensor` `tensor`, whose type parameters are
  /// `params` (its layout is the fourth): the static size where the layout's
  /// shape says `ComptimeInt[n]`, otherwise `tdim(tensor, k)`, not negative.
  MaybeTerm tensorDim(ArrayRef<TypedAttr> params, Value tensor, int64_t k,
                      State &state) {
    if (params.size() < 4 || k < 0)
      return std::nullopt;
    // The shape is the first list of the layout type's parameters.
    std::string layout = layoutText(resolveParam(params[3]));
    SmallVector<StringRef> shape = layoutList(layout, 0);
    if ((size_t)k < shape.size())
      if (std::optional<int64_t> n = comptimeIntValue(shape[k]))
        return bvConst(*n, 64);
    if (MaybeTerm n = comptimeShape(params[3], k))
      return n;
    std::string value = isa<LIT::RefType>(tensor.getType())
                            ? valueThrough(tensor, state)
                            : term(tensor, state);
    if (sortOfTerm(value).width != 64 || sortOfTerm(value).isBool)
      return std::nullopt;
    if (!tensorDimDeclared) {
      prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                 "(_ BitVec 64))\n";
      tensorDimDeclared = true;
    }
    std::string d = "(tdim " + value + " " + bvConst(k, 64) + ")";
    facts.push_back("(bvsge " + d + " " + bvConst(0, 64) + ")");
    std::string dim = define(Sort{false, 64, true}, d);
    std::pair<std::string, int64_t> at{layoutKey(params[3]), k};
    auto &terms = dimTerms[at];
    if (!llvm::is_contained(terms, dim))
      terms.push_back(dim);
    relateStaticShape(at);
    return dim;
  }

  /// A layout type parameter, as the frame it belongs to and its printed
  /// value there: the same layout reached through a callee's parameters has
  /// the same key, and two callees' `Self.LayoutType` different ones.
  std::string layoutKey(TypedAttr layout) {
    ParamFrame *scope = nullptr;
    TypedAttr resolved = resolveParam(layout, &scope);
    std::string text = printed(resolved);
    // A closed expression (no parameter in it: a concrete layout, the
    // accelerator's target) is the same in every frame.
    bool closed = !StringRef(text).contains("param.decl.ref") &&
                  !StringRef(text).contains("param.index.ref");
    std::string key = closed ? std::string() : scopeKey(scope, text);
    return (key.empty() ? "|" : key) + text;
  }

  /// The `rank` or `flat_rank` witness of a layout (by `layoutKey`): one
  /// unknown per layout.
  std::string layoutWitness(StringRef name, const std::string &layout) {
    auto [it, inserted] = layoutWitnesses.try_emplace({name.str(), layout});
    if (inserted) {
      it->second = declare(Sort{false, 64, true}, "p");
      prelude += "; " + it->second + ": " + name.str() + " of " +
                 StringRef(layout).take_front(300).str() + "\n";
      // A concrete `Layout` whose shape has no nested mode: both are the
      // number of its modes.
      if (StringRef(layout).starts_with(
              "|#kgen.type<!lit.struct<@layout::@layout::@Layout<")) {
        SmallVector<StringRef> shape = layoutList(layout, 0);
        if (!shape.empty() && llvm::all_of(shape, [](StringRef element) {
              return element.starts_with(
                         "@std::@utils::@coord::@ComptimeInt<") ||
                     isRuntimeExtent(element);
            }))
          facts.push_back("(= " + it->second + " " + bvConst(shape.size(), 64) +
                          ")");
      }
    }
    return it->second;
  }

  /// `static_shape[k]` is the `k`th extent of the flattened shape, -1 where
  /// it is known only at run time; `dim[k]()` is the `k`th outer mode's
  /// extent. They are the same extent where no mode is nested (`flat_rank
  /// == rank`), and then a known `static_shape[k]` is `dim[k]()`.
  void relateStaticShape(const std::pair<std::string, int64_t> &at) {
    auto shapes = staticShapeTerms.find(at);
    auto dims = dimTerms.find(at);
    if (shapes == staticShapeTerms.end() || dims == dimTerms.end())
      return;
    std::string flat = "(= " + layoutWitness("flat_rank", at.first) + " " +
                       layoutWitness("rank", at.first) + ")";
    for (const std::string &shape : shapes->second)
      for (const std::string &dim : dims->second) {
        std::string fact = "(=> (and " + flat + " (bvsge " + shape + " " +
                           bvConst(0, 64) + ")) (= " + dim + " " + shape + "))";
        if (addedFacts.insert(fact).second)
          facts.push_back(fact);
      }
  }

  /// Extent `k` of a `TileTensor` layout type parameter whose shape says
  /// `ComptimeInt[v]` for a parameter expression `v` (`BM` in a function
  /// generic over it), as a term in the scope the layout came from.
  /// The printed layout type, for `layoutList`. A tile's layout
  /// (`Parent._NestedTileLayout[shape]`, the type `tile[...]` returns) is
  /// spelled as a `Layout` with the tile's shape and no stride list: its
  /// strides are the parent's, mode for mode where the parent is flat,
  /// which the parent's `static_stride` answers (`_access_in_bounds`).
  std::string layoutText(TypedAttr layoutAttr) {
    std::string text = printed(layoutAttr);
    auto bind = dyn_cast<BindParamsAttr>(layoutAttr);
    auto witness =
        bind ? dyn_cast<GetWitnessAttr>(bind.getGenerator()) : GetWitnessAttr();
    if (!witness || witness.getWitnessName() != "_NestedTileLayout" ||
        !bind.getParams().isFullyBound() || !bind.getParams().size())
      return text;
    std::string list =
        printed(resolveParam(bind.getParams().getBoundValues()[0]));
    StringRef rest = list;
    if (!rest.consume_front("#kgen.param_list<"))
      return text;
    std::string elements;
    for (StringRef element : listElements(rest))
      elements += (elements.empty() ? "" : ", ") + element.str();
    return "@layout::@layout::@Layout<:param_list<> [" + elements +
           "], :param_list<> []> " + text;
  }

  MaybeTerm comptimeShape(TypedAttr layoutParam, int64_t k) {
    ParamFrame *scope = nullptr;
    auto layout = dyn_cast<TypeParamAttr>(resolveParam(layoutParam, &scope));
    auto type =
        layout ? structTypeOf(layout.getTypeValue()) : LIT::StructType();
    if (!type || type.getParamValues().empty() ||
        printed(type.getSymbol()) != "@layout::@layout::@Layout")
      return std::nullopt;
    auto shape = dyn_cast<ParamListAttr>(type.getParamValues()[0]);
    if (!shape || k >= (int64_t)shape.getValues().size())
      return std::nullopt;
    ParamFrame *saved = params;
    params = scope;
    MaybeTerm n = comptimeIntTerm(shape.getValues()[k]);
    params = saved;
    return n;
  }

  /// The value of a `ComptimeInt[v]` type parameter, for a parameter
  /// expression `v`, as a term in the current scope.
  MaybeTerm comptimeIntTerm(TypedAttr mode) {
    auto type = dyn_cast<TypeParamAttr>(mode);
    auto comptimeInt =
        type ? structTypeOf(type.getTypeValue()) : LIT::StructType();
    if (!comptimeInt || comptimeInt.getParamValues().size() != 1 ||
        printed(comptimeInt.getSymbol()) !=
            "@std::@utils::@coord::@ComptimeInt")
      return std::nullopt;
    TypedAttr value = comptimeInt.getParamValues()[0];
    Sort sort = sortOf(value.getType());
    if (sort.isBool || sort.width != 64)
      return std::nullopt;
    return paramTerm(value, sort);
  }

  /// Element `k` of the `Coord` value `coord`, whose type is `type`, as a
  /// 64-bit term: a literal `ComptimeInt`'s value, or the integer the
  /// coordinate was built with (`Coord(*values)`), widened by its
  /// signedness. None for any other element, so that a struct's value is
  /// never taken for an integer.
  MaybeTerm coordElement(StringRef type, const std::string &coord, size_t k) {
    if (std::optional<int64_t> n = comptimeIntValue(type))
      return bvConst(*n, 64);
    // An extent of another tensor's layout (`t.layout.shape[0]()`).
    if (auto built = builtFields.find({coord, "/" + std::to_string(k)});
        built != builtFields.end())
      if (auto extent = layoutExtents.find(built->second);
          extent != layoutExtents.end())
        return extent->second;
    // An integer, or the index of a `comptime for` (the range's `Element`).
    if (!type.starts_with("@std::@simd::@SIMD<") &&
        !type.contains("\"Element\", @std::@simd::@SIMD<"))
      return std::nullopt;
    auto it = builtFields.find({coord, "/" + std::to_string(k)});
    if (it == builtFields.end())
      return std::nullopt;
    std::string c = it->second;
    Sort sort = sortOfTerm(c);
    if (sort.isBool || sort.width > 64)
      return std::nullopt;
    if (sort.width < 64)
      c = "((_ " + std::string(sort.isSigned ? "sign" : "zero") + "_extend " +
          std::to_string(64 - sort.width) + ") " + c + ")";
    return c;
  }

  /// The element types of a `Coord` from its `#kgen.param_list` parameter.
  std::optional<SmallVector<StringRef>> coordTypes(StringRef printedList) {
    if (!printedList.consume_front("#kgen.param_list<"))
      return std::nullopt;
    return listElements(printedList);
  }

  /// The integers of a parameter list (`#kgen.param_list<2, 4>`, or of
  /// parameters `BM, BN` in a generic function), such as a `*sizes: Int`
  /// parameter, as terms.
  std::optional<SmallVector<std::string>> intList(TypedAttr param) {
    // The list's elements are in the scope of the frame it came from (a
    // caller's `BM`, passed on as `tile[BM, 16]`).
    ParamFrame *scope = nullptr;
    auto list = dyn_cast<ParamListAttr>(resolveParam(param, &scope));
    if (!list)
      return std::nullopt;
    ParamFrame *saved = params;
    params = scope;
    llvm::scope_exit restore([&] { params = saved; });
    SmallVector<std::string> values;
    for (TypedAttr value : list.getValues()) {
      std::string v = paramTerm(value, Sort{false, 64, true});
      if (sortOfTerm(v).isBool || sortOfTerm(v).width != 64)
        return std::nullopt;
      values.push_back(v);
    }
    return values;
  }

  /// `TileTensor` from the `layout` package: `dim[k]()`, the extent of
  /// dimension `k`, is the static size where the layout's shape says
  /// `ComptimeInt[n]`, and otherwise a function of the tensor's value (one
  /// per dimension, not negative). `_coord_in_bounds(i, n)`, the clause of
  /// its indexing, is `0 <= i < n` for an `Int` or `ComptimeInt` coordinate
  /// and true for a tuple one.
  bool evalTileTensor(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol || call->getNumResults() != 1)
      return false;
    Value result = call->getResult(0);
    Sort sort{false, 64, true};
    // An integer parameter, as a type argument (`{:scalar<index> 8}`) or a
    // value (`{_mlir_value: scalar<index> = 0}`); the number is group 2.
    static llvm::Regex intValue(
        "(\\{:scalar<index> |scalar<index> = )(-?[0-9]+)\\}");
    // `Int(t.dim[k]())`: the extent, whatever the tensor's index dtype (an
    // extent is not negative and fits).
    if (path.starts_with("std::simd::SIMD::__init__[::DType](::SIMD[") &&
        call.getNumOperands() == 1 && tensorDims.count(call.getOperands()[0])) {
      Sort target = sortOf(result.getType());
      if (target.isBool || target.width != 64)
        return false;
      values[result] = term(call.getOperands()[0], state);
      return true;
    }
    // `Int(x)` of a scalar of another integer dtype (`Int(block_idx.x)`, a
    // `UInt`): its value, widened as its dtype says.
    if (path.starts_with("std::simd::SIMD::__init__[::DType](::SIMD[") &&
        call.getNumOperands() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType())) {
      Sort target = sortOf(result.getType());
      std::string value = term(call.getOperands()[0], state);
      Sort actual = sortOfTerm(value);
      std::optional<Sort> source;
      if (auto simd = structTypeOf(call.getOperands()[0].getType());
          simd && simd.getParamValues().size() == 2 &&
          printed(simd.getSymbol()) == "@std::@simd::@SIMD" &&
          isWidthOne(printed(simd.getParamValues()[1])))
        source = dtypeSort(printed(resolveParam(simd.getParamValues()[0])));
      std::optional<Sort> to = dtypeSort(printed(result.getType()));
      if (source && to && !target.isBool && target.width == 64 &&
          to->width == 64 && !actual.isBool && actual.width == source->width) {
        checkConversion(call, value, *source, *to, state);
        values[result] =
            source->width == 64
                ? value
                : define(target, "((_ " +
                                     std::string(source->isSigned
                                                     ? "sign_extend "
                                                     : "zero_extend ") +
                                     std::to_string(64 - source->width) + ") " +
                                     value + ")");
        return true;
      }
      // Of a dtype that is not known, for a value whose `Int` is already
      // named (a tensor's `_linear_offset`): that term.
      if (!source && to && !target.isBool && target.width == 64 &&
          to->width == 64)
        if (auto it = intConversions.find(value); it != intConversions.end()) {
          values[result] = it->second;
          return true;
        }
    }
    // `Int(x)` of an `Int` (`Int(block_idx.x)`), the scalar's own
    // constructor from a scalar of its dtype: `x`.
    if (path.starts_with("std::simd::SIMD::__init__(::SIMD[$0, 1])") &&
        call.getNumOperands() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType())) {
      std::string value = term(call.getOperands()[0], state);
      Sort to = sortOf(result.getType()), from = sortOfTerm(value);
      if (to.isBool == from.isBool && (to.isBool || to.width == from.width)) {
        values[result] = value;
        return true;
      }
    }
    // `rebind[T](x)`: the same value under another type.
    if (path.starts_with("std::builtin::rebind::rebind[") &&
        call.getNumOperands() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType())) {
      std::string value = term(call.getOperands()[0], state);
      Sort to = sortOf(result.getType()), from = sortOfTerm(value);
      if (to.isBool == from.isBool && (to.isBool || to.width == from.width)) {
        values[result] = value;
        if (auto it = records.find(call.getOperands()[0]); it != records.end())
          records[result] = it->second;
        return true;
      }
    }
    // `Int(x)` of an `Int` (in a function generic over an `Intable` index):
    // `x`.
    if (path.starts_with("std::simd::SIMD::__init__[::Intable") &&
        call.getNumOperands() == 1) {
      Value operand = call.getOperands()[0];
      Type from = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(from))
        from = ref.getElementType();
      bool isInt = false;
      if (auto param = dyn_cast<KGEN::ParamType>(from))
        isInt = isIntType(resolveParam(param.getParam()));
      else
        isInt = isIntPlace(from);
      Sort target = sortOf(result.getType());
      if (isInt && !target.isBool && target.width == 64) {
        std::string value = isa<LIT::RefType>(operand.getType())
                                ? valueThrough(operand, state)
                                : term(operand, state);
        if (!sortOfTerm(value).isBool && sortOfTerm(value).width == 64) {
          values[result] = value;
          return true;
        }
      }
      // Of another integer scalar (`Int(block_idx.x)`, a `UInt`): its
      // value, widened as its type says.
      if (Sort source = sortOf(from);
          isScalar(from) && !source.isBool && source.width <= 64 &&
          !target.isBool && target.width == 64) {
        std::string value = isa<LIT::RefType>(operand.getType())
                                ? valueThrough(operand, state)
                                : term(operand, state);
        Sort actual = sortOfTerm(value);
        if (!actual.isBool && actual.width == source.width) {
          values[result] =
              source.width == 64
                  ? value
                  : define(target, "((_ " +
                                       std::string(source.isSigned
                                                       ? "sign_extend "
                                                       : "zero_extend ") +
                                       std::to_string(64 - source.width) +
                                       ") " + value + ")");
          return true;
        }
      }
      // Of any other `Intable` value: one result per value (the conversion
      // is assumed to be a function of the value), so a clause's
      // `Int(index)` is the body's.
      if (!target.isBool && target.width == 64) {
        std::string value = isa<LIT::RefType>(operand.getType())
                                ? valueThrough(operand, state)
                                : term(operand, state);
        auto [it, inserted] = intConversions.try_emplace(value, "");
        if (inserted)
          it->second = declare(target);
        values[result] = it->second;
        return true;
      }
    }
    // `t.unsafe_ptr()`: a function of the tensor's value, so a clause's
    // `t.unsafe_ptr()._extent()` is about the pointer the body reads.
    if (path.starts_with("layout::tile_tensor::TileTensor::unsafe_ptr(") &&
        call.getNumOperands() == 1) {
      std::string tensor = tensorTerm(call.getOperands()[0], state);
      Sort field = sortOf(result.getType());
      if (sortOfTerm(tensor).isBool || sortOfTerm(tensor).width != 64)
        return false;
      // The pointer the tensor was built from.
      if (auto built = tensorPointers.find(tensor);
          built != tensorPointers.end() && !field.isBool &&
          field.width == 64) {
        values[result] = built->second;
        return true;
      }
      // One pointer per tensor, whatever its type parameters are spelled
      // as (a kernel's and its launcher's).
      auto [it, inserted] = tensorFields.try_emplace({tensor, "ptr"}, "");
      if (inserted)
        it->second = declare(field);
      values[result] = it->second;
      return true;
    }
    // `t._linear_offset(Index(i0, ..., in))`: the offset of that element
    // from `t.ptr`. As for `t[i0, ..., in]` and `load[width]`, a tensor's
    // elements are taken to be backed (assumption: its dimensions and
    // strides describe memory its pointer has, and its offsets fit its
    // index type): for an index within the dimensions, the offset is not
    // negative, and where the last stride is 1 the rest of that row
    // follows it.
    if (path.starts_with("layout::tile_tensor::TileTensor::_linear_offset[") &&
        call.getNumOperands() == 2) {
      Value tensor = call.getOperands()[0];
      Type type = tensor.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      auto st = structTypeOf(type);
      Value list = call.getOperands()[1];
      std::string index = isa<LIT::RefType>(list.getType())
                              ? valueThrough(list, state)
                              : term(list, state);
      setResultsUnknown(call);
      auto elements = indexLists.find(index);
      if (!st || st.getParamValues().size() < 4 ||
          elements == indexLists.end() || elements->second.empty())
        return true;
      linearOffsetFacts(tensor, st.getParamValues(), elements->second, result,
                        state);
      return true;
    }
    // `TileTensor(storage, layout)`: over a pointer (the default engine's
    // storage, passed by reference to the constructor), its `ptr` is that
    // pointer; over any storage, with a layout `row_major(Coord(...))`
    // built, its dimensions are the layout's shape (a kernel test's
    // `TileTensor(buffer, row_major(Coord(m, Idx[K])))`).
    if (path.starts_with("layout::tile_tensor::TileTensor::__init__(") &&
        call.getNumOperands() == 2) {
      Value storage = call.getOperands()[0];
      Type type = storage.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      bool overPointer =
          StringRef(printed(type))
              .starts_with("!lit.struct<@std::@memory::@pointer::@Pointer<");
      auto shape = layoutShapes.find(tensorTerm(call.getOperands()[1], state));
      if (overPointer || shape != layoutShapes.end()) {
        std::string pointer;
        if (overPointer)
          pointer = isa<LIT::RefType>(storage.getType())
                        ? valueThrough(storage, state)
                        : term(storage, state);
        setResultsUnknown(call);
        std::string tensor = values[result];
        if (sortOfTerm(tensor).isBool || sortOfTerm(tensor).width != 64)
          return true;
        if (overPointer && !sortOfTerm(pointer).isBool &&
            sortOfTerm(pointer).width == 64)
          tensorPointers[tensor] = pointer;
        if (shape != layoutShapes.end()) {
          if (!tensorDimDeclared) {
            prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                       "(_ BitVec 64))\n";
            tensorDimDeclared = true;
          }
          for (auto [k, d] : llvm::enumerate(shape->second))
            facts.push_back("(= (tdim " + tensor + " " + bvConst(k, 64) +
                            ") " + d + ")");
        }
        return true;
      }
    }
    // A copy or a move of a tensor: the same tensor, in another place.
    if ((path.starts_with("layout::tile_tensor::TileTensor::__init__(copy:") ||
         path.starts_with("layout::tile_tensor::TileTensor::__init__(move:")) &&
        call.getNumOperands() == 2 &&
        isa<LIT::RefType>(call.getOperands()[1].getType())) {
      std::optional<Loc> out = placeOf(call.getOperands()[1]);
      if (!out)
        return false;
      store(*out, state, tensorTerm(call.getOperands()[0], state));
      setResultsUnknown(call);
      return true;
    }
    // The implicit conversion of a mutable tensor to an immutable one, and
    // `t.as_imm()`: the same tensor (layout and storage), so the same
    // dimensions.
    if (path.starts_with("layout::tile_tensor::TileTensor::__init__[") &&
        path.contains("](::TileTensor[") && call.getNumOperands() == 1) {
      values[result] = tensorTerm(call.getOperands()[0], state);
      return true;
    }
    if (path.starts_with("layout::tile_tensor::TileTensor::as_imm(") &&
        call.getNumOperands() == 1) {
      Value t = call.getOperands()[0];
      values[result] = isa<LIT::RefType>(t.getType()) ? valueThrough(t, state)
                                                      : term(t, state);
      return true;
    }
    // `t.num_elements()`: the product of its dimensions (its rank from its
    // layout's shape).
    if (path.starts_with("layout::tile_tensor::TileTensor::num_elements(") &&
        call.getNumOperands() == 1) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      if (params.size() < 4)
        return false;
      auto product = [&](size_t rank) -> MaybeTerm {
        std::string p;
        for (size_t k = 0; k < rank; ++k) {
          MaybeTerm d = tensorDim(params, call.getOperands()[0], k, state);
          if (!d)
            return std::nullopt;
          p = k ? "(bvmul " + p + " " + *d + ")" : *d;
        }
        return p;
      };
      std::string layout = layoutText(resolveParam(params[3]));
      size_t rank = layoutList(layout, 0).size();
      if (rank != 0) {
        MaybeTerm p = product(rank);
        if (!p)
          return false;
        values[result] = define(sort, *p);
        return true;
      }
      // A generic layout: by its rank where one was seen (`comptime assert
      // t.rank == 2`), for ranks up to 4.
      auto it = layoutWitnesses.find({"rank", layoutKey(params[3])});
      if (it == layoutWitnesses.end())
        return false;
      std::string n = declare(sort, "n");
      for (size_t r = 1; r <= 4; ++r)
        if (MaybeTerm p = product(r))
          facts.push_back("(=> (= " + it->second + " " + bvConst(r, 64) +
                          ") (= " + n + " " + *p + "))");
      values[result] = n;
      return true;
    }
    if (path.starts_with("layout::tile_tensor::_coord_in_bounds[") &&
        call.getNumOperands() == 2 && !boundParamValues(symbol).empty()) {
      std::string type = printed(resolveParam(boundParamValues(symbol)[0]));
      SmallVector<StringRef> m;
      std::string bound = term(call.getOperands()[1], state), v;
      if (StringRef(type).contains("@std::@utils::@coord::@Coord<")) {
        values[result] = "true";
        return true;
      }
      if (StringRef(type).contains("@std::@utils::@coord::@ComptimeInt<") &&
          intValue.match(type, &m)) {
        int64_t n;
        if (m[2].getAsInteger(10, n))
          return false;
        v = bvConst(n, 64);
      } else if (isIntType(resolveParam(boundParamValues(symbol)[0]))) {
        v = term(call.getOperands()[0], state);
      } else {
        return false;
      }
      if (sortOfTerm(v).width != 64 || sortOfTerm(bound).width != 64)
        return false;
      values[result] = define({true, 1, false},
                              "(and (bvsle " + bvConst(0, 64) + " " + v +
                                  ") (bvslt " + v + " " + bound + "))");
      return true;
    }
    if (path.starts_with(
            "layout::tile_tensor::TileTensor::dim[::SIMD[DType.int, 1]](") &&
        call.getNumOperands() == 1) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      SmallVector<StringRef> m;
      int64_t k;
      std::string last =
          params.empty() ? "" : printed(resolveParam(params.back()));
      if (!intValue.match(last, &m) || m[2].getAsInteger(10, k))
        return false;
      MaybeTerm d = tensorDim(params, call.getOperands()[0], k, state);
      if (!d)
        return false;
      tensorDims.insert(result);
      values[result] = *d;
      return true;
    }
    // `t._valid_dim[k]()`: the valid extent (`validExtent`).
    if (path.starts_with("layout::tile_tensor::TileTensor::_valid_dim[") &&
        call.getNumOperands() == 1) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      SmallVector<StringRef> m;
      int64_t k;
      std::string last =
          params.empty() ? "" : printed(resolveParam(params.back()));
      if (!intValue.match(last, &m) || m[2].getAsInteger(10, k))
        return false;
      MaybeTerm d = validExtent(params, call.getOperands()[0], k, state);
      if (!d)
        return false;
      values[result] = *d;
      return true;
    }
    // `t._indices_in_bounds(*items)`, the clause of writing an element:
    // every index `i` of the pack in `[0, dim[i])`.
    if (path.starts_with(
            "layout::tile_tensor::TileTensor::_indices_in_bounds[") &&
        call.getNumOperands() == 2) {
      Value pack = call.getOperands()[1];
      while (auto rebind = pack.getDefiningOp<RebindOp>())
        pack = rebind->getOperand(0);
      if (!isa<LIT::RefType>(pack.getType()))
        return false;
      auto refs = packRefs.find(valueThrough(pack, state));
      if (refs == packRefs.end()) {
        // The function's own pack, passed on.
        MaybeTerm all =
            packIndicesInBounds(boundParamValues(symbol), call.getOperands()[0],
                                valueThrough(pack, state), state);
        if (!all)
          return false;
        values[result] = *all;
        return true;
      }
      std::string all = "true";
      for (auto [k, ref] : llvm::enumerate(refs->second)) {
        std::optional<Loc> place = placeOf(ref);
        // An `Int` (possibly behind an alias), as `index` takes it.
        if (!place || !isIntPlace(placeType(*place)))
          return false;
        std::string v = load(*place, state, sort);
        MaybeTerm d = validExtent(boundParamValues(symbol),
                                  call.getOperands()[0], k, state);
        if (!d)
          return false;
        all = "(and " + all + " (bvsle " + bvConst(0, 64) + " " + v +
              ") (bvslt " + v + " " + *d + "))";
      }
      values[result] = define({true, 1, false}, all);
      return true;
    }
    // `t._tile_in_bounds[*sizes](*coords)`, the clause of taking a tile:
    // every coordinate `c` of the pack not negative for a positive size
    // (`sizes` is the ninth parameter). The tile may extend past the edge:
    // its valid extents say how much of it is backed (`recordTile`).
    if (path.starts_with("layout::tile_tensor::TileTensor::_tile_in_bounds[") &&
        call.getNumOperands() == 2) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      if (params.size() < 9)
        return false;
      std::optional<SmallVector<std::string>> sizes = intList(params[8]);
      std::optional<SmallVector<std::string>> coords =
          intPack(call.getOperands()[1], state);
      if (!sizes || !coords || coords->size() != sizes->size())
        return false;
      std::string all = "true";
      for (auto [c, size] : llvm::zip(*coords, *sizes))
        all = "(and " + all + " (ite (bvsgt " + size + " " + bvConst(0, 64) +
              ") (bvsle " + bvConst(0, 64) + " " + c + ") true))";
      values[result] = define({true, 1, false}, all);
      return true;
    }
    // `t._tile_coords_in_bounds[*sizes](coords)` and
    // `t._tile_shape_in_bounds(shape, coords)`, the clauses of taking a tile
    // with `Coord` coordinates: as `_tile_in_bounds`, with each dimension's
    // coordinate the `Coord`'s element, and its size from the integer list
    // `sizes` (the ninth parameter) or the shape `Coord`'s element. The
    // `Coord`s' element types are the type lists among the parameters after
    // the tensor's eight (and the sizes). A nested layout, another rank or a
    // tuple element is true, as in the helpers.
    bool fromSizes = path.starts_with(
        "layout::tile_tensor::TileTensor::_tile_coords_in_bounds[");
    if ((fromSizes && call.getNumOperands() == 2) ||
        (path.starts_with(
             "layout::tile_tensor::TileTensor::_tile_shape_in_bounds") &&
         call.getNumOperands() == 3)) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      std::optional<SmallVector<std::string>> sizes;
      if (fromSizes && (params.size() < 9 || !(sizes = intList(params[8]))))
        return false;
      SmallVector<std::string> lists;
      for (size_t i = fromSizes ? 9 : 8;
           i < params.size() && lists.size() < (fromSizes ? 1u : 2u); ++i) {
        std::string text = printed(resolveParam(params[i]));
        if (StringRef(text).starts_with("#kgen.param_list<@") ||
            StringRef(text).starts_with("#kgen.param_list<!"))
          lists.push_back(text);
      }
      if (lists.size() != (fromSizes ? 1u : 2u))
        return false;
      std::optional<SmallVector<StringRef>> shapeTypes;
      if (!fromSizes && !(shapeTypes = coordTypes(lists[0])))
        return false;
      std::optional<SmallVector<StringRef>> elementTypes =
          coordTypes(lists.back());
      SmallVector<StringRef> shape =
          layoutList(layoutText(resolveParam(params[3])), 0);
      if (!elementTypes || shape.empty())
        return false;
      size_t rank = shape.size();
      bool nested = llvm::any_of(shape, [](StringRef mode) {
        return mode.starts_with("@std::@utils::@coord::@Coord<");
      });
      if (nested || elementTypes->size() != rank ||
          (sizes ? sizes->size() : shapeTypes->size()) != rank) {
        values[result] = "true";
        return true;
      }
      auto valueOf = [&](Value v) {
        return isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                              : term(v, state);
      };
      std::string shapeValue = fromSizes ? "" : valueOf(call.getOperands()[1]);
      std::string coordValue = valueOf(call.getOperands().back());
      auto tuple = [](StringRef type) {
        return type.starts_with("@std::@utils::@coord::@Coord<");
      };
      std::string all = "true", zero = bvConst(0, 64);
      for (size_t k = 0; k < rank; ++k) {
        StringRef ct = (*elementTypes)[k];
        if (tuple(ct) || (!fromSizes && tuple((*shapeTypes)[k])))
          continue;
        MaybeTerm size = fromSizes
                             ? MaybeTerm((*sizes)[k])
                             : coordElement((*shapeTypes)[k], shapeValue, k);
        MaybeTerm c = coordElement(ct, coordValue, k);
        MaybeTerm d = validExtent(params, call.getOperands()[0], k, state);
        if (!size || !c || !d)
          return false;
        all = "(and " + all + " (ite (bvsgt " + *size + " " + zero +
              ") (and (bvsle " + zero + " " + *c + ") (bvslt " + *c +
              " (bvsdiv " + *d + " " + *size + "))) true))";
      }
      values[result] = define({true, 1, false}, all);
      return true;
    }
    // `t._access_in_bounds[width](coord)`, the clause of `load` and
    // `store`: for a flat layout without vectorization, indexed by one
    // value per dimension, every integer coordinate in `[0, dim)`, and with
    // a width above one the last at most `dim - width` and its stride 1.
    // Anything else is true, as in the helper. The width is the ninth
    // parameter, the coordinate's element types the tenth.
    if (path.starts_with(
            "layout::tile_tensor::TileTensor::_access_in_bounds[") &&
        call.getNumOperands() == 2) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      if (params.size() < 10)
        return false;
      // The width: a literal, or a parameter's value (`load[simd_width]`).
      static llvm::Regex widthRe("_mlir_value = ([0-9]+)\\}");
      SmallVector<StringRef> m;
      std::string widthText = printed(resolveParam(params[8]));
      int64_t literalWidth;
      std::string width;
      if (widthRe.match(widthText, &m) && !m[1].getAsInteger(10, literalWidth))
        width = bvConst(literalWidth, 64);
      else
        width = paramTerm(params[8], Sort{false, 64, true});
      std::string typesText = printed(resolveParam(params[9]));
      StringRef types(typesText);
      if (!types.consume_front("#kgen.param_list<"))
        return false;
      SmallVector<StringRef> elementTypes = listElements(types);
      ParamFrame *layoutScope = nullptr;
      TypedAttr layoutAttr = resolveParam(params[3], &layoutScope);
      std::string layout = layoutText(layoutAttr);
      SmallVector<StringRef> shape = layoutList(layout, 0);
      SmallVector<StringRef> strides = layoutList(layout, 1);
      // A tile of a generic layout: its strides are not a list but the
      // parent's (`_NestedTileResultStrideTypes[Parent]`, which names the
      // parent's `__stride_types`), mode for mode where the parent is
      // flat. Whether the last is 1 is then the parent's `static_stride`.
      std::string parentUnit;
      if (!shape.empty() &&
          (StringRef(layout).contains("\"__stride_types\"") ||
           StringRef(layout).contains("\"_NestedTileLayout\""))) {
        TypedAttr parent;
        bool one = true;
        layoutAttr.walk([&](GetWitnessAttr witness) {
          if (witness.getWitnessName() != "__stride_types" &&
              witness.getWitnessName() != "_NestedTileLayout")
            return;
          if (!parent)
            parent = witness.getTypeValue();
          else if (parent != witness.getTypeValue())
            one = false;
        });
        if (!parent || !one)
          return false;
        ParamFrame *saved = this->params;
        this->params = layoutScope;
        std::string key = layoutKey(parent);
        this->params = saved;
        int64_t last = shape.size() - 1;
        auto [it, inserted] = staticStrideTerms.try_emplace({key, last}, "");
        if (inserted) {
          it->second = declare(Sort{false, 64, true}, "p");
          prelude += "; " + it->second + ": static_stride[" +
                     std::to_string(last) + "] of " +
                     StringRef(key).take_front(300).str() + "\n";
        }
        const std::string &stride = it->second;
        // A runtime stride (-1) is not known to be 1, nor is the stride
        // of a tile of a nested parent.
        parentUnit =
            "(ite (and (= " + layoutWitness("flat_rank", key) + " " +
            layoutWitness("rank", key) + ") (= " + layoutWitness("rank", key) +
            " " + bvConst(shape.size(), 64) + ")) (or (= " + stride + " " +
            bvConst(1, 64) + ") (and (bvslt " + stride + " " + bvConst(0, 64) +
            ") " + declare({true, 1, false}) + ")) " +
            declare({true, 1, false}) + ")";
      }
      // The engine's element width (`DefaultEngine[element_width=n]`); of
      // another engine (a tile's `OffsetResultType`) it is not known, and
      // the helper is true where it is not 1.
      static llvm::Regex engineRe(
          "^#kgen.type<!lit.struct<@layout::@tensor_engine::@"
          "(DefaultEngine|DevicePointerEngine)<.*\\{:scalar<index> "
          "([0-9]+)\\}>>> :");
      std::string engine = printed(resolveParam(params[5]));
      int64_t elementWidth = 1;
      bool engineKnown =
          engineRe.match(engine, &m) && !m[2].getAsInteger(10, elementWidth);
      if (shape.empty() ||
          (parentUnit.empty() &&
           (strides.size() != shape.size() || !engineKnown)))
        return false;
      bool nested = llvm::any_of(shape, [](StringRef mode) {
        return mode.starts_with("@std::@utils::@coord::@Coord<");
      });
      if (nested || elementTypes.size() != shape.size() || elementWidth != 1) {
        values[result] = "true";
        return true;
      }
      Value coord = call.getOperands()[1];
      std::string coordValue = isa<LIT::RefType>(coord.getType())
                                   ? valueThrough(coord, state)
                                   : term(coord, state);
      std::string all = "true";
      size_t last = shape.size() - 1;
      for (auto [k, type] : llvm::enumerate(elementTypes)) {
        if (type.starts_with("@std::@utils::@coord::@Coord<"))
          continue;
        MaybeTerm element = coordElement(type, coordValue, k);
        if (!element)
          return false;
        std::string c = *element;
        MaybeTerm d = validExtent(params, call.getOperands()[0], k, state);
        if (!d)
          return false;
        std::string zero = bvConst(0, 64);
        std::string scalar =
            "(and (bvsle " + zero + " " + c + ") (bvslt " + c + " " + *d + "))";
        if (k == last) {
          // A runtime stride is not known to be 1.
          std::string unit = parentUnit;
          if (unit.empty()) {
            std::optional<int64_t> stride = comptimeIntValue(strides[k]);
            unit = !stride        ? declare({true, 1, false})
                   : *stride == 1 ? "true"
                                  : "false";
          }
          std::string wide = "(and " + unit + " (bvsle " + zero + " " + c +
                             ") (bvsle " + c + " (bvsub " + *d + " " + width +
                             ")))";
          all = "(and " + all + " (ite (bvsgt " + width + " " + bvConst(1, 64) +
                ") " + wide + " " + scalar + "))";
        } else {
          all = "(and " + all + " " + scalar + ")";
        }
      }
      if (!engineKnown)
        all = "(or " + declare({true, 1, false}) + " " + all + ")";
      values[result] = define({true, 1, false}, all);
      return true;
    }
    // `Coord(*values)`: field `/k` of the coordinate is the `k`th value
    // where it is an integer (a `ComptimeInt`'s value is in its type).
    if (path.starts_with("std::utils::coord::Coord::__init__[") &&
        path.contains("](*$0)") && call.getNumOperands() == 1) {
      std::optional<Loc> packPlace = placeOf(call.getOperands()[0]);
      if (!packPlace)
        return false;
      auto it = packRefs.find(load(*packPlace, state, placeType(*packPlace)));
      if (it == packRefs.end())
        return false;
      std::string built = declare({false, 64, false}, "g");
      for (auto [k, ref] : llvm::enumerate(it->second)) {
        std::optional<Loc> place = placeOf(ref);
        if (place && isa<KGEN::ParamType>(placeType(*place)) &&
            isIntPlace(placeType(*place))) {
          // The index of a `comptime for`.
          setBuiltField(built, "/" + std::to_string(k),
                        load(*place, state, Sort{false, 64, true}));
          continue;
        }
        if (!place || !isScalar(placeType(*place)) ||
            sortOf(placeType(*place)).isBool) {
          // An extent of a generic layout (`t.layout.shape[0]()`, of the
          // layout's own coordinate type).
          if (place) {
            std::string value = load(*place, state, Sort{false, 64, false});
            if (layoutExtents.count(value))
              setBuiltField(built, "/" + std::to_string(k), value);
          }
          continue;
        }
        setBuiltField(built, "/" + std::to_string(k),
                      load(*place, state, sortOf(placeType(*place))));
      }
      values[result] = built;
      return true;
    }
    // `Coord(tuple)`, as a tuple literal converts (`t.load((i, j))`): the
    // fields the tuple was built with.
    if (path.starts_with("std::utils::coord::Coord::__init__(::Tuple[") &&
        call.getNumOperands() == 1) {
      Value tuple = call.getOperands()[0];
      std::string from = isa<LIT::RefType>(tuple.getType())
                             ? valueThrough(tuple, state)
                             : term(tuple, state);
      SmallVector<std::pair<std::string, std::string>> fields;
      for (auto it = builtFields.lower_bound({from, ""});
           it != builtFields.end() && it->first.first == from; ++it)
        fields.push_back({it->first.second, it->second});
      std::string built = declare({false, 64, false}, "g");
      for (auto &[field, value] : fields)
        setBuiltField(built, field, value);
      values[result] = built;
      return true;
    }
    // `t._vectorize_in_bounds[*sizes]()`, the clause of vectorizing: every
    // dimension a multiple of its size, where that is more than one.
    if (path.starts_with(
            "layout::tile_tensor::TileTensor::_vectorize_in_bounds[") &&
        call.getNumOperands() == 1) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      std::optional<SmallVector<std::string>> sizes;
      if (params.size() < 9 || !(sizes = intList(params[8])))
        return false;
      std::string all = "true";
      for (auto [k, size] : llvm::enumerate(*sizes)) {
        MaybeTerm d = tensorDim(params, call.getOperands()[0], k, state);
        if (!d)
          return false;
        all = "(and " + all + " (ite (bvsgt " + size + " " + bvConst(1, 64) +
              ") (= (bvsrem " + *d + " " + size + ") " + bvConst(0, 64) +
              ") true))";
      }
      values[result] = define({true, 1, false}, all);
      return true;
    }
    // `t.distribute[thread_layout](tid)`: a view with `dim // threads`
    // elements per dimension (stride `stride * threads`, starting at the
    // thread's coordinate `(tid // s) % threads`, so within the tensor for
    // any `tid`). Its layout type may hold them unevaluated, or computed at
    // run time; `threads` is the thread layout's shape, the ninth parameter.
    // `distribute_with_offset` returns the same view as the first of a
    // tuple (with the thread's coordinates and offset, unknown here).
    bool withOffset = path.starts_with(
        "layout::tile_tensor::TileTensor::distribute_with_offset[");
    if ((withOffset ||
         path.starts_with("layout::tile_tensor::TileTensor::distribute[")) &&
        call.getNumOperands() == 2) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      if (params.size() < 9)
        return false;
      ParamFrame *scope = nullptr;
      auto threads = dyn_cast<ParamListAttr>(resolveParam(params[8], &scope));
      SmallVector<StringRef> shape =
          layoutList(layoutText(resolveParam(params[3])), 0);
      if (!threads || shape.empty() ||
          threads.getValues().size() != shape.size() ||
          llvm::any_of(shape, [](StringRef mode) {
            return mode.starts_with("@std::@utils::@coord::@Coord<");
          }))
        return false;
      SmallVector<std::string> counts;
      {
        ParamFrame *saved = this->params;
        this->params = scope;
        for (TypedAttr mode : threads.getValues())
          if (MaybeTerm n = comptimeIntTerm(mode))
            counts.push_back(*n);
        this->params = saved;
      }
      if (counts.size() != shape.size())
        return false;
      SmallVector<std::string> dims;
      for (size_t k = 0; k < shape.size(); ++k) {
        MaybeTerm d = tensorDim(params, call.getOperands()[0], k, state);
        if (!d)
          return false;
        dims.push_back("(bvsdiv " + *d + " " + counts[k] + ")");
      }
      std::string view = declare({false, 64, false}, "g");
      if (withOffset) {
        std::string tuple = declare({false, 64, false}, "g");
        setBuiltField(tuple, "/0", view);
        values[result] = tuple;
      } else {
        values[result] = view;
      }
      if (!tensorDimDeclared) {
        prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                   "(_ BitVec 64))\n";
        tensorDimDeclared = true;
      }
      for (auto [k, d] : llvm::enumerate(dims))
        facts.push_back("(=> (bvsgt " + counts[k] + " " + bvConst(0, 64) +
                        ") (= (tdim " + view + " " + bvConst(k, 64) + ") " + d +
                        "))");
      return true;
    }
    // `t.vectorize[*sizes]()`: a view with `ceildiv(dim, size)` vectors per
    // dimension (its layout type gives them unevaluated).
    if (path.starts_with("layout::tile_tensor::TileTensor::vectorize[") &&
        call.getNumOperands() == 1) {
      ArrayRef<TypedAttr> params = boundParamValues(symbol);
      std::optional<SmallVector<std::string>> sizes;
      if (params.size() < 9 || !(sizes = intList(params[8])))
        return false;
      SmallVector<std::string> dims;
      for (auto [k, s] : llvm::enumerate(*sizes)) {
        MaybeTerm d = tensorDim(params, call.getOperands()[0], k, state);
        if (!d)
          return false;
        dims.push_back("(ite (= (bvsrem " + *d + " " + s + ") " +
                       bvConst(0, 64) + ") (bvsdiv " + *d + " " + s +
                       ") (bvadd (bvsdiv " + *d + " " + s + ") " +
                       bvConst(1, 64) + "))");
      }
      setResultsUnknown(call);
      std::string view = values[result];
      if (sortOfTerm(view).width != 64 || sortOfTerm(view).isBool)
        return false;
      if (!tensorDimDeclared) {
        prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                   "(_ BitVec 64))\n";
        tensorDimDeclared = true;
      }
      // For a positive size; a view of another has no extents to state.
      for (auto [k, d] : llvm::enumerate(dims))
        facts.push_back("(=> (bvsgt " + (*sizes)[k] + " " + bvConst(0, 64) +
                        ") (= (tdim " + view + " " + bvConst(k, 64) + ") " + d +
                        "))");
      // A view of a partial tile: a vector is valid where all its elements
      // are, so `valid // size` of them.
      std::string parent = tensorTerm(call.getOperands()[0], state);
      if (auto it = partialValid.find(parent);
          it != partialValid.end() && it->second.size() == sizes->size()) {
        SmallVector<std::string> valid;
        for (auto [v, size] : llvm::zip(it->second, *sizes))
          valid.push_back(define(sort, "(ite (bvsgt " + size + " " +
                                           bvConst(0, 64) + ") (bvsdiv " + v +
                                           " " + size + ") " + v + ")"));
        partialValid[view] = std::move(valid);
      }
      return true;
    }
    return false;
  }

  /// A tensor argument's value, through a reference.
  std::string tensorTerm(Value tensor, State &state) {
    return isa<LIT::RefType>(tensor.getType()) ? valueThrough(tensor, state)
                                               : term(tensor, state);
  }

  /// `_valid_dim[k]()` of a tensor whose type parameters are `params`: the
  /// recorded extent of a partial tile (or a view of one), else `dim[k]()`.
  MaybeTerm validExtent(ArrayRef<TypedAttr> params, Value tensor, int64_t k,
                        State &state) {
    if (auto it = partialValid.find(tensorTerm(tensor, state));
        it != partialValid.end() && k >= 0 && (size_t)k < it->second.size())
      return it->second[k];
    return tensorDim(params, tensor, k, state);
  }

  /// Whether a place holds a 64-bit integer: an `Int`, or a type that is
  /// one by a parameter expression (the index of a `comptime for` over a
  /// range has the range's `Element` type).
  bool isIntPlace(Type type) {
    if (auto param = dyn_cast<KGEN::ParamType>(type))
      return isIntType(param.getParam());
    return isScalar(type) && !sortOf(type).isBool && sortOf(type).width == 64;
  }

  /// The integers a variadic `*args: Int` pack holds (its references'
  /// values), in order.
  std::optional<SmallVector<std::string>> intPack(Value pack, State &state) {
    while (auto rebind = pack.getDefiningOp<RebindOp>())
      pack = rebind->getOperand(0);
    if (!isa<LIT::RefType>(pack.getType()))
      return std::nullopt;
    auto refs = packRefs.find(valueThrough(pack, state));
    if (refs == packRefs.end())
      return std::nullopt;
    SmallVector<std::string> ints;
    for (Value ref : refs->second) {
      std::optional<Loc> place = placeOf(ref);
      if (!place || !isIntPlace(placeType(*place)))
        return std::nullopt;
      ints.push_back(load(*place, state, Sort{false, 64, true}));
    }
    return ints;
  }

  /// After `t.tile[*sizes](*coords)` (the `Int` coordinates form): the
  /// tile's valid extents, `clamp(valid(t) - c * size, 0, size)` per
  /// dimension, so a tile past the edge (partial) is indexed only where it
  /// is backed.
  void recordTile(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol || call->getNumResults() != 1 || call.getNumOperands() != 2 ||
        !path.starts_with("layout::tile_tensor::TileTensor::tile[") ||
        !path.contains("*::SIMD[DType.int, 1]"))
      return;
    ArrayRef<TypedAttr> params = boundParamValues(symbol);
    if (params.size() < 9)
      return;
    std::optional<SmallVector<std::string>> sizes = intList(params[8]);
    std::optional<SmallVector<std::string>> coords =
        intPack(call.getOperands()[1], state);
    std::string tile = term(call->getResult(0), state);
    if (!sizes || !coords || coords->size() != sizes->size() ||
        sortOfTerm(tile).isBool || sortOfTerm(tile).width != 64)
      return;
    Sort sort{false, 64, true};
    std::string zero = bvConst(0, 64);
    SmallVector<std::string> valid;
    for (auto [k, size] : llvm::enumerate(*sizes)) {
      MaybeTerm parent = validExtent(params, call.getOperands()[0], k, state);
      if (!parent)
        return;
      const std::string &c = (*coords)[k];
      std::string rest = define(sort, "(bvsub " + *parent + " (bvmul " + c +
                                          " " + size + "))");
      std::string clamped = define(
          sort, "(ite (bvslt " + rest + " " + zero + ") " + zero +
                    " (ite (bvslt " + size + " " + rest + ") " + size + " " +
                    rest + "))");
      // A whole tile (`0 <= c < valid // size`, the old clause) is valid
      // throughout: stated so, the solver need not multiply `c * size`.
      valid.push_back(define(
          sort, "(ite (and (bvsgt " + size + " " + zero + ") (bvsle " + zero +
                    " " + c + ") (bvslt " + c + " (bvsdiv " + *parent + " " +
                    size + "))) " + size + " " + clamped + ")"));
    }
    partialValid[tile] = std::move(valid);
  }

  /// After `Index(a, b, c)` of `Int`s: the list's elements.
  void recordIndexList(LIT::CallOp call, const CalleeName &name,
                       State &state) {
    if (!StringRef(name.path).starts_with("std::utils::index::Index[") ||
        call.getNumOperands() != 1 || call->getNumResults() != 1 ||
        !isa<LIT::RefType>(call.getOperands()[0].getType()))
      return;
    auto it = packRefs.find(valueThrough(call.getOperands()[0], state));
    if (it == packRefs.end())
      return;
    SmallVector<std::string> elements;
    for (Value ref : it->second) {
      auto type = dyn_cast<LIT::RefType>(ref.getType());
      if (!type || !isInt(type.getElementType()))
        return;
      elements.push_back(valueThrough(ref, state));
    }
    indexLists[term(call->getResult(0), state)] = std::move(elements);
  }
  std::map<std::string, SmallVector<std::string>> indexLists;

  /// The facts of the offset `result` of element `elements` (one index per
  /// dimension) of the tensor `tensor`, whose type parameters are `params`:
  /// as for `t[i0, ..., in]` and `load[width]`, a tensor's elements are
  /// taken to be backed (assumption: its dimensions and strides describe
  /// memory its pointer has, and its offsets fit its index type), so for
  /// an index within the dimensions the offset is not negative, and where
  /// the last stride is 1 the rest of that row follows it.
  void linearOffsetFacts(Value tensor, ArrayRef<TypedAttr> params,
                         ArrayRef<std::string> elements, Value result,
                         State &state) {
    size_t rank = elements.size();
    std::string within = "true";
    std::string rest;
    for (size_t k = 0; k < rank; ++k) {
      MaybeTerm d = tensorDim(params, tensor, k, state);
      const std::string &i = elements[k];
      if (!d || sortOfTerm(i).isBool || sortOfTerm(i).width != 64)
        return;
      bool last = k + 1 == rank;
      within = "(and " + within + " (bvsle " + bvConst(0, 64) + " " + i +
               ") (" + (last ? "bvsle " : "bvslt ") + i + " " + *d + "))";
      if (last)
        rest = "(bvsub " + *d + " " + i + ")";
    }
    // The last stride: the layout's own list, or a generic layout's
    // `static_stride` (flat, of this rank).
    ParamFrame *layoutScope = nullptr;
    TypedAttr layoutAttr = resolveParam(params[3], &layoutScope);
    std::string layout = layoutText(layoutAttr);
    SmallVector<StringRef> strides = layoutList(layout, 1);
    std::string unit;
    if (strides.size() == rank) {
      std::optional<int64_t> stride = comptimeIntValue(strides[rank - 1]);
      if (!stride || *stride != 1)
        return;
      unit = "true";
    } else {
      ParamFrame *saved = this->params;
      this->params = layoutScope;
      std::string key = layoutKey(layoutAttr);
      this->params = saved;
      auto [it, inserted] =
          staticStrideTerms.try_emplace({key, (int64_t)rank - 1}, "");
      if (inserted) {
        it->second = declare(Sort{false, 64, true}, "p");
        prelude += "; " + it->second + ": static_stride[" +
                   std::to_string(rank - 1) + "] of " +
                   StringRef(key).take_front(300).str() + "\n";
      }
      unit = "(and (= " + layoutWitness("flat_rank", key) + " " +
             bvConst(rank, 64) + ") (= " + layoutWitness("rank", key) + " " +
             bvConst(rank, 64) + ") (= " + it->second + " " + bvConst(1, 64) +
             "))";
    }
    // The offset as an `Int`: what `Int(offset)` gives.
    std::string offset = term(result, state);
    Sort got = sortOfTerm(offset);
    if (got.isBool)
      return;
    std::string asInt = offset;
    std::optional<Sort> dtype = dtypeSort(printed(result.getType()));
    if (!dtype) {
      auto [it, inserted] = intConversions.try_emplace(offset, "");
      if (inserted)
        it->second = declare(Sort{false, 64, true});
      asInt = it->second;
    } else if (dtype->width != 64) {
      if (got.width != dtype->width)
        return;
      asInt = define(
          Sort{false, 64, true},
          "((_ " +
              std::string(dtype->isSigned ? "sign_extend " : "zero_extend ") +
              std::to_string(64 - dtype->width) + ") " + offset + ")");
    }
    std::string tensorValue = tensorTerm(tensor, state);
    std::string pointer;
    if (auto built = tensorPointers.find(tensorValue);
        built != tensorPointers.end()) {
      pointer = built->second;
    } else {
      auto [it, inserted] = tensorFields.try_emplace({tensorValue, "ptr"}, "");
      if (inserted)
        it->second = declare(Sort{false, 64, false});
      pointer = it->second;
    }
    state.pc = define({true, 1, false},
                      "(and " + state.pc + " (=> (and " + within + " " + unit +
                          ") (and (bvsle " + bvConst(0, 64) + " " + asInt +
                          ") (bvsge (bvsub " + extentOf(pointer) + " " + asInt +
                          ") " + rest + "))))",
                      "r");
  }

  /// After `t.layout[linear_idx_type=...](Coord(i0, ..., in))` (the
  /// layout's `__call__`, a witness call on the `layout` field of `t`):
  /// the result is the offset of that element from `t.ptr`, with the facts
  /// `_linear_offset` had.
  void recordLayoutCall(LIT::CallOp call, State &before, State &state) {
    auto bind = dyn_cast<BindParamsAttr>(call.getCallee());
    auto witness =
        bind ? dyn_cast<GetWitnessAttr>(bind.getGenerator()) : GetWitnessAttr();
    if (!witness ||
        !witness.getWitnessName().getValue().starts_with("__call__[") ||
        call.getNumOperands() != 2 || call->getNumResults() != 1 ||
        !StringRef(printed(witness.getTraitSymbol())).contains("TensorLayout"))
      return;
    // The field, of a tensor value or through a reference to one.
    Operation *access = call.getOperands()[0].getDefiningOp();
    while (isa_and_nonnull<LIT::RefImmutOp, RebindOp>(access))
      access = access->getOperand(0).getDefiningOp();
    if (!isa_and_nonnull<LIT::StructExtractOp, LIT::RefStructGEROp>(access))
      return;
    auto field = access->getAttrOfType<StringAttr>("field");
    if (!field || field.getValue() != "layout")
      return;
    Value tensor = access->getOperand(0);
    Type tensorType = tensor.getType();
    if (auto ref = dyn_cast<LIT::RefType>(tensorType))
      tensorType = ref.getElementType();
    auto st = structTypeOf(tensorType);
    if (!st || st.getParamValues().size() < 4)
      return;
    // The coordinate's elements, by the element types of its `Coord`.
    Value coord = call.getOperands()[1];
    Type coordType = coord.getType();
    if (auto ref = dyn_cast<LIT::RefType>(coordType))
      coordType = ref.getElementType();
    std::string typeText = printed(coordType);
    size_t at = typeText.find("@std::@utils::@coord::@Coord<");
    size_t open = at == std::string::npos ? at : typeText.find('[', at);
    if (open == std::string::npos)
      return;
    StringRef rest = StringRef(typeText).drop_front(open + 1);
    SmallVector<StringRef> types = listElements(rest);
    std::string coordValue = isa<LIT::RefType>(coord.getType())
                                 ? valueThrough(coord, before)
                                 : term(coord, before);
    SmallVector<std::string> elements;
    for (auto [k, type] : llvm::enumerate(types)) {
      // A type in a type list is spelled as a type; the element types of a
      // parameter list, which `coordElement` reads, as attributes.
      if (type.consume_front("!lit.struct<"))
        type = type.drop_back(1);
      MaybeTerm element = coordElement(type, coordValue, k);
      if (!element)
        return;
      elements.push_back(*element);
    }
    if (elements.empty())
      return;
    linearOffsetFacts(tensor, st.getParamValues(), elements, call->getResult(0),
                      state);
  }

  /// After `t.layout.shape[k]()` (a generic layout's extent, of its own
  /// coordinate type): the value stands for `t`'s `k`th dimension.
  void recordLayoutExtent(LIT::CallOp call, State &state) {
    auto bind = dyn_cast<BindParamsAttr>(call.getCallee());
    auto witness =
        bind ? dyn_cast<GetWitnessAttr>(bind.getGenerator()) : GetWitnessAttr();
    if (!witness || !witness.getWitnessName().getValue().starts_with("shape[") ||
        !bind.getParams().isFullyBound() || bind.getParams().size() != 1 ||
        call.getNumOperands() != 1 ||
        call->getNumResults() != 1 ||
        !StringRef(printed(witness.getTraitSymbol())).contains("TensorLayout"))
      return;
    Sort i64{false, 64, true};
    std::string k = paramTerm(bind.getParams().getBoundValues()[0], i64);
    if (!StringRef(k).starts_with("(_ bv"))
      return;
    Value layout = call.getOperands()[0];
    std::string value = isa<LIT::RefType>(layout.getType())
                            ? valueThrough(layout, state)
                            : term(layout, state);
    auto owner = fieldOwners.find(value);
    if (owner == fieldOwners.end() || owner->second.second != "/layout")
      return;
    if (!tensorDimDeclared) {
      prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                 "(_ BitVec 64))\n";
      tensorDimDeclared = true;
    }
    std::string extent = "(tdim " + owner->second.first + " " + k + ")";
    facts.push_back("(bvsge " + extent + " " + bvConst(0, 64) + ")");
    layoutExtents[term(call->getResult(0), state)] = define(i64, extent);
  }
  std::map<std::string, std::string> layoutExtents;

  /// After `row_major(coord)`: the layout's shape is the coordinate's
  /// elements (`Coord(n, k)` built with integers).
  void recordRowMajor(LIT::CallOp call, const CalleeName &name,
                      State &state) {
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol || call->getNumResults() != 1 || call.getNumOperands() != 1 ||
        !StringRef(name.path).starts_with("layout::layout::row_major[") ||
        boundParamValues(symbol).empty())
      return;
    // Kept alive while its elements are used.
    std::string typeList = printed(resolveParam(boundParamValues(symbol)[0]));
    std::optional<SmallVector<StringRef>> types = coordTypes(typeList);
    if (!types)
      return;
    std::string coord = tensorTerm(call.getOperands()[0], state);
    SmallVector<std::string> shape;
    for (auto [k, type] : llvm::enumerate(*types)) {
      MaybeTerm e = coordElement(type, coord, k);
      if (!e)
        return;
      shape.push_back(*e);
    }
    layoutShapes[term(call->getResult(0), state)] = std::move(shape);
  }

  /// The number of elements of a tensor's valid extents: their product, for
  /// a rank its layout gives or a `rank` seen (up to 4).
  MaybeTerm validCount(ArrayRef<TypedAttr> params, Value tensor,
                       State &state) {
    if (params.size() < 4)
      return std::nullopt;
    auto product = [&](size_t rank) -> MaybeTerm {
      std::string p;
      for (size_t k = 0; k < rank; ++k) {
        MaybeTerm d = validExtent(params, tensor, k, state);
        if (!d)
          return std::nullopt;
        p = k ? "(bvmul " + p + " " + *d + ")" : *d;
      }
      return p;
    };
    size_t rank = layoutList(layoutText(resolveParam(params[3])), 0).size();
    if (rank)
      return product(rank);
    auto it = layoutWitnesses.find({"rank", layoutKey(params[3])});
    if (it == layoutWitnesses.end())
      return std::nullopt;
    std::string n = declare(Sort{false, 64, true}, "n");
    for (size_t r = 1; r <= 4; ++r)
      if (MaybeTerm p = product(r))
        facts.push_back("(=> (= " + it->second + " " + bvConst(r, 64) +
                        ") (= " + n + " " + *p + "))");
    return n;
  }

  /// `t.reshape(layout)` for a layout `row_major(Coord(...))` built: the
  /// view's dimensions are the layout's shape, and an obligation that it
  /// covers no more elements than `t` validly holds (the view reads from
  /// `t`'s first element on; assumed: `t` has no zero stride). Any other
  /// layout leaves the view's dimensions unknown, as before.
  void checkReshape(LIT::CallOp call, const CalleeName &name, State &state) {
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol || call->getNumResults() != 1 || call.getNumOperands() != 2 ||
        !StringRef(name.path).starts_with(
            "layout::tile_tensor::TileTensor::reshape["))
      return;
    auto it = layoutShapes.find(tensorTerm(call.getOperands()[1], state));
    std::string view = term(call->getResult(0), state);
    if (sortOfTerm(view).isBool || sortOfTerm(view).width != 64)
      return;
    // A view is over the tensor's memory: the same pointer.
    {
      std::string source = tensorTerm(call.getOperands()[0], state);
      std::string pointer;
      if (auto built = tensorPointers.find(source);
          built != tensorPointers.end()) {
        pointer = built->second;
      } else {
        auto [field, inserted] = tensorFields.try_emplace({source, "ptr"}, "");
        if (inserted)
          field->second = declare(Sort{false, 64, false});
        pointer = field->second;
      }
      tensorPointers.try_emplace(view, pointer);
    }
    if (it == layoutShapes.end())
      return;
    if (!tensorDimDeclared) {
      prelude += "(declare-fun tdim ((_ BitVec 64) (_ BitVec 64)) "
                 "(_ BitVec 64))\n";
      tensorDimDeclared = true;
    }
    std::string size;
    for (auto [k, d] : llvm::enumerate(it->second)) {
      facts.push_back("(= (tdim " + view + " " + bvConst(k, 64) + ") " + d +
                      ")");
      size = k ? "(bvmul " + size + " " + d + ")" : d;
    }
    if (inContract || size.empty())
      return;
    Obligation ob{state.pc, "false", call.getLoc(), call.getLoc(),
                  "TileTensor.reshape"};
    ob.claim = "that the new layout covers no more elements than the tensor";
    if (MaybeTerm count =
            validCount(boundParamValues(symbol), call.getOperands()[0], state))
      ob.cond = define({true, 1, false}, "(bvsle " + size + " " + *count + ")");
    else
      ob.analyzed = false;
    noteCondition(ob.cond);
    addObligation(ob);
  }

  /// A `Pointer` method (`path` after `Pointer::`) that keeps the element
  /// type and the address: the same pointer. (`unsafe_bitcast` changes the
  /// element type, so its extent stays unknown.)
  static bool isSamePointerCast(StringRef path) {
    return (path.starts_with("__init__[") && path.contains("](::Pointer[")) ||
           path.starts_with("as_imm(") ||
           path.starts_with("as_unsafe_any_origin(") ||
           path.starts_with("unsafe_as_noalias(") ||
           path.starts_with("unsafe_mut_cast[") ||
           path.starts_with("unsafe_origin_cast[") ||
           path.starts_with("address_space_cast[") ||
           path.starts_with("unsafe_address_space_cast[");
  }

  /// The extent of the pointer value `p`, `Pointer._extent()`: how many
  /// elements are valid from it, an unknown per pointer, not negative.
  MaybeTerm pointerExtent(Value p, State &state) {
    std::string value = isa<LIT::RefType>(p.getType()) ? valueThrough(p, state)
                                                       : term(p, state);
    if (sortOfTerm(value).isBool || sortOfTerm(value).width != 64)
      return std::nullopt;
    return define(Sort{false, 64, true}, extentOf(value));
  }

  /// `pext(value)`, not negative.
  std::string extentOf(const std::string &value) {
    if (!pointerExtentDeclared) {
      prelude += "(declare-fun pext ((_ BitVec 64)) (_ BitVec 64))\n";
      pointerExtentDeclared = true;
    }
    std::string e = "(pext " + value + ")";
    facts.push_back("(bvsge " + e + " " + bvConst(0, 64) + ")");
    // At most a quarter of the address space: a length below it plus a
    // few does not wrap.
    facts.push_back("(bvsle " + e + " " + bvConst((int64_t(1) << 62) - 1, 64) +
                    ")");
    return e;
  }

  /// A struct with a single integer field and no parameters (an enum-like
  /// wrapper such as `GEMVAlgorithm`, a file descriptor): its values are
  /// represented by that integer. Null if `type` is not one.
  LIT::StructDeclOp intWrapper(Type type) {
    auto st = structTypeOf(type);
    if (!st || !st.getParamValues().empty())
      return {};
    auto decl = dyn_cast_or_null<LIT::StructDeclOp>(
        symbols.lookupSymbolIn(module, st.getSymbol()));
    if (!decl)
      return {};
    SmallVector<LIT::StructFieldOp> fields;
    for (Region &region : decl->getRegions())
      for (Block &block : region)
        for (auto field : block.getOps<LIT::StructFieldOp>())
          fields.push_back(field);
    if (fields.size() != 1)
      return {};
    Type fieldType = fields.front().getType();
    Sort sort = sortOf(fieldType);
    if (!isScalar(fieldType) || sort.isBool || sort.width != 64)
      return {};
    return decl;
  }

  /// Whether `init` is the constructor of an integer wrapper from its one
  /// integer argument: it stores that argument into the field and returns
  /// the value, and does nothing else.
  bool isFieldInit(LIT::FnOp init) {
    if (init.getFunctionBody().empty() ||
        !init->getParentOfType<LIT::StructDeclOp>())
      return false;
    Block &body = init.getFunctionBody().front();
    if (body.getNumArguments() != 1 || init->getNumResults() > 1)
      return false;
    Value arg = body.getArgument(0);
    unsigned stores = 0;
    for (Operation &op : body) {
      StringRef opName = op.getName().getStringRef();
      if (opName == "lit.ref.store") {
        Value stored = op.getOperand(0);
        for (Operation *def = stored.getDefiningOp();
             def && def->getName().getStringRef() == "kgen.rebind";
             def = stored.getDefiningOp())
          stored = def->getOperand(0);
        if (stored != arg)
          return false;
        ++stores;
        continue;
      }
      if (!llvm::is_contained(
              {StringRef("lit.var.decl"), StringRef("lit.ref.struct.ger"),
               StringRef("kgen.rebind"), StringRef("lit.load.consume"),
               StringRef("lit.var.lifetime.start"),
               StringRef("lit.var.lifetime.end"), StringRef("hlcf.return"),
               StringRef("debuginfo.value"), StringRef("debuginfo.kill")},
              opName))
        return false;
    }
    if (stores != 1)
      return false;
    // The value returned is of an integer wrapper type.
    for (Operation &op : body)
      if (isa<HLCF::ReturnOp>(op))
        return op.getNumOperands() == 1 &&
               intWrapper(op.getOperand(0).getType());
    return false;
  }

  /// A call of an integer wrapper's own function: its constructor from the
  /// integer is that integer; a method whose body only reads fields,
  /// rebinds, calls and returns (`__eq__`, `__is__`, `__ne__`) is
  /// evaluated in place, with its arguments' values (so `k is
  /// GEMVAlgorithm.GEMV_KERNEL` is `k == 0`).
  bool evalIntWrapperCall(LIT::CallOp call, LIT::FnOp callee, State &state) {
    auto decl = callee->getParentOfType<LIT::StructDeclOp>();
    if (!decl || callee.getFunctionBody().empty() ||
        call->getNumResults() != 1)
      return false;
    // Only functions of integer wrappers.
    bool ofWrapper = false;
    for (Type t : callee.getFunctionBody().front().getArgumentTypes())
      ofWrapper = ofWrapper || intWrapper(t);
    if (!ofWrapper && !intWrapper(call->getResult(0).getType()))
      return false;
    if (isFieldInit(callee) && call.getNumOperands() == 1) {
      values[call->getResult(0)] = term(call.getOperands()[0], state);
      return true;
    }
    Block &body = callee.getFunctionBody().front();
    if (!llvm::hasSingleElement(callee.getFunctionBody()) ||
        body.getNumArguments() != call.getNumOperands() ||
        !body.getOps<RequiresOp>().empty())
      return false;
    for (Value operand : call.getOperands())
      if (isa<LIT::RefType>(operand.getType()))
        return false;
    for (Operation &op : body)
      if (!isa<LIT::StructExtractOp, LIT::CallOp, HLCF::ReturnOp>(op) &&
          !llvm::is_contained({StringRef("kgen.rebind"),
                               StringRef("kgen.param.constant")},
                              op.getName().getStringRef()))
        return false;
    for (auto [arg, operand] : llvm::zip(body.getArguments(), call.getOperands()))
      values[arg] = term(operand, state);
    for (Operation &op : body) {
      if (auto ret = dyn_cast<HLCF::ReturnOp>(op)) {
        if (ret.getNumOperands() != 1)
          return false;
        values[call->getResult(0)] = term(ret.getOperand(0), state);
        return true;
      }
      walkOp(&op, state);
    }
    return false;
  }

  /// `p[]`: the pointer's extent is at least 1, the precondition of
  /// `p[unsafe_offset=0]`. Stated here, not as a clause: one on `self` of
  /// this method (it returns a reference) makes code generation fail
  /// (`StackReuse`: "was supposed to be elidable").
  void checkDereference(LIT::CallOp call, const CalleeName &name,
                        LIT::FnOp callee, State &state) {
    if (!StringRef(name.path).starts_with(
            "std::memory::pointer::Pointer::__getitem__(::Pointer[") ||
        call.getNumOperands() != 1)
      return;
    Obligation ob{state.pc, "false", call.getLoc(),
                  callee ? callee.getLoc() : call.getLoc(),
                  "Pointer.__getitem__"};
    if (MaybeTerm e = pointerExtent(call.getOperands()[0], state)) {
      ob.cond = define({true, 1, false},
                       "(bvsle " + bvConst(1, 64) + " " + *e + ")");
      noteCondition(ob.cond);
    } else {
      ob.analyzed = false;
    }
    addObligation(ob);
  }

  /// Whether `type` is `Span`, or a reference to one.
  bool isSpanType(Type type) {
    if (auto ref = dyn_cast<LIT::RefType>(type))
      type = ref.getElementType();
    return StringRef(printed(type))
        .starts_with("!lit.struct<@std::@collections::@span::@Span<");
  }

  /// The length a field of `xs` holds: an allocation handle's layout
  /// length, a tracked list's `_len`, a span's `_len` where the span is in
  /// memory (`out self` of its constructors; a span by value is its `len`).
  MaybeTerm fieldLength(Value xs, State &state) {
    Sort i64{false, 64, true};
    Type type = xs.getType();
    if (auto ref = dyn_cast<LIT::RefType>(type))
      type = ref.getElementType();
    std::string t = printed(type);
    const char *field = nullptr;
    if (StringRef(t).starts_with(
            "!lit.struct<@std::@memory::@alloc::@Allocation<"))
      field = "/_layout/_length";
    else if (StringRef(t).starts_with(
                 "!lit.struct<@std::@memory::@alloc::@ManagedAllocation<"))
      field = "/_alloc/_layout/_length";
    else if (StringRef(t).starts_with(
                 "!lit.struct<@std::@collections::@list::@List<") &&
             trackedPointerOf(xs, state))
      field = "/_len";
    else if (isSpanType(type) && isa<LIT::RefType>(xs.getType())) {
      // A span in memory: its `_len` where something determines it (the
      // `out self` a constructor fills, a span stored whole); else `len`
      // of its value, which `Span.__len__` returns, with `Sized`'s bound.
      std::optional<Loc> loc = placeOf(xs);
      if (!loc)
        return std::nullopt;
      Loc len{loc->root, loc->path + "/_len"};
      if (!loadKnown(len, state, i64))
        return std::nullopt;
      return load(len, state, i64);
    }
    if (!field)
      return std::nullopt;
    if (isa<LIT::RefType>(xs.getType())) {
      std::optional<Loc> loc = placeOf(xs);
      if (!loc)
        return std::nullopt;
      return load(Loc{loc->root, loc->path + field}, state, i64);
    }
    return fieldOf(term(xs, state), field, i64);
  }

  /// The tracked pointer a list's storage or a span's `_data` holds
  /// (`self` by reference or by value), if it is one.
  MaybeTerm trackedPointerOf(Value self, State &state) {
    Sort handle{false, 64, false};
    Type type = self.getType();
    if (auto ref = dyn_cast<LIT::RefType>(type))
      type = ref.getElementType();
    std::string t = printed(type);
    const char *field = StringRef(t).starts_with(
                            "!lit.struct<@std::@collections::@list::@List<")
                            ? "/_storage/_alloc/_ptr"
                        : StringRef(t).starts_with(
                              "!lit.struct<@std::@collections::@span::@Span<")
                            ? "/_data"
                            : nullptr;
    if (!field)
      return std::nullopt;
    MaybeTerm pointer = clausePointer(self, field, state);
    if (!pointer)
      return std::nullopt;
    auto it = pointerBases.find(*pointer);
    if (it == pointerBases.end() || !it->second.storage.empty())
      return std::nullopt;
    return pointer;
  }

  /// `Pointer._extent()`, and `p._offset_in_bounds[width](offset)`, the
  /// clause of accessing `width` elements at `offset`:
  /// `0 <= offset <= extent - width` (the width is the last parameter).
  /// Also the pointers whose extents no clause can state: `List.unsafe_ptr()`
  /// and `Span.unsafe_ptr()` point to at least `len(self)` elements (a
  /// list's capacity and a span's memory can be longer), `Array.unsafe_ptr()`
  /// to at least its size; casts of the origin or the address space (the
  /// implicit conversion of a mutable pointer to an immutable one, an
  /// ordinary call, among them) are the same pointer.
  bool evalPointer(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!symbol || call->getNumResults() != 1)
      return false;
    Value result = call->getResult(0);
    if ((path.starts_with("std::collections::list::List::unsafe_ptr[") ||
         path.starts_with("std::collections::span::Span::unsafe_ptr(")) &&
        call.getNumOperands() == 1) {
      Value self = call.getOperands()[0];
      std::string value = isa<LIT::RefType>(self.getType())
                              ? valueThrough(self, state)
                              : term(self, state);
      if (sortOfTerm(value).isBool || sortOfTerm(value).width != 64)
        return false;
      // Of a list whose storage is tracked (in its own methods, by its
      // invariant), or a span of such memory: that pointer.
      if (MaybeTerm tracked = trackedPointerOf(self, state)) {
        values[result] = *tracked;
        return true;
      }
      std::string pointer = declare({false, 64, false}, "ptr");
      facts.push_back("(bvsge " + extentOf(pointer) + " " + lenOf(value) + ")");
      // A pointer into the list's storage, which a reallocation retires.
      if (path.starts_with("std::collections::list::List::unsafe_ptr["))
        if (std::optional<Loc> list = placeOf(self))
          pointerBases[pointer] = {*list, bvConst(0, 64),
                                   storageOf(*list, state), pointer};
      values[result] = pointer;
      return true;
    }
    // `Allocation.unsafe_ptr()` (a list's `self._storage.unsafe_ptr()`, in
    // its clauses): the allocation's pointer, a field of it, read without
    // writing the allocation (it is `ref self`, which a call could write).
    if (path.starts_with("std::memory::alloc::Allocation::unsafe_ptr[") &&
        call.getNumOperands() == 1) {
      std::optional<Loc> loc = placeOf(call.getOperands()[0]);
      if (!loc)
        return false;
      values[result] = load(Loc{loc->root, loc->path + "/_alloc/_ptr"}, state,
                            Sort{false, 64, false});
      return true;
    }
    // `Allocation.unsafe_span()`: a span as long as the layout, over the
    // allocation's pointer; the allocation is not written either.
    if ((path.starts_with("std::memory::alloc::Allocation::unsafe_span[") ||
         path.starts_with("std::memory::alloc::Allocation::storage[")) &&
        call.getNumOperands() == 1) {
      std::optional<Loc> loc = placeOf(call.getOperands()[0]);
      if (!loc)
        return false;
      std::string n = load(Loc{loc->root, loc->path + "/_layout/_length"},
                           state, Sort{false, 64, true});
      std::string pointer = load(Loc{loc->root, loc->path + "/_alloc/_ptr"},
                                 state, Sort{false, 64, false});
      std::string span = declare({false, 64, false}, "g");
      facts.push_back("(= " + lenOf(span) + " " + n + ")");
      facts.push_back("(bvsge " + extentOf(pointer) + " " + n + ")");
      fieldValues[{span, "/_data"}] = pointer;
      fieldValues[{span, "/_len"}] = n;
      values[result] = span;
      return true;
    }
    if ((path.starts_with("std::collections::array::Array::unsafe_ptr[") ||
         path.starts_with("std::collections::array::Array::ptr[")) &&
        call.getNumOperands() == 1) {
      std::optional<Loc> loc = placeOf(call.getOperands()[0]);
      MaybeTerm n;
      if (loc && loc->path.empty())
        n = arrayLength(*loc);
      // An array that is a field (`self.a_engine.unsafe_ptr()`): its length
      // is in the type of the reference it is called on.
      if (!n)
        if (auto ref = dyn_cast<LIT::RefType>(call.getOperands()[0].getType()))
          if (auto type = structTypeOf(ref.getElementType());
              type && type.getParamValues().size() == 2 &&
              printed(type.getSymbol()) ==
                  "@std::@collections::@array::@Array") {
            TypedAttr size = type.getParamValues()[1];
            Sort sort = sortOf(size.getType());
            if (!sort.isBool && sort.width == 64)
              n = paramTerm(size, sort);
          }
      if (!n)
        return false;
      std::string pointer = declare({false, 64, false}, "ptr");
      facts.push_back("(bvsge " + extentOf(pointer) + " " + *n + ")");
      values[result] = pointer;
      return true;
    }
    if (!path.consume_front("std::memory::pointer::Pointer::"))
      return false;
    if (isSamePointerCast(path) && call.getNumOperands() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType())) {
      values[result] = term(call.getOperands()[0], state);
      return true;
    }
    // `p.bitcast[T]()` between scalar element types: the same bytes, so
    // `extent * size_of[old] // size_of[new]` elements. The extent counted
    // is capped (2^40 elements), which keeps the product from wrapping and
    // is still a number of valid elements.
    if ((path.starts_with("bitcast[") || path.starts_with("unsafe_bitcast[")) &&
        call.getNumOperands() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType())) {
      auto elementBytes = [&](Type type) -> MaybeTerm {
        auto pointer = structTypeOf(type);
        if (!pointer || pointer.getParamValues().size() < 3)
          return std::nullopt;
        auto element = dyn_cast<TypeParamAttr>(
            unwrapValue(resolveParam(pointer.getParamValues()[2])));
        auto simd =
            element ? structTypeOf(element.getTypeValue()) : LIT::StructType();
        if (!element)
          return std::nullopt;
        // Any other element type: its `size_of`.
        if (!simd || simd.getParamValues().size() != 2 ||
            printed(simd.getSymbol()) != "@std::@simd::@SIMD" ||
            !isWidthOne(printed(simd.getParamValues()[1])))
          return typeBytes(element);
        return dtypeBytes(simd.getParamValues()[0]);
      };
      MaybeTerm from = elementBytes(call.getOperands()[0].getType());
      MaybeTerm to = elementBytes(result.getType());
      MaybeTerm extent = pointerExtent(call.getOperands()[0], state);
      if (from && to && extent) {
        std::string pointer = declare({false, 64, false}, "ptr");
        std::string cap = bvConst(int64_t(1) << 40, 64);
        std::string counted = "(ite (bvsgt " + *extent + " " + cap + ") " + cap +
                              " " + *extent + ")";
        facts.push_back("(=> (bvsgt " + *to + " " + bvConst(0, 64) +
                        ") (bvsge " + extentOf(pointer) + " (bvsdiv (bvmul " +
                        counted + " " + *from + ") " + *to + ")))");
        // Elements of no size: any number of them.
        facts.push_back("(=> (= " + *to + " " + bvConst(0, 64) + ") (bvsge " +
                        extentOf(pointer) + " " + cap + "))");
        values[result] = pointer;
        return true;
      }
    }
    // `Pointer(to=x)` points to at least `x` (an element of an array may
    // have more after it). Not a clause: one on this constructor makes the
    // compile-time interpreter read a null `to` (`Pointer(to=...)` in
    // `Tuple.__getitem__`).
    if (path.starts_with("__init__(to:") && call.getNumOperands() == 1) {
      std::string pointer = declare({false, 64, false}, "ptr");
      facts.push_back("(bvsge " + extentOf(pointer) + " " + bvConst(1, 64) +
                      ")");
      values[result] = pointer;
      return true;
    }
    if (path.starts_with("_extent(") && call.getNumOperands() == 1) {
      MaybeTerm e = pointerExtent(call.getOperands()[0], state);
      if (!e)
        return false;
      values[result] = *e;
      return true;
    }
    if (path.starts_with("_offset_in_bounds[") && call.getNumOperands() == 2 &&
        !boundParamValues(symbol).empty()) {
      MaybeTerm e = pointerExtent(call.getOperands()[0], state);
      std::string width =
          paramTerm(boundParamValues(symbol).back(), Sort{false, 64, true});
      std::string offset = term(call.getOperands()[1], state);
      if (!e || sortOfTerm(width).width != 64 || sortOfTerm(width).isBool ||
          sortOfTerm(offset).width != 64 || sortOfTerm(offset).isBool)
        return false;
      values[result] =
          define({true, 1, false}, "(and (bvsle " + bvConst(0, 64) + " " +
                                       offset + ") (bvsle " + offset +
                                       " (bvsub " + *e + " " + width + ")))");
      return true;
    }
    return false;
  }

  /// `ceildiv(a, b)` of two integers (`Int`, or a `SIMD` scalar of an
  /// integer dtype): their `__ceildiv__`, which it calls. Generic over its
  /// type, it returns through an out slot, its last operand.
  bool evalCeildiv(LIT::CallOp call, const CalleeName &name, State &state) {
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!StringRef(name.path).starts_with("std::math::math::ceildiv[") ||
        !symbol || boundParamValues(symbol).size() != 1 ||
        call.getNumOperands() != 3)
      return false;
    std::optional<Loc> out = placeOf(call.getOperands()[2]);
    if (!out)
      return false;
    TypedAttr type = resolveParam(boundParamValues(symbol)[0]);
    std::optional<Sort> sort;
    if (isIntType(type))
      sort = Sort{false, 64, true};
    else if (auto param = dyn_cast<TypeParamAttr>(type))
      if (std::string text = printed(param.getTypeValue());
          StringRef(text).starts_with("!lit.struct<@std::@simd::@SIMD<") &&
          isWidthOne(text))
        sort = dtypeSort(text);
    if (!sort || sort->isBool)
      return false;
    SmallVector<std::string, 2> args;
    for (Value v : call.getOperands().take_front(2)) {
      std::string a = isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                                     : term(v, state);
      if (sortOfTerm(a).isBool || sortOfTerm(a).width != sort->width)
        return false;
      args.push_back(a);
    }
    checkDivisor(call, args[1], state);
    store(*out, state, define(*sort, ceilDivision(*sort, args[0], args[1])));
    setResultsUnknown(call);
    return true;
  }

  /// `min(a, b)` and `max(a, b)` of two integers (`Int`, or a `SIMD` scalar
  /// of an integer dtype): the smaller and the larger, as their dtype
  /// compares. `align_down(a, b)` and `align_up(a, b)` of two such: `a // b`
  /// and `ceildiv(a, b)` times `b`, as the stdlib computes them (by zero as
  /// `//` is here).
  bool evalMinMax(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    bool isMin = path ==
                 "std::math::math::min[::DType,::SIMDLength](::SIMD[$0, "
                 "$1],::SIMD[$0, $1])";
    bool isMax = path ==
                 "std::math::math::max[::DType,::SIMDLength](::SIMD[$0, "
                 "$1],::SIMD[$0, $1])";
    bool isDown = path.starts_with(
        "std::math::math::align_down[::DType,::SIMDLength](::SIMD[$0, $1],"
        "::SIMD[$0, $1])");
    bool isUp = path.starts_with(
        "std::math::math::align_up[::DType,::SIMDLength](::SIMD[$0, $1],"
        "::SIMD[$0, $1])");
    if ((!isMin && !isMax && !isDown && !isUp) || call.getNumOperands() != 2 ||
        call->getNumResults() != 1)
      return false;
    std::string type = printed(call->getResult(0).getType());
    if (!StringRef(type).starts_with("!lit.struct<@std::@simd::@SIMD<") ||
        !isWidthOne(type))
      return false;
    std::optional<Sort> sort = dtypeSort(type);
    if (!sort || sort->isBool)
      return false;
    SmallVector<std::string, 2> args;
    for (Value v : call.getOperands()) {
      std::string a = isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                                     : term(v, state);
      if (sortOfTerm(a).isBool || sortOfTerm(a).width != sort->width)
        return false;
      args.push_back(a);
    }
    if (isDown || isUp) {
      std::string quotient =
          isDown ? floorDivision(/*remainder=*/false, *sort, args[0], args[1])
                 : ceilDivision(*sort, args[0], args[1]);
      values[call->getResult(0)] =
          define(*sort, "(bvmul " + quotient + " " + args[1] + ")");
      return true;
    }
    std::string less =
        std::string(sort->isSigned ? "(bvslt " : "(bvult ") +
        (isMin ? args[0] + " " + args[1] : args[1] + " " + args[0]) + ")";
    values[call->getResult(0)] =
        define(*sort, "(ite " + less + " " + args[0] + " " + args[1] + ")");
    return true;
  }

  /// `divmod(a, b)` of two `Int`s and `udivmod(a, b)` (and its unchecked
  /// form): a tuple of the quotient and the remainder (fields `/0`, `/1`),
  /// rounding toward negative infinity, or for `udivmod` of the arguments
  /// as unsigned. Division by zero is as for `//` and `%`.
  bool evalDivmod(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    bool isUnsigned =
        path == "std::math::uutils::udivmod(::SIMD[DType.int, 1],::SIMD[DType."
                "int, 1])" ||
        path == "std::math::uutils::udivmod_unchecked(::SIMD[DType.int, 1],::"
                "SIMD[DType.int, 1])";
    bool isSigned = false;
    if (!isUnsigned && path.starts_with("std::math::math::divmod[")) {
      auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
      isSigned = symbol && boundParamValues(symbol).size() == 1 &&
                 isIntType(resolveParam(boundParamValues(symbol)[0]));
    }
    if ((!isUnsigned && !isSigned) || call.getNumOperands() != 2 ||
        call->getNumResults() != 1)
      return false;
    SmallVector<std::string, 2> args;
    for (Value v : call.getOperands())
      args.push_back(isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                                    : term(v, state));
    Sort sort{false, 64, true};
    for (const std::string &a : args)
      if (sortOfTerm(a).isBool || sortOfTerm(a).width != 64)
        return false;
    Sort as{false, 64, !isUnsigned};
    // `udivmod_unchecked` states `b > 0` as a precondition.
    if (!path.contains("_unchecked("))
      checkDivisor(call, args[1], state);
    std::string built = declare({false, 64, false}, "g");
    std::string q = define(sort, floorDivision(false, as, args[0], args[1]));
    std::string r = define(sort, floorDivision(true, as, args[0], args[1]));
    setBuiltField(built, "/0", q);
    setBuiltField(built, "/1", r);
    // What a solver needs to bound them (division by a symbolic divisor is
    // nonlinear): unsigned, `q * b + r == a` and `r < b` for `b != 0`.
    if (isUnsigned)
      facts.push_back("(=> (distinct " + args[1] + " " + bvConst(0, 64) +
                      ") (and (= (bvadd (bvmul " + q + " " + args[1] + ") " +
                      r + ") " + args[0] + ") (bvult " + r + " " + args[1] +
                      ") (bvule " + q + " " + args[0] + ")))");
    values[call->getResult(0)] = built;
    return true;
  }

  /// `ufloordiv(a, b)`, `udiv_unchecked(a, b)` and `uceildiv(a, b)` of two
  /// `Int`s: bounded, `0 <= q <= a` for `a >= 0`, which holds for any
  /// divisor allowed (`q` is 0 for a zero one; `udiv_unchecked` requires
  /// `b > 0`). Not exact: an exact quotient times
  /// an unknown made a Houdini script of a MAX kernel take 909 s instead of
  /// 4 s (11.7 s as shift and mask by the literal 32).
  bool evalUnsignedDivision(LIT::CallOp call, const CalleeName &name,
                            State &state) {
    StringRef path = name.path;
    StringRef args2 = "(::SIMD[DType.int, 1],::SIMD[DType.int, 1])";
    if (path != ("std::math::uutils::ufloordiv" + args2).str() &&
        path != ("std::math::uutils::udiv_unchecked" + args2).str() &&
        path != ("std::math::uutils::uceildiv" + args2).str())
      return false;
    if (call.getNumOperands() != 2 || call->getNumResults() != 1)
      return false;
    Value dividend = call.getOperands()[0];
    std::string a = isa<LIT::RefType>(dividend.getType())
                        ? valueThrough(dividend, state)
                        : term(dividend, state);
    if (sortOfTerm(a).isBool || sortOfTerm(a).width != 64)
      return false;
    // `udiv_unchecked` states `b > 0` as a precondition (by 0 it is
    // undefined); the others return 0 for it.
    if (!path.starts_with("std::math::uutils::udiv_unchecked")) {
      Value divisor = call.getOperands()[1];
      checkDivisor(call,
                   isa<LIT::RefType>(divisor.getType())
                       ? valueThrough(divisor, state)
                       : term(divisor, state),
                   state);
    }
    std::string q = declare({false, 64, true}, "q");
    facts.push_back("(=> (bvsle " + bvConst(0, 64) + " " + a +
                    ") (and (bvsle " + bvConst(0, 64) + " " + q + ") (bvsle " +
                    q + " " + a + ")))");
    // By 0 the quotient is 0 (`udiv_unchecked` requires `b > 0` instead).
    Value divisorValue = call.getOperands()[1];
    std::string b = isa<LIT::RefType>(divisorValue.getType())
                        ? valueThrough(divisorValue, state)
                        : term(divisorValue, state);
    if (!sortOfTerm(b).isBool && sortOfTerm(b).width == 64) {
      facts.push_back("(=> (= " + b + " " + bvConst(0, 64) + ") (= " + q +
                      " " + bvConst(0, 64) + "))");
      std::string exact = path.starts_with("std::math::uutils::uceildiv")
                              ? ceilDivision(Sort{false, 64, false}, a, b)
                              : "(bvudiv " + a + " " + b + ")";
      caseQuotients.insert(q);
      caseFacts.push_back("(=> (and (bvsle " + bvConst(0, 64) + " " + a +
                          ") (bvsgt " + b + " " + bvConst(0, 64) + ")) (= " +
                          q + " " + exact + "))");
    }
    values[call->getResult(0)] = q;
    return true;
  }

  /// `Dim(x)`, `Dim(x, y)`, `Dim(x, y, z)` and `Dim(tuple)` from MAX's GPU
  /// host API: fields `/x`, `/y` and `/z`, an omitted axis 1. An argument is
  /// an `Int` (its value) or an `IntLiteral` (its value, in its type); a
  /// tuple's elements are the fields its literal was built with.
  bool evalDim(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    if (!(path.starts_with("max::gpu::host::dim::Dim::__init__[") ||
          path.starts_with("max::gpu::host::_legacy::dim::Dim::__init__[")) ||
        !symbol || call->getNumResults() != 1)
      return false;
    ArrayRef<TypedAttr> types = boundParamValues(symbol);
    bool fromTuple = path.contains("](::Tuple[");
    if (call.getNumOperands() != (fromTuple ? 1 : types.size()) ||
        types.empty() || types.size() > 3)
      return false;
    std::string tuple;
    if (fromTuple) {
      Value t = call.getOperands()[0];
      tuple = isa<LIT::RefType>(t.getType()) ? valueThrough(t, state)
                                             : term(t, state);
    }
    SmallVector<std::string, 3> axes;
    for (auto [k, param] : llvm::enumerate(types)) {
      TypedAttr type = resolveParam(param);
      std::string v;
      if (std::optional<int64_t> n = intLiteralType(type)) {
        v = bvConst(*n, 64);
      } else if (!isIntType(type)) {
        return false;
      } else if (fromTuple) {
        auto it = builtFields.find({tuple, "/" + std::to_string(k)});
        if (it == builtFields.end())
          return false;
        v = it->second;
      } else {
        Value x = call.getOperands()[k];
        v = isa<LIT::RefType>(x.getType()) ? valueThrough(x, state)
                                           : term(x, state);
      }
      if (sortOfTerm(v).isBool || sortOfTerm(v).width != 64)
        return false;
      axes.push_back(v);
    }
    while (axes.size() < 3)
      axes.push_back(bvConst(1, 64));
    std::string built = declare({false, 64, false}, "g");
    for (auto [k, axis] : llvm::enumerate(axes))
      setBuiltField(built, std::string("/") + "xyz"[k], axis);
    values[call->getResult(0)] = built;
    return true;
  }

  /// A kernel launch, `ctx.enqueue_function[kernel](*args, grid_dim=g,
  /// block_dim=b)` (of `DeviceContext`, or of the `DeviceContextBase`
  /// extension every context shares): the kernel's preconditions are
  /// obligations here, with its arguments the launch's and its `grid_dim`
  /// and `block_dim` the launch's dimensions. They are not analyzed where
  /// the arguments or dimensions are not known.
  void checkLaunch(LIT::CallOp call, const CalleeName &name, State &state) {
    auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
    StringRef path = name.path;
    if (!symbol ||
        !(path.contains("DeviceContext::enqueue_function[") ||
          path.contains("DeviceContextBase::enqueue_function[")) ||
        call.getNumOperands() < 4)
      return;
    auto [kernel, kernelSymbol] =
        launchedKernel(symbol, module, symbols,
                       [&](TypedAttr param) { return resolveParam(param); });
    if (!kernel || kernel.getFunctionBody().empty())
      return;
    // The arguments: the references of the pack, the first operand that is
    // one (after `self`, and after the compiled function `f` in
    // `enqueue_function(f, *args, ...)`).
    auto valueOf = [&](Value v) {
      return isa<LIT::RefType>(v.getType()) ? valueThrough(v, state)
                                            : term(v, state);
    };
    SmallVector<Value> refs;
    bool known = false;
    size_t next = call.getNumOperands();
    for (size_t i = 1; i < call.getNumOperands(); ++i)
      if (auto it = packRefs.find(valueOf(call.getOperands()[i]));
          it != packRefs.end()) {
        refs = it->second;
        known = true;
        next = i + 1;
        break;
      }
    // The dimensions: the first two `Dim`s after it, as `Dim` built them.
    // Operands between the pack and them are host arguments, the kernel's
    // last arguments: each `host_arg=` one, or the elements of the
    // `host_args=(...)` tuple (none for the default `()`).
    SmallVector<Value, 2> dimOperands;
    for (size_t i = next; i < call.getNumOperands() && dimOperands.size() < 2;
         ++i) {
      Value operand = call.getOperands()[i];
      Type type = operand.getType();
      if (auto ref = dyn_cast<LIT::RefType>(type))
        type = ref.getElementType();
      std::string text = printed(type);
      if (StringRef(text).contains("::@dim::@Dim")) {
        dimOperands.push_back(operand);
      } else if (!dimOperands.empty() || !known) {
        continue;
      } else if (StringRef(text).starts_with("!lit.struct<#Tuple <")) {
        if (StringRef(text).contains("<:param_list<!AnyType> [], "))
          continue;
        std::optional<Loc> place = placeOf(operand);
        auto elements = place && place->path.empty()
                            ? tupleRefs.find(place->root)
                            : tupleRefs.end();
        if (elements == tupleRefs.end())
          known = false;
        else
          refs.append(elements->second.begin(), elements->second.end());
      } else {
        refs.push_back(operand);
      }
    }
    if (dimOperands.size() != 2)
      known = false;
    // A `DeviceBuffer` passed to the kernel becomes a pointer to its
    // elements (its `device_type`): the extent of that pointer is the
    // buffer's length.
    for (Value ref : refs) {
      Type type = ref.getType();
      if (auto r = dyn_cast<LIT::RefType>(type))
        type = r.getElementType();
      StringRef typeName(printed(type));
      if (!typeName.contains("::@device_buffer::@DeviceBuffer<") &&
          !typeName.contains("::@device_context::@LegacyDeviceBuffer<"))
        continue;
      std::string value = valueOf(ref);
      if (!sortOfTerm(value).isBool && sortOfTerm(value).width == 64)
        facts.push_back("(= " + extentOf(value) + " " + lenOf(value) + ")");
    }
    std::map<std::string, std::string> dims;
    const char *kinds[] = {"grid_dim_", "block_dim_"};
    for (auto [k, dim] : llvm::enumerate(dimOperands)) {
      std::string value = valueOf(dim);
      for (char axis : {'x', 'y', 'z'}) {
        auto it = builtFields.find({value, std::string("/") + axis});
        if (it == builtFields.end())
          known = false;
        else
          dims[std::string(kinds[k]) + axis] = it->second;
      }
    }
    // `shared_mem_bytes=n`: an operand built by `OptionalReg(n)`.
    for (Value operand : call.getOperands())
      if (auto init = operand.getDefiningOp<LIT::CallOp>())
        if (std::optional<CalleeName> made = calleeName(init.getCallee());
            made && init.getNumOperands() == 1 &&
            StringRef(made->path).starts_with(
                "std::collections::optional::OptionalReg::__init__($0)")) {
          // Of an `Int`: `func_attribute=` is an optional too.
          std::string bytes = valueOf(init.getOperands()[0]);
          Type type = init.getOperands()[0].getType();
          if (auto ref = dyn_cast<LIT::RefType>(type))
            type = ref.getElementType();
          if (isInt(type) &&
              !sortOfTerm(bytes).isBool && sortOfTerm(bytes).width == 64)
            dims["shared_mem_bytes"] = bytes;
        }
    // (The launch does not bind the implicit origins of the arguments the
    // kernel takes by reference.)
    ParamFrame frame = paramFrame(
        kernelSymbol, kernel,
        kernel.getFuncTypeGenerator().getNumImplicitOriginDecls(),
        ParamFrame{});
    frame.parent = params;
    // A launch whose instantiation is not verified (`opaqueParameter`,
    // reported where the instantiations are): its clauses, over the same
    // unknown values, are not asked either.
    {
      ParamFrame *saved = params;
      params = &frame;
      bool opaque = opaqueParameterOf(kernel).has_value();
      params = saved;
      if (opaque)
        return;
    }
    for (RequiresOp req :
         kernel.getFunctionBody().front().getOps<RequiresOp>()) {
      if (req.getInvariant())
        continue;
      Obligation ob{state.pc, "false", call.getLoc(), req.getLoc(),
                    displayName(kernel)};
      MaybeTerm cond;
      if (known) {
        ParamFrame *saved = params;
        params = &frame;
        launchDims = &dims;
        cond = instantiate(req.getBody(), req.getArgs(), state,
                           ValueRange(refs), kernel, nullptr, false);
        launchDims = nullptr;
        params = saved;
      }
      if (cond) {
        ob.cond = *cond;
        noteCondition(ob.cond);
      } else {
        ob.analyzed = false;
      }
      addObligation(ob);
    }
    // The kernel's hardware contract, its top-level `comptime assert`s that
    // name the target (a GPU predicate, `WARP_SIZE`), for the target it is
    // compiled for: the build's accelerator (assumption). The launcher runs
    // on the host (`DeviceContext` is host-only). Its other asserts are the
    // compiler's to check where the kernel is compiled.
    for (auto assertion :
         kernel.getFunctionBody().front().getOps<ParamAssertOp>()) {
      Obligation ob{state.pc, "false", call.getLoc(), assertion.getLoc(),
                    displayName(kernel)};
      ob.claim = "the assertion of '" + displayName(kernel) +
                 "' for the accelerator it is launched on";
      ParamFrame *saved = params;
      params = &frame;
      deviceView = true;
      std::string cond = paramTerm(assertion.getCond(), {true, 1, false});
      deviceView = false;
      params = saved;
      if (!mentionsTarget(cond))
        continue;
      std::string host = targetPredicate("std::sys::info::is_gpu()",
                                         {true, 1, false})
                             .value_or("false");
      ob.pc = define({true, 1, false},
                     "(and " + state.pc + " (not " + host + "))", "r");
      ob.cond = cond;
      noteCondition(ob.cond);
      addObligation(ob);
    }
  }

  /// `warp.broadcast(x)` and the unmasked `shuffle_idx/up/down/xor(x, k)`:
  /// `x` as another lane of the warp has it (or this lane's own), so as
  /// SOME thread of the same block has it. That is `x`'s term with what
  /// varies by thread renamed to fresh copies (`inOtherThread`); which lane
  /// is not needed. Where `x` depends on what cannot be copied (a load, an
  /// unknown result), the value stays unknown.
  bool evalWarpShuffle(LIT::CallOp call, const CalleeName &name,
                       State &state) {
    StringRef path = name.path;
    if (!(path.consume_front("std::_gpu::primitives::warp::") ||
          path.consume_front("max::gpu::primitives::warp::")) ||
        call->getNumResults() != 1)
      return false;
    unsigned operands = path.starts_with("broadcast[") ? 1 : 2;
    if (!(path.starts_with("broadcast[") || path.starts_with("shuffle_idx[") ||
          path.starts_with("shuffle_up[") ||
          path.starts_with("shuffle_down[") ||
          path.starts_with("shuffle_xor[")) ||
        call.getNumOperands() != operands)
      return false;
    Value val = call.getOperands()[0];
    if (isa<LIT::RefType>(val.getType()))
      return false;
    std::string x = term(val, state);
    Sort sort = sortOfTerm(x);
    if (sort.isBool || sort.width != sortOf(call->getResult(0).getType()).width)
      return false;
    if (MaybeTerm other = inOtherThread(x))
      values[call->getResult(0)] = *other;
    else
      setResultsUnknown(call);
    return true;
  }

  /// `term` as another thread of the same block computes it: kernel
  /// parameters, block ids and dimensions and the target are the same;
  /// thread ids, `lane_id`, arguments (a device helper may be called with
  /// thread-dependent ones) and bounded quotients become fresh copies, with
  /// every fact about them copied too. Nothing if `term` depends on any
  /// other unknown.
  MaybeTerm inOtherThread(const std::string &term) {
    static llvm::Regex uniform(
        "^(p[0-9]+|gpu_(block_idx|block_dim|grid_dim)_[xyz]|target_.*)$");
    static llvm::Regex varying("^(a[0-9]+|q[0-9]+|gpu_thread_idx_[xyz]|"
                               "gpu_lane_id)$");
    std::map<std::string, std::string> copied;
    std::set<std::string> uncopyable; // Never shared: copying them fails.
    bool failed = false;
    std::function<std::string(StringRef)> rewrite;
    auto copyName = [&](const std::string &name) -> std::string {
      if (auto it = copied.find(name); it != copied.end())
        return it->second;
      if (uncopyable.count(name)) {
        failed = true;
        return name;
      }
      auto sort = sorts.find(name);
      if (sort == sorts.end())
        return name; // A function or keyword.
      std::string result = name;
      if (auto def = definitions.find(name); def != definitions.end()) {
        bool before = failed;
        failed = false;
        std::string expr = rewrite(def->second);
        if (failed) {
          uncopyable.insert(name);
          return name;
        }
        failed = before;
        if (expr != def->second)
          result = define(sort->second, expr);
      } else if (uniform.match(name)) {
        result = name;
      } else if (varying.match(name)) {
        result = declare(sort->second, "o");
      } else {
        uncopyable.insert(name);
        failed = true;
        return name;
      }
      copied[name] = result;
      return result;
    };
    rewrite = [&](StringRef expr) -> std::string {
      std::string out;
      size_t i = 0;
      while (i < expr.size() && !failed) {
        char c = expr[i];
        if (isalpha(static_cast<unsigned char>(c)) || c == '_') {
          size_t j = i;
          while (j < expr.size() &&
                 (isalnum(static_cast<unsigned char>(expr[j])) ||
                  expr[j] == '_'))
            ++j;
          out += copyName(expr.slice(i, j).str());
          i = j;
        } else {
          out += c;
          ++i;
        }
      }
      return out;
    };
    std::string result = rewrite(term);
    if (failed)
      return std::nullopt;
    // The facts about what was renamed hold for the other thread too (they
    // are the semantics of ids and models, not this thread's path). Copying
    // one may rename more; repeat until nothing changes.
    std::set<size_t> done;
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t k = 0; k < facts.size(); ++k) {
        if (done.count(k))
          continue;
        bool mentions = false;
        StringRef fact(facts[k]);
        for (size_t i = 0; i < fact.size() && !mentions;) {
          if (!isalpha(static_cast<unsigned char>(fact[i])) && fact[i] != '_') {
            ++i;
            continue;
          }
          size_t j = i;
          while (j < fact.size() &&
                 (isalnum(static_cast<unsigned char>(fact[j])) ||
                  fact[j] == '_'))
            ++j;
          auto it = copied.find(fact.slice(i, j).str());
          mentions = it != copied.end() && it->second != it->first;
          i = j;
        }
        if (!mentions)
          continue;
        done.insert(k);
        size_t before = copied.size();
        std::string original = facts[k];
        std::string copy = rewrite(original);
        if (failed) {
          failed = false; // This fact names what cannot be copied: skip it.
          continue;
        }
        if (copy != original)
          facts.push_back(copy);
        changed = changed || copied.size() != before;
      }
    }
    return result;
  }

  /// The unknown of a GPU id on an axis (`thread_idx`, `block_idx`,
  /// `block_dim`, `grid_dim`), declared with its limits at its first use.
  std::string gpuIdSymbol(StringRef which, char axis) {
    std::string symbol = ("gpu_" + which + "_" + Twine(axis)).str();
    if (gpuIds.insert(symbol).second) {
      prelude += "(declare-const " + symbol + " (_ BitVec 64))\n";
      sorts[symbol] = Sort{false, 64, true};
      std::string dim = ("gpu_block_dim_" + Twine(axis)).str();
      std::string grid = ("gpu_grid_dim_" + Twine(axis)).str();
      if (which == "thread_idx")
        facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + symbol +
                        ") (bvslt " + symbol + " " + dim + "))");
      else if (which == "block_idx")
        facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + symbol +
                        ") (bvslt " + symbol + " " + grid + "))");
      else if (which == "block_dim")
        facts.push_back("(and (bvsle " + bvConst(1, 64) + " " + symbol +
                        ") (bvsle " + symbol + " " + bvConst(1024, 64) + "))");
      else
        facts.push_back("(and (bvsle " + bvConst(1, 64) + " " + symbol +
                        ") (bvslt " + symbol + " " +
                        bvConst(int64_t(1) << 31, 64) + "))");
    }
    return symbol;
  }

  /// `external_memory[T, address_space=.shared, ...]()`: the dynamic shared
  /// memory of the launch (`shared_mem_bytes=`), so a pointer to as many
  /// `T` as fit in it. In a kernel that is one unknown number of bytes, not
  /// negative; in a kernel's clause at its launch it is the launch's (0 if
  /// it gives none), so the kernel can state what it needs with
  /// `external_memory[UInt8, ...]()._extent() >= n`.
  bool evalExternalMemory(LIT::CallOp call, const CalleeName &name,
                          State &state) {
    if (!StringRef(name.path)
             .starts_with("max::gpu::memory::memory::external_memory[") ||
        call.getNumOperands() != 0 || call->getNumResults() != 1)
      return false;
    Value result = call->getResult(0);
    auto pointer = structTypeOf(result.getType());
    if (!pointer || pointer.getParamValues().size() < 3 ||
        !StringRef(printed(result.getType())).contains("\"shared\""))
      return false;
    std::string bytes;
    if (launchDims) {
      auto it = launchDims->find("shared_mem_bytes");
      bytes = it != launchDims->end() ? it->second : bvConst(0, 64);
    } else {
      bytes = "gpu_shared_mem_bytes";
      if (gpuIds.insert(bytes).second) {
        prelude += "(declare-const " + bytes + " (_ BitVec 64))\n";
        sorts[bytes] = Sort{false, 64, true};
        facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + bytes +
                        ") (bvslt " + bytes + " " +
                        bvConst(int64_t(1) << 31, 64) + "))");
      }
    }
    auto element = dyn_cast<TypeParamAttr>(
        unwrapValue(resolveParam(pointer.getParamValues()[2])));
    auto simd =
        element ? structTypeOf(element.getTypeValue()) : LIT::StructType();
    if (!element)
      return false;
    std::string size =
        simd && simd.getParamValues().size() == 2 &&
                printed(simd.getSymbol()) == "@std::@simd::@SIMD" &&
                isWidthOne(printed(simd.getParamValues()[1]))
            ? dtypeBytes(simd.getParamValues()[0]).value_or("")
            : typeBytes(element);
    if (size.empty())
      return false;
    // The same memory at every call: one pointer per element type (and
    // per launch, in a clause), with exactly as many elements as fit.
    auto [it, inserted] = simdWidths.try_emplace(
        "external_memory|" + bytes + "|" + size, "");
    if (inserted) {
      it->second = declare({false, 64, false}, "ptr");
      facts.push_back("(=> (bvsgt " + size + " " + bvConst(0, 64) + ") (= " +
                      extentOf(it->second) + " (bvsdiv " + bytes + " " + size +
                      ")))");
    }
    values[result] = it->second;
    return true;
  }

  /// GPU ids (`thread_idx.x`, `block_idx.y`, `block_dim.z`, `grid_dim.x`,
  /// `global_idx.x`): one value per id and axis in a function, so reads
  /// agree, with the launch limits every supported GPU has (assumptions):
  /// `0 <= thread_idx < block_dim <= 1024` and `0 <= block_idx < grid_dim <
  /// 2^31`. `global_idx` is `block_idx * block_dim + thread_idx`, as the
  /// stdlib defines it.
  bool evalGpuId(LIT::CallOp call, const CalleeName &name) {
    StringRef path = name.path;
    StringRef rest = path;
    if (!(rest.consume_front("std::_gpu::primitives::id::") ||
          rest.consume_front("max::gpu::primitives::id::")) ||
        call->getNumResults() != 1)
      return false;
    // `lane_id()`: below the warp size (`WARP_SIZE`), 32 or 64 on
    // supported GPUs.
    if (rest.starts_with("lane_id(") && call.getNumOperands() == 0 &&
        !launchDims) {
      std::string symbol = "gpu_lane_id";
      if (gpuIds.insert(symbol).second) {
        prelude += "(declare-const " + symbol + " (_ BitVec 64))\n";
        sorts[symbol] = Sort{false, 64, true};
        facts.push_back("(and (bvsle " + bvConst(0, 64) + " " + symbol +
                        ") (bvslt " + symbol + " " + bvConst(64, 64) + "))");
        if (MaybeTerm warp = targetPredicate(
                "std::_gpu::globals::_resolve_warp_size()",
                Sort{false, 64, true}))
          facts.push_back("(=> (bvsgt " + *warp + " " + bvConst(0, 64) +
                          ") (bvslt " + symbol + " " + *warp + "))");
      }
      values[call->getResult(0)] = symbol;
      return true;
    }
    // `warp_id()`: `thread_idx.x` divided by the warp size, unsigned, for
    // a warp size of 32 or 64. Broadcast within the warp, it is the same
    // value.
    if ((rest.starts_with("warp_id[") || rest.starts_with("_warp_id[")) &&
        call.getNumOperands() == 0 && !launchDims &&
        sortOf(call->getResult(0).getType()).width == 64) {
      MaybeTerm warp = targetPredicate(
          "std::_gpu::globals::_resolve_warp_size()", Sort{false, 64, true});
      if (!warp)
        return false;
      gpuIdSymbol("block_dim", 'x');
      gpuIdSymbol("grid_dim", 'x');
      std::string thread = gpuIdSymbol("thread_idx", 'x');
      // By shifts for the warp sizes GPUs have, and unknown for any other:
      // a quotient of two unknowns made every query that reads it a
      // nonlinear one, asked three times (blockwise_fp8: 150M more work to
      // leave the same obligations open).
      std::string other = declare(Sort{false, 64, true}, "u");
      values[call->getResult(0)] =
          define(Sort{false, 64, true},
                 "(ite (= " + *warp + " " + bvConst(32, 64) + ") (bvlshr " +
                     thread + " " + bvConst(5, 64) + ") (ite (= " + *warp +
                     " " + bvConst(64, 64) + ") (bvlshr " + thread + " " +
                     bvConst(6, 64) + ") " + other + "))");
      return true;
    }
    StringRef kind = rest.take_until([](char c) { return c == ':'; });
    if (!rest.drop_front(kind.size()).starts_with("::__getattr_param__["))
      return false;
    // The axis: the string parameter (`"x"`).
    std::optional<char> axis;
    for (const std::string &param : name.params)
      for (const char *a : {"\"x\"", "\"y\"", "\"z\""})
        if (StringRef(param).contains(a))
          axis = a[1];
    if (!axis || sortOf(call->getResult(0).getType()).width != 64)
      return false;
    // In a kernel's clause at its launch: the launch's dimensions; the
    // indices of a thread are unknowns, which only makes the clause harder
    // to prove.
    if (launchDims) {
      std::string key;
      if (kind == "_BlockDim")
        key = "block_dim_";
      else if (kind == "_GridDim")
        key = "grid_dim_";
      key += *axis;
      auto it = launchDims->find(key);
      values[call->getResult(0)] =
          it != launchDims->end() ? it->second : declare(Sort{false, 64, true});
      return true;
    }
    auto id = [&](StringRef which) { return gpuIdSymbol(which, *axis); };
    // Declare the dimensions first: the ids' facts name them.
    id("block_dim");
    id("grid_dim");
    Value result = call->getResult(0);
    if (kind == "_ThreadIdx")
      values[result] = id("thread_idx");
    else if (kind == "_BlockIdx")
      values[result] = id("block_idx");
    else if (kind == "_BlockDim")
      values[result] = id("block_dim");
    else if (kind == "_GridDim")
      values[result] = id("grid_dim");
    else if (kind == "_GlobalIdx")
      values[result] = define(Sort{false, 64, true},
                              "(bvadd (bvmul " + id("block_idx") + " " +
                                  id("block_dim") + ") " + id("thread_idx") +
                                  ")");
    else
      return false;
    return true;
  }

  /// `List.unsafe_set(i, v)`: writing element `i`, as `xs[i] = v` does.
  bool evalElementWrite(LIT::CallOp call, const CalleeName &name,
                        State &state) {
    if (!StringRef(name.path).starts_with(
            "std::collections::list::List::unsafe_set(") ||
        call.getNumOperands() != 3 || call->getNumResults() != 0)
      return false;
    std::optional<Loc> list = placeOf(call.getOperands()[0]);
    Value idx = call.getOperands()[1], value = call.getOperands()[2];
    if (!list || sortOfTerm(term(idx, state)).width != 64)
      return false;
    storeElement(*list, term(idx, state),
                 isa<LIT::RefType>(value.getType()) ? valueThrough(value, state)
                                                    : term(value, state),
                 state);
    return true;
  }

  std::string elem(StringRef list, StringRef index, Sort sort) {
    std::string fn = "elem" + std::to_string(sort.isBool ? 1 : sort.width) +
                     (sort.isBool ? "b" : "");
    if (elementFunctions.insert(fn).second)
      prelude += "(declare-fun " + fn + " ((_ BitVec 64) (_ BitVec 64)) " +
                 sort.str() + ")\n";
    // The element a write made this collection value with, read at the
    // same index: that value itself, whose fields are then the written
    // element's (a field is known of a value's term, not of its equals).
    if (auto it = elementStores.find(list.str());
        it != elementStores.end() && it->second.index == index) {
      Sort stored = sortOfTerm(it->second.value);
      if (stored.isBool == sort.isBool &&
          (sort.isBool || stored.width == sort.width))
        return it->second.value;
    }
    return define(sort, ("(" + fn + " " + list + " " + index + ")").str());
  }

  /// Writing element `index` of the list at `list` with `value`.
  void storeElement(const Loc &list, StringRef index, StringRef value,
                    State &state) {
    ++storing;
    std::string old = load(list, state, placeType(list));
    --storing;
    std::string updated = declare({false, 64, false}, "h");
    Sort sort = sortOfTerm(value);
    std::string fn = "elem" + std::to_string(sort.isBool ? 1 : sort.width) +
                     (sort.isBool ? "b" : "");
    elem(updated, index, sort); // Declares the function.
    facts.push_back("(= " + lenOf(updated) + " " + lenOf(old) + ")");
    facts.push_back(("(= (" + fn + " " + updated + " " + index + ") " + value +
                     ")")
                        .str());
    facts.push_back(("(forall ((j (_ BitVec 64))) (! (=> (not (= j " + index +
                     ")) (= (" + fn + " " + updated + " j) (" + fn + " " + old +
                     " j))) :pattern ((" + fn + " " + updated + " j))))")
                        .str());
    elementStores[updated] = {old, index.str(), value.str()};
    // The collection's own fields (`_len`, `_storage`) are as before: only
    // an element changed.
    updates[updated] = {old, "/*"};
    store(list, state, updated);
  }
  /// While a store loads the value it replaces a part of, or a field's
  /// read the value of the place it is a field of.
  unsigned storing = 0;
  /// What each collection value made by an element write is: the value
  /// before, the index, and the element written.
  struct ElementStore {
    std::string old, index, value;
  };
  std::map<std::string, ElementStore> elementStores;

  /// Integer and Boolean operators, `len`, and `range` iteration.
  bool evalBuiltin(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    if (call->getNumResults() != 1)
      return false;
    Value result = call->getResult(0);
    auto operand = [&](unsigned i) {
      return term(call.getOperands()[i], state);
    };
    // `Bool(scalar)` too: what `a and b` yields where `a` is false.
    if ((path.starts_with("std::builtin::bool::Bool::__mlir_bool__(") ||
         path.starts_with("std::builtin::bool::Bool::__bool__(") ||
         path.starts_with(
             "std::builtin::bool::Bool::__init__(!kgen.scalar<bool>)")) &&
        call.getNumOperands() == 1 && sortOfTerm(operand(0)).isBool) {
      values[result] = operand(0);
      return true;
    }
    // `Bool`'s operators (`not x` is `__invert__`).
    if (path.starts_with("std::builtin::bool::Bool::__") &&
        sortOf(result.getType()).isBool) {
      StringRef method = path.drop_front(strlen("std::builtin::bool::Bool::"))
                             .take_until([](char c) { return c == '('; });
      static const std::pair<const char *, const char *> binary[] = {
          {"__and__", "and"},
          {"__or__", "or"},
          {"__xor__", "xor"},
          {"__eq__", "="}};
      if (call.getNumOperands() == 1 && method == "__invert__") {
        values[result] = define({true, 1, false}, "(not " + operand(0) + ")");
        return true;
      }
      if (call.getNumOperands() == 2) {
        for (auto &[m, smt] : binary)
          if (method == m) {
            values[result] = define({true, 1, false},
                                    "(" + std::string(smt) + " " + operand(0) +
                                        " " + operand(1) + ")");
            return true;
          }
        if (method == "__ne__") {
          values[result] =
              define({true, 1, false},
                     "(not (= " + operand(0) + " " + operand(1) + "))");
          return true;
        }
      }
    }
    // `len(xs)`, or a collection's `__len__` called directly (a list
    // pattern, `var [a, *rest] = xs`, reads `xs.__len__()`).
    if ((path.starts_with("std::builtin::len::len[") ||
         path.starts_with("std::collections::list::List::__len__(") ||
         path.starts_with("std::collections::span::Span::__len__(") ||
         path.starts_with("std::collections::array::Array::__len__(") ||
         path.starts_with("std::collections::deque::Deque::__len__(")) &&
        call.getNumOperands() == 1) {
      // An `Array`'s length is its size parameter, in its type (an
      // expression in the parameters of the function the place is in).
      if (std::optional<Loc> loc = placeOf(call.getOperands()[0]);
          loc && loc->path.empty())
        if (MaybeTerm n = arrayLength(*loc)) {
          values[result] = *n;
          return true;
        }
      Value xs = call.getOperands()[0];
      // An allocation's length is its layout's; a list's whose storage
      // is tracked (in its own methods) is its `_len` field, which its
      // `__len__` returns.
      if (MaybeTerm n = fieldLength(xs, state)) {
        values[result] = *n;
        return true;
      }
      // A register-passable collection (`len(self._layout)` in the
      // stdlib) is passed by value.
      values[result] =
          define({false, 64, true},
                 lenOf(isa<LIT::RefType>(xs.getType()) ? valueThrough(xs, state)
                                                       : term(xs, state)));
      return true;
    }
    // `List.capacity()`: the length of its storage.
    if (path.starts_with("std::collections::list::List::capacity(") &&
        call.getNumOperands() == 1 &&
        isa<LIT::RefType>(call.getOperands()[0].getType())) {
      if (std::optional<Loc> loc = placeOf(call.getOperands()[0])) {
        values[result] =
            load(Loc{loc->root, loc->path + "/_storage/_layout/_length"}, state,
                 Sort{false, 64, true});
        return true;
      }
    }
    if (evalRange(call, name, state))
      return true;
    if (evalOptional(call, name, state))
      return true;
    // `ImmSpan(span)`, the implicit cast of a span to one over an immutable
    // origin (`__init__[...](::Span[...])`, with the origin's parameters):
    // the same span.
    if (path.starts_with("std::collections::span::Span::__init__") &&
        path.contains("](::Span[") && call.getNumOperands() == 1 &&
        call->getNumResults() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType()) &&
        sortOf(result.getType()).width == 64) {
      std::string value = term(call.getOperands()[0], state);
      if (!sortOfTerm(value).isBool && sortOfTerm(value).width == 64) {
        values[result] = value;
        return true;
      }
    }
    // `Span(list)`: a span of the list's length over its storage (which
    // the constructor reads, and does not write).
    if (path.starts_with("std::collections::span::Span::__init__[") &&
        path.contains("](::List[") &&
        call.getNumOperands() == 1 && call->getNumResults() == 1 &&
        isa<LIT::RefType>(call.getOperands()[0].getType())) {
      Value list = call.getOperands()[0];
      if (placeOf(list)) {
        std::string n = fieldLength(list, state)
                            .value_or(define({false, 64, true},
                                             lenOf(valueThrough(list, state))));
        std::string span = declare({false, 64, false}, "g");
        facts.push_back("(= " + lenOf(span) + " " + n + ")");
        fieldValues[{span, "/_len"}] = n;
        if (MaybeTerm data = trackedPointerOf(list, state))
          fieldValues[{span, "/_data"}] = *data;
        values[result] = span;
        return true;
      }
    }
    // `Span(unsafe_ptr=p, length=n)`: a span of `n` elements. The
    // constructor is `@always_inline("builtin")`, which admits no clause.
    if (path.starts_with(
            "std::collections::span::Span::__init__(unsafe_ptr:") &&
        call.getNumOperands() == 2 && call->getNumResults() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[1].getType())) {
      std::string n = term(call.getOperands()[1], state);
      if (!sortOfTerm(n).isBool && sortOfTerm(n).width == 64) {
        std::string span = declare({false, 64, false}, "g");
        facts.push_back("(= " + lenOf(span) + " " + n + ")");
        fieldValues[{span, "/_len"}] = n;
        if (!isa<LIT::RefType>(call.getOperands()[0].getType()))
          fieldValues[{span, "/_data"}] = term(call.getOperands()[0], state);
        values[result] = span;
        return true;
      }
    }
    // `s._unchecked_subspan(start=a, end=b)`: the elements from `a` to
    // `b` (to the end, when `end` is not given) of `s`, over the memory
    // `s` is over when that is tracked.
    if (path.starts_with("std::collections::span::Span::_unchecked_subspan(") &&
        call.getNumOperands() == 3 && call->getNumResults() == 1 &&
        !isa<LIT::RefType>(call.getOperands()[0].getType()) &&
        !isa<LIT::RefType>(call.getOperands()[1].getType())) {
      Sort i64{false, 64, true};
      std::string self = term(call.getOperands()[0], state);
      std::string start = term(call.getOperands()[1], state);
      std::optional<Loc> end = placeOf(call.getOperands()[2]);
      if (!end || sortOfTerm(start).isBool || sortOfTerm(start).width != 64)
        return false;
      std::string has =
          load(Loc{end->root, end->path + "/has"}, state, Sort{true, 1, false});
      std::string val = load(Loc{end->root, end->path + "/val"}, state, i64);
      std::string last =
          define(i64, "(ite " + has + " " + val + " " + lenOf(self) + ")");
      std::string span = declare({false, 64, false}, "g");
      std::string n = define(i64, "(bvsub " + last + " " + start + ")");
      facts.push_back("(= " + lenOf(span) + " " + n + ")");
      fieldValues[{span, "/_len"}] = n;
      if (MaybeTerm data = trackedPointerOf(call.getOperands()[0], state)) {
        Allocation at = pointerBases[*data];
        at.offset = define(i64, "(bvadd " + at.offset + " " + start + ")");
        std::string moved =
            define({false, 64, false}, "(bvadd " + *data + " " + start + ")");
        pointerBases[moved] = at;
        fieldValues[{span, "/_data"}] = moved;
      }
      values[result] = span;
      return true;
    }
    // A string's length in bytes: `len` of its value (`String` has no
    // `__len__` of its own); a literal's, from its type.
    if ((path.starts_with(
             "std::collections::string::string::String::byte_length(") ||
         path.starts_with("std::collections::string::string_span::StringSpan::"
                          "byte_length(")) &&
        call.getNumOperands() == 1) {
      Value self = call.getOperands()[0];
      std::string value = isa<LIT::RefType>(self.getType())
                              ? valueThrough(self, state)
                              : term(self, state);
      values[result] = define({false, 64, true}, lenOf(value));
      return true;
    }
    if (path.starts_with(
            "std::builtin::string_literal::StringLiteral::byte_length("))
      if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          symbol && boundParamValues(symbol).size() == 1)
        if (std::optional<int64_t> n =
                stringLength(resolveParam(boundParamValues(symbol)[0]))) {
          values[result] = bvConst(*n, 64);
          return true;
        }
    // `ord("a")` of a literal: its code point, a constant (the function's
    // clause can only bound it).
    if (path.starts_with("std::collections::string::string::ord[!kgen.string]("
                         "::StringLiteral["))
      if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          symbol && boundParamValues(symbol).size() == 1 &&
          sortOf(result.getType()).width == 64)
        if (std::optional<uint32_t> code =
                onlyCodepoint(resolveParam(boundParamValues(symbol)[0]))) {
          values[result] = bvConst(*code, 64);
          return true;
        }
    // `index(x)` of an `Int` (passed by reference): `x`; of an
    // `IntLiteral`: its value, in its type.
    if (path.starts_with("std::builtin::int::index[") &&
        call.getNumOperands() == 1 &&
        isa<LIT::RefType>(call.getOperands()[0].getType()))
      if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          symbol && boundParamValues(symbol).size() == 1) {
        TypedAttr type = resolveParam(boundParamValues(symbol)[0]);
        if (isIntType(type)) {
          values[result] = valueThrough(call.getOperands()[0], state);
          return true;
        }
        if (std::optional<int64_t> v = intLiteralType(type)) {
          values[result] = bvConst(*v, 64);
          return true;
        }
      }
    // `index(items[k])` of a pack that is a parameter: `pidx(items, k)`.
    if (path.starts_with("std::builtin::int::index[") &&
        call.getNumOperands() == 1 && sortOf(result.getType()).width == 64 &&
        !sortOf(result.getType()).isBool) {
      Value element = call.getOperands()[0];
      while (auto rebind = element.getDefiningOp<RebindOp>())
        element = rebind->getOperand(0);
      if (auto it = packElements.find(element); it != packElements.end()) {
        values[result] = define(Sort{false, 64, true},
                                packIndex(it->second.first, it->second.second));
        return true;
      }
    }
    // `items[k]` of such a pack (the last parameter is `k`): noted for
    // `index`; the element itself is unknown.
    if (path.starts_with(
            "std::builtin::variadics::VariadicPack::__getitem_param__[") &&
        call.getNumOperands() == 1 &&
        isa<LIT::RefType>(call.getOperands()[0].getType()))
      if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          symbol && !boundParamValues(symbol).empty()) {
        std::string pack = valueThrough(call.getOperands()[0], state);
        std::string k =
            paramTerm(boundParamValues(symbol).back(), Sort{false, 64, true});
        if (!packRefs.count(pack) && !sortOfTerm(pack).isBool &&
            sortOfTerm(pack).width == 64 && !sortOfTerm(k).isBool &&
            sortOfTerm(k).width == 64)
          packElements[result] = {pack, k};
      }
    // `Int(literal)`: the literal's value.
    if (path.starts_with("std::simd::SIMD::__init__[!pop.int_literal](") &&
        call.getNumOperands() == 1) {
      values[result] = term(call.getOperands()[0], state);
      return true;
    }
    // The pack of a heterogeneous variadic call (a tuple literal): the
    // references it is built from (`lit.ref.pack.create`).
    if (path.starts_with("std::builtin::variadics::VariadicPack::__init__(") &&
        call.getNumOperands() == 1)
      if (Operation *create = call.getOperands()[0].getDefiningOp();
          create && create->getName().getStringRef() == "lit.ref.pack.create") {
        std::string pack = declare({false, 64, false}, "g");
        packRefs[pack] = SmallVector<Value>(create->getOperands());
        values[result] = pack;
        return true;
      }
    // The pack of a variadic call (`[1, 2, 3]`): as long as the array of
    // references it is built from (`array<3, ...>`).
    if ((path.starts_with("std::builtin::variadics::VariadicList::__init__[") ||
         path.starts_with(
             "std::builtin::variadics::VariadicListMem::__init__[")) &&
        call.getNumOperands() == 1) {
      static llvm::Regex arrayRe("array<([0-9]+),");
      SmallVector<StringRef> m;
      std::string type = printed(call.getOperands()[0].getType());
      int64_t n;
      if (arrayRe.match(type, &m) && !m[1].getAsInteger(10, n)) {
        std::string pack = declare({false, 64, false}, "g");
        facts.push_back("(= " + lenOf(pack) + " " + bvConst(n, 64) + ")");
        values[result] = pack;
        // The references the pack holds, from the array stored into the
        // variable it is built from (`pop.array.create [%a, %b]`).
        if (std::optional<Loc> array = placeOf(call.getOperands()[0]);
            array && array->path.empty())
          for (Operation *user : array->root.getUsers())
            if (auto store = dyn_cast<LIT::RefStoreOp>(user);
                store && store->getOperand(1) == array->root)
              if (Operation *create = store->getOperand(0).getDefiningOp();
                  create &&
                  create->getName().getStringRef() == "pop.array.create" &&
                  create->getNumOperands() == (unsigned)n)
                packRefs[pack] = SmallVector<Value>(create->getOperands());
        return true;
      }
    }
    // `_allocated(p)`, `_initialized(p, lo, hi)`, `_uninitialized(p, lo,
    // hi)`: the state of memory this function allocated or tracks as a
    // declared argument; of any other pointer nothing is known, which is
    // stated as holding (as the other defaults take it).
    if (path.starts_with("std::builtin::_verification::_allocated[") &&
        call.getNumOperands() == 1) {
      std::optional<Allocation> a = allocationOf(call.getOperands()[0], state);
      values[result] = a ? aliveOf(*a, state) : "true";
      return true;
    }
    if ((path.starts_with("std::builtin::_verification::_initialized[") ||
         path.starts_with("std::builtin::_verification::_uninitialized[")) &&
        call.getNumOperands() == 3) {
      std::optional<Allocation> a = allocationOf(call.getOperands()[0], state);
      std::string lo = operand(1), hi = operand(2);
      if (!a || !a->storage.empty() || sortOfTerm(lo).isBool ||
          sortOfTerm(lo).width != 64 || sortOfTerm(hi).isBool ||
          sortOfTerm(hi).width != 64) {
        values[result] = "true";
        return true;
      }
      if (rangeSink) {
        Sort i64{false, 64, true};
        rangeSink->push_back(
            {a->base, define(i64, "(bvadd " + a->offset + " " + lo + ")"),
             define(i64, "(bvadd " + a->offset + " " + hi + ")")});
      }
      values[result] = initializedWindow(
          *a, lo, hi, path.contains("::_uninitialized["), state);
      return true;
    }
    if (path.starts_with("std::builtin::_verification::_same_elements[") &&
        call.getNumOperands() == 3) {
      values[result] = sameElements(term(call.getOperands()[0], state),
                                    term(call.getOperands()[1], state),
                                    term(call.getOperands()[2], state), state);
      return true;
    }
    if (path.starts_with("std::builtin::_verification::_elements_kept[") &&
        call.getNumOperands() == 2) {
      values[result] = elementsKept(call.getOperands()[0], state,
                                    term(call.getOperands()[1], state));
      return true;
    }
    if (path.starts_with("std::builtin::_verification::_has_key[") &&
        call.getNumOperands() == 2) {
      values[result] =
          hasKey(call.getOperands()[0], call.getOperands()[1], state);
      return true;
    }
    if (path.starts_with("std::builtin::_verification::_other_keys_kept[") &&
        call.getNumOperands() == 2) {
      values[result] =
          otherKeysKept(call.getOperands()[0], call.getOperands()[1], state);
      return true;
    }
    if (path.starts_with("std::builtin::_verification::_element_is[") &&
        call.getNumOperands() == 3) {
      values[result] =
          elementIs(call.getOperands()[0], state,
                    term(call.getOperands()[1], state), call.getOperands()[2]);
      return true;
    }
    // `check_list_length(xs, n, exact)` (a list pattern, `var [a, *rest] =
    // xs`): raises unless `xs` has `n` elements, at least `n` when not
    // `exact`. Its result is the raised flag.
    if (path.starts_with("std::builtin::_stubs::check_list_length[") &&
        call.getNumOperands() == 5 && sortOf(result.getType()).isBool &&
        isa<LIT::RefType>(call.getOperands()[0].getType())) {
      std::string list = valueThrough(call.getOperands()[0], state);
      std::string n = operand(1), exact = operand(2);
      if (sortOfTerm(list).isBool || sortOfTerm(list).width != 64 ||
          sortOfTerm(n).isBool || sortOfTerm(n).width != 64 ||
          !sortOfTerm(exact).isBool)
        return false;
      std::string len = lenOf(list);
      values[result] =
          define({true, 1, false}, "(not (ite " + exact + " (= " + len + " " +
                                       n + ") (bvsge " + len + " " + n + ")))");
      return true;
    }
    // An integer conversion (`Int(u8)`, `UInt8(i)`): extended by the
    // source's signedness, or truncated, as integer `cast` does.
    // The parameters resolved: in a callee's clause they may name its own
    // (`Int(offset)` for an `offset: Scalar` of any dtype).
    // The dtype such a parameter names. Not one that occurs in an
    // expression still to be evaluated (`_get_index_type[Layout[...]](a)`
    // names `index` in the layout's type, and gives `int32`).
    auto conversionSort = [](StringRef dtype) -> std::optional<Sort> {
      if (std::optional<Sort> index = layoutIndexType(dtype))
        return index;
      if (dtype.contains("#kgen.param."))
        return std::nullopt;
      return dtypeSort(dtype);
    };
    auto resolved = [&](size_t i) {
      auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
      return symbol && i < boundParamValues(symbol).size()
                 ? printed(resolveDeep(boundParamValues(symbol)[i]))
                 : name.params[i];
    };
    // The source's type; where it is not known (a tensor's index type),
    // the one its value is modelled with.
    auto sourceSort = [&]() -> std::optional<Sort> {
      if (std::optional<Sort> from = conversionSort(resolved(2)))
        return from;
      if (call.getNumOperands() != 1 || sortOfTerm(operand(0)).isBool)
        return std::nullopt;
      return sortOfTerm(operand(0));
    };
    if (path.starts_with("std::simd::SIMD::__init__[::DType](::SIMD[") &&
        call.getNumOperands() == 1 && name.params.size() == 3 &&
        isWidthOne(resolved(1)))
      if (std::optional<Sort> to = conversionSort(resolved(0)),
          from = sourceSort();
          to && from && sortOfTerm(operand(0)).width == from->width &&
          !sortOfTerm(operand(0)).isBool) {
        std::string v = operand(0);
        checkConversion(call, v, *from, *to, state);
        // A type known only through an alias or the layout's choice of
        // index type, which the result's own type does not show (it is
        // modelled as 64-bit): checked, and its value left unknown.
        if (Sort declared = sortOf(result.getType());
            declared.isBool || declared.width != to->width)
          return false;
        std::string w;
        if (to->width > from->width)
          w = "((_ " + std::string(from->isSigned ? "sign" : "zero") +
              "_extend " + std::to_string(to->width - from->width) + ") " + v +
              ")";
        else if (to->width < from->width)
          w = "((_ extract " + std::to_string(to->width - 1) + " 0) " + v + ")";
        else
          w = v;
        values[result] = define(*to, w);
        return true;
      }
    // To a type that is not known here.
    if (path.starts_with("std::simd::SIMD::__init__[::DType](::SIMD[") &&
        call.getNumOperands() == 1 && name.params.size() == 3 &&
        !conversionSort(resolved(0)))
      if (std::optional<Sort> from = sourceSort();
          from && !sortOfTerm(operand(0)).isBool &&
          sortOfTerm(operand(0)).width == from->width)
        parametricConversion(call, operand(0), *from, resolved(0), state);
    if (!path.starts_with("std::simd::SIMD::__") || name.params.size() < 2)
      return false;
    std::optional<Sort> sort = dtypeSort(name.params[0]);
    // A dtype that is the enclosing function's parameter (`Scalar[a.dtype]`
    // in a helper evaluated at its call): what the call binds it to.
    std::string boundDtype;
    if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
        !sort && symbol && !boundParamValues(symbol).empty()) {
      boundDtype = printed(resolveParam(boundParamValues(symbol)[0]));
      sort = dtypeSort(boundDtype);
      // The operands were given their sorts where the dtype was not known.
      for (Value v : call.getOperands()) {
        if (!sort)
          break;
        if (isa<LIT::RefType>(v.getType())) {
          sort.reset();
          break;
        }
        Sort got = sortOfTerm(term(v, state));
        if (got.isBool != sort->isBool ||
            (!got.isBool && got.width != sort->width))
          sort.reset();
      }
    }
    if (!sort || !isWidthOne(name.params[1]))
      return false;
    StringRef method = path.drop_front(strlen("std::simd::SIMD::"));
    method = method.take_until([](char c) { return c == '('; });
    static const std::pair<const char *, const char *> binary[] = {
        {"__add__", "bvadd"}, {"__sub__", "bvsub"}, {"__mul__", "bvmul"},
        {"__and__", "bvand"}, {"__or__", "bvor"},   {"__xor__", "bvxor"},
    };
    bool s = sort->isSigned;
    const std::pair<const char *, const char *> compare[] = {
        {"__lt__", s ? "bvslt" : "bvult"}, {"__le__", s ? "bvsle" : "bvule"},
        {"__gt__", s ? "bvsgt" : "bvugt"}, {"__ge__", s ? "bvsge" : "bvuge"},
    };
    if (call.getNumOperands() == 2) {
      for (auto &[m, smt] : binary) {
        if (method == m) {
          values[result] = define(*sort, "(" + std::string(smt) + " " +
                                             operand(0) + " " + operand(1) +
                                             ")");
          return true;
        }
        // In-place: `x += y` writes `x + y` through the reference `x`.
        if (method == ("__i" + StringRef(m).drop_front(2)).str()) {
          std::optional<Loc> loc = placeOf(call.getOperands()[0]);
          if (!loc)
            return false;
          std::string old = load(*loc, state, *sort);
          store(*loc, state,
                define(*sort, "(" + std::string(smt) + " " + old + " " +
                                  operand(1) + ")"));
          values[result] = declare(sortOf(result.getType()));
          return true;
        }
      }
      for (auto &[m, smt] : compare)
        if (method == m) {
          values[result] =
              define({true, 1, false}, "(" + std::string(smt) + " " +
                                           operand(0) + " " + operand(1) + ")");
          noteCondition(values[result]);
          return true;
        }
      if (method == "__eq__" || method == "__ne__") {
        std::string eq = "(= " + operand(0) + " " + operand(1) + ")";
        values[result] = define({true, 1, false},
                                method == "__eq__" ? eq : "(not " + eq + ")");
        return true;
      }
    }
    if (call.getNumOperands() == 2 &&
        (method == "__floordiv__" || method == "__mod__")) {
      checkDivisor(call, operand(1), state);
      values[result] = define(*sort, floorDivision(method == "__mod__", *sort,
                                                   operand(0), operand(1)));
      return true;
    }
    if (call.getNumOperands() == 2 && method == "__ceildiv__") {
      checkDivisor(call, operand(1), state);
      values[result] =
          define(*sort, ceilDivision(*sort, operand(0), operand(1)));
      return true;
    }
    // In place (`x //= y`): not modelled, but its divisor is checked.
    if (call.getNumOperands() == 2 &&
        (method == "__ifloordiv__" || method == "__imod__"))
      checkDivisor(call, operand(1), state);
    if (call.getNumOperands() == 1 && method == "__neg__") {
      values[result] = define(*sort, "(bvneg " + operand(0) + ")");
      return true;
    }
    if (call.getNumOperands() == 1 && method == "__invert__" &&
        !sort->isBool) {
      values[result] = define(*sort, "(bvnot " + operand(0) + ")");
      return true;
    }
    if (call.getNumOperands() == 2 && !sort->isBool &&
        (method == "__lshift__" || method == "__rshift__")) {
      values[result] =
          shiftTerm(method == "__lshift__", *sort, operand(0), operand(1));
      return true;
    }
    return false;
  }

  /// A parameter value with the callee parameters it names replaced by the
  /// values their calls bind, as far as they are known.
  TypedAttr resolveParam(TypedAttr attr, ParamFrame **scope = nullptr) {
    // A type passed where a wider trait is expected: the type itself.
    attr = stripTypeViews(attr);
    // The frame the result's own parameter references belong to.
    if (scope)
      *scope = params;
    for (ParamFrame *frame = params; frame; frame = frame->parent) {
      attr = stripTypeViews(attr);
      auto ref = dyn_cast<ParamDeclRefAttr>(attr);
      if (!ref)
        break;
      if (frame->fill) {
        auto fill = std::move(frame->fill);
        frame->fill = nullptr;
        fill(*frame);
      }
      auto it = frame->values.find(ref.getName());
      if (it == frame->values.end()) {
        if (!frame->transparent)
          break;
        // Not a closure's own parameter: its caller's.
        if (scope)
          *scope = frame->parent;
        continue;
      }
      attr = it->second;
      if (scope)
        *scope = frame->parent;
    }
    return stripTypeViews(attr);
  }

  /// `resolveParam` also inside an expression, and through aliases: a
  /// dtype named by `comptime idx_type = dt`, or computed from parameters
  /// (`_get_index_type[LayoutType](address_space)`), as far as the frames
  /// give it.
  TypedAttr resolveDeep(TypedAttr attr, unsigned depth = 0) {
    if (depth > 8)
      return attr;
    using Replaced = std::optional<std::pair<Attribute, WalkResult>>;
    mlir::AttrTypeReplacer replacer;
    replacer.addReplacement([&](Attribute a) -> Replaced {
      if (auto sugar = dyn_cast<SugarAttr>(a))
        return std::make_pair(
            Attribute(resolveDeep(sugar.getCanonical(), depth + 1)),
            WalkResult::skip());
      auto ref = dyn_cast<ParamDeclRefAttr>(a);
      if (!ref)
        return std::nullopt;
      ParamFrame *scope = params;
      TypedAttr value = resolveParam(ref, &scope);
      if (value == ref)
        return std::make_pair(a, WalkResult::skip());
      // What a call binds names its caller's parameters.
      llvm::SaveAndRestore<ParamFrame *> saved(params, scope);
      return std::make_pair(Attribute(resolveDeep(value, depth + 1)),
                            WalkResult::skip());
    });
    auto result =
        dyn_cast_or_null<TypedAttr>(replacer.replace(Attribute(attr)));
    return result ? result : attr;
  }

  /// Whether a type parameter's value is `Int`.
  static bool isIntType(TypedAttr attr) {
    // Through aliases, and through a type given by a parameter expression
    // (`comptime for k in range(n)`: `k` is the range's `Element`, `Int`).
    for (int depth = 0; depth < 8; ++depth) {
      if (auto sugar = dyn_cast<SugarAttr>(attr)) {
        attr = sugar.getCanonical();
        continue;
      }
      auto type = dyn_cast<TypeParamAttr>(attr);
      if (!type)
        return false;
      if (auto param = dyn_cast<KGEN::ParamType>(type.getTypeValue())) {
        attr = param.getParam();
        continue;
      }
      return isInt(type.getTypeValue());
    }
    return false;
  }

  /// The value of an `IntLiteral` type parameter's literal.
  static std::optional<int64_t> intLiteralType(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    auto type = dyn_cast<TypeParamAttr>(attr);
    if (!type)
      return std::nullopt;
    static llvm::Regex literalRe(
        "^!lit.struct<@std::@builtin::@int_literal::@IntLiteral"
        "<:!pop.int_literal (-?[0-9]+)>>$");
    SmallVector<StringRef> m;
    int64_t v;
    if (!literalRe.match(printed(type.getTypeValue()), &m) ||
        m[1].getAsInteger(10, v))
      return std::nullopt;
    return v;
  }

  /// The code point of a `!kgen.string` parameter value that is one
  /// well-formed UTF-8 character.
  static std::optional<uint32_t> onlyCodepoint(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    auto str = dyn_cast<StringAttr>(attr);
    if (!str || str.getValue().empty())
      return std::nullopt;
    StringRef text = str.getValue();
    auto *begin = reinterpret_cast<const llvm::UTF8 *>(text.data());
    const llvm::UTF8 *at = begin;
    llvm::UTF32 code = 0;
    if (llvm::convertUTF8Sequence(&at, begin + text.size(), &code,
                                  llvm::strictConversion) !=
            llvm::conversionOK ||
        at != begin + text.size())
      return std::nullopt;
    return code;
  }

  /// The length in bytes of a `!kgen.string` parameter value.
  static std::optional<int64_t> stringLength(TypedAttr attr) {
    if (auto sugar = dyn_cast<SugarAttr>(attr))
      attr = sugar.getCanonical();
    if (auto str = dyn_cast<StringAttr>(attr))
      return str.getValue().size();
    return std::nullopt;
  }

  /// Whether `type` is `Int` (possibly through an alias).
  static bool isInt(Type type) {
    static llvm::Regex intRe("^!lit.struct<@std::@simd::@SIMD<:[^ ]* "
                             "\\{:dtype index\\}, :[^ ]* \\{1\\}>>$");
    return intRe.match(printed(type));
  }

  /// The length of the `Array` at `loc`, from its type.
  MaybeTerm arrayLength(const Loc &loc) {
    auto type = structTypeOf(placeType(loc));
    if (!type || type.getParamValues().size() != 2 ||
        printed(type.getSymbol()) != "@std::@collections::@array::@Array")
      return std::nullopt;
    TypedAttr size = type.getParamValues()[1];
    Sort sort = sortOf(size.getType());
    if (sort.isBool || sort.width != 64)
      return std::nullopt;
    ParamFrame *saved = params;
    params = frameOfPlace(loc);
    std::string n = paramTerm(size, sort);
    params = saved;
    // A count: an array of a negative length cannot be made.
    facts.push_back("(bvsge " + n + " " + bvConst(0, 64) + ")");
    return n;
  }

  /// Field `field` of the struct value `built`, which a modelled
  /// constructor made: it keeps it wherever the value is moved or copied.
  void setBuiltField(const std::string &built, const std::string &field,
                     const std::string &value) {
    fieldValues[{built, field}] = value;
    builtFields[{built, field}] = value;
  }

  /// Writes a struct value with known fields to `loc`: the struct itself is
  /// a fresh value, its fields the given terms.
  void storeFields(const Loc &loc, State &state,
                   ArrayRef<std::pair<std::string, std::string>> fields) {
    std::string built = declare({false, 64, false}, "g");
    store(loc, state, built);
    // The value keeps its fields wherever it is moved or copied to.
    for (auto &[field, value] : fields) {
      state.env[Loc{loc.root, loc.path + field}] = value;
      fieldValues[{built, field}] = value;
      builtFields[{built, field}] = value;
    }
  }

  /// `Optional` as the stdlib defines it: whether it holds a value (`/has`)
  /// and the value (`/val`); its constructors from a value, from `None` and
  /// by copy, `or_else` and `__bool__` (of an integer or Boolean), and
  /// `value()`, a reference to `/val` (of any type: `len(o.value())` of an
  /// `Optional[List[T]]` is the list's length). And
  /// `ContiguousSlice`'s constructor from two optional bounds, into its
  /// `start` and `end` fields. The results are out-result slots, the
  /// callee's last operand.
  bool evalOptional(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    const char *optional = "std::collections::optional::Optional::";
    const char *slice = "std::builtin::builtin_slice::ContiguousSlice::";
    const char *strided = "std::builtin::builtin_slice::StridedSlice::";
    bool isOptional = path.starts_with(optional);
    bool isSlice = path.starts_with(slice);
    bool isStrided = path.starts_with(strided);
    if (!isOptional && !isSlice && !isStrided)
      return false;
    StringRef method = path.drop_front(strlen(isOptional ? optional
                                              : isSlice  ? slice
                                                         : strided));
    ValueRange ops = call.getOperands();
    // An operand passed by value (an `Optional` that fits a register) has no
    // place: it gets one of its own, which holds it.
    auto place = [&](Value v) -> std::optional<Loc> {
      if (isa<LIT::RefType>(v.getType()))
        return placeOf(v);
      Loc held{v, ""};
      if (!state.env.count(held))
        store(held, state, term(v, state), v);
      return held;
    };
    Sort flag{true, 1, false};
    // The element sort, from `Optional[Int]`'s parameter.
    Sort valueSort{false, 64, true};
    if (!name.params.empty())
      if (std::optional<Sort> sort = dtypeSort(name.params[0]))
        valueSort = *sort;
    auto has = [&](const Loc &opt) {
      return load(Loc{opt.root, opt.path + "/has"}, state, flag);
    };
    auto val = [&](const Loc &opt) {
      return load(Loc{opt.root, opt.path + "/val"}, state, valueSort);
    };
    if (isSlice) {
      if (!method.starts_with("__init__(::Optional") || ops.size() < 3)
        return false;
      std::optional<Loc> start = place(ops[0]), end = place(ops[1]),
                         out = place(ops.back());
      if (!start || !end || !out)
        return false;
      storeFields(*out, state,
                  {{"/start/has", has(*start)}, {"/start/val", val(*start)},
                   {"/end/has", has(*end)}, {"/end/val", val(*end)}});
      setResultsUnknown(call);
      return true;
    }
    // `StridedSlice(start, end, stride)`: its inner `Slice`'s fields, with a
    // step that is always present.
    if (isStrided) {
      if (!method.starts_with("__init__(::Optional") || ops.size() < 4)
        return false;
      std::optional<Loc> start = place(ops[0]), end = place(ops[1]),
                         out = place(ops.back());
      if (!start || !end || !out || sortOf(ops[2].getType()).width != 64 ||
          sortOf(ops[2].getType()).isBool)
        return false;
      storeFields(*out, state,
                  {{"/_inner/start/has", has(*start)},
                   {"/_inner/start/val", val(*start)},
                   {"/_inner/end/has", has(*end)},
                   {"/_inner/end/val", val(*end)},
                   {"/_inner/step/has", "true"},
                   {"/_inner/step/val", term(ops[2], state)}});
      setResultsUnknown(call);
      return true;
    }
    if (method.starts_with("__bool__(") && ops.size() == 1 &&
        call->getNumResults() == 1) {
      std::optional<Loc> self = place(ops[0]);
      if (!self)
        return false;
      values[call->getResult(0)] = has(*self);
      return true;
    }
    // `not o`, `o is None`, `o is not None`, `o == None`, `o != None`.
    if (call->getNumResults() == 1 &&
        ((method.starts_with("__invert__(") && ops.size() == 1) ||
         ((method.starts_with("__is__(") || method.starts_with("__isnot__(") ||
           method.starts_with("__eq__(") || method.starts_with("__ne__(")) &&
          ops.size() == 2 &&
          StringRef(printed(ops[1].getType())).contains("NoneType")))) {
      std::optional<Loc> self = place(ops[0]);
      if (!self)
        return false;
      bool present =
          method.starts_with("__isnot__(") || method.starts_with("__ne__(");
      values[call->getResult(0)] =
          present ? has(*self) : define(flag, "(not " + has(*self) + ")");
      return true;
    }
    if ((method.starts_with("value[") || method.starts_with("value(")) &&
        ops.size() == 1 && call->getNumResults() == 1 &&
        isa<LIT::RefType>(call->getResult(0).getType())) {
      std::optional<Loc> self = place(ops[0]);
      if (!self)
        return false;
      Value result = call->getResult(0);
      values[result] = declare({false, 64, false}, "g");
      derivedPlaces[result] = Loc{self->root, self->path + "/val"};
      return true;
    }
    if (ops.size() < 2)
      return false;
    std::optional<Loc> out = place(ops.back());
    if (!out)
      return false;
    if (method.starts_with("__init__(None)")) {
      storeFields(*out, state, {{"/has", "false"}});
    } else if (method.starts_with("__init__[") &&
               method.contains("](init_with:")) {
      // Built in place by a closure: a value is held, whatever it is. The
      // closure (not walked) writes what it captures mutably.
      havocCaptures(call, state, confinedWrites(call));
      storeFields(*out, state, {{"/has", "true"}});
    } else if (method.starts_with("copied[") || method.starts_with("map[")) {
      // A copy of the pointee, or the mapper's result: held exactly when
      // `self` holds a value.
      std::optional<Loc> src = place(ops[0]);
      if (!src)
        return false;
      havocCaptures(call, state, confinedWrites(call));
      storeFields(*out, state, {{"/has", has(*src)}});
    } else if (method.starts_with("__init__(copy:") ||
               method.starts_with("copy(")) {
      std::optional<Loc> src = place(ops[0]);
      if (!src)
        return false;
      storeFields(*out, state, {{"/has", has(*src)}, {"/val", val(*src)}});
    } else if (method.starts_with("take(") && ops.size() == 2) {
      // The value moves out: the `Optional` is empty afterwards.
      std::optional<Loc> self = place(ops[0]);
      if (!self)
        return false;
      store(*out, state, val(*self));
      storeFields(*self, state, {{"/has", "false"}});
    } else if (method.starts_with("__init__($0$)")) {
      std::optional<Loc> value = place(ops[0]);
      if (!value)
        return false;
      // A value that is not a scalar (a list) is stored as its own place's
      // value, so that what is known of it (its length) carries over.
      Sort sort = !name.params.empty() && !dtypeSort(name.params[0])
                      ? sortOf(placeType(*value))
                      : valueSort;
      storeFields(*out, state,
                  {{"/has", "true"}, {"/val", load(*value, state, sort)}});
    } else if (method.starts_with("or_else(") && ops.size() == 3) {
      std::optional<Loc> self = place(ops[0]), fallback = place(ops[1]);
      if (!self || !fallback)
        return false;
      store(*out, state,
            define(valueSort, "(ite " + has(*self) + " " + val(*self) + " " +
                                  load(*fallback, state, valueSort) + ")"));
    } else {
      return false;
    }
    setResultsUnknown(call);
    return true;
  }

  /// `range(end)` and `range(start, end)` over an integer dtype, and their
  /// iterators' `__iter__` and `__next__`, as the stdlib defines them: the
  /// range holds a current value and an end (`max(end, 0)`, `max(start,
  /// end)`); `__next__` raises when they are equal, and otherwise returns the
  /// current value and increments it. The fields are named `/curr` and
  /// `/end` here.
  bool evalRange(LIT::CallOp call, const CalleeName &name, State &state) {
    StringRef path = name.path;
    Value result = call->getResult(0);
    auto max = [&](Sort sort, StringRef a, StringRef b) {
      std::string lt = sort.isSigned ? "bvslt" : "bvult";
      return define(sort, ("(ite (" + lt + " " + a + " " + b + ") " + b +
                           " " + a + ")")
                              .str());
    };
    if (path.starts_with("std::builtin::range::range[::DType](")) {
      if (name.params.empty())
        return false;
      std::optional<Sort> sort = dtypeSort(name.params[0]);
      if (!sort)
        return false;
      std::map<std::string, std::string> fields;
      if (call.getNumOperands() == 1) {
        fields["/curr"] = bvConst(0, sort->width);
        fields["/end"] =
            max(*sort, term(call.getOperands()[0], state), bvConst(0, sort->width));
      } else if (call.getNumOperands() == 2) {
        std::string start = term(call.getOperands()[0], state);
        fields["/curr"] = start;
        fields["/end"] = max(*sort, start, term(call.getOperands()[1], state));
      } else if (call.getNumOperands() == 3 && sort->width == 64 &&
                 sort->isSigned) {
        // `range(start, end, step)`, a forward `_StridedRange`: a zero step
        // makes it the empty range from 0 with step 1.
        std::string step = term(call.getOperands()[2], state);
        std::string zero = bvConst(0, 64);
        std::string degenerate =
            define({true, 1, false}, "(= " + step + " " + zero + ")");
        auto unless = [&](const std::string &v, const std::string &other) {
          return define(*sort,
                        "(ite " + degenerate + " " + other + " " + v + ")");
        };
        fields["/start"] = unless(term(call.getOperands()[0], state), zero);
        fields["/end"] = unless(term(call.getOperands()[1], state), zero);
        fields["/step"] = unless(step, bvConst(1, 64));
        fields["/idx"] = zero;
      } else {
        return false;
      }
      values[result] = declare({false, 64, false}, "g");
      records[result] = std::move(fields);
      return true;
    }
    bool zero = path.starts_with("std::builtin::range::_ZeroStartingRange::");
    bool sequential = path.starts_with("std::builtin::range::_SequentialRange::");
    if (!zero && !sequential)
      return false;
    // The method name follows the struct's (and may itself contain `::` in
    // its mangled signature).
    StringRef method = path.drop_front(
        strlen(zero ? "std::builtin::range::_ZeroStartingRange::"
                    : "std::builtin::range::_SequentialRange::"));
    if (name.params.empty())
      return false;
    std::optional<Sort> sort = dtypeSort(name.params[0]);
    if (!sort || call.getNumOperands() < 1)
      return false;
    std::optional<Loc> self = placeOf(call.getOperands()[0]);
    if (!self)
      return false;
    Loc curr{self->root, self->path + "/curr"}, end{self->root, self->path + "/end"};
    if (method.starts_with("__iter__") && call.getNumOperands() == 1) {
      values[result] = declare({false, 64, false}, "g");
      records[result] = {{"/curr", load(curr, state, *sort)},
                         {"/end", load(end, state, *sort)}};
      return true;
    }
    if (method.starts_with("__next__") && call.getNumOperands() == 3) {
      std::optional<Loc> error = placeOf(call.getOperands()[1]);
      std::optional<Loc> out = placeOf(call.getOperands()[2]);
      if (!error || !out)
        return false;
      std::string c = load(curr, state, *sort);
      std::string e = load(end, state, *sort);
      std::string raised = define({true, 1, false}, "(= " + c + " " + e + ")");
      noteCondition(raised);
      store(curr, state,
            define(*sort, "(ite " + raised + " " + c + " (bvadd " + c + " " +
                              bvConst(1, sort->width) + "))"));
      // `store` makes the range itself unknown, not its other field.
      state.env[end] = e;
      store(*out, state, c);
      havoc(*error, state, placeType(*error));
      values[result] = raised;
      return true;
    }
    return false;
  }

  /// The forward `_StridedRange` over `Int` (`range(start, end, step)`), its
  /// `__iter__` and `__next__` as the stdlib defines them: `__next__` raises
  /// once a step has wrapped (`/idx`) or the cursor (`/start`) has reached
  /// the end in the step's direction, and otherwise returns the cursor and
  /// advances it by the step.
  bool evalStridedRange(LIT::CallOp call, const CalleeName &name,
                        State &state) {
    StringRef path = name.path;
    const char *strided = "std::builtin::range::_StridedRange::";
    std::optional<Sort> dtype = dtypeSort(name.params[0]);
    if (!dtype || dtype->isBool || dtype->width != 64 || !dtype->isSigned ||
        !StringRef(name.params[1]).contains("= true") ||
        call.getNumOperands() < 1)
      return false;
    Sort sort = *dtype;
    StringRef method = path.drop_front(strlen(strided));
    std::optional<Loc> self = placeOf(call.getOperands()[0]);
    if (!self)
      return false;
    Loc start{self->root, self->path + "/start"},
        end{self->root, self->path + "/end"},
        step{self->root, self->path + "/step"},
        idx{self->root, self->path + "/idx"};
    if (method.starts_with("__iter__") && call.getNumOperands() == 1 &&
        call->getNumResults() == 1) {
      Value result = call->getResult(0);
      values[result] = declare({false, 64, false}, "g");
      records[result] = {{"/start", load(start, state, sort)},
                         {"/end", load(end, state, sort)},
                         {"/step", load(step, state, sort)},
                         {"/idx", load(idx, state, sort)}};
      return true;
    }
    if (method.starts_with("__next__") && call.getNumOperands() == 3 &&
        call->getNumResults() == 1) {
      std::optional<Loc> error = placeOf(call.getOperands()[1]);
      std::optional<Loc> out = placeOf(call.getOperands()[2]);
      if (!error || !out)
        return false;
      std::string s = load(start, state, sort), e = load(end, state, sort),
                  st = load(step, state, sort), i = load(idx, state, sort);
      std::string zero = bvConst(0, 64);
      std::string raised =
          define({true, 1, false}, "(or (not (= " + i + " " + zero +
                                       ")) (ite (bvsgt " + st + " " + zero +
                                       ") (bvsge " + s + " " + e + ") (bvsge " +
                                       e + " " + s + ")))");
      noteCondition(raised);
      std::string next = "(bvadd " + s + " " + st + ")";
      std::string wrapped = "(xor (bvslt " + next + " " + s + ") (bvslt " + st +
                            " " + zero + "))";
      std::string newStart =
          define(sort, "(ite " + raised + " " + s + " " + next + ")");
      std::string newIdx =
          define(sort, "(ite " + raised + " " + i + " (ite " + wrapped + " " +
                           bvConst(1, 64) + " " + zero + "))");
      store(start, state, newStart);
      store(idx, state, newIdx);
      // `store` makes the range itself unknown, not its other fields.
      state.env[start] = newStart;
      state.env[idx] = newIdx;
      state.env[end] = e;
      state.env[step] = st;
      store(*out, state, s);
      havoc(*error, state, placeType(*error));
      values[call->getResult(0)] = raised;
      return true;
    }
    return false;
  }

  /// `reversed(range(...))` over `Int`, and the reversed iterator's
  /// `__iter__` and `__next__`. The stdlib walks from `end - 1` down to the
  /// range's start, inclusive, flagging exhaustion; this models the same
  /// sequence mirrored from the forward range, with an exclusive cursor
  /// (`/curr`, starting at the forward range's end) and the lower bound
  /// (`/end`, its start): `__next__` raises when they are equal, and
  /// otherwise decrements the cursor and returns it.
  bool evalReversedRange(LIT::CallOp call, const CalleeName &name,
                         State &state) {
    StringRef path = name.path;
    Sort sort{false, 64, true};
    if (path.starts_with(
            "std::builtin::reversed::reversed[::ReversibleRange")) {
      StringRef type = name.params.empty() ? "" : StringRef(name.params[0]);
      if (call.getNumOperands() != 2 || name.params.size() != 1 ||
          !(type.contains("@std::@builtin::@range::@_ZeroStartingRange<") ||
            type.contains("@std::@builtin::@range::@_SequentialRange<")) ||
          !type.contains("{:dtype index}>"))
        return false;
      std::optional<Loc> range = placeOf(call.getOperands()[0]);
      std::optional<Loc> out = placeOf(call.getOperands()[1]);
      if (!range || !out)
        return false;
      std::string start =
          load(Loc{range->root, range->path + "/curr"}, state, sort);
      std::string end =
          load(Loc{range->root, range->path + "/end"}, state, sort);
      storeFields(*out, state, {{"/curr", end}, {"/end", start}});
      setResultsUnknown(call);
      return true;
    }
    const char *strided = "std::builtin::range::_StridedRange::";
    if (!path.starts_with(strided) || name.params.size() < 2)
      return false;
    if (evalStridedRange(call, name, state))
      return true;
    std::optional<Sort> dtype = dtypeSort(name.params[0]);
    if (!dtype || dtype->isBool || dtype->width != 64 || !dtype->isSigned ||
        !StringRef(name.params[1]).contains("= false") ||
        call.getNumOperands() < 1)
      return false;
    StringRef method = path.drop_front(strlen(strided));
    std::optional<Loc> self = placeOf(call.getOperands()[0]);
    if (!self)
      return false;
    Loc curr{self->root, self->path + "/curr"},
        end{self->root, self->path + "/end"};
    if (method.starts_with("__iter__") && call.getNumOperands() == 1 &&
        call->getNumResults() == 1) {
      Value result = call->getResult(0);
      values[result] = declare({false, 64, false}, "g");
      records[result] = {{"/curr", load(curr, state, sort)},
                         {"/end", load(end, state, sort)}};
      return true;
    }
    if (method.starts_with("__next__") && call.getNumOperands() == 3 &&
        call->getNumResults() == 1) {
      std::optional<Loc> error = placeOf(call.getOperands()[1]);
      std::optional<Loc> out = placeOf(call.getOperands()[2]);
      if (!error || !out)
        return false;
      std::string c = load(curr, state, sort);
      std::string e = load(end, state, sort);
      std::string raised = define({true, 1, false}, "(= " + c + " " + e + ")");
      noteCondition(raised);
      std::string next =
          define(sort, "(ite " + raised + " " + c + " (bvsub " + c + " " +
                           bvConst(1, sort.width) + "))");
      store(curr, state, next);
      // `store` makes the range itself unknown, not its other field.
      state.env[end] = e;
      store(*out, state, next);
      havoc(*error, state, placeType(*error));
      values[call->getResult(0)] = raised;
      return true;
    }
    return false;
  }

  /// The condition of a contract region (`kgen.requires` or `kgen.ensures`)
  /// of `callee` (the function itself when `callee` is null), with its block
  /// arguments bound to the caller's `operands` (the function's own arguments
  /// when empty) in `state`. `kgen.old` inside it is evaluated in `old`.
  /// Quantifiers are real `forall`s when the condition is `assumed`, and a
  /// fresh index (enough to prove one) otherwise.
  MaybeTerm instantiate(Region &region, OperandRange args, State &state,
                        ValueRange operands, LIT::FnOp callee, State *old,
                        bool assumed) {
    Block &body = region.front();
    Block &calleeEntry = (callee ? callee : fn).getFunctionBody().front();
    // This clause's own detail: not that of the clauses of calls inside it.
    ClauseDetail *sink = clauseSink;
    clauseSink = nullptr;
    DenseMap<Value, std::string> saved = values;
    DenseMap<Value, Value> savedActuals = actuals;
    State *savedOld = oldState;
    bool savedAssuming = assuming;
    SmallVector<Value> boundRefs;
    auto restore = [&] {
      for (Value ref : boundRefs)
        refArgs.erase(ref);
      // Values of the region's ops belong to this instantiation only.
      values = std::move(saved);
      actuals = std::move(savedActuals);
      oldState = savedOld;
      assuming = savedAssuming;
    };
    // The callee's arguments, as the caller's values (for `kgen.old`).
    if (callee)
      for (BlockArgument formal : calleeEntry.getArguments())
        if (formal.getArgNumber() < operands.size())
          actuals[formal] = operands[formal.getArgNumber()];
    for (auto [i, blockArg] : llvm::enumerate(body.getArguments())) {
      if (i >= args.size()) {
        restore();
        return std::nullopt;
      }
      Value formal = args[i];
      Value actual = callee ? actuals.lookup(formal) : formal;
      // A register `out` result is a local of the callee
      // (`lit.var.decl "r" arg`): at a call, the call's result.
      if (callee && !actual && isNamedResult(callee, formal) &&
          callResult && isa<LIT::RefType>(blockArg.getType())) {
        Loc loc{callResult, ""};
        state.env[loc] = term(callResult, state);
        refArgs[blockArg] = loc;
        boundRefs.push_back(blockArg);
        continue;
      }
      auto formalArg = dyn_cast<BlockArgument>(formal);
      bool ownLocal = !callee && formal.getDefiningOp<LIT::VarDeclOp>();
      if (!ownLocal &&
          (!formalArg || formalArg.getOwner() != &calleeEntry || !actual)) {
        restore();
        return std::nullopt;
      }
      if (!bind(blockArg, actual, state, boundRefs)) {
        restore();
        return std::nullopt;
      }
    }
    oldState = old;
    assuming = assumed;
    State inner = state;
    inner.yields.clear();
    ++inContract;
    walkBlock(body, inner);
    --inContract;
    MaybeTerm result;
    if (inner.yields.size() == 1)
      result = inner.yields.front();
    // Calls inside the contract assumed their callees' postconditions into
    // the path condition of `inner`: they belong to the clause, as facts
    // when it is assumed and as premises when it is proven.
    bool premises =
        result && inner.pc != state.pc && sortOfTerm(*result).isBool;
    if (sink && callee && result) {
      if (premises && !assumed)
        sink->holds = "(and " + inner.pc + " " + *result + ")";
      // The operands the clause was given: a value by the callee's name for
      // it, a collection by its length if the clause read it.
      for (auto [i, blockArg] : llvm::enumerate(body.getArguments())) {
        auto formal = dyn_cast<BlockArgument>(args[i]);
        if (!formal || formal.getOwner() != &calleeEntry)
          continue;
        StringAttr name =
            callee.getFuncTypeGenerator().getArgName(formal.getArgNumber());
        if (!name || name.getValue().empty())
          continue;
        if (auto ref = refArgs.find(blockArg); ref != refArgs.end()) {
          // The collection's value as the clause read it: one written, or
          // the unknown `load` gave the place.
          const Loc &loc = ref->second;
          MaybeTerm handle = loadKnown(loc, inner, Sort{false, 64, false});
          if (!handle && loc.path.empty()) {
            if (auto it = epochValues.find({loc, inner.epoch});
                inner.epoch && it != epochValues.end())
              handle = it->second;
            else if (auto it = entryValues.find(loc);
                     !inner.epoch && it != entryValues.end())
              handle = it->second;
          }
          if (!handle)
            continue;
          auto length = defined.find(Sort{false, 64, true}.str() + " (len " +
                                     *handle + ")");
          if (length != defined.end())
            sink->operands.push_back(
                {("len(" + name.getValue() + ")").str(), length->second});
        } else if (auto value = values.find(blockArg);
                   value != values.end() && isScalar(blockArg.getType()) &&
                   !StringRef(printed(blockArg.getType())).contains("float")) {
          sink->operands.push_back({name.getValue().str(), value->second});
        }
      }
    }
    if (premises)
      result =
          define({true, 1, false}, "(" + std::string(assumed ? "and" : "=>") +
                                       " " + inner.pc + " " + *result + ")");
    restore();
    return result;
  }

  /// Whether `formal`, an operand of the callee's contract, is its result: a
  /// local of the callee (a named `out` result, `lit.var.decl "r" arg`, or a
  /// constructor's `self`, `lit.var.decl "self" initoutarg`). A contract's
  /// operands are the function's arguments and its result, so any local is
  /// the result.
  static bool isNamedResult(LIT::FnOp callee, Value formal) {
    auto decl = formal.getDefiningOp<LIT::VarDeclOp>();
    return decl && decl->getParentOfType<LIT::FnOp>() == callee;
  }

  /// Binds a region's block argument to the caller's value `actual`: a
  /// reference to its place, a value to its term in `state`.
  bool bind(BlockArgument blockArg, Value actual, State &state,
            SmallVectorImpl<Value> &boundRefs) {
    if (isa<LIT::RefType>(blockArg.getType())) {
      std::optional<Loc> loc = placeOf(actual);
      // An element behind a pointer: the clause reads it.
      if (!loc && actual)
        loc = cellPlaceOf(actual);
      // A reference to a place that is not tracked (`self` of a struct in
      // shared memory): left unbound, so what the clause reads through it
      // is unknown, and the rest of the clause still counts.
      if (!loc)
        return actual && isa<LIT::RefType>(actual.getType());
      refArgs[blockArg] = *loc;
      boundRefs.push_back(blockArg);
      return true;
    }
    // A value argument given by reference (a launch's argument pack).
    values[blockArg] = isa<LIT::RefType>(actual.getType())
                           ? valueThrough(actual, state)
                           : term(actual, state);
    return true;
  }

  /// `kgen.old(%entry, args...)`: its region evaluated on its arguments as
  /// they were at the entry token (`oldState`).
  void evalOld(OldOp old, State &state) {
    Value result = old->getResult(0);
    Region &region = old->getRegion(0);
    if (!oldState || region.empty() ||
        region.front().getNumArguments() + 1 != old->getNumOperands()) {
      values[result] = declare(sortOf(result.getType()));
      return;
    }
    SmallVector<Value> boundRefs;
    DenseMap<Value, std::string> saved = values;
    bool ok = true;
    for (auto [i, blockArg] : llvm::enumerate(region.front().getArguments())) {
      Value operand = old->getOperand(i + 1);
      // A callee's argument stands for the caller's value.
      if (Value actual = actuals.lookup(operand))
        operand = actual;
      ok = ok && bind(blockArg, operand, *oldState, boundRefs);
    }
    State inner = *oldState;
    inner.yields.clear();
    if (ok)
      walkBlock(region.front(), inner);
    for (Value ref : boundRefs)
      refArgs.erase(ref);
    std::string value = ok && inner.yields.size() == 1
                            ? inner.yields.front()
                            : declare(sortOf(result.getType()));
    // What the region's calls guarantee about the entry values (`count() >=
    // 0` in `old(self.count())`) holds here too; like the facts of calls in
    // the clause itself, it becomes a fact or premise of the clause.
    if (ok && inner.pc != oldState->pc)
      state.pc =
          define({true, 1, false}, "(and " + state.pc + " " + inner.pc + ")",
                 "r");
    values = std::move(saved);
    values[result] = value;
  }

  /// `kgen.forall(lo?, hi)`: its condition for every index in `[lo, hi)`.
  void evalForall(ForallOp forall, State &state) {
    Value result = forall->getResult(0);
    Region &region = forall->getRegion(0);
    auto unknown = [&] {
      // Assumed, nothing; to prove, false.
      values[result] = assuming ? "true" : "false";
    };
    if (region.empty() || region.front().getNumArguments() != 1 ||
        forall->getNumOperands() < 1 || forall->getNumOperands() > 2) {
      unknown();
      return;
    }
    BlockArgument index = region.front().getArgument(0);
    Sort sort = sortOf(index.getType());
    std::string lo = forall->getNumOperands() == 2
                         ? term(forall->getOperand(0), state)
                         : bvConst(0, sort.width);
    std::string hi = term(forall->getOperands().back(), state);
    unsigned firstName = counter;
    std::string k = declare(sort, "k");
    values[index] = k;
    State inner = state;
    inner.yields.clear();
    walkBlock(region.front(), inner);
    if (inner.yields.size() != 1) {
      unknown();
      return;
    }
    std::string body = inner.yields.front();
    std::string range = "(and (bvsle " + lo + " " + k + ") (bvslt " + k +
                        " " + hi + "))";
    if (!assuming) {
      // To prove it, one arbitrary index in the range suffices.
      values[result] =
          define({true, 1, false}, "(=> " + range + " " + body + ")");
      return;
    }
    // Assumed: a real quantifier over the body, with the definitions that
    // depend on the index inlined. An unknown made while evaluating the
    // body (e.g. a call's result) would be one value for every index, so
    // the quantifier is not assumed then.
    llvm::StringSet<> used = closure({body});
    for (auto &entry : used) {
      StringRef name = entry.getKey();
      unsigned id;
      if (name != k && StringRef("ugh").contains(name.front()) &&
          !name.drop_front(1).getAsInteger(10, id) && id >= firstName) {
        unknown();
        return;
      }
    }
    std::map<std::string, std::string> memo;
    std::string expanded = expandOver(body, k, memo);
    values[result] = define({true, 1, false},
                            "(forall ((" + k + " " + sort.str() + ")) (=> " +
                                range + " " + expanded + "))");
  }

  /// `term` with every definition that depends on `var` inlined, so `var`
  /// can be bound by a quantifier.
  std::string expandOver(StringRef term, StringRef var,
                         std::map<std::string, std::string> &memo) {
    std::string out;
    for (size_t i = 0; i < term.size();) {
      if (llvm::isAlpha(term[i]) && (i == 0 || !llvm::isAlnum(term[i - 1]))) {
        size_t j = i + 1;
        while (j < term.size() && llvm::isAlnum(term[j]))
          ++j;
        std::string name = term.slice(i, j).str();
        auto def = definitions.find(name);
        if (def != definitions.end() && dependsOn(name, var)) {
          auto [it, inserted] = memo.try_emplace(name, "");
          if (inserted)
            it->second = expandOver(def->second, var, memo);
          out += it->second;
        } else {
          out += name;
        }
        i = j;
        continue;
      }
      out += term[i++];
    }
    return out;
  }

  bool dependsOn(const std::string &name, StringRef var) {
    if (name == var)
      return true;
    auto key = std::make_pair(name, var.str());
    if (auto it = dependsMemo.find(key); it != dependsMemo.end())
      return it->second;
    dependsMemo[key] = false; // Definitions are acyclic.
    bool result = false;
    if (auto it = deps.find(name); it != deps.end())
      for (const std::string &dep : it->second)
        if (dependsOn(dep, var)) {
          result = true;
          break;
        }
    dependsMemo[key] = result;
    return result;
  }
};

/// A required trait method: a declaration, whose clauses every
/// implementation provides, with nothing to verify of its own.
bool isRequiredTraitMethod(LIT::FnOp fn) {
  return isa_and_nonnull<LIT::TraitDeclOp>(fn->getParentOp()) &&
         !fn.isDefaultedTraitFn();
}

/// A struct's synthesized wrapper for an inherited trait default: it only
/// forwards to the default, whose precondition is its own (callers are held
/// to it), so there is nothing to verify of its own.
bool isDefaultWrapper(LIT::FnOp fn) {
  return fn.getDefaultFnRefAttr() != nullptr;
}

/// Code from an imported package (the stdlib, `layout`, ...), not from the
/// file being checked.
bool inLibrary(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<LIT::PackageOp>(parent))
      return true;
  return false;
}

/// The top-level package `op` is in (`nn` for `nn.softmax`), or "".
StringRef packageOf(Operation *op) {
  StringRef name;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (auto package = dyn_cast<LIT::PackageOp>(parent))
      name = package.getSymName();
  return name;
}

/// Whether `op`, in the body of `fn`, is a run-time check of one of `fn`'s
/// preconditions: what the parser emits for a `requires` clause, or, in
/// `List.__getitem__`, the call of `check_bounds`, which checks what its
/// clause states.
// TODO: The second is an assumption about one function. The standard
// library should state which of its checks a clause stands for.
static bool isPreconditionCheck(Operation &op, LIT::FnOp fn) {
  if (isa<HLCF::IfOp>(op))
    return op.hasAttr(kContractCheckAttrName);
  auto call = dyn_cast<LIT::CallOp>(&op);
  if (!call || !call->use_empty() ||
      fn.getSourceName().value_or("") != "__getitem__")
    return false;
  SymbolRefAttr callee = call.getDirectCallee();
  if (!callee || callee.getRootReference().getValue() != "std" ||
      !callee.getLeafReference().getValue().starts_with("check_bounds["))
    return false;
  auto list = dyn_cast_or_null<LIT::StructDeclOp>(fn->getParentOp());
  return list && list.getSymName() == "List";
}

/// The copy of `fn` without the run-time checks of its preconditions, for
/// the calls that are proven to meet them; null if `fn` has no such check.
static LIT::FnOp withoutChecks(LIT::FnOp fn,
                               DenseMap<Operation *, Operation *> &copies) {
  auto [it, inserted] = copies.try_emplace(fn.getOperation(), nullptr);
  if (!inserted)
    return cast_or_null<LIT::FnOp>(it->second);
  if (fn.getFunctionBody().empty() || !fn.getSymNameAttr() ||
      llvm::none_of(fn.getFunctionBody().front(),
                    [&](Operation &op) { return isPreconditionCheck(op, fn); }))
    return {};
  auto copy = cast<LIT::FnOp>(fn->clone());
  fn->getBlock()->getOperations().insertAfter(Block::iterator(fn), copy);
  copy.setSymName((*fn.getSymName() + "$unchecked").str());
  for (Operation &op :
       llvm::make_early_inc_range(copy.getFunctionBody().front()))
    if (isPreconditionCheck(op, fn))
      op.erase();
  copies[fn.getOperation()] = copy;
  return copy;
}

/// Points `call`, every precondition of which is proven, at the copy of
/// `callee` without their run-time checks. Returns whether it did.
static bool callWithoutChecks(LIT::CallOp call, LIT::FnOp callee,
                              DenseMap<Operation *, Operation *> &copies) {
  SymbolRefAttr symbol = call.getDirectCallee();
  if (!symbol)
    return false;
  // A call of a function the parser split names the wrapper, and `callee`
  // is already the copy without checks.
  LIT::FnOp copy =
      callee.getSymName() &&
              symbol.getLeafReference().getValue() != *callee.getSymName()
          ? callee
          : withoutChecks(callee, copies);
  if (!copy)
    return false;
  MLIRContext *ctx = call->getContext();
  SmallVector<FlatSymbolRefAttr> nested(symbol.getNestedReferences());
  SymbolRefAttr fresh;
  if (nested.empty()) {
    fresh = FlatSymbolRefAttr::get(ctx, *copy.getSymName());
  } else {
    nested.back() = FlatSymbolRefAttr::get(ctx, *copy.getSymName());
    fresh = SymbolRefAttr::get(symbol.getRootReference(), nested);
  }
  Attribute target = retargetCallee(call.getCallee(), symbol, fresh);
  if (target == Attribute(call.getCallee()))
    return false;
  call->setAttr(call.getCalleeAttrName(), target);
  return true;
}

struct VerifyContractsPass
    : impl::VerifyContractsBase<VerifyContractsPass> {
  using VerifyContractsBase::VerifyContractsBase;

  void runOnOperation() override {
    if (!intTranslateFile.empty()) {
      auto buffer = llvm::MemoryBuffer::getFile(intTranslateFile);
      std::optional<std::string> ints;
      if (buffer)
        ints = IntTranslator().translate((*buffer)->getBuffer());
      if (!ints) {
        getOperation().emitError("verify-contracts: cannot translate ")
            << intTranslateFile;
        return signalPassFailure();
      }
      std::error_code ec;
      llvm::raw_fd_ostream os(intTranslateFile + ".int.smt2", ec);
      if (ec)
        return signalPassFailure();
      os << *ints;
      return;
    }
    // `checked-clauses=build`: by the assertion mode of the build, the
    // define `ASSERT` of the module (`safe` if it has none). With `warn` a
    // failed check does not stop the program, so no clause counts as
    // checked; with `none` there is no check to remove.
    std::string checked = checkedClauses;
    if (checked == "build") {
      std::string mode;
      if (auto env =
              getOperation()->getAttrOfType<EnvAttr>(EnvAttr::getEnvAttrName()))
        if (Attribute value = env.getValues().get("ASSERT")) {
          llvm::raw_string_ostream os(mode);
          value.print(os);
        }
      if (StringRef(mode).contains("none"))
        return;
      checked = StringRef(mode).contains("all")    ? "all"
                : StringRef(mode).contains("warn") ? "none"
                                                   : "bounds";
    }
    std::string z3 = z3Path;
    if (z3.empty()) {
      if (auto found = llvm::sys::findProgramByName("z3"))
        z3 = *found;
    }
    if (z3.empty()) {
      emitError(getOperation().getLoc(), "verify-contracts: z3 not found");
      return signalPassFailure();
    }
    if (!dumpFn.empty())
      getOperation().walk([&](LIT::FnOp fn) {
        if (displayName(fn) == dumpFn)
          fn.print(llvm::errs());
      });
    SolverConfig solver{z3,          rlimit,  houdiniRlimit,
                        wallSeconds, dumpDir, cacheDirectory(cacheDir)};
    solver.rangeRlimit = rangeRlimit;
    if (intRetry)
      solver.nonlinearRlimit = nonlinearRlimit;
    solver.exactRetry = intRetry && exactRetry;
    solver.checkedClauses = checked;
    if (!checked.empty()) {
      // By name, as the clauses give it: not one a struct outside the
      // standard library has too.
      llvm::StringSet<> others;
      getOperation().walk([&](LIT::StructDeclOp decl) {
        StringRef name = decl.getSymName();
        (packageOf(decl) == "std" ? solver.trustedInvariants : others)
            .insert(name);
      });
      for (const auto &other : others)
        solver.trustedInvariants.erase(other.getKey());
    }
    solver.caseSplit = caseSplit;
    solver.invariantRetry = invariantRetry;
    solver.liveSolver = liveSolver;
    solver.memo = std::make_shared<ScriptMemo>();
    // A cache that cannot be created (a read-only home, a sandbox) is not
    // used.
    if (!solver.cacheDir.empty()) {
      if (llvm::sys::fs::create_directories(solver.cacheDir))
        solver.cacheDir.clear();
      else
        pruneCache(solver.cacheDir);
    }
    // The scripts are run from `dump-dir`: one that cannot be written to
    // would leave every query unanswered.
    if (!dumpDir.empty())
      if (std::error_code ec = llvm::sys::fs::create_directories(dumpDir)) {
        // By location: an error on the module prints all of it.
        emitError(getOperation().getLoc(),
                  "verify-contracts: cannot create dump-dir '" + dumpDir +
                      "': " + ec.message());
        return signalPassFailure();
      }
    // Functions are verified independently, in parallel; their results are
    // reported afterwards, in order.
    // Each function, and each implementation of a trait method with
    // clauses against them (`refines`).
    struct Job {
      LIT::FnOp fn, refines;
      /// A member of a local closure that is only called, or handed to
      /// functions to call: verified on its own only if a walk of such a
      /// function does not reach a call of it (`UnreachedClosures`).
      bool deferred = false;
    };
    SmallVector<Job> fns;
    // Functions from the file, and from imported packages when asked.
    auto selected = [&](Operation *op) {
      return includeStdlib || !inLibrary(op) ||
             llvm::is_contained(packages, packageOf(op));
    };
    // A local closure only ever called directly is verified where it is
    // called, with its caller's state (`inlineClosure`); one that escapes
    // (a value of it given to another function: `vectorize[f]`, a launch's
    // argument) on its own too, with nothing known of its captures: its
    // body, which the `__call__` wrapper and the constructors have no
    // obligations beyond. It escapes where anything but a call of a
    // closure's members (its own, or another closure's that captures it
    // and is walked the same way), or the bookkeeping of its variable, has
    // a value of its type. One handed to a function to call (`handed`) is
    // walked where that function's body calls it, when the walk gets there.
    DenseSet<Operation *> escaping, handed;
    {
      SymbolTableCollection symbols;
      ModuleOp module = getOperation();
      auto closureOf = [&](Type type) -> Operation * {
        if (auto ref = dyn_cast<LIT::RefType>(type))
          type = ref.getElementType();
        auto st = structTypeOf(type);
        if (!st)
          return nullptr;
        StringRef leaf = st.getSymbol().getLeafReference().getValue();
        if (!leaf.starts_with("closure$") || !leaf.ends_with("::__storage"))
          return nullptr;
        return symbols.lookupSymbolIn(module, st.getSymbol());
      };
      module.walk([&](Operation *op) {
        if (isa<LIT::VarDeclOp, LIT::VarLifetimeStartOp, LIT::VarLifetimeEndOp,
                LIT::RefImmutOp, LIT::RefUpcastOp, RebindOp,
                LIT::OwnershipMarkInitializedOp, LIT::OwnershipMarkConsumedOp,
                LIT::OwnershipMarkDestroyedOp>(op))
          return;
        // Debug info names a variable; it does not use its value.
        if (op->getName().getStringRef().starts_with("debuginfo."))
          return;
        Operation *owner = op->getParentOfType<LIT::StructDeclOp>();
        if (auto call = dyn_cast<LIT::CallOp>(op))
          if (auto symbol = FuncSymbolGenerator::dynCast(call.getCallee()))
            if (auto callee = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                    symbols.lookupSymbolIn(module, symbol.getSymbol())))) {
              // A closure's own member, or a function with a body the
              // closure is handed to as a function to call (`map(n, f)`,
              // `xs^.deinit_with(f)`): the body is walked where it is
              // called, and the closure's where the body calls it.
              if (closureStructOf(callee))
                return;
              // (A closure's own `copy` calls `Copyable.copy` of itself.)
              for (auto [index, operand] : llvm::enumerate(call.getOperands()))
                if (Operation *closure = closureOf(operand.getType());
                    closure && closure != owner)
                  (closureParam(callee, index) ? handed : escaping)
                      .insert(closure);
              return;
            }
        for (Value operand : op->getOperands())
          if (Operation *closure = closureOf(operand.getType());
              closure && closure != owner)
            escaping.insert(closure);
      });
    }
    // The members of a closure with no obligations of their own.
    auto closureGlue = [](LIT::FnOp fn) {
      std::optional<StringRef> name = fn.getSymName();
      return name && (name->starts_with("__call__$trait") ||
                      name->starts_with("__init__(") ||
                      name->starts_with("__deinit__("));
    };
    auto calledOnly = [&](LIT::FnOp fn) {
      LIT::StructDeclOp closure = closureStructOf(fn);
      if (!closure)
        return false;
      return !escaping.count(closure) || closureGlue(fn);
    };
    getOperation().walk([&](LIT::FnOp fn) {
      // A function split for its checks is verified as its copy with the
      // body.
      if (selected(fn) && !isRequiredTraitMethod(fn) && !isDefaultWrapper(fn) &&
          !fn->hasAttr(kCheckedWrapperAttrName)) {
        if (!calledOnly(fn))
          fns.push_back({fn, {}});
        else if (handed.count(closureStructOf(fn)) && !closureGlue(fn))
          fns.push_back({fn, {}, /*deferred=*/true});
      }
    });
    ModuleOp module = getOperation();
    TraitImpls impls;
    {
      SymbolTableCollection symbols;
      getOperation().walk([&](ConformanceOp conformance) {
        if (!selected(conformance))
          return;
        auto trait = dyn_cast_or_null<LIT::TraitDeclOp>(symbols.lookupSymbolIn(
            module, conformance.getTraitSymbol().getSymbol()));
        if (!trait)
          return;
        for (auto witness : conformance.getBody().getOps<WitnessOp>()) {
          auto method = dyn_cast_or_null<LIT::FnOp>(
              symbols.lookupSymbolIn(trait, witness.getSymNameAttr()));
          auto value = FuncSymbolGenerator::dynCast(witness.getValue());
          if (!method || !value || method.getFunctionBody().empty())
            continue;
          auto impl = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
              symbols.lookupSymbolIn(module, value.getSymbol())));
          if (std::string owner = impl ? plainStructOf(impl) : "";
              !owner.empty()) {
            std::string key = implKey(conformance.getTraitSymbol(),
                                      witness.getSymName(), owner);
            impls.byKey[key] = impl;
            impls.keyOf[impl] = key;
          }
          bool hasClauses = !method.getFunctionBody()
                                 .getOps<RequiresOp>()
                                 .empty() ||
                            !postconditionClauses(method).empty();
          if (impl && hasClauses && !isDefaultWrapper(impl))
            fns.push_back({impl, method});
        }
      });
    }
    // Generic kernels as they are launched (`enqueue_function[kernel[16,
    // 16]](...)`, possibly with parameters of the launching function), by
    // kernel: what the generic proof leaves open is checked for each.
    struct Instance {
      SmallVector<InstanceLink> chain;
      Location launch;
      // The outermost call that gave parameters, when not the launch.
      std::optional<Location> via;
      // Whether it runs in a launched kernel (on the GPU).
      bool kernel = true;
    };
    DenseMap<Operation *, SmallVector<Instance>> instances;
    // With `check-conversions`: the functions (not launched kernels) with a
    // conversion to a type a parameter gives. They are verified for every
    // value of their parameters; `instances` then has the instantiations
    // the module calls (`launch` is that call), which only say what type
    // each such conversion is to (`FunctionEncoder::parametricConversion`).
    DenseSet<Operation *> genericFirst;
    {
      SymbolTableCollection symbols;
      DenseSet<Operation *> verified;
      for (Job &job : fns)
        if (!job.refines)
          verified.insert(job.fn);
      // The launches, by the callee's symbol alone: printing every call's
      // parameters (`calleeName`) costs more than the rest of this scan.
      struct Launch {
        InstanceLink kernel;
        LIT::FnOp launcher;
        Location loc;
      };
      SmallVector<Launch> launches;
      module.walk([&](LIT::CallOp call) {
        auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
        ArrayRef<FlatSymbolRefAttr> nested =
            symbol ? symbol.getSymbol().getNestedReferences()
                   : ArrayRef<FlatSymbolRefAttr>();
        if (nested.size() < 2 ||
            !nested.back().getValue().starts_with("enqueue_function[") ||
            !(nested[nested.size() - 2].getValue().ends_with("DeviceContext") ||
              nested[nested.size() - 2].getValue().ends_with(
                  "DeviceContextBase")))
          return;
        auto [kernel, instance] = launchedKernel(
            symbol, module, symbols, [](TypedAttr param) { return param; });
        if (kernel && verified.count(kernel) &&
            !instance.getParamValues().empty())
          launches.push_back({{instance, kernel, 0},
                              call->getParentOfType<LIT::FnOp>(),
                              call.getLoc()});
      });
      // Whether a parameter of the calling function is in it.
      auto openValues = [](ArrayRef<TypedAttr> values) {
        bool found = false;
        for (TypedAttr value : values)
          value.walk([&](ParamDeclRefAttr) { found = true; });
        return found;
      };
      auto open = [&](FuncSymbolGenerator symbol) {
        return openValues(boundParamValues(symbol));
      };
      // The same of a chain's last step.
      auto openChain = [&](ArrayRef<InstanceLink> chain) {
        return openValues(chain.back().values());
      };
      // The calls of the functions whose parameters a launch (or a call
      // on the way to it) passes on, up to three levels out.
      struct Caller {
        InstanceLink link;
        LIT::FnOp from;
        Location loc;
      };
      DenseMap<Operation *, SmallVector<Caller>> callers;
      DenseSet<Operation *> wanted;
      for (Launch &launch : launches)
        if (launch.launcher && open(launch.kernel.symbol))
          wanted.insert(launch.launcher);
      // A launch in a local closure's body (`launch[rows]()` in a function
      // that calls it): the calls of the closure's `__call__` wrapper give
      // the body's parameters, the closure struct's (the captures' origins,
      // and the function's parameters the body reads) and its own, which
      // the wrapper passes on as they are.
      for (Operation *op :
           SmallVector<Operation *>(wanted.begin(), wanted.end())) {
        auto body = cast<LIT::FnOp>(op);
        LIT::StructDeclOp closure = closureStructOf(body);
        if (!closure)
          continue;
        LIT::FnOp wrapper;
        for (auto member : closure.getBody()->getOps<LIT::FnOp>())
          if (member.getSymName() &&
              member.getSymName()->starts_with("__call__$trait"))
            wrapper = member;
        if (!wrapper)
          continue;
        StringRef wrapperName = *wrapper.getSymName();
        module.walk([&](LIT::CallOp call) {
          auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          if (!symbol ||
              symbol.getSymbol().getLeafReference().getValue() != wrapperName ||
              symbols.lookupSymbolIn(module, symbol.getSymbol()) != wrapper)
            return;
          auto from = call->getParentOfType<LIT::FnOp>();
          callers[body].push_back(
              {{symbol, body, call.getImplicitOrigins().size()},
               from,
               call.getLoc()});
          if (from)
            wanted.insert(from);
        });
        wanted.erase(op);
      }
      for (int level = 0; level < 3 && !wanted.empty(); ++level) {
        llvm::StringSet<> names;
        for (Operation *fn : wanted)
          if (auto name = cast<LIT::FnOp>(fn).getSymName())
            names.insert(*name);
        DenseSet<Operation *> next;
        module.walk([&](LIT::CallOp call) {
          auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
          if (!symbol ||
              !names.contains(symbol.getSymbol().getLeafReference().getValue()))
            return;
          auto fn = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
              symbols.lookupSymbolIn(module, symbol.getSymbol())));
          if (!fn || !wanted.count(fn))
            return;
          auto from = call->getParentOfType<LIT::FnOp>();
          callers[fn].push_back({{symbol, fn, call.getImplicitOrigins().size()},
                                 from,
                                 call.getLoc()});
          if (from && open(symbol) && !callers.count(from))
            next.insert(from);
        });
        wanted = std::move(next);
      }
      // Each launch, through every chain of calls that gives its open
      // parameters; at most 32 instantiations per kernel.
      std::set<std::string> seen;
      // A chain's key: its symbols as printed, each printed once (a chain
      // is reached along many paths, and a symbol's text is long).
      DenseMap<const void *, unsigned> symbolIds;
      llvm::StringMap<unsigned> textIds;
      auto chainKey = [&](ArrayRef<InstanceLink> chain) {
        std::string key;
        for (const InstanceLink &link : chain) {
          Attribute symbol = link.symbol;
          auto [it, inserted] =
              symbolIds.try_emplace(symbol.getAsOpaquePointer(), 0);
          if (inserted)
            it->second = textIds.try_emplace(printed(symbol), textIds.size())
                             .first->second;
          key += std::to_string(it->second) + "|";
        }
        return key;
      };
      // Whether `fn` has its 32 instantiations: no chain adds one.
      auto full = [&](Operation *fn) {
        auto it = instances.find(fn);
        return it != instances.end() && it->second.size() >= 32;
      };
      std::function<void(SmallVector<InstanceLink>, LIT::FnOp, Location,
                         std::optional<Location>, int)>
          expand = [&](SmallVector<InstanceLink> chain, LIT::FnOp outer,
                       Location launch, std::optional<Location> via,
                       int depth) {
            if (full(chain.front().fn))
              return;
            auto it = outer ? callers.find(outer) : callers.end();
            if (depth < 3 && openChain(chain) && it != callers.end() &&
                !it->second.empty()) {
              for (const Caller &caller : it->second) {
                SmallVector<InstanceLink> longer = chain;
                longer.push_back(caller.link);
                expand(std::move(longer), caller.from, launch, caller.loc,
                       depth + 1);
              }
              return;
            }
            std::string key = chainKey(chain);
            SmallVector<Instance> &list = instances[chain.front().fn];
            if (list.size() < 32 && seen.insert(key).second)
              list.push_back({std::move(chain), launch, via});
          };
      for (Launch &launch : launches)
        expand({launch.kernel}, launch.launcher, launch.loc, std::nullopt, 0);
      // The instantiations of the functions of `genericFirst`: each call of
      // one, with the calls of the calling function where the call passes
      // that function's own parameters on (three levels out), ending in the
      // instantiations of a launched kernel where the caller is one.
      if (!checkConversions.empty()) {
        SmallVector<LIT::FnOp> converting;
        for (Job &job : fns) {
          if (job.refines || instances.count(job.fn))
            continue;
          bool found = false;
          job.fn->walk([&](LIT::CallOp call) {
            found = found || isParametricConversion(call);
          });
          if (found && genericFirst.insert(job.fn).second)
            converting.push_back(job.fn);
        }
        DenseMap<Operation *, SmallVector<Caller>> calledBy;
        DenseSet<Operation *> level(genericFirst.begin(), genericFirst.end());
        for (int depth = 0; depth < 4 && !level.empty(); ++depth) {
          llvm::StringSet<> names;
          // A function split for its checked preconditions is called
          // through its wrapper, by the name without the suffix.
          for (Operation *fn : level)
            if (auto name = cast<LIT::FnOp>(fn).getSymName()) {
              names.insert(*name);
              if (name->ends_with(kUncheckedSuffix))
                names.insert(name->drop_back(strlen(kUncheckedSuffix)));
            }
          DenseSet<Operation *> next;
          module.walk([&](LIT::CallOp call) {
            auto symbol = FuncSymbolGenerator::dynCast(call.getCallee());
            if (!symbol ||
                !names.contains(
                    symbol.getSymbol().getLeafReference().getValue()))
              return;
            auto fn = behindWrapper(dyn_cast_or_null<LIT::FnOp>(
                symbols.lookupSymbolIn(module, symbol.getSymbol())));
            if (!fn || !level.count(fn))
              return;
            auto from = call->getParentOfType<LIT::FnOp>();
            // The wrapper's own call of its copy gives no parameter.
            if (from && behindWrapper(from) == fn)
              return;
            calledBy[fn].push_back(
                {{symbol, fn, call.getImplicitOrigins().size()},
                 from,
                 call.getLoc()});
            if (from && open(symbol) && !calledBy.count(from) &&
                !instances.count(from))
              next.insert(from);
          });
          level = std::move(next);
        }
        auto add = [&](SmallVector<InstanceLink> chain, Location at,
                       std::optional<Location> via, bool kernel) {
          if (full(chain.front().fn))
            return;
          std::string key = chainKey(chain);
          SmallVector<Instance> &list = instances[chain.front().fn];
          if (list.size() < 32 && seen.insert(key).second)
            list.push_back({std::move(chain), at, via, kernel});
        };
        std::function<void(SmallVector<InstanceLink>, LIT::FnOp, Location,
                           std::optional<Location>, int)>
            expandCalled = [&](SmallVector<InstanceLink> chain, LIT::FnOp outer,
                               Location at, std::optional<Location> via,
                               int depth) {
              if (full(chain.front().fn))
                return;
              if (depth < 3 && outer && openChain(chain)) {
                if (auto launchedAs = instances.find(outer);
                    launchedAs != instances.end() &&
                    !genericFirst.count(outer)) {
                  for (const Instance &instance :
                       SmallVector<Instance>(launchedAs->second)) {
                    SmallVector<InstanceLink> longer = chain;
                    llvm::append_range(longer, instance.chain);
                    add(std::move(longer), at, instance.launch, true);
                  }
                  return;
                }
                if (auto it = calledBy.find(outer);
                    it != calledBy.end() && !it->second.empty()) {
                  for (const Caller &caller : SmallVector<Caller>(it->second)) {
                    SmallVector<InstanceLink> longer = chain;
                    longer.push_back(caller.link);
                    expandCalled(std::move(longer), caller.from, at, caller.loc,
                                 depth + 1);
                  }
                  return;
                }
              }
              add(std::move(chain), at, via, false);
            };
        for (LIT::FnOp fn : converting)
          if (auto it = calledBy.find(fn); it != calledBy.end())
            for (const Caller &caller : SmallVector<Caller>(it->second))
              expandCalled({caller.link}, caller.from, caller.loc, std::nullopt,
                           0);
      }
    }
    struct Result {
      SmallVector<Obligation, 0> obligations;
      SmallVector<Answer> answers;
      unsigned loops = 0, invariants = 0;
      /// See `FunctionEncoder::assumedCallees`.
      SmallVector<Operation *> assumedCallees;
      /// The conditions of the function's own code that are decided.
      SmallVector<FunctionEncoder::DecidedCondition> conditions;
      unsigned conditionsAsked = 0;
    };
    // An obligation's answer in each instantiation of its function: the
    // obligation with the same call, clause and occurrence.
    using Key = std::tuple<const void *, const void *, unsigned>;
    auto keys = [](ArrayRef<Obligation> obligations) {
      std::map<std::pair<const void *, const void *>, unsigned> seen;
      SmallVector<Key> out;
      for (const Obligation &ob : obligations) {
        std::pair<const void *, const void *> at{
            ob.callLoc.getAsOpaquePointer(), ob.clauseLoc.getAsOpaquePointer()};
        // Not an occurrence of its own: see `Obligation::variant`.
        if (!ob.variant.empty())
          out.push_back({at.first, at.second, ~0u - unsigned(out.size())});
        else
          out.push_back({at.first, at.second, seen[at]++});
      }
      return out;
    };
    // Encodes and solves one function (or instantiation) into `result`;
    // with `only`, of its obligations just those, and the ones that answer
    // them (`Obligation::variant`): the others are not asked.
    auto verify = [&](FunctionEncoder &enc, Result &result,
                      const std::string &name,
                      const std::set<Key> *only = nullptr) {
      if (!enc.encode())
        return;
      if (only) {
        bool kept = false;
        for (auto [key, ob] :
             llvm::zip(keys(enc.obligations), enc.obligations)) {
          if (ob.variant.empty())
            kept = only->count(key);
          if (!kept)
            ob.analyzed = false;
        }
      }
      result.loops = enc.loopsAnalyzed;
      result.invariants = enc.invariantsFound;
      llvm::append_range(result.assumedCallees, enc.assumedCallees);
      // A proof does not cover paths through code the walk did not follow.
      if (!enc.incomplete && !enc.conditions.empty()) {
        result.conditions =
            enc.decideConditions(conditionRlimit, name + ".conditions");
        std::set<std::pair<Operation *, unsigned>> asked = enc.undecidable;
        for (const Condition &c : enc.conditions)
          asked.insert({c.ifOp, c.arm});
        result.conditionsAsked = asked.size();
      }
      if (enc.obligations.empty())
        return;
      std::optional<SmallVector<Answer>> answers =
          runZ3(solver, enc.script(), name, enc.liveSolver());
      // Still open: case splitting over the finite-domain unknowns, before
      // the full limit (a case makes them constants, so it is quick where
      // the full limit runs to its end).
      auto cases = [&] {
        SmallVector<size_t> open;
        SmallVector<bool> reask;
        std::string text = enc.scriptHeader();
        size_t k = 0;
        for (const Obligation &ob : enc.obligations) {
          if (!ob.analyzed)
            continue;
          if (k < answers->size() && ((*answers)[k] == Answer::Unknown ||
                                      (*answers)[k] == Answer::Unproven)) {
            open.push_back(k);
            reask.push_back(enc.obligationDependsOnCases(ob));
            text += query({ob.pc}, ob.cond, enc.limitOf(ob));
          }
          ++k;
        }
        if (!open.empty()) {
          SmallVector<Answer> sub;
          for (size_t k : open)
            sub.push_back((*answers)[k]);
          enc.solveCases(text, sub, name + ".cases", reask);
          for (auto [i, k] : llvm::enumerate(open))
            if (sub[i] == Answer::Proven)
              (*answers)[k] = Answer::Proven;
        }
      };

      // Queries answered `unknown`: once more over the integers (with the
      // limit they were asked with), and those asked with a lower limit and
      // still open, again with the full one.
      if (intRetry && answers) {
        SmallVector<const Obligation *> analyzed;
        for (const Obligation &ob : enc.obligations)
          if (ob.analyzed)
            analyzed.push_back(&ob);
        auto retry = [&](bool lowered, StringRef suffix) {
          SmallVector<size_t> open;
          std::string text = enc.scriptHeader();
          for (auto [k, ob] : llvm::enumerate(analyzed)) {
            unsigned limit = enc.limitOf(*ob);
            if (k >= answers->size() || (*answers)[k] != Answer::Unknown ||
                (lowered && limit == enc.fullLimit()))
              continue;
            open.push_back(k);
            // Over the integers a unit of work can take a thousand times
            // longer than over bit-vectors (nonlinear queries: 10M units
            // in a minute), so these get a limit of their own, not a time
            // limit: the same answers on every machine.
            text += query({ob->pc}, ob->cond,
                          lowered ? enc.fullLimit()
                                  : std::min<uint64_t>(limit, intRlimit));
          }
          if (open.empty())
            return;
          std::optional<std::string> ints;
          if (!lowered)
            ints = IntTranslator().translate(text);
          if (!lowered && !ints)
            return;
          if (std::optional<SmallVector<Answer>> retried =
                  runZ3(solver, lowered ? text : *ints, name + suffix.str(),
                        enc.liveSolver()))
            for (auto [i, k] : llvm::enumerate(open))
              if (i < retried->size() &&
                  (lowered || (*retried)[i] == Answer::Proven))
                (*answers)[k] = (*retried)[i];
        };
        cases();
        retry(/*lowered=*/false, ".int");
        // Still open with a product in the goal: over the integers with
        // exact products, in each case of the finite-domain unknowns.
        if (solver.exactRetry) {
          SmallVector<size_t> open;
          std::string text = enc.scriptHeader();
          for (auto [k, ob] : llvm::enumerate(analyzed))
            if (k < answers->size() && (*answers)[k] == Answer::Unknown &&
                enc.isNonlinear(*ob)) {
              open.push_back(k);
              text += query({ob->pc}, ob->cond, enc.limitOf(*ob));
            }
          if (!open.empty()) {
            SmallVector<Answer> sub(open.size(), Answer::Unknown);
            enc.solveCases(text, sub, name + ".exact", {}, /*exact=*/true);
            for (auto [i, k] : llvm::enumerate(open))
              if (sub[i] == Answer::Proven)
                (*answers)[k] = Answer::Proven;
          }
        }
        retry(/*lowered=*/true, ".full");
      } else if (answers) {
        cases();
      }
      unsigned next = 0;
      SmallVector<Obligation *> refuted;
      for (Obligation &ob : enc.obligations) {
        Answer answer = Answer::NotAnalyzed;
        if (ob.analyzed) {
          answer = answers && next < answers->size() ? (*answers)[next]
                                                     : Answer::Unknown;
          ++next;
        }
        if (answer == Answer::Unproven)
          refuted.push_back(&ob);
        result.answers.push_back(answer);
      }
      enc.explain(refuted, /*examples=*/!quiet, name + ".explain");
      result.obligations = std::move(enc.obligations);
    };
    std::vector<Result> results(fns.size());
    // A launched generic kernel is verified only for its launched
    // instantiations, unless `generic-launched`: a proof for every value of
    // its parameters can be far slower (nonlinear in them) than one for the
    // values launched.
    auto launched = [&](size_t i) {
      return !fns[i].refines && instances.count(fns[i].fn) &&
             !genericFirst.count(fns[i].fn);
    };
    HeapEffects heapEffects;
    UnreachedClosures unreached;
    llvm::DefaultThreadPool pool(llvm::hardware_concurrency());
    auto run = [&](size_t i) {
      pool.async([&, i] {
        SymbolTableCollection symbols;
        std::string name = "f" + std::to_string(i);
        FunctionEncoder enc(fns[i].fn, module, symbols, solver, name, impls,
                            fns[i].refines);
        enc.unreached = &unreached;
        enc.recordConditions = !redundantConditions.empty() && !fns[i].refines;
        enc.checkDivision = checkDivision;
        enc.checkConversions = checkConversions == "narrowing" ? 1
                               : checkConversions == "all"     ? 2
                                                               : 0;
        enc.typeInvariants = typeInvariants;
        enc.heapEffects = &heapEffects;
        if (launched(i))
          enc.queryRlimit = genericRlimit;
        verify(enc, results[i], name);
      });
    };
    for (size_t i = 0; i < fns.size(); ++i)
      if (!fns[i].deferred && !(launched(i) && !genericLaunched))
        run(i);
    pool.wait();
    // The instantiations of the launched kernels: all of them, or with
    // `generic-launched`, those whose generic proof left obligations open.
    struct InstanceJob {
      size_t job, instance;
      Result result;
      /// The parameter that makes it opaque (`opaqueParameter`): skipped.
      std::optional<std::string> opaque = std::nullopt;
    };
    std::vector<InstanceJob> instanceJobs;
    for (size_t i = 0; i < fns.size(); ++i) {
      auto it = fns[i].refines ? instances.end() : instances.find(fns[i].fn);
      if (it == instances.end() || fns[i].deferred ||
          genericFirst.count(fns[i].fn) ||
          (genericLaunched && llvm::all_of(results[i].answers, [](Answer a) {
             return a == Answer::Proven;
           })))
        continue;
      for (size_t j = 0; j < it->second.size(); ++j)
        instanceJobs.push_back({i, j, {}});
    }
    for (size_t n = 0; n < instanceJobs.size(); ++n)
      pool.async([&, n] {
        InstanceJob &job = instanceJobs[n];
        SymbolTableCollection symbols;
        std::string name =
            "f" + std::to_string(job.job) + ".i" + std::to_string(job.instance);
        FunctionEncoder enc(fns[job.job].fn, module, symbols, solver, name,
                            impls);
        enc.checkDivision = checkDivision;
        enc.checkConversions = checkConversions == "narrowing" ? 1
                               : checkConversions == "all"     ? 2
                                                               : 0;
        enc.typeInvariants = typeInvariants;
        enc.heapEffects = &heapEffects;
        enc.unreached = &unreached;
        enc.bindInstance(instances.find(fns[job.job].fn.getOperation())
                             ->second[job.instance]
                             .chain);
        if ((job.opaque = enc.opaqueParameter()))
          return;
        verify(enc, job.result, name);
      });
    pool.wait();
    // The closures those walks handed on and did not reach, and those
    // these in turn hand on.
    for (bool again = true; again;) {
      again = false;
      for (size_t i = 0; i < fns.size(); ++i)
        if (fns[i].deferred &&
            unreached.closures.count(closureStructOf(fns[i].fn))) {
          fns[i].deferred = false;
          again = true;
          run(i);
        }
      pool.wait();
    }
    for (InstanceJob &job : instanceJobs)
      if (job.opaque && !quiet) {
        LIT::FnOp kernel = fns[job.job].fn;
        const Instance &at = instances[kernel.getOperation()][job.instance];
        auto diag = mlir::emitWarning(at.launch);
        diag << "'" << displayName(kernel)
             << "' is not verified for the instantiation launched here: its "
                "parameter '"
             << *job.opaque
             << "' is computed by a function the verifier does not evaluate";
        if (at.via)
          diag.attachNote(*at.via) << "with the parameters given here";
      }
    std::map<size_t, SmallVector<std::pair<size_t, std::map<Key, Answer>>>>
        instanceAnswers;
    // What an instantiation says of its obligation (`Obligation::detail`,
    // and a counterexample).
    std::map<std::tuple<size_t, size_t, Key>, std::string> instanceDetails;
    // Calls from a function that is itself generic in the conversion's
    // type: not instantiations of it.
    std::set<std::tuple<size_t, size_t, Key>> genericCallers;
    for (InstanceJob &job : instanceJobs) {
      if (job.opaque)
        continue;
      std::map<Key, Answer> answers;
      for (auto [key, answer] :
           llvm::zip(keys(job.result.obligations), job.result.answers))
        answers[key] = answer;
      instanceAnswers[job.job].push_back({job.instance, std::move(answers)});
    }
    // A conversion to a type a parameter gives, in each instantiation the
    // module calls. First by the obligation for its type there, among
    // those that follow the function's own (none where nothing is lost):
    // what is proven for every value of the parameters. Where that one is
    // open, the instantiation is verified for these conversions: its
    // parameters may decide them (an index into a layout of static size).
    {
      // In `result`, for the conversion whose own obligation is at `k`,
      // to the type `to`: the answer, and a counterexample.
      auto byType = [](const Result &result, size_t k, Sort to) {
        std::pair<Answer, std::string> found{Answer::Proven, ""};
        const Obligation &ob = result.obligations[k];
        for (size_t m = k + 1;
             m < result.obligations.size() &&
             result.obligations[m].conversion == ob.conversion &&
             !result.obligations[m].variant.empty();
             ++m)
          if (result.obligations[m].variant == variantName(to)) {
            found = {m < result.answers.size() ? result.answers[m]
                                               : Answer::Unknown,
                     result.obligations[m].counterexample};
            break;
          }
        return found;
      };
      auto describe = [](Sort to, bool assumed, StringRef example) {
        std::string text = "to " + sortName(to);
        if (assumed)
          text += ", if the layout's index type is 32-bit";
        if (!example.empty())
          text += ": it does not hold with " + example.str();
        return text;
      };
      struct Pending {
        size_t job, instance;
        // The conversions open in it, with their types there.
        std::map<Key, std::pair<Sort, bool>> open;
        Result result;
      };
      std::vector<Pending> pending;
      for (size_t i = 0; i < fns.size(); ++i) {
        auto found = fns[i].refines || !genericFirst.count(fns[i].fn)
                         ? instances.end()
                         : instances.find(fns[i].fn);
        const Result &result = results[i];
        if (found == instances.end() ||
            llvm::none_of(result.obligations, [](const Obligation &ob) {
              return ob.conversion && ob.variant.empty();
            }))
          continue;
        SmallVector<Key> resultKeys = keys(result.obligations);
        SymbolTableCollection symbols;
        for (auto [j, instance] : llvm::enumerate(found->second)) {
          FunctionEncoder enc(
              fns[i].fn, module, symbols, solver,
              "f" + std::to_string(i) + ".t" + std::to_string(j), impls);
          enc.bindInstance(instance.chain, instance.kernel);
          std::map<Key, Answer> answers;
          Pending again{i, j, {}, {}};
          for (size_t k = 0; k < result.obligations.size(); ++k) {
            const Obligation &ob = result.obligations[k];
            if (!ob.conversion || !ob.variant.empty())
              continue;
            bool assumed = false, generic = false;
            std::optional<Sort> to =
                enc.conversionTarget(ob.conversion, assumed, generic);
            if (!to && generic) {
              genericCallers.insert({i, j, resultKeys[k]});
              continue;
            }
            if (!to) {
              answers[resultKeys[k]] = Answer::NotAnalyzed;
              instanceDetails[{i, j, resultKeys[k]}] =
                  "to a type that is not known";
              continue;
            }
            auto [answer, example] = byType(result, k, *to);
            answers[resultKeys[k]] = answer;
            instanceDetails[{i, j, resultKeys[k]}] =
                describe(*to, assumed, example);
            if (answer != Answer::Proven)
              again.open[resultKeys[k]] = {*to, assumed};
          }
          instanceAnswers[i].push_back({j, std::move(answers)});
          if (!again.open.empty())
            pending.push_back(std::move(again));
        }
      }
      for (size_t n = 0; n < pending.size(); ++n)
        pool.async([&, n] {
          Pending &job = pending[n];
          SymbolTableCollection symbols;
          std::string name = "f" + std::to_string(job.job) + ".c" +
                             std::to_string(job.instance);
          FunctionEncoder enc(fns[job.job].fn, module, symbols, solver, name,
                              impls);
          enc.checkConversions = checkConversions == "all" ? 2 : 1;
          enc.typeInvariants = typeInvariants;
          enc.checkDivision = checkDivision;
          enc.heapEffects = &heapEffects;
          const Instance &instance =
              instances.find(fns[job.job].fn.getOperation())
                  ->second[job.instance];
          enc.bindInstance(instance.chain, instance.kernel);
          std::set<Key> only;
          for (auto &entry : job.open)
            only.insert(entry.first);
          verify(enc, job.result, name, &only);
        });
      pool.wait();
      for (Pending &job : pending) {
        auto &list = instanceAnswers[job.job];
        auto entry = llvm::find_if(
            list, [&](auto &e) { return e.first == job.instance; });
        SmallVector<Key> jobKeys = keys(job.result.obligations);
        for (size_t k = 0; k < jobKeys.size() && entry != list.end(); ++k) {
          auto open = job.open.find(jobKeys[k]);
          const Obligation &ob = job.result.obligations[k];
          if (open == job.open.end() || !ob.variant.empty())
            continue;
          auto [to, assumed] = open->second;
          // The conversion's own obligation there, its type known; or as
          // in the function, with those for each type.
          std::pair<Answer, std::string> found =
              ob.conversion ? byType(job.result, k, to)
                            : std::pair<Answer, std::string>{
                                  job.result.answers[k], ob.counterexample};
          if (found.first == Answer::NotAnalyzed)
            continue;
          entry->second[jobKeys[k]] = found.first;
          instanceDetails[{job.job, job.instance, jobKeys[k]}] =
              describe(to, assumed, found.second);
        }
      }
    }
    // A kernel verified only for its instantiations: its obligations are
    // those of its instantiations, in order of first appearance, each
    // standing for its worst answer among them (the per-instantiation
    // answers then decide what is reported).
    if (!genericLaunched)
      for (InstanceJob &job : instanceJobs) {
        if (job.opaque)
          continue;
        Result &result = results[job.job];
        std::set<Key> have;
        for (const Key &key : keys(result.obligations))
          have.insert(key);
        if (result.obligations.empty()) {
          result.loops = job.result.loops;
          result.invariants = job.result.invariants;
        }
        for (auto [key, ob, answer] :
             llvm::zip(keys(job.result.obligations), job.result.obligations,
                       job.result.answers))
          if (have.insert(key).second) {
            result.obligations.push_back(ob);
            result.answers.push_back(Answer::NotAnalyzed);
          }
      }
    // The worst of an obligation's answers across instantiations.
    auto rank = [](Answer a) {
      switch (a) {
      case Answer::Unproven:
        return 3;
      case Answer::Unknown:
        return 2;
      case Answer::NotAnalyzed:
        return 1;
      default:
        return 0;
      }
    };
    // In a build (`checked-clauses`), a proof only removes a check if all it
    // may rest on is proven or checked at run time. Per function: every
    // precondition of a call in it is proven, or checked by this build (a
    // call that breaks one runs a callee nothing is known of); and every
    // function whose postconditions it assumes is in the standard library,
    // which is trusted, or is verified here with all its own postconditions
    // proven by proofs that can be relied on in the same way. The largest
    // set of functions with that property: mutual recursion does not
    // exclude any.
    std::vector<bool> reliable(results.size(), true);
    if (!checked.empty()) {
      DenseMap<Operation *, size_t> jobOf;
      for (auto [i, job] : llvm::enumerate(fns))
        if (!job.refines)
          jobOf.try_emplace(job.fn.getOperation(), i);
      DenseMap<Operation *, bool> allChecked;
      auto checksAll = [&](Operation *callee) {
        auto [it, inserted] = allChecked.try_emplace(callee, false);
        if (inserted) {
          SmallVector<bool> each =
              checkedPreconditions(cast<LIT::FnOp>(callee), checked);
          it->second =
              !each.empty() && llvm::all_of(each, [](bool c) { return c; });
        }
        return it->second;
      };
      std::vector<bool> postconditionsProven(results.size(), true);
      for (auto [i, result] : llvm::enumerate(results))
        for (auto [ob, answer] :
             llvm::zip(result.obligations, result.answers)) {
          if (answer == Answer::Proven)
            continue;
          // Of an invariant that no proof here assumes, nothing follows.
          if (!ob.invariant.empty() &&
              !solver.trustedInvariants.contains(ob.invariant))
            continue;
          if (ob.postcondition)
            postconditionsProven[i] = false;
          else if (ob.claim.empty() && ob.implementation.empty() &&
                   !(ob.checkedCallee && checksAll(ob.checkedCallee)))
            reliable[i] = false;
        }
      for (bool changed = true; changed;) {
        changed = false;
        for (auto [i, result] : llvm::enumerate(results)) {
          if (!reliable[i])
            continue;
          for (Operation *callee : result.assumedCallees) {
            auto it = jobOf.find(callee);
            bool trusted =
                it == jobOf.end()
                    ? packageOf(callee) == "std"
                    : postconditionsProven[it->second] && reliable[it->second];
            if (!trusted) {
              reliable[i] = false;
              changed = true;
              break;
            }
          }
        }
      }
    }
    unsigned total = 0, proven = 0, forInstances = 0, forCalled = 0, loops = 0,
             invariants = 0;
    // For `drop-proven-checks`: the direct calls of the verified functions,
    // with the function called, or null once one of the call's preconditions
    // is not proven generically.
    llvm::MapVector<Operation *, Operation *> checkedCalls;
    for (auto [i, result] : llvm::enumerate(results)) {
      loops += result.loops;
      invariants += result.invariants;
      SmallVector<Key> resultKeys = keys(result.obligations);
      for (auto [k, ob, answer] :
           llvm::enumerate(result.obligations, result.answers)) {
        // Answers an instantiation: see `Obligation::variant`.
        if (!ob.variant.empty())
          continue;
        ++total;
        if (ob.call) {
          bool ok = answer == Answer::Proven && ob.checkedCallee &&
                    reliable[i] &&
                    ob.call->getParentOfType<LIT::FnOp>() == fns[i].fn;
          auto it = checkedCalls.try_emplace(ob.call, ob.checkedCallee).first;
          if (!ok)
            it->second = nullptr;
        }
        StringRef what = !ob.invariant.empty() ? "invariant"
                         : ob.postcondition    ? "postcondition"
                                               : "precondition";
        // A refinement: `Box.get`'s precondition follows from
        // `Counter.get`'s; `Box.bump` establishes `Counter.bump`'s
        // postcondition.
        // `Deque.append` keeps the invariant of `Deque`.
        std::string claim =
            !ob.claim.empty()           ? ob.claim
            : !ob.invariant.empty()     ? "the invariant of '" + ob.invariant +
                                              "' where '" + ob.callee + "' returns"
            : ob.implementation.empty() ? ""
            : ob.postcondition
                ? "that '" + ob.implementation + "' establishes the " +
                      what.str() + " of '" + ob.callee + "'"
                : "that the precondition of '" + ob.implementation +
                      "' follows from that of '" + ob.callee + "'";
        if (answer == Answer::Proven) {
          ++proven;
          if (verbose && !claim.empty())
            mlir::emitRemark(ob.callLoc) << "proven " << claim;
          else if (verbose)
            mlir::emitRemark(ob.callLoc)
                << what << " of '" << ob.callee << "' proven";
          continue;
        }
        // Open in general: proven, or not, for each launched instantiation.
        SmallVector<std::pair<size_t, Answer>> perInstance;
        if (auto it = instanceAnswers.find(i); it != instanceAnswers.end())
          for (auto &[instance, answers] : it->second) {
            auto found = answers.find(resultKeys[k]);
            // An instantiation that has this call but fewer occurrences
            // of it unrolled a loop fewer times (`tile_n` iterations): it
            // has nothing to prove for this one.
            Key first = resultKeys[k];
            std::get<2>(first) = 0;
            if (found == answers.end() && answers.count(first))
              continue;
            if (genericCallers.count({i, instance, resultKeys[k]}))
              continue;
            perInstance.push_back({instance, found == answers.end()
                                                 ? Answer::NotAnalyzed
                                                 : found->second});
          }
        // Reported by the worst instantiation, if it is not checked
        // generically.
        if (!genericLaunched && launched(i) && !perInstance.empty()) {
          answer = Answer::Proven;
          for (auto &p : perInstance)
            if (rank(p.second) > rank(answer))
              answer = p.second;
        }
        if (!perInstance.empty() && llvm::all_of(perInstance, [](auto &p) {
              return p.second == Answer::Proven;
            })) {
          ++proven;
          bool called = genericFirst.count(fns[i].fn);
          ++(called ? forCalled : forInstances);
          if (verbose) {
            auto remark = mlir::emitRemark(ob.callLoc);
            if (claim.empty())
              remark << what << " of '" << ob.callee << "' proven";
            else
              remark << "proven " << claim;
            remark << " for the " << perInstance.size()
                   << (called ? " called" : " launched") << " instantiation"
                   << (perInstance.size() == 1 ? "" : "s");
          }
          continue;
        }
        // Not proven, and nothing that reaches it meets it: reported in a
        // build too. A warning, not an error: a test that an out-of-bounds
        // index aborts has such a call on purpose.
        bool never =
            answer == Answer::Unproven && ob.neverHolds && perInstance.empty();
        if (quiet && !never)
          continue;
        auto diag = mlir::emitWarning(ob.callLoc);
        switch (answer) {
        case Answer::Unproven:
          if (never && !claim.empty())
            diag << "never true here: " << claim;
          else if (never)
            diag << "the " << what << " of '" << ob.callee
                 << "' cannot hold here";
          else if (!claim.empty())
            diag << "cannot prove " << claim;
          else
            diag << "cannot prove the " << what << " of '" << ob.callee << "'";
          break;
        case Answer::Unknown:
          diag << "the " << what << " of '" << ob.callee
               << "' was not decided within the solver limits";
          break;
        default:
          if (ob.claim == kUnevaluatedConversion)
            diag << "not checked (the type is not evaluated here): " << claim;
          else if (ob.claim == kParametricConversion)
            diag << (perInstance.empty() ? "not checked (no call here gives "
                                           "the parameter a value): "
                                         : "cannot prove ")
                 << claim;
          else
            diag << "the " << what << " of '" << ob.callee
                 << "' is not analyzed yet (this control flow is not "
                    "supported)";
          break;
        }
        if (ob.claim.empty())
          diag.attachNote(ob.clauseLoc) << what << " declared here";
        else if (ob.clauseLoc != ob.callLoc)
          diag.attachNote(ob.clauseLoc) << "stated here";
        if (!ob.counterexample.empty() && perInstance.empty())
          diag.attachNote(ob.callLoc)
              << (never ? "with " : "it does not hold with ")
              << ob.counterexample;
        Operation *fn = fns[i].fn.getOperation();
        for (auto [instance, instanceAnswer] : perInstance)
          if (instanceAnswer != Answer::Proven) {
            const Instance &at = instances[fn][instance];
            bool called = genericFirst.count(fn);
            Diagnostic &note = diag.attachNote(at.launch);
            note << (instanceAnswer == Answer::Unknown
                         ? "not decided within the solver limits"
                         : "not proven")
                 << " for the instantiation "
                 << (called ? "called" : "launched") << " here"
                 << (genericLaunched && !called ? " either" : "");
            if (auto detail =
                    instanceDetails.find({i, instance, resultKeys[k]});
                detail != instanceDetails.end())
              note << " (" << detail->second << ")";
            if (at.via)
              diag.attachNote(*at.via) << "with the parameters given here";
          }
      }
    }
    // The conditions that are decided, of functions whose proofs hold up in
    // the program as it is built (`reliable`).
    unsigned conditionsAsked = 0, conditionsDecided = 0;
    for (auto [i, result] : llvm::enumerate(results)) {
      conditionsAsked += result.conditionsAsked;
      if (!reliable[i])
        continue;
      for (FunctionEncoder::DecidedCondition &c : result.conditions) {
        // One that nothing reaches stays: dropping it saves nothing, and
        // where what is known contradicts itself (a contract that is
        // trusted and wrong) every condition looks like one.
        if (c.unreachable)
          continue;
        ++conditionsDecided;
        Operation *holder = c.ifOp;
        if (c.arm)
          holder =
              c.ifOp.getElifRegions()[2 * (c.arm - 1)].front().getTerminator();
        OpOperand &cond = holder->getOpOperand(0);
        if (redundantConditions == "report") {
          // One written as a constant (`while True`) is meant to be.
          if (!cond.get().getDefiningOp<ParamConstantOp>())
            mlir::emitWarning(cond.get().getLoc())
                << "this condition is always " << (c.value ? "true" : "false")
                << " here";
          continue;
        }
        // Only the choice goes: what computes the condition stays, and is
        // removed by later passes if it has no effect.
        OpBuilder b(holder);
        cond.set(ParamConstantOp::create(
            b, holder->getLoc(),
            SIMDAttr::getScalarBool(b.getContext(), c.value)));
      }
    }
    if (!redundantConditions.empty() && !quiet)
      llvm::errs() << "verify-contracts: " << conditionsDecided << " of "
                   << conditionsAsked << " conditions are always true or "
                   << "always false\n";
    if (dropProvenChecks) {
      unsigned dropped = 0;
      DenseMap<Operation *, Operation *> uncheckedFns;
      for (auto &[call, callee] : checkedCalls)
        if (callee && callWithoutChecks(cast<LIT::CallOp>(call),
                                        cast<LIT::FnOp>(callee), uncheckedFns))
          ++dropped;
      if (!quiet)
        llvm::errs() << "verify-contracts: " << dropped << " of "
                     << checkedCalls.size()
                     << " calls with preconditions run without their checks\n";
    }
    if (quiet)
      return;
    llvm::errs() << "verify-contracts: " << proven << "/" << total
                 << " obligations proven (";
    if (forInstances)
      llvm::errs() << forInstances << " only for the launched instantiations; ";
    if (forCalled)
      llvm::errs() << forCalled << " only for the called instantiations; ";
    llvm::errs() << loops << " loops, " << invariants << " invariants)\n";
    if (stoppedScripts)
      llvm::errs() << "verify-contracts: " << stoppedScripts
                   << " solver runs were stopped at the " << wallSeconds
                   << " s cap, leaving " << stoppedQueries
                   << " queries unanswered: this result depends on the "
                      "machine's load\n";
    if (erroredScripts)
      llvm::errs() << "verify-contracts: the solver reported an error in "
                   << erroredScripts
                   << " scripts (a bug in verify-contracts: please report "
                      "it); their answers may miss facts and are not "
                      "cached\n";
  }
};

} // namespace
