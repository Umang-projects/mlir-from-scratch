# Pass Infrastructure — Day 2

> Revision ke liye: flow diagram dekh, concept yaad aa jaayega

---

## PassManager Kya Hai?

Ek **pipeline** — jisme passes daalo, ek ke baad ek chalte hain.

```
PassManager
    ├── Pass 1
    ├── Pass 2
    └── Pass 3
```

Jaise conveyor belt — IR ek jagah se doosri jagah jaata hai, har pass kuch karta hai.

---

## toyc.cpp mein PassManager ka use

```cpp
if (enableOpt) {
    mlir::PassManager pm(module.get()->getName());  // pipeline banao
    
    pm.addNestedPass<mlir::toy::FuncOp>(mlir::createCanonicalizerPass());
    //      ↑                                    ↑
    //  FuncOp ke andar                    kaunsa pass
    
    pm.run(*module);  // chalaao
}
```

**`addNestedPass<FuncOp>`** — matlab ye pass sirf `toy.func` ke **andar** wale ops pe apply hoga.

`toy.mul`, `toy.transpose` — ye sab function ke andar hote hain, module level pe nahi. Isliye `FuncOp` ke andar jaana padta hai.

---

## CanonicalizerPass Ka Connection

```
pm.addNestedPass<FuncOp>(createCanonicalizerPass())
                                    ↓
              har op pe jaata hai
                                    ↓
              getCanonicalizationPatterns() call karta hai
                                    ↓
              matchAndRewrite chalta hai
```

Tune `SimplifyMulByOne` likha → `getCanonicalizationPatterns` mein register kiya → CanonicalizerPass automatically usse call karta hai.

**Tu directly call nahi karta apna pattern — framework karta hai.**

---

## Canonicalization Pattern vs Standalone Pass

| | Canonicalization | Standalone Pass |
|---|---|---|
| Control | MLIR ke hawaale | Tere hawaale |
| Trigger | CanonicalizerPass | Seedha PassManager mein |
| Kab use karein | Simple 1-1 patterns | Complex logic |

---

## Standalone Pass — Structure

```cpp
// 1. Pass class
struct MulOptPass
    : public mlir::PassWrapper<MulOptPass,
                               mlir::OperationPass<mlir::toy::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MulOptPass)
  
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<SimplifyMulByOne>(&getContext());

    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

// 2. Factory function — PassManager isse use karta hai
std::unique_ptr<mlir::Pass> createMulOptPass() {
  return std::make_unique<MulOptPass>();
}
```

---

## runOnOperation() Ke Andar — Teen Lines

```cpp
mlir::RewritePatternSet patterns(&getContext());
```
Patterns ka **bag** banao. Multiple patterns ek saath daal sakte ho.

```cpp
patterns.add<SimplifyMulByOne>(&getContext());
```
Apna pattern bag mein daalo.

```cpp
mlir::applyPatternsGreedily(getOperation(), std::move(patterns))
```
`getOperation()` = current FuncOp.
"Greedy" = baar baar try karo jab tak koi change na ho.

---

## PassManager mein Apna Pass Add Karna

```cpp
// CanonicalizerPass ki jagah apna pass
pm.addNestedPass<mlir::toy::FuncOp>(createMulOptPass());

// Ya dono saath mein
pm.addNestedPass<mlir::toy::FuncOp>(mlir::createCanonicalizerPass());
pm.addNestedPass<mlir::toy::FuncOp>(createMulOptPass());
```

---

## Declarative Patterns — `.td` Wala Shortcut

Simple patterns ke liye C++ nahi likhna padta — `.td` mein seedha likho:

```tablegen
// C++ mein 20 lines → .td mein 2 lines
def ReshapeReshapeOptPattern : Pat<
  (ReshapeOp(ReshapeOp $arg)),   // match: reshape(reshape(x))
  (ReshapeOp $arg)>;              // replace: reshape(x)
```

**`Pat<match, replace>`** — bas itna.

Kab use karein: simple 1-1 replacement.
Kab nahi: complex conditions, multiple ops banana, custom logic.

---

## Out-of-Tree Build Setup

LLVM ke andar modify karne ki zarurat nahi — apna alag project banao:

```cmake
# CMakeLists.txt
find_package(MLIR REQUIRED CONFIG
  PATHS /workspace/llvm-project/build/lib/cmake/mlir)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(AddLLVM)
include(AddMLIR)
```

```cmake
# Pass ke liye
add_library(SimplifyMulByOne STATIC MulOptPass.cpp)
target_link_libraries(SimplifyMulByOne PRIVATE MLIRIR MLIRPass MLIRTransforms)
```

Build karo:
```bash
mkdir build && cd build
cmake .. -G Ninja
ninja
```

---

## Key APIs — Yaad Rakhne Wale

| Kaam | API |
|------|-----|
| Pipeline banao | `mlir::PassManager pm(...)` |
| Pass add karo | `pm.addNestedPass<FuncOp>(...)` |
| Pipeline chalaao | `pm.run(*module)` |
| Patterns ka bag | `mlir::RewritePatternSet patterns(...)` |
| Pattern daalo | `patterns.add<MyPattern>(...)` |
| Patterns apply karo | `mlir::applyPatternsGreedily(...)` |
| Pass fail karo | `signalPassFailure()` |
| Factory function | `std::make_unique<MyPass>()` |

---

## Agle Session Mein
- [x] PassManager samjha
- [x] Standalone pass likha
- [x] Out-of-tree build setup kiya
- [ ] Ch4 Type Inference (next)
- [ ] Ch5 Dialect Lowering
