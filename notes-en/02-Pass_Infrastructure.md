# Pass Infrastructure — Day 2

> Quick revision: look at the flow diagrams, concepts will come back

---

## What is a PassManager?

A **pipeline** — add passes to it, they run one after another.

```
PassManager
    ├── Pass 1
    ├── Pass 2
    └── Pass 3
```

Like a conveyor belt — IR moves through it, each pass does something.

---

## PassManager in toyc.cpp

```cpp
if (enableOpt) {
    mlir::PassManager pm(module.get()->getName());  // create pipeline
    
    pm.addNestedPass<mlir::toy::FuncOp>(mlir::createCanonicalizerPass());
    //      ↑                                    ↑
    //  run inside FuncOp               which pass to run
    
    pm.run(*module);  // execute
}
```

**`addNestedPass<FuncOp>`** — this pass runs only on ops **inside** `toy.func`.

`toy.mul`, `toy.transpose` — these live inside functions, not at module level. So we need to go inside `FuncOp`.

---

## CanonicalizerPass Connection

```
pm.addNestedPass<FuncOp>(createCanonicalizerPass())
                                    ↓
              visits every op
                                    ↓
              calls getCanonicalizationPatterns()
                                    ↓
              runs matchAndRewrite
```

You wrote `SimplifyMulByOne` → registered in `getCanonicalizationPatterns` → CanonicalizerPass calls it automatically.

**You never directly call your pattern — the framework does.**

---

## Canonicalization Pattern vs Standalone Pass

| | Canonicalization | Standalone Pass |
|---|---|---|
| Control | MLIR's responsibility | Your responsibility |
| Trigger | Via CanonicalizerPass | Directly in PassManager |
| When to use | Simple 1-1 patterns | Complex logic |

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

// 2. Factory function — used by PassManager
std::unique_ptr<mlir::Pass> createMulOptPass() {
  return std::make_unique<MulOptPass>();
}
```

---

## Inside runOnOperation() — Three Lines

```cpp
mlir::RewritePatternSet patterns(&getContext());
```
Create a **bag** of patterns. Multiple patterns can go in here.

```cpp
patterns.add<SimplifyMulByOne>(&getContext());
```
Add your pattern to the bag.

```cpp
mlir::applyPatternsGreedily(getOperation(), std::move(patterns))
```
`getOperation()` = current FuncOp being processed.
"Greedy" = keep trying until no more changes happen.

---

## Adding Your Pass to PassManager

```cpp
// Replace CanonicalizerPass with your pass
pm.addNestedPass<mlir::toy::FuncOp>(createMulOptPass());

// Or chain both
pm.addNestedPass<mlir::toy::FuncOp>(mlir::createCanonicalizerPass());
pm.addNestedPass<mlir::toy::FuncOp>(createMulOptPass());
```

---

## Declarative Patterns — The `.td` Shortcut

For simple patterns, skip C++ — write directly in `.td`:

```tablegen
// 20 lines of C++ → 2 lines in .td
def ReshapeReshapeOptPattern : Pat<
  (ReshapeOp(ReshapeOp $arg)),   // match: reshape(reshape(x))
  (ReshapeOp $arg)>;              // replace: reshape(x)
```

**`Pat<match, replace>`** — that's it.

Use when: simple 1-1 replacement.
Don't use when: complex conditions, creating multiple ops, custom logic.

---

## Out-of-Tree Build Setup

No need to modify LLVM — build your own project:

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
# For your pass
add_library(SimplifyMulByOne STATIC MulOptPass.cpp)
target_link_libraries(SimplifyMulByOne PRIVATE MLIRIR MLIRPass MLIRTransforms)
```

Build:
```bash
mkdir build && cd build
cmake .. -G Ninja
ninja
```

---

## Key APIs — Quick Reference

| Task | API |
|------|-----|
| Create pipeline | `mlir::PassManager pm(...)` |
| Add a pass | `pm.addNestedPass<FuncOp>(...)` |
| Run pipeline | `pm.run(*module)` |
| Pattern bag | `mlir::RewritePatternSet patterns(...)` |
| Add pattern | `patterns.add<MyPattern>(...)` |
| Apply patterns | `mlir::applyPatternsGreedily(...)` |
| Fail the pass | `signalPassFailure()` |
| Factory function | `std::make_unique<MyPass>()` |

---

## Next Session
- [x] PassManager understood
- [x] Standalone pass written
- [x] Out-of-tree build configured
- [ ] Ch4 Type Inference
- [ ] Ch5 Dialect Lowering
