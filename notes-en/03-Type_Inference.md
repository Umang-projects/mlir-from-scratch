# Ch4 — Type Inference (Shape Propagation)

> Quick revision: look at the pipeline diagram, concepts will come back

---

## Problem — Why `tensor<*xf64>`?

In Ch3, everything had unknown shapes — `tensor<*xf64>`.

```mlir
toy.func @multiply_transpose(%arg0: tensor<*xf64>, ...) -> tensor<*xf64>
```

It's a generic function — accepts tensors of any shape. Shape unknown at compile time.

**Problem:** Without concrete shapes, code generation is impossible. Machine code needs specific sizes.

---

## Solution — Two Passes Working Together

```
1. Inliner Pass     → bring function into caller
2. Shape Inference  → now shapes are visible, propagate them
```

**This order is mandatory** — inline first, then shapes become visible.

---

## Ch4 Pass Pipeline

```cpp
pm.addPass(mlir::createInlinerPass());          // module level

mlir::OpPassManager &optPM = pm.nest<mlir::toy::FuncOp>();
optPM.addPass(mlir::toy::createShapeInferencePass());
optPM.addPass(mlir::createCanonicalizerPass());
optPM.addPass(mlir::createCSEPass());
```

---

## What Each Pass Does

### 1. `createInlinerPass()` — At Module Level

Brings `multiply_transpose` into `main`.

**Why at module level?**
The function is defined outside `main`. The inliner needs to see both — the function definition and its call site. Only possible from module level.

```
BEFORE:
module {
  toy.func @multiply_transpose(...) { ... }  ← separate function
  toy.func @main() {
    toy.generic_call @multiply_transpose(...)  ← call
  }
}

AFTER:
module {
  toy.func @main() {
    // multiply_transpose body is now here
    // generic_call is gone
  }
}
```

---

### 2. `createShapeInferencePass()` — Inside FuncOp

Now that `main` has actual shapes (`tensor<2x3xf64>`), Shape Inference propagates them:

```
input: tensor<2x3xf64>
    ↓  transpose
output: tensor<3x2xf64>   ← shape flipped
    ↓  mul
output: tensor<3x2xf64>   ← same shape
```

`*` → concrete shape for every op.

---

### 3. `createCanonicalizerPass()` — Inside FuncOp

Removes redundant ops — useless reshapes, redundant transposes, etc.

---

### 4. `createCSEPass()` — Inside FuncOp

**CSE = Common Subexpression Elimination**

Don't compute the same thing twice. Source had:
```toy
var c = multiply_transpose(a, b);   // transpose(a) * transpose(b)
var d = multiply_transpose(b, a);   // transpose(b) * transpose(a)
```

Since `a == b` (same matrix) → both produce the same result → compute once.

```mlir
// Without CSE:
%1 = toy.mul %0, %0
%2 = toy.mul %0, %0   ← duplicate!

// After CSE:
%1 = toy.mul %0, %0   ← computed only once
```

---

## Nested PassManager — `pm.nest<FuncOp>()`

```cpp
mlir::OpPassManager &optPM = pm.nest<mlir::toy::FuncOp>();
optPM.addPass(pass1);
optPM.addPass(pass2);
```

`nest<FuncOp>()` = "create another pipeline that runs only inside FuncOp."

`addNestedPass<FuncOp>()` was for a single pass. `nest()` is for chaining multiple passes inside FuncOp.

---

## Before vs After — Full Difference

```mlir
-- WITHOUT -opt --
toy.func private @multiply_transpose(%arg0: tensor<*xf64>...) {  ← separate, unknown shapes
  ...
}
toy.func @main() {
  toy.generic_call @multiply_transpose(...)  ← function call
}

-- WITH -opt --
toy.func @main() {
  %0 = toy.constant ... : tensor<2x3xf64>      ← concrete shape
  %1 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
  %2 = toy.mul %1, %1 : tensor<3x2xf64>        ← %1 reused (CSE)
  toy.print %2
}
```

What happened:
- `multiply_transpose` → inlined
- `tensor<*xf64>` → `tensor<3x2xf64>`
- Two `generic_call`s → one `toy.mul` (CSE detected same computation)

---

## Why Pass Order Matters

```
❌ WRONG ORDER:
ShapeInference → Inliner
(ShapeInference can't propagate * — function is still separate)

✅ CORRECT ORDER:
Inliner → ShapeInference → Canonicalizer → CSE
(First inline, then shapes visible, then cleanup)
```

Every pass uses the output of the previous one.

---

## Key Takeaway

> Type Inference is not one pass — it's a **chain of passes** where each enables the next.

```
Inliner made shapes visible
    ↓
ShapeInference propagated * → concrete
    ↓
Canonicalizer cleaned up redundant ops
    ↓
CSE eliminated duplicate computations
```

---

## Next Session
- [x] Inliner pass understood
- [x] Shape inference understood
- [x] CSE understood
- [x] Pass ordering importance understood
- [ ] Ch5 Dialect Lowering — Toy → Affine/LLVM
