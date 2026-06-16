# MLIR Basics — Day 1

---

## Why Does MLIR Exist?

**Problem:** PyTorch, TensorFlow — every framework had its own separate IR. No sharing, no reuse.

**Solution:** MLIR = **Multi-Level Intermediate Representation**
- Multiple abstraction levels within a single framework
- Each level is a **Dialect**

```
Source Code (Python/C++)
       ↓
  [Toy Dialect]      ← high level, domain specific  →  toy.add, toy.mul
       ↓
  [Linalg Dialect]   ← mid level, math ops          →  linalg.matmul
       ↓
  [LLVM Dialect]     ← low level, machine close      →  llvm.add
       ↓
  Machine Code
```

Optimizations can happen at every level — all within the same framework.

---

## What is a Dialect?

Simply a **namespace + collection of operations**.

```
toy    dialect →  toy.add, toy.mul, toy.transpose, toy.print
arith  dialect →  arith.addi, arith.mulf
func   dialect →  func.func, func.return
```

---

## The 4 Building Blocks of MLIR IR

### 1. Operation
Every computation is an Operation. Format:
```
dialect_name.operation_name
```
```mlir
toy.transpose    ← transpose op from the toy dialect
arith.addi       ← integer add op from the arith dialect
```

### 2. Value (`%0`, `%arg0`)
- Always prefixed with `%`
- **SSA Rule:** every `%` variable is defined exactly **once**
- `%arg0` → came from **outside** (function parameter)
- `%0` → produced **inside** by an operation (operation result)

```mlir
toy.func @foo(%arg0: tensor<*xf64>) {   ← %arg0 came from outside
  %0 = toy.transpose(%arg0 ...)          ← %0 produced inside
```

### 3. Type (`tensor<2x3xf64>`)
```
tensor<2x3xf64>   →  2x3 matrix, 64-bit float
tensor<*xf64>     →  unknown shape, 64-bit float (* = known at runtime)
tensor<6xf64>     →  flat 1D array, 6 elements, 64-bit float
```

### 4. Attribute (`dense<...>`)
Compile-time **constant data**:
```mlir
toy.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf64>
```

---

## Reading Real MLIR — Toy Example

**Source (Toy language):**
```toy
def multiply_transpose(a, b) {
  return transpose(a) * transpose(b);
}
```

**Generated MLIR (`toyc-ch2 file.toy -emit=mlir`):**
```mlir
toy.func @multiply_transpose(%arg0: tensor<*xf64>, %arg1: tensor<*xf64>) -> tensor<*xf64> {
  %0 = toy.transpose(%arg0 : tensor<*xf64>) to tensor<*xf64>
  %1 = toy.transpose(%arg1 : tensor<*xf64>) to tensor<*xf64>
  %2 = toy.mul %0, %1 : tensor<*xf64>
  toy.return %2 : tensor<*xf64>
}
```

**Source → IR Mapping:**
```
a            →  %arg0
b            →  %arg1
transpose(a) →  %0 = toy.transpose(%arg0...)
transpose(b) →  %1 = toy.transpose(%arg1...)
a * b        →  %2 = toy.mul %0, %1
return       →  toy.return %2
```

---

## What is a Pass?

> **Pass = take IR → transform it → return IR**

```
IR (before)  →  [Pass]  →  IR (after)
```

**Real example — `trivial_reshape.toy`:**

```toy
var a<2,1> = [1, 2];
var b<2,1> = a;      ← copy, same shape
var c<2,1> = b;      ← copy, same shape
print(c);
```

**Without optimization (3 redundant reshapes):**
```mlir
%0 = toy.constant dense<[1.0, 2.0]> : tensor<2xf64>
%1 = toy.reshape(%0 : tensor<2xf64>) to tensor<2x1xf64>
%2 = toy.reshape(%1 : tensor<2x1xf64>) to tensor<2x1xf64>   ← REDUNDANT
%3 = toy.reshape(%2 : tensor<2x1xf64>) to tensor<2x1xf64>   ← REDUNDANT
toy.print %3
```

**After the pass (`-opt` flag):**
```mlir
%0 = toy.constant dense<[[1.0], [2.0]]> : tensor<2x1xf64>
toy.print %0
```

3 reshapes → 0 reshapes. The pass detected that reshaping to the same shape is pointless and eliminated all redundant operations.

---

## Pass Writing Skeleton — Always the Same

```cpp
struct MyPattern : public mlir::OpRewritePattern<TargetOp> {
  MyPattern(mlir::MLIRContext *context)
      : OpRewritePattern<TargetOp>(context, 1) {}

  llvm::LogicalResult
  matchAndRewrite(TargetOp op, mlir::PatternRewriter &rewriter) const override {

    // Step 1: Check the condition
    if (condition not met)
      return failure();   // no match — skip

    // Step 2: Apply the replacement
    rewriter.replaceOp(op, replacement);
    return success();     // match found — done
  }
};
```

**The only three things that change:**
1. `TargetOp` → which op to match
2. Condition → what to check
3. Replacement → what to replace with

---

## Real Pass — SimplifyRedundantTranspose

**Goal:** `transpose(transpose(x))` → `x`

```cpp
struct SimplifyRedundantTranspose : public mlir::OpRewritePattern<TransposeOp> {
  ...
  llvm::LogicalResult
  matchAndRewrite(TransposeOp op, mlir::PatternRewriter &rewriter) const override {

    mlir::Value input = op.getOperand();                          // get current transpose's input
    TransposeOp inputOp = input.getDefiningOp<TransposeOp>();    // is that input also a transpose?

    if (!inputOp)
      return failure();   // no → no match

    rewriter.replaceOp(op, {inputOp.getOperand()});  // replace with x
    return success();
  }
};
```

**Visual:**
```
transpose( transpose( x ) )
    ↑           ↑       ↑
   op        inputOp   .getOperand() → return this
```

---

## Extracting Op Info from `.td` Files

Look up the op in the `.td` file:
```tablegen
def MulOp : Toy_Op<"mul"> {
  let arguments = (ins F64Tensor:$lhs, F64Tensor:$rhs);
  let results = (outs F64Tensor);
}
```

**Rule:** `$lhs` in TableGen → `op.getLhs()` in C++ (auto-generated by TableGen)

```
$lhs   →  op.getLhs()
$rhs   →  op.getRhs()
$input →  op.getInput()
```

---

## Key APIs — Quick Reference

| Task | API |
|------|-----|
| Get op's input | `op.getOperand()` or `op.getLhs()` |
| Find which op produced a value | `value.getDefiningOp<SomeOp>()` |
| Replace an op with a new value | `rewriter.replaceOp(op, newValue)` |
| Delete an op | `rewriter.eraseOp(op)` |
| No match found | `return failure()` |
| Match applied successfully | `return success()` |

---

## Commands Used Today

```bash
# Compile Toy source to MLIR IR
/workspace/llvm-project/build/bin/toyc-ch2 file.toy -emit=mlir 2>&1

# Without optimization
/workspace/llvm-project/build/bin/toyc-ch3 file.toy -emit=mlir 2>&1

# With optimization pass
/workspace/llvm-project/build/bin/toyc-ch3 file.toy -emit=mlir -opt 2>&1

# Find all .toy files
find /workspace/llvm-project/mlir/test -name "*.toy"
```

---

## Next Session
- [ ] Write our first custom pass (`SimplifyMulByOne`)
- [ ] Add it to `ToyCombine.cpp`
- [ ] Compile and run it
