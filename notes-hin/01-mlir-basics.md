# MLIR Basics — Day 1

---

## MLIR Kyun Exist Karta Hai?

**Problem:** PyTorch, TensorFlow — sab ke apne alag IRs the. Koi sharing nahi, koi reuse nahi.

**Solution:** MLIR = **Multi-Level Intermediate Representation**
- Ek hi framework mein **multiple abstraction levels** rakh sakte ho
- Har level ek **Dialect** hai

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

Har level pe **optimizations** ho sakti hain — aur ye sab ek hi framework mein.

---

## Dialect Kya Hai?

Bas ek **namespace + operations ka collection**.

```
toy    dialect →  toy.add, toy.mul, toy.transpose, toy.print
arith  dialect →  arith.addi, arith.mulf
func   dialect →  func.func, func.return
```

---

## MLIR IR Ke 4 Building Blocks

### 1. Operation
Har kaam ek operation hai. Format:
```
dialect_name.operation_name
```
```mlir
toy.transpose    ← toy dialect ki transpose op
arith.addi       ← arith dialect ki integer add op
```

### 2. Value (`%0`, `%arg0`)
- `%` se hamesha start hota hai
- **SSA Rule:** har `%` variable sirf **ek baar define** hota hai
- `%arg0` → **bahar se aaya** (function parameter)
- `%0` → **andar operation se bana** (operation ka result)

```mlir
toy.func @foo(%arg0: tensor<*xf64>) {   ← %arg0 bahar se aaya
  %0 = toy.transpose(%arg0 ...)          ← %0 andar bana
```

### 3. Type (`tensor<2x3xf64>`)
```
tensor<2x3xf64>   →  2x3 matrix, float64
tensor<*xf64>     →  unknown shape, float64 (* = runtime pe pata chalega)
tensor<6xf64>     →  flat 1D, 6 elements, float64
```

### 4. Attribute (`dense<...>`)
Compile time ka **fixed data**:
```mlir
toy.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf64>
```

---

## Actual MLIR Dekhna — Toy Example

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

**Mapping:**
```
a           →  %arg0
b           →  %arg1
transpose(a)→  %0 = toy.transpose(%arg0...)
transpose(b)→  %1 = toy.transpose(%arg1...)
a * b       →  %2 = toy.mul %0, %1
return      →  toy.return %2
```

---

## Pass Kya Hota Hai?

> **Pass = IR lelo → transform karo → IR do**

```
IR (before)  →  [Pass]  →  IR (after)
```

**Real example — `trivial_reshape.toy`:**

```toy
var a<2,1> = [1, 2];
var b<2,1> = a;      ← same shape copy
var c<2,1> = b;      ← same shape copy
print(c);
```

**Bina pass ke (3 redundant reshapes):**
```mlir
%0 = toy.constant dense<[1.0, 2.0]> : tensor<2xf64>
%1 = toy.reshape(%0 : tensor<2xf64>) to tensor<2x1xf64>
%2 = toy.reshape(%1 : tensor<2x1xf64>) to tensor<2x1xf64>   ← BEKAAR
%3 = toy.reshape(%2 : tensor<2x1xf64>) to tensor<2x1xf64>   ← BEKAAR
toy.print %3
```

**Pass ke baad (`-opt` flag):**
```mlir
%0 = toy.constant dense<[[1.0], [2.0]]> : tensor<2x1xf64>
toy.print %0
```

3 reshapes → 0 reshapes. Pass ne detect kiya same shape pe reshape bakwaas hai.

---

## Pass Likhne Ka Skeleton — Hamesha Same

```cpp
struct MeraPattern : public mlir::OpRewritePattern<KaunsiOp> {
  MeraPattern(mlir::MLIRContext *context)
      : OpRewritePattern<KaunsiOp>(context, 1) {}

  llvm::LogicalResult
  matchAndRewrite(KaunsiOp op, mlir::PatternRewriter &rewriter) const override {

    // Step 1: Condition check karo
    if (condition nahi mili)
      return failure();   // match nahi — chhoddo

    // Step 2: Replace karo
    rewriter.replaceOp(op, replacement);
    return success();     // match mila — done
  }
};
```

**Teeno cheezein jo badlti hain:**
1. `KaunsiOp` → kis op pe apply karna hai
2. Condition → kya check karna hai
3. Replacement → kya se replace karna hai

---

## Real Pass — SimplifyRedundantTranspose

**Goal:** `transpose(transpose(x))` → `x`

```cpp
struct SimplifyRedundantTranspose : public mlir::OpRewritePattern<TransposeOp> {
  ...
  llvm::LogicalResult
  matchAndRewrite(TransposeOp op, mlir::PatternRewriter &rewriter) const override {

    mlir::Value input = op.getOperand();                          // transpose ka input lo
    TransposeOp inputOp = input.getDefiningOp<TransposeOp>();    // kya wo bhi transpose hai?

    if (!inputOp)
      return failure();   // nahi hai → match nahi

    rewriter.replaceOp(op, {inputOp.getOperand()});  // x se replace kardo
    return success();
  }
};
```

**Visual:**
```
transpose( transpose( x ) )
    ↑           ↑       ↑
   op        inputOp   .getOperand() → ye return kardo
```

---

## .td File Se Op Info Kaise Nikalte Hain

`.td` file mein op dekhte hain:
```tablegen
def MulOp : Toy_Op<"mul"> {
  let arguments = (ins F64Tensor:$lhs, F64Tensor:$rhs);
  let results = (outs F64Tensor);
}
```

**Rule:** `$lhs` → C++ mein `op.getLhs()` ban jaata hai (TableGen auto-generate karta hai)

```
$lhs   →  op.getLhs()
$rhs   →  op.getRhs()
$input →  op.getInput()
```

---

## Key APIs — Yaad Rakhne Wale

| Kaam | API |
|------|-----|
| Op ka input lo | `op.getOperand()` ya `op.getLhs()` |
| Kisi value ko kisne banaya | `value.getDefiningOp<SomeOp>()` |
| Op ko replace karo | `rewriter.replaceOp(op, newValue)` |
| Op delete karo | `rewriter.eraseOp(op)` |
| Match nahi mila | `return failure()` |
| Match mila, done | `return success()` |

---

## Commands Jo Aaj Chalaye

```bash
# Toy source → MLIR IR generate karo
/workspace/llvm-project/build/bin/toyc-ch2 file.toy -emit=mlir 2>&1

# Bina optimization
/workspace/llvm-project/build/bin/toyc-ch3 file.toy -emit=mlir 2>&1

# Pass ke saath
/workspace/llvm-project/build/bin/toyc-ch3 file.toy -emit=mlir -opt 2>&1

# .toy files dhundho
find /workspace/llvm-project/mlir/test -name "*.toy"
```

---

## Agle Session Mein
- [ ] Apna pehla pass likhna (`SimplifyMulByOne`)
- [ ] `ToyCombine.cpp` mein add karna
- [ ] Compile aur run karna
