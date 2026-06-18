# Ch4 — Type Inference (Shape Propagation)

> Revision ke liye: pipeline diagram dekh, concept yaad aa jaayega

---

## Problem — `tensor<*xf64>` Kyun Hota Hai?

Ch3 mein sab kuch `tensor<*xf64>` tha — shape unknown thi.

```mlir
toy.func @multiply_transpose(%arg0: tensor<*xf64>, ...) -> tensor<*xf64>
```

Generic function hai — kisi bhi shape ke tensors le sakta hai. Compile time pe shape pata nahi.

**Problem:** Agar shape pata nahi toh code generate karna mushkil hai. Machine code ke liye concrete sizes chahiye.

---

## Solution — Do Passes Milke Kaam Karte Hain

```
1. Inliner Pass     → function ko caller mein le aao
2. Shape Inference  → ab shapes visible hain, propagate karo
```

**Yahi order zaroori hai** — pehle inline, tab shape pata chalti hai.

---

## Ch4 Ka Pass Pipeline

```cpp
pm.addPass(mlir::createInlinerPass());          // module level

mlir::OpPassManager &optPM = pm.nest<mlir::toy::FuncOp>();
optPM.addPass(mlir::toy::createShapeInferencePass());
optPM.addPass(mlir::createCanonicalizerPass());
optPM.addPass(mlir::createCSEPass());
```

---

## Har Pass Kya Karta Hai

### 1. `createInlinerPass()` — Module Level Pe

`multiply_transpose` function ko `main` ke andar le aata hai.

**Module level pe kyun?**
Function `main` ke bahar defined hota hai. Inliner ko dono dekhne hote hain — function definition aur uska call. Ye sirf module level se possible hai.

```
PEHLE:
module {
  toy.func @multiply_transpose(...) { ... }  ← alag function
  toy.func @main() {
    toy.generic_call @multiply_transpose(...)  ← call
  }
}

BAAD MEIN:
module {
  toy.func @main() {
    // multiply_transpose ka code yahan aa gaya
    // generic_call gayab
  }
}
```

---

### 2. `createShapeInferencePass()` — FuncOp Ke Andar

Ab `main` mein actual shapes dikh rahi hain — `tensor<2x3xf64>`.
Shape Inference propagate karta hai:

```
input: tensor<2x3xf64>
    ↓  transpose
output: tensor<3x2xf64>   ← shape flip ho gayi
    ↓  mul
output: tensor<3x2xf64>   ← same shape
```

`*` → concrete shape ho jaati hai har op ke liye.

---

### 3. `createCanonicalizerPass()` — FuncOp Ke Andar

Redundant ops hata deta hai — jaise bekaar reshapes.

---

### 4. `createCSEPass()` — FuncOp Ke Andar

**CSE = Common Subexpression Elimination**

Same computation baar baar mat karo. Source mein tha:
```toy
var c = multiply_transpose(a, b);   // transpose(a) * transpose(b)
var d = multiply_transpose(b, a);   // transpose(b) * transpose(a)
```

`a == b` hai (same matrix) → dono same result dete hain → ek baar compute karo.

```mlir
// Bina CSE:
%1 = toy.mul %0, %0
%2 = toy.mul %0, %0   ← duplicate!

// CSE ke baad:
%1 = toy.mul %0, %0   ← sirf ek baar
```

---

## Nested PassManager — `pm.nest<FuncOp>()`

```cpp
mlir::OpPassManager &optPM = pm.nest<mlir::toy::FuncOp>();
optPM.addPass(pass1);
optPM.addPass(pass2);
```

`nest<FuncOp>()` = "ek aur pipeline banao jo sirf FuncOp ke andar chalegi."

`addNestedPass<FuncOp>()` ek pass ke liye tha. `nest()` ek se zyada passes ek saath FuncOp ke andar chalane ke liye.

---

## Before vs After — Poora Difference

```mlir
-- BINA -opt --
toy.func private @multiply_transpose(%arg0: tensor<*xf64>...) {  ← alag function, unknown shapes
  ...
}
toy.func @main() {
  toy.generic_call @multiply_transpose(...)  ← function call
}

-- -opt KE BAAD --
toy.func @main() {
  %0 = toy.constant ... : tensor<2x3xf64>      ← concrete shape
  %1 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
  %2 = toy.mul %1, %1 : tensor<3x2xf64>        ← %1 reuse
  toy.print %2
}
```

Kya kya hua:
- `multiply_transpose` → inline ho gayi
- `tensor<*xf64>` → `tensor<3x2xf64>`
- Do `generic_call` → ek `toy.mul` (CSE ne detect kiya same computation)

---

## Pass Order Kyun Matter Karta Hai

```
❌ GALAT ORDER:
ShapeInference → Inliner
(ShapeInference * ko propagate nahi kar sakti — function abhi bhi alag hai)

✅ SAHI ORDER:
Inliner → ShapeInference → Canonicalizer → CSE
(Pehle inline, tab shapes visible, tab cleanup)
```

Har pass pichle pass ka output use karta hai.

---

## Key Takeaway

> Type Inference ek pass nahi hai — **passes ki chain** hai jisme har pass agle ko enable karta hai.

```
Inliner ne shapes visible kiye
    ↓
ShapeInference ne * → concrete
    ↓
Canonicalizer ne cleanup kiya
    ↓
CSE ne duplicates hataye
```

---

## Agle Session Mein
- [x] Inliner pass samjha
- [x] Shape inference samjha
- [x] CSE samjha
- [x] Pass order ka importance samjha
- [ ] Ch5 Dialect Lowering — Toy → Affine/LLVM
