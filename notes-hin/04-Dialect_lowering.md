# Ch5 — Dialect Lowering (Partial)

> Revision ke liye: before/after IR compare karo, concept yaad aa jaayega

---

## Lowering Kya Hai?

> **Lowering = Abstract ops → Concrete ops**

```
Toy Dialect (abstract — "kya karna hai")
        ↓  [Lowering Pass]
Affine Dialect (concrete — "exactly kaise karna hai")
```

Compiler ko eventually machine code banana hai — machine code ke liye concrete loops, memory addresses chahiye. Lowering yahi karta hai.

---

## Partial Lowering — Ek Baar Mein Sab Nahi

Ch5 mein **sirf computation ops** lower hue:
- `toy.transpose` → affine loops
- `toy.mul` → `arith.mulf`
- `toy.constant` → `arith.constant` + `affine.store`

**`toy.print` nahi hua** — intentionally. I/O operations alag pass mein lower hote hain (Ch6 mein).

```
Toy Dialect
    ↓  Ch5
Affine + arith + memref + toy.print (mixed IR!)
    ↓  Ch6
LLVM Dialect (fully lowered)
    ↓
Machine Code
```

**Ye valid hai MLIR mein** — alag dialects ek saath ek IR mein reh sakte hain.

---

## Kya Kya Badla — Before vs After

```
toy.func       →   func.func
toy.constant   →   arith.constant (6 alag constants)
toy.transpose  →   affine.for loops + affine.load/store
toy.mul        →   arith.mulf
tensor<>       →   memref<>
(kuch nahi)    →   memref.alloc + memref.dealloc
toy.print      →   toy.print (unchanged!)
```

---

## `tensor` vs `memref` — Important Fark

| `tensor` | `memref` |
|----------|----------|
| Abstract — kahan store hai pata nahi | Actual memory buffer |
| Value semantics (immutable) | Reference semantics (mutable) |
| High-level ops mein | Low-level ops mein |
| `toy.mul %a, %b` | `affine.load`, `affine.store` |

Lowering ke time **tensor → memref** hota hai — abstract se physical memory.

---

## affine Dialect Kya Hai?

Structured loops aur memory access ke liye:

```mlir
affine.for %i = 0 to 3 {       ← for loop (i = 0,1,2)
  affine.for %j = 0 to 2 {     ← nested loop (j = 0,1)
    affine.load %mem[%i, %j]    ← memory se read
    affine.store %val, %mem[%i, %j]  ← memory mein write
  }
}
```

**"Affine"** = loop bounds aur indices linear expressions hain — compiler analysis ke liye acha.

---

## Transpose Loop — Index Swap Se Kaise Hua

Input: `memref<2x3xf64>` (2 rows, 3 cols)
Output: `memref<3x2xf64>` (3 rows, 2 cols)

```mlir
affine.for %arg0 = 0 to 3 {
  affine.for %arg1 = 0 to 2 {
    %0 = affine.load %input[%arg1, %arg0]   ← [row=arg1, col=arg0] — SWAP!
    %1 = arith.mulf %0, %0                  ← element * element
    affine.store %1, %output[%arg0, %arg1]  ← [row=arg0, col=arg1] — normal
  }
}
```

**Magic:** Load mein `[j, i]` likha, store mein `[i, j]` — yahi transpose hai.

```
Input[1][0]  →  Output[0][1]
Input[0][2]  →  Output[2][0]
```

Row aur column positions swap ho gayi — no extra memory, sirf index swap.

---

## `toy.print` Kyun Nahi Lower Hua?

**Partial lowering intentional hai.**

Ch5 ka goal = computation ops lower karo. Print ek I/O operation hai — computation nahi.

Ch6 mein `toy.print` → actual `printf` call (LLVM IR level pe).

**MLIR mein ye perfectly valid hai** — mixed dialect IR ek intermediate state hai.

---

## arith Dialect Kya Hai?

Basic math operations:

```mlir
arith.constant 1.0 : f64    ← floating point constant
arith.mulf %a, %b : f64     ← multiply floats
arith.addf %a, %b : f64     ← add floats
arith.addi %a, %b : i32     ← add integers
```

`f` suffix = float, `i` suffix = integer. Har type ke liye alag ops.

---

## Key Takeaway

> **Lowering = ek pass mein ek kaam.** Sab ek saath lower karne ki zarurat nahi.

```
Pass 1 (Ch5): toy computation ops → affine/arith
Pass 2 (Ch6): toy.print + affine → LLVM
Pass 3:       LLVM → Machine Code
```

Har pass apna kaam karta hai — agli stage ke liye IR ready karta hai.

---

## Agle Session Mein
- [x] Partial lowering samjha
- [x] tensor vs memref samjha
- [x] affine dialect samjha
- [x] Index swap se transpose samjha
- [ ] Apna pass likhna (Triton related)
- [ ] Triton OSS contribution
