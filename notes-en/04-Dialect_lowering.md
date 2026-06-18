# Ch5 — Dialect Lowering (Partial)

> Quick revision: compare before/after IR, concept will come back

---

## What is Lowering?

> **Lowering = Abstract ops → Concrete ops**

```
Toy Dialect (abstract — "what to do")
        ↓  [Lowering Pass]
        Affine Dialect (concrete — "exactly how to do it")
        ```

        The compiler ultimately needs machine code — which requires concrete loops, memory addresses. Lowering is what gets us there.

        ---

        ## Partial Lowering — Not Everything at Once

        In Ch5, only **computation ops** were lowered:
        - `toy.transpose` → affine loops
        - `toy.mul` → `arith.mulf`
        - `toy.constant` → `arith.constant` + `affine.store`

        **`toy.print` was not lowered** — intentionally. I/O operations are lowered in a separate pass (Ch6).

        ```
        Toy Dialect
            ↓  Ch5
            Affine + arith + memref + toy.print (mixed IR!)
                ↓  Ch6
                LLVM Dialect (fully lowered)
                    ↓
                    Machine Code
                    ```

                    **This is valid in MLIR** — different dialects can coexist in the same IR.

                    ---

                    ## What Changed — Before vs After

                    ```
                    toy.func       →   func.func
                    toy.constant   →   arith.constant (6 separate constants)
                    toy.transpose  →   affine.for loops + affine.load/store
                    toy.mul        →   arith.mulf
                    tensor<>       →   memref<>
                    (nothing)      →   memref.alloc + memref.dealloc
                    toy.print      →   toy.print (unchanged!)
                    ```

                    ---

                    ## `tensor` vs `memref` — Key Difference

                    | `tensor` | `memref` |
                    |----------|----------|
                    | Abstract — storage location unknown | Actual memory buffer |
                    | Value semantics (immutable) | Reference semantics (mutable) |
                    | Used in high-level ops | Used in low-level ops |
                    | `toy.mul %a, %b` | `affine.load`, `affine.store` |

                    During lowering, **tensor → memref** — from abstract to physical memory.

                    ---

                    ## affine Dialect — What is it?

                    For structured loops and memory access:

                    ```mlir
                    affine.for %i = 0 to 3 {            ← for loop (i = 0,1,2)
                      affine.for %j = 0 to 2 {          ← nested loop (j = 0,1)
                          affine.load %mem[%i, %j]         ← read from memory
                              affine.store %val, %mem[%i, %j]  ← write to memory
                                }
                                }
                                ```

                                **"Affine"** = loop bounds and indices are linear expressions — great for compiler analysis and optimization.

                                ---

                                ## Transpose via Index Swap

                                Input: `memref<2x3xf64>` (2 rows, 3 cols)
                                Output: `memref<3x2xf64>` (3 rows, 2 cols)

                                ```mlir
                                affine.for %arg0 = 0 to 3 {
                                	  affine.for %arg1 = 0 to 2 {
                                	  	    %0 = affine.load %input[%arg1, %arg0]   ← [row=arg1, col=arg0] — SWAPPED!
                                	  	        %1 = arith.mulf %0, %0                  ← element * element
                                	  	            affine.store %1, %output[%arg0, %arg1]  ← [row=arg0, col=arg1] — normal
                                	  	              }
                                	  	              }
                                	  	              ```

                                	  	              **The trick:** Load uses `[j, i]`, store uses `[i, j]` — that's the transpose.

                                	  	              ```
                                	  	              Input[1][0]  →  Output[0][1]
                                	  	              Input[0][2]  →  Output[2][0]
                                	  	              ```

                                	  	              Row and column positions are swapped — no extra memory needed, just index swap.

                                	  	              ---

                                	  	              ## Why Wasn't `toy.print` Lowered?

                                	  	              **Partial lowering is intentional.**

                                	  	              Ch5's goal = lower computation ops. Print is an I/O operation — not computation.

                                	  	              In Ch6, `toy.print` → actual `printf` call (at LLVM IR level).

                                	  	              **In MLIR, mixed-dialect IR is a valid intermediate state.**

                                	  	              ---

                                	  	              ## arith Dialect — What is it?

                                	  	              Basic arithmetic operations:

                                	  	              ```mlir
                                	  	              arith.constant 1.0 : f64    ← floating point constant
                                	  	              arith.mulf %a, %b : f64     ← multiply floats
                                	  	              arith.addf %a, %b : f64     ← add floats
                                	  	              arith.addi %a, %b : i32     ← add integers
                                	  	              ```

                                	  	              `f` suffix = float operation, `i` suffix = integer operation.

                                	  	              ---

                                	  	              ## Key Takeaway

                                	  	              > **Lowering = one pass does one thing.** No need to lower everything at once.

                                	  	              ```
                                	  	              Pass 1 (Ch5): toy computation ops → affine/arith
                                	  	              Pass 2 (Ch6): toy.print + affine → LLVM
                                	  	              Pass 3:       LLVM → Machine Code
                                	  	              ```

                                	  	              Each pass prepares the IR for the next stage.

                                	  	              ---

                                	  	              ## Next Steps
                                	  	              - [x] Partial lowering understood
                                	  	              - [x] tensor vs memref understood
                                	  	              - [x] affine dialect understood
                                	  	              - [x] Transpose via index swap understood
                                	  	              - [ ] Write a Triton-related pass
                                	  	              - [ ] Triton OSS contribution
                                	  }
                                }]
