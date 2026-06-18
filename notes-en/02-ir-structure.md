# MLIR IR Structural Anatomy

MLIR (Multi-Level Intermediate Representation) uses a highly structured, hierarchical, and nested representation of code. Unlike traditional compiler IRs (like LLVM IR, which are flat lists of basic blocks containing instructions), MLIR represents structured control flow, nested loops, functions, and modules natively using nested structures.

---

## 1. Structural Hierarchy Tree

In MLIR, everything is represented inside a nested tree of four core primitives: **Operations, Regions, Blocks, and Values**.

```text
Operation (e.g., builtin.module)
└── Region (Module Body)
    └── Block (^bb0)
            ├── Operation (e.g., func.func)
                    │   └── Region (Function Body)
                            │       └── Block (^bb0)
                                    │           ├── Operation (e.g., arith.addi)
                                            │           ├── Operation (e.g., toy.print)
                                                    │           └── Operation (Terminator: e.g., func.return)
                                                            └── Operation (Terminator)

                                                              - Nesting Rules:
                                                                    - An Operation contains zero or more Regions.
                                                                          - A Region contains zero or more Blocks.
                                                                                - A Block contains a sequential list of Operations.
                                                                                      - An Operation produces and consumes Values (SSA variables).

                                                                                      2. Concrete Code Example

                                                                                      This example showcases how the nesting rules map to actual MLIR text:

                                                                                      // 1. Operation (Module level)
                                                                                      module {
                                                                                      	  // 2. Region (Inside module)
                                                                                      	    // 3. Block (Implicit entry block of the module region)

                                                                                      	      // 4. Operation (Function level)
                                                                                      	        func.func @multiply_add(%arg0: i32, %arg1: i32) -> i32 {
                                                                                      	        	    // 5. Region (Inside the function)
                                                                                      	        	        // 6. Block (Explicit entry block with block arguments)
                                                                                      	        	            ^bb0(%a: i32, %b: i32):
                                                                                      	        	                  %c = arith.muli %a, %b : i32
                                                                                      	        	                        %res = arith.addi %c, %a : i32
                                                                                      	        	                              return %res : i32 // Terminator operation
                                                                                      	        	                                }
                                                                                      	        	                                }

                                                                                      	        	                                3. The Four Core Primitives

                                                                                      	        	                                A. Operation (Op)

                                                                                      	        	                                An operation is the fundamental unit of execution, representing everything from
                                                                                      	        	                                a single instruction to an entire function or module.

                                                                                      	        	                                Generic Assembly Syntax:

                                                                                      	        	                                %result = "dialect.op_name"(%operand) {attribute = value} : (InputType) -> OutputType loc("source_file.cpp":line:col)

                                                                                      	        	                                  - %result (Value / SSA ID): The output produced by the operation.
                                                                                      	        	                                    - "dialect.op_name": The globally unique name of the operation (e.g.,
                                                                                      	        	                                        "arith.addi").
                                                                                      	        	                                          - (%operand): The input value(s) consumed by the operation.
                                                                                      	        	                                            - {attribute}: Compile-time constant metadata (e.g., {value = 42 : i32}).
                                                                                      	        	                                              - : (Type) -> Type: The type signature (mappings from operand types to result
                                                                                      	        	                                                  types).
                                                                                      	        	                                                    - loc(...): Source location metadata mapping the operation to the original
                                                                                      	        	                                                        source code.

                                                                                      	        	                                                        B. Region

                                                                                      	        	                                                        A region is a nested container of Blocks. It provides a scope and structural
                                                                                      	        	                                                        hierarchy (e.g., the body of a loop, the body of a function, or the branches of
                                                                                      	        	                                                        an if-else statement).

                                                                                      	        	                                                          - Regions do not have names or types directly.
                                                                                      	        	                                                            - They are owned by the parent Operation.
                                                                                      	        	                                                              - They execute sequentially or concurrently depending on the parent
                                                                                      	        	                                                                  Operation's semantics.

                                                                                      	        	                                                                  C. Block

                                                                                      	        	                                                                  A block is a linear sequence of Operations. It represents a basic block in
                                                                                      	        	                                                                  compiler terminology—meaning control flow enters at the top, executes
                                                                                      	        	                                                                  sequentially, and exits through a terminator operation at the bottom.

                                                                                      	        	                                                                    - Blocks start with a label (e.g., ^bb0 or ^bb1).
                                                                                      	        	                                                                      - Blocks can accept Block Arguments (e.g., ^bb0(%arg0: i32)). This avoids the
                                                                                      	        	                                                                          need for \phi-nodes (Phi nodes) commonly used in standard SSA.
                                                                                      	        	                                                                            - The last operation in a block must be a Terminator (e.g., func.return,
                                                                                      	        	                                                                                cf.br, scf.yield).

                                                                                      	        	                                                                                D. Value

                                                                                      	        	                                                                                A Value is a typed unit of data representing a run-time result.

                                                                                      	        	                                                                                  - Values are bound by Static Single Assignment (SSA) rules.
                                                                                      	        	                                                                                    - They are produced either by an Operation (as a result) or defined as a Block
                                                                                      	        	                                                                                        Argument (as a parameter).

                                                                                      	        	                                                                                        4. Summary of Structure Mappings

                                                                                      	        	                                                                                        | Component     | Defined By            | Contained Within  | Purpose                                             |
                                                                                      	        	                                                                                        | :------------ | :-------------------- | :---------------- | :-------------------------------------------------- |
                                                                                      	        	                                                                                        | **Operation** | Dialect Specification | Block             | Defines execution step / computation / structure    |
                                                                                      	        	                                                                                        | **Region**    | Parent Operation      | Operation         | Defines lexical scope / nested execution bounds     |
                                                                                      	        	                                                                                        | **Block**     | Label (`^bbX`)        | Region            | Defines sequential instruction sequence             |
                                                                                      	        	                                                                                        | **Value**     | Op Result / Block Arg | Operation / Block | Represents data flowing through the execution graph |

                                                                                      	        	                                                                                       
                                                                                      	        }
                                                                                      }]
