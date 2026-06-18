#include "toy/Dialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace toy;

// Wahi pattern jo pehle likha tha
struct SimplifyMulByOne : public mlir::OpRewritePattern<MulOp> {
  SimplifyMulByOne(mlir::MLIRContext *context)
      : OpRewritePattern<MulOp>(context, 1) {}

  llvm::LogicalResult
  matchAndRewrite(MulOp op, mlir::PatternRewriter &rewriter) const override {
    mlir::Value lhs = op.getLhs();
    mlir::Value rhs = op.getRhs();

    ConstantOp constOp = rhs.getDefiningOp<ConstantOp>();
    if (!constOp)
      return failure();

    auto val = constOp.getValue();
    if (!val.isSplat() || val.getSplatValue<double>() != 1.0)
      return failure();

    rewriter.replaceOp(op, {lhs});
    return success();
  }
};

// Standalone pass class
struct MulOptPass
    : public mlir::PassWrapper<MulOptPass,
                               mlir::OperationPass<mlir::toy::FuncOp>> {

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<SimplifyMulByOne>(&getContext());

    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

// Factory function
std::unique_ptr<mlir::Pass> createMulOptPass() {
  return std::make_unique<MulOptPass>();
}
