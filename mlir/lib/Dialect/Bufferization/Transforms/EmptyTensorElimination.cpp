//===- EmptyTensorElimination.cpp - tensor.empty op elimination -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/IR/BufferizationTypeInterfaces.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/BufferizationDialect.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SubsetOpInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/LogicalResult.h"

#define GEN_PASS_DEF_EMPTYTENSORELIMINATIONPASS
#include "mlir/Dialect/Bufferization/Transforms/Passes.h.inc"

using namespace mlir;
using namespace mlir::bufferization;

/// Return true if all `neededValues` are in scope at the given
/// `insertionPoint`.
static bool neededValuesDominateInsertionPoint(const DominanceInfo &domInfo,
                                               Operation *insertionPoint,
                                               ArrayRef<Value> neededValues) {
  for (Value val : neededValues) {
    if (auto bbArg = dyn_cast<BlockArgument>(val)) {
      Block *owner = bbArg.getOwner();
      if (!owner->findAncestorOpInBlock(*insertionPoint))
        return false;
    } else {
      auto opResult = cast<OpResult>(val);
      if (!domInfo.properlyDominates(opResult.getOwner(), insertionPoint))
        return false;
    }
  }
  return true;
}

/// Find a valid insertion point for a replacement of `emptyTensorOp`'s
/// use of `user` operation, assuming that the replacement may use any
/// value from `neededValues`.
static Operation *findValidInsertionPoint(const DominanceInfo &domInfo,
                                          Operation *emptyTensorOp,
                                          Operation *user,
                                          ArrayRef<Value> neededValues) {
  Operation *candidateInsertionPoint = emptyTensorOp;

  // Gather all possible insertion points: the location of
  // `candidateInsertionPoint` and right after the definition of each value in
  // `neededValues`.
  SmallVector<Operation *> insertionPointCandidates;
  insertionPointCandidates.push_back(candidateInsertionPoint);
  for (Value val : neededValues) {
    // Note: The anchor op is using all of `neededValues`, so:
    // * in case of a block argument: There must be at least one op in the block
    //                                (the anchor op or one of its parents).
    // * in case of an OpResult: There must be at least one op right after the
    //                           defining op (the anchor op or one of its
    //                           parents).
    if (auto bbArg = dyn_cast<BlockArgument>(val)) {
      insertionPointCandidates.push_back(
          &bbArg.getOwner()->getOperations().front());
    } else {
      insertionPointCandidates.push_back(val.getDefiningOp()->getNextNode());
    }
  }

  // Select first matching insertion point.
  for (Operation *insertionPoint : insertionPointCandidates) {
    // Check if all needed values are in scope.
    if (!neededValuesDominateInsertionPoint(domInfo, insertionPoint,
                                            neededValues))
      continue;
    // Check if the insertion point is before the use to be replaced.
    if (!domInfo.dominates(insertionPoint, user))
      continue;
    return insertionPoint;
  }

  // No suitable insertion point was found.
  return nullptr;
}

/// Find a valid insertion point for a replacement of `emptyTensorOp`'s use in
/// `user`, assuming that the replacement may use any value from `neededValues`.
/// If no suitable insertion point already exists, attempt to move the
/// definitions of `neededValues` before `user` and return `user`. Return
/// nullptr if no valid insertion point can be found.
static Operation *
findOrCreateValidInsertionPoint(RewriterBase &rewriter,
                                Operation *emptyTensorOp, Operation *user,
                                ArrayRef<Value> neededValues) {
  DominanceInfo domInfo;
  if (Operation *insertionPoint =
          findValidInsertionPoint(domInfo, emptyTensorOp, user, neededValues))
    return insertionPoint;
  if (failed(moveValueDefinitions(rewriter, neededValues, user, domInfo)))
    return nullptr;
  return user;
}

Value mlir::bufferization::buildSubsetExtraction(RewriterBase &rewriter,
                                                 SubsetInsertionOpInterface op,
                                                 tensor::EmptyOp emptyTensorOp,
                                                 Operation *user) {
  // Skip before moving any values if the replacement cannot be built.
  if (!op.canBuildSubsetExtraction())
    return {};

  mlir::OpBuilder::InsertionGuard guard(rewriter);
  // All values that are needed to create the replacement op.
  SmallVector<Value> neededValues = op.getValuesNeededToBuildSubsetExtraction();
  // Find a suitable insertion point. If no suitable insertion point
  // for the replacement can be found, return an empty value to skip
  // this replacement.
  Operation *insertionPoint = findOrCreateValidInsertionPoint(
      rewriter, emptyTensorOp, user, neededValues);
  if (!insertionPoint)
    return {};

  rewriter.setInsertionPoint(insertionPoint);
  Value replacement =
      op.buildSubsetExtraction(rewriter, emptyTensorOp->getLoc());
  return replacement;
}

namespace {
/// A step from `operand` to `nextValue`, the value that it aliases with, on the
/// use-def chain between a tensor.empty and a subset insertion.
struct ForwardEdge {
  OpOperand *operand;
  Value nextValue;
};
} // namespace

/// The edges of a use-def chain, grouped by the value that is being used.
using ForwardEdges = llvm::DenseMap<Value, SmallVector<ForwardEdge, 1>>;

/// Return the values between `use` (exclusive) and `source` (inclusive) if
/// there is exactly one path between them. The path is empty if `use` is
/// `source`.
static FailureOr<SmallVector<Value>>
findUniqueForwardPath(OpOperand *use, OpOperand *source,
                      const ForwardEdges &forwardEdges) {
  SmallVector<Value> path;
  // tensor.empty directly feeds source
  if (use == source)
    return path;

  Value curr;
  for (const ForwardEdge &edge : forwardEdges.at(use->get())) {
    if (edge.operand != use)
      continue;
    if (curr)
      return failure();
    curr = edge.nextValue;
  }
  assert(curr && "expected an edge for `use`");

  llvm::SmallPtrSet<Value, 8> visited;
  while (true) {
    if (!visited.insert(curr).second)
      return failure(); // cycle
    path.push_back(curr);
    if (curr == source->get()) {
      // Reject if `source->get()` also has outgoing edges (cycle through
      // source).
      if (forwardEdges.contains(curr))
        return failure();
      return path;
    }

    const auto &edges = forwardEdges.at(curr);
    if (!llvm::all_of(edges, [&](const ForwardEdge &e) {
          return e.nextValue == edges[0].nextValue;
        }))
      return failure();
    curr = edges[0].nextValue;
  }
}

/// Return the buffer type of the subset that `op` inserts into.
static FailureOr<MemRefType> getSubsetType(SubsetInsertionOpInterface op,
                                           const BufferizationOptions &options,
                                           const BufferizationState &state) {

  auto getMemRefType = [&](Value val) -> FailureOr<MemRefType> {
    // MaterializeInDestinationOp can already have a memref dest, and
    // bufferization::getBufferType asserts TensorLikeType.
    if (auto memrefType = dyn_cast<MemRefType>(val.getType()))
      return memrefType;
    if (!isa<TensorLikeType>(val.getType()))
      return failure();
    FailureOr<BufferLikeType> bufType =
        bufferization::getBufferType(val, options, state);
    if (failed(bufType))
      return failure();
    auto memrefType = dyn_cast<MemRefType>(*bufType);
    if (!memrefType)
      return failure();
    return memrefType;
  };
  return llvm::TypeSwitch<Operation *, FailureOr<MemRefType>>(op.getOperation())
      .Case<tensor::InsertSliceOp, tensor::ParallelInsertSliceOp>(
          [&](auto sliceOp) -> FailureOr<MemRefType> {
            // assuming insert_slice and parallel_insert_slice directly
            // bufferize to memref.subview, using inferRankReducedResultType
            FailureOr<MemRefType> destType = getMemRefType(sliceOp.getDest());
            if (failed(destType) || !destType->isStrided())
              return failure();
            return memref::SubViewOp::inferRankReducedResultType(
                sliceOp.getSourceType().getShape(), *destType,
                sliceOp.getMixedOffsets(), sliceOp.getMixedSizes(),
                sliceOp.getMixedStrides());
          })
      .Default([&](Operation *) -> FailureOr<MemRefType> {
        Value dest = op.getDestinationOperand().get();
        // Conservatively, if the operation confirms that the subset it writes
        // to is equivalent to the whole destination, then we can be sure that
        // the memref type is exactly the same. The default implementation of
        // `isEquivalentSubset` returns `false` for any value that is not the
        // result of a `SubsetExtractionOpInterface`. If `dest` is such a
        // result, it is compared with the source it was extracted from, so the
        // default is `false` in that case as well. An operation should
        // intentionally override this method, which means that the semantics
        // match it and the memref type is kept. This is the case for
        // `linalg.copy` and `bufferization.materialize_in_destination`.
        if (!op.isEquivalentSubset(dest,
                                   [](Value v1, Value v2) { return v1 == v2; }))
          return failure();
        return getMemRefType(dest);
      });
}

static bool isReassociativeReshapeValue(Value val) {
  return val.getDefiningOp<tensor::CollapseShapeOp>() ||
         val.getDefiningOp<tensor::ExpandShapeOp>();
}

/// Return true if any forward path from `use` to `source` in `forwardEdges`
/// passes through a `tensor.expand_shape` or `tensor.collapse_shape`.
static bool reachesReassociativeReshape(OpOperand *use, OpOperand *source,
                                        const ForwardEdges &forwardEdges) {
  if (use == source)
    return false;

  SmallVector<Value, 8> worklist;
  llvm::SmallPtrSet<Value, 8> visited;
  for (const ForwardEdge &edge : forwardEdges.at(use->get())) {
    if (edge.operand != use)
      continue;
    visited.insert(edge.nextValue);
    worklist.push_back(edge.nextValue);
  }

  while (!worklist.empty()) {
    Value curr = worklist.pop_back_val();
    // Check before stopping at `source->get()`, since `source->get()` itself
    // may be the reshape result.
    if (isReassociativeReshapeValue(curr))
      return true;
    if (curr == source->get())
      continue;

    for (const ForwardEdge &edge : forwardEdges.at(curr)) {
      if (visited.insert(edge.nextValue).second)
        worklist.push_back(edge.nextValue);
    }
  }
  return false;
}

/// Return the buffer type of a tensor with buffer type `srcType` after a
/// tensor.cast to `targetTensorType`. The layout does not change. If
/// `keepStaticDims` is set, dimensions that are static in `srcType` stay
/// static. Return failure if the types are not cast compatible.
static FailureOr<MemRefType> castMemRefType(MemRefType srcType,
                                            RankedTensorType targetTensorType,
                                            bool keepStaticDims = false) {
  auto srcTensorType =
      RankedTensorType::get(srcType.getShape(), srcType.getElementType());
  if (!tensor::CastOp::areCastCompatible(srcTensorType, targetTensorType))
    return failure();
  SmallVector<int64_t> newShape(targetTensorType.getShape());
  if (keepStaticDims) {
    for (auto [newDim, srcDim] : llvm::zip_equal(newShape, srcType.getShape()))
      if (ShapedType::isDynamic(newDim))
        newDim = srcDim;
  }
  return MemRefType::get(newShape, srcType.getElementType(),
                         srcType.getLayout(), srcType.getMemorySpace());
}

/// Derive the narrowed `(expandedType, collapsedType)` pair for the inverse
/// `tensor.expand_shape` of `collapseOp` given its resolved `outputShape`. The
/// types have no encoding, since it may not be valid for the narrowed shape.
static std::pair<RankedTensorType, RankedTensorType>
getNarrowedExpandTypes(tensor::CollapseShapeOp collapseOp,
                       ArrayRef<OpFoldResult> outputShape) {
  auto expandedType =
      RankedTensorType::get(decomposeMixedValues(outputShape).first,
                            collapseOp.getSrcType().getElementType());
  RankedTensorType collapsedType = tensor::CollapseShapeOp::inferCollapsedType(
      expandedType, collapseOp.getReassociationIndices());
  return {expandedType, collapsedType};
}

namespace {
/// A reshape that undoes a reshape between a tensor.empty and a subset
/// insertion: a tensor.expand_shape if `outputShape` is set, otherwise a
/// tensor.collapse_shape.
struct InverseReshape {
  /// The operand must be cast to this type if it has a different type.
  RankedTensorType srcType;
  /// Target result type for tensor.expand_shape. Unset for
  /// tensor.collapse_shape, whose result type is inferred by the builder.
  RankedTensorType resultType;
  SmallVector<ReassociationIndices, 4> reassociation;
  std::optional<SmallVector<OpFoldResult>> outputShape;
};

/// The reshapes that turn a destination subset into a replacement for a
/// tensor.empty.
struct InverseReshapePlan {
  /// The reshapes in the order in which they must be built.
  SmallVector<InverseReshape> reshapes;
  /// The buffer type of the replacement.
  MemRefType replacementType;
};
} // namespace

/// Plan the reshapes that turn a subset with buffer type `subsetType` into a
/// replacement for a tensor.empty of type `emptyTensorType`, by walking `path`
/// in reverse. `outputShapes` are the output shapes of the inverse
/// tensor.expand_shape ops, in the order of `path`. Return failure if one of
/// the reshapes would not bufferize without a copy. This does not modify the
/// IR.
static FailureOr<InverseReshapePlan>
planInverseReshapes(MemRefType subsetType, ArrayRef<Value> path,
                    ArrayRef<SmallVector<OpFoldResult>> outputShapes,
                    RankedTensorType emptyTensorType) {
  InverseReshapePlan plan;
  MemRefType currType = subsetType;
  for (Value val : llvm::reverse(path)) {
    if (auto expandOp = val.getDefiningOp<tensor::ExpandShapeOp>()) {
      // The type of a tensor.collapse_shape can be inferred from its source, so
      // keep as many static dims as possible. This is not the case for a
      // tensor.expand_shape: a more static source can even make it invalid.
      RankedTensorType expandedType = expandOp.getResultType();
      FailureOr<MemRefType> srcType =
          castMemRefType(currType, expandedType, /*keepStaticDims=*/true);
      auto reassociation = expandOp.getReassociationIndices();
      if (failed(srcType) || !memref::CollapseShapeOp::isGuaranteedCollapsible(
                                 *srcType, reassociation))
        return failure();
      currType = memref::CollapseShapeOp::computeCollapsedType(*srcType,
                                                               reassociation);

      // Drop the encoding: the tensor.collapse_shape builder would copy it to
      // the result type, for which it may not be valid.
      auto srcTensorType =
          RankedTensorType::get(srcType->getShape(), srcType->getElementType());
      plan.reshapes.push_back({srcTensorType, /*resultType=*/RankedTensorType(),
                               std::move(reassociation),
                               /*outputShape=*/std::nullopt});
    } else if (auto collapseOp = val.getDefiningOp<tensor::CollapseShapeOp>()) {
      assert(!outputShapes.empty() && "missing output shape");
      const SmallVector<OpFoldResult> &outputShape = outputShapes.back();
      outputShapes = outputShapes.drop_back();

      auto [expandedType, collapsedType] =
          getNarrowedExpandTypes(collapseOp, outputShape);
      FailureOr<MemRefType> srcType = castMemRefType(currType, collapsedType);
      if (failed(srcType))
        return failure();
      auto reassociation = collapseOp.getReassociationIndices();
      FailureOr<MemRefType> resultType =
          memref::ExpandShapeOp::computeExpandedType(
              *srcType, expandedType.getShape(), reassociation);
      if (failed(resultType))
        return failure();
      currType = *resultType;

      plan.reshapes.push_back(
          {collapsedType, expandedType, std::move(reassociation), outputShape});
    }
  }
  assert(outputShapes.empty() && "unused output shape");

  FailureOr<MemRefType> replacementType =
      castMemRefType(currType, emptyTensorType);
  if (failed(replacementType))
    return failure();
  plan.replacementType = *replacementType;
  return plan;
}

static bool mayReconcileLayout(Value val, const AnalysisState &state) {
  // Multiple distinct incoming aliasing values (covers arith.select,
  // scf.if, scf.index_switch, and CFG BlockArguments via
  // getCallerOpOperands).
  AliasingOpOperandList aliases = state.getAliasingOpOperands(val);
  if (aliases.getNumAliases() > 1) {
    Value first = aliases.getAliases().front().opOperand->get();
    if (llvm::any_of(aliases, [&](const AliasingOpOperand &a) {
          return a.opOperand->get() != first;
        }))
      return true;
  }

  // Yielding loops (e.g. scf.for, scf.while) whose getAliasingOpOperands
  // only lists init_arg, while getBufferType reconciles init_arg vs yield.
  // Checking getYieldedValuesMutable() filters out non-yielding loops like
  // scf.forall, whose shared_outs have a single buffer with no yield
  // back-edge and therefore never reconcile layouts.
  if (auto loopOp = dyn_cast_or_null<LoopLikeOpInterface>(getOwnerOfValue(val)))
    return loopOp.getYieldedValuesMutable().has_value();

  return false;
}

/// Return true if `val` is guaranteed to have the exact same runtime shape as
/// `prevVal` (including dynamic dimensions).
static bool isGuaranteedSameRuntimeShape(Value val, Value prevVal) {
  if (auto opResult = dyn_cast<OpResult>(val)) {
    if (auto dpsOp = dyn_cast<DestinationStyleOpInterface>(opResult.getOwner()))
      return dpsOp.getTiedOpOperand(opResult)->get() == prevVal;
  }

  // Non-yielding loops (e.g. scf.forall) tie each shared_outs init directly to
  // both its region iter_arg and its loop result with no yield back-edge, so
  // the runtime shape matches the init.
  if (auto loopOp =
          dyn_cast_or_null<LoopLikeOpInterface>(getOwnerOfValue(val))) {
    if (loopOp.getYieldedValuesMutable().has_value())
      return false;
    OpOperand *init = isa<BlockArgument>(val)
                          ? loopOp.getTiedLoopInit(cast<BlockArgument>(val))
                          : loopOp.getTiedLoopInit(cast<OpResult>(val));
    return init && init->get() == prevVal;
  }

  return false;
}

/// Return the sizes of a tensor of the given type. Sizes that are dynamic in
/// `type` are taken from `knownSizes`. They are null (unknown) if `knownSizes`
/// is empty.
static SmallVector<OpFoldResult>
getKnownSizes(RankedTensorType type, ArrayRef<OpFoldResult> knownSizes = {}) {
  SmallVector<OpFoldResult> sizes(knownSizes);
  sizes.resize(type.getRank());
  for (auto [size, dim] : llvm::zip_equal(sizes, type.getShape()))
    if (ShapedType::isStatic(dim))
      size = getAsIndexOpFoldResult(type.getContext(), dim);
  return sizes;
}

/// Return the sizes of the result of `collapseOp`, given the sizes of its
/// source. Sizes that would have to be computed are null (unknown).
static SmallVector<OpFoldResult>
getCollapsedSizes(tensor::CollapseShapeOp collapseOp,
                  ArrayRef<OpFoldResult> srcSizes) {
  SmallVector<OpFoldResult> sizes = getKnownSizes(collapseOp.getResultType());
  for (auto [size, srcDims] :
       llvm::zip_equal(sizes, collapseOp.getReassociationIndices())) {
    if (size)
      continue;
    SmallVector<OpFoldResult> nonUnitSizes;
    for (int64_t srcDim : srcDims)
      if (!isConstantIntValue(srcSizes[srcDim], 1))
        nonUnitSizes.push_back(srcSizes[srcDim]);
    if (nonUnitSizes.empty())
      size = getAsIndexOpFoldResult(collapseOp.getContext(), 1);
    else if (nonUnitSizes.size() == 1)
      size = nonUnitSizes.front();
  }
  return sizes;
}

/// Walk `path` forward from `emptyTensorOp` and return the output shapes of the
/// `tensor.expand_shape` ops that are the inverse of the
/// `tensor.collapse_shape` ops on `path`. Return failure if a size is unknown.
static FailureOr<SmallVector<SmallVector<OpFoldResult>>>
inferInverseOutputShapes(ArrayRef<Value> path, tensor::EmptyOp emptyTensorOp) {
  SmallVector<SmallVector<OpFoldResult>> outputShapes;
  if (llvm::none_of(path, [](Value val) {
        return val.getDefiningOp<tensor::CollapseShapeOp>();
      }))
    return outputShapes;
  // The sizes of `prevVal`. Unknown sizes are null. Empty if `prevVal` is
  // unranked.
  SmallVector<OpFoldResult> sizes = emptyTensorOp.getMixedSizes();
  Value prevVal = emptyTensorOp.getResult();
  for (Value val : path) {
    if (val.getDefiningOp<CastOpInterface>()) {
      if (auto rankedType = dyn_cast<RankedTensorType>(val.getType())) {
        // CastOpInterface only guarantees that the op is a no-op when input and
        // output types match 1-to-1; it says nothing about the semantics of
        // arbitrary cast ops, so we cannot assume anything about what happens
        // to dynamic dimensions at runtime. Only tensor.cast is known to
        // preserve them.
        bool keepsSizes = val.getDefiningOp<tensor::CastOp>() &&
                          isa<RankedTensorType>(prevVal.getType());
        sizes = keepsSizes ? getKnownSizes(rankedType, sizes)
                           : getKnownSizes(rankedType);
      } else if (isa<UnrankedTensorType>(val.getType())) {
        sizes.clear();
      } else {
        return failure();
      }
    } else if (auto collapseOp = val.getDefiningOp<tensor::CollapseShapeOp>()) {
      SmallVector<OpFoldResult> srcSizes =
          getKnownSizes(collapseOp.getSrcType(), sizes);
      if (llvm::any_of(srcSizes, [](OpFoldResult size) { return !size; }))
        return failure();
      sizes = getCollapsedSizes(collapseOp, srcSizes);
      outputShapes.push_back(std::move(srcSizes));
    } else if (auto expandOp = val.getDefiningOp<tensor::ExpandShapeOp>()) {
      sizes = expandOp.getMixedOutputShape();
    } else if (auto rankedType = dyn_cast<RankedTensorType>(val.getType())) {
      if (!isGuaranteedSameRuntimeShape(val, prevVal))
        sizes = getKnownSizes(rankedType);
    }
    prevVal = val;
  }
  return outputShapes;
}

/// Return true if all reshapes on `path` still bufferize without a copy when
/// the tensor.empty at the start of `path` is replaced with a tensor that has
/// the buffer type `replacementType`.
static bool isPathLegalForLayout(MemRefType replacementType,
                                 ArrayRef<Value> path,
                                 const AnalysisState &state) {
  // The buffer type of the previous value. Unranked if that value is unranked.
  BaseMemRefType currType = replacementType;

  for (Value val : path) {
    if (val.getDefiningOp<CastOpInterface>()) {
      auto tensorType = dyn_cast<TensorType>(val.getType());
      if (!tensorType ||
          tensorType.getElementType() != currType.getElementType())
        return false;
      auto rankedType = dyn_cast<RankedTensorType>(tensorType);
      if (!rankedType) {
        currType = UnrankedMemRefType::get(tensorType.getElementType(),
                                           currType.getMemorySpace());
        continue;
      }
      if (auto srcType = dyn_cast<MemRefType>(currType)) {
        FailureOr<MemRefType> castType = castMemRefType(srcType, rankedType);
        if (failed(castType))
          return false;
        if (val.getDefiningOp<tensor::CastOp>()) {
          currType = *castType;
          continue;
        }
      }
      // Either `currType` was unranked or this is not a `tensor.cast`, so we
      // don't know the resulting layout.
      currType = getMemRefTypeWithFullyDynamicLayout(rankedType,
                                                     currType.getMemorySpace());
    } else if (auto collapseOp = val.getDefiningOp<tensor::CollapseShapeOp>()) {
      FailureOr<MemRefType> srcType =
          castMemRefType(cast<MemRefType>(currType), collapseOp.getSrcType());
      auto reassociation = collapseOp.getReassociationIndices();
      if (failed(srcType) || !memref::CollapseShapeOp::isGuaranteedCollapsible(
                                 *srcType, reassociation))
        return false;
      currType = memref::CollapseShapeOp::computeCollapsedType(*srcType,
                                                               reassociation);
    } else if (auto expandOp = val.getDefiningOp<tensor::ExpandShapeOp>()) {
      FailureOr<MemRefType> srcType =
          castMemRefType(cast<MemRefType>(currType), expandOp.getSrcType());
      if (failed(srcType))
        return false;
      FailureOr<MemRefType> resultType =
          memref::ExpandShapeOp::computeExpandedType(
              *srcType, expandOp.getResultType().getShape(),
              expandOp.getReassociationIndices());
      if (failed(resultType))
        return false;
      currType = *resultType;
    } else if (auto rankedType = dyn_cast<RankedTensorType>(val.getType())) {
      if (mayReconcileLayout(val, state))
        currType = getMemRefTypeWithFullyDynamicLayout(
            rankedType, currType.getMemorySpace());
    }
  }

  return true;
}

/// Build a replacement for `use` of `emptyTensorOp`, for the case that the
/// tensor is reshaped by `tensor.expand_shape` or `tensor.collapse_shape` ops
/// before `op` inserts it into the destination. The replacement is the subset
/// extraction returned by `subsetsExtractionFn`, followed by the inverse of
/// these reshapes. Return an empty Value if there is no such replacement or if
/// it would introduce a copy.
static Value buildReshapedSubsetExtraction(
    RewriterBase &rewriter, SubsetInsertionOpInterface op,
    tensor::EmptyOp emptyTensorOp, OpOperand *use, MemRefType subsetType,
    const ForwardEdges &forwardEdges,
    const ControlBuildSubsetExtractionFn &subsetsExtractionFn,
    const AnalysisState &state) {
  FailureOr<SmallVector<Value>> path =
      findUniqueForwardPath(use, &op.getSourceOperand(), forwardEdges);
  if (failed(path))
    return {};
  FailureOr<SmallVector<SmallVector<OpFoldResult>>> outputShapes =
      inferInverseOutputShapes(*path, emptyTensorOp);
  if (failed(outputShapes))
    return {};
  FailureOr<InverseReshapePlan> plan = planInverseReshapes(
      subsetType, *path, *outputShapes, emptyTensorOp.getType());
  if (failed(plan) ||
      !isPathLegalForLayout(plan->replacementType, *path, state))
    return {};
  assert(!plan->reshapes.empty() && "expected a reshape on the path");

  // Move every needed value together, making sure that subsetExtractionFn
  // doesn't break on finding insertion point later, leaving the IR mutated
  // without building the extraction.
  Operation *user = use->getOwner();
  SmallVector<Value> dynamicSizes;
  for (ArrayRef<OpFoldResult> outputShape : *outputShapes)
    llvm::append_range(dynamicSizes, decomposeMixedValues(outputShape).second);
  if (!dynamicSizes.empty()) {
    SmallVector<Value> allNeededValues =
        op.getValuesNeededToBuildSubsetExtraction();
    llvm::append_range(allNeededValues, dynamicSizes);
    if (!findOrCreateValidInsertionPoint(rewriter, emptyTensorOp, user,
                                         allNeededValues))
      return {};
  }

  Value replacement = subsetsExtractionFn(rewriter, op, emptyTensorOp, user);
  if (!replacement ||
      !tensor::CastOp::areCastCompatible(replacement.getType(),
                                         plan->reshapes.front().srcType))
    return {};

  // All needed values dominate `user`, but prefer an earlier insertion point,
  // so that the reshapes are not built inside of a loop if `user` is in one.
  SmallVector<Value> neededValues = std::move(dynamicSizes);
  neededValues.push_back(replacement);
  DominanceInfo domInfo;
  Operation *insertionPoint =
      findValidInsertionPoint(domInfo, emptyTensorOp, user, neededValues);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(insertionPoint ? insertionPoint : user);
  Location loc = emptyTensorOp.getLoc();
  for (const InverseReshape &reshape : plan->reshapes) {
    if (replacement.getType() != reshape.srcType)
      replacement =
          tensor::CastOp::create(rewriter, loc, reshape.srcType, replacement);
    if (reshape.outputShape)
      replacement = tensor::ExpandShapeOp::create(
          rewriter, loc, reshape.resultType, replacement, reshape.reassociation,
          *reshape.outputShape);
    else
      replacement = tensor::CollapseShapeOp::create(rewriter, loc, replacement,
                                                    reshape.reassociation);
  }
  return replacement;
}

LogicalResult mlir::bufferization::eliminateEmptyTensors(
    RewriterBase &rewriter, Operation *op, OneShotAnalysisState &state,
    ControlBuildSubsetExtractionFn subsetsExtractionFn) {
  OpBuilder::InsertionGuard g(rewriter);
  BufferizationState bufferizationState;
  ForwardEdges forwardEdges;
  bool sawReshape = false;
  // Follow only if the types match or if the op is a cast or a reassociative
  // reshape. Other ops that change the type (e.g., slices) are not supported.
  auto followFn = [&](Value value, OpOperand *opOperand) {
    if (opOperand->get().getType() != value.getType() &&
        !value.getDefiningOp<CastOpInterface>() &&
        !isReassociativeReshapeValue(value))
      return false;
    sawReshape |= isReassociativeReshapeValue(value);
    forwardEdges[opOperand->get()].push_back({opOperand, value});
    return true;
  };

  op->walk([&](SubsetInsertionOpInterface op) {
    // Skip ops for which no replacement can be built.
    if (!op.canBuildSubsetExtraction())
      return WalkResult::skip();

    forwardEdges.clear();
    sawReshape = false;
    OpOperand &source = op.getSourceOperand();
    // Skip operands that do not bufferize inplace. "tensor.empty" could still
    // be replaced, but the transformation may not be beneficial.
    if (!state.isInPlace(source))
      return WalkResult::skip();

    // Find tensor.empty ops on the reverse SSA use-def chain. Only follow
    // equivalent tensors. I.e., stop when there are ops such as extract_slice
    // on the path.
    TraversalConfig config;
    config.followEquivalentOnly = true;
    config.alwaysIncludeLeaves = false;
    SetVector<Value> emptyTensors = state.findValueInReverseUseDefChain(
        &source, /*condition=*/
        [&](Value val) { return val.getDefiningOp<tensor::EmptyOp>(); }, config,
        followFn);

    std::optional<FailureOr<MemRefType>> cachedSubsetType;
    auto getCachedSubsetType = [&]() -> FailureOr<MemRefType> {
      if (!cachedSubsetType)
        cachedSubsetType =
            getSubsetType(op, state.getOptions(), bufferizationState);
      return *cachedSubsetType;
    };

    for (Value v : emptyTensors) {
      auto emptyTensorOp = v.getDefiningOp<tensor::EmptyOp>();
      assert(emptyTensorOp && "expected tensor.empty op");
      // Do not replace a tensor.empty with a subset of itself.
      if (op.getDestinationOperand().get() == v)
        continue;
      // Find all the uses that are in the reverse use-def chain and whose
      // immediate defining op is the tensor.empty op.
      llvm::SmallSetVector<OpOperand *, 4> usesForReplacement;
      if (source.get() == v)
        usesForReplacement.insert(&source);
      for (const ForwardEdge &edge : forwardEdges.lookup(v))
        usesForReplacement.insert(edge.operand);

      assert(!usesForReplacement.empty() && "could not find any use");
      for (OpOperand *useToBeReplaced : usesForReplacement) {
        // A previous replacement may have modified `op` such that no further
        // replacements can be built. This check is needed because a custom
        // `subsetsExtractionFn` might mutate the IR before checking whether a
        // subset extraction can be built.
        if (!op.canBuildSubsetExtraction())
          return WalkResult::advance();

        Operation *user = useToBeReplaced->getOwner();

        Value replacement;
        if (sawReshape && reachesReassociativeReshape(useToBeReplaced, &source,
                                                      forwardEdges)) {
          FailureOr<MemRefType> subsetType = getCachedSubsetType();
          if (failed(subsetType))
            continue;
          replacement = buildReshapedSubsetExtraction(
              rewriter, op, emptyTensorOp, useToBeReplaced, *subsetType,
              forwardEdges, subsetsExtractionFn, state);
        } else {
          replacement = subsetsExtractionFn(rewriter, op, emptyTensorOp, user);
        }
        if (!replacement)
          continue;
        if (replacement.getType() != v.getType()) {
          if (cast<ShapedType>(replacement.getType()).getElementType() !=
              cast<ShapedType>(v.getType()).getElementType())
            continue;
          rewriter.setInsertionPointAfterValue(replacement);
          replacement = tensor::CastOp::create(rewriter, v.getLoc(),
                                               v.getType(), replacement);
        }
        // Replace the specific use of the tensor::EmptyOp.
        rewriter.modifyOpInPlace(user, [&]() {
          user->setOperand(useToBeReplaced->getOperandNumber(), replacement);
        });
        state.resetCache();
      }
    }

    return WalkResult::advance();
  });

  return success();
}

namespace {
struct EmptyTensorElimination
    : public bufferization::impl::EmptyTensorEliminationPassBase<
          EmptyTensorElimination> {
  using Base::Base;

  void runOnOperation() override;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<bufferization::BufferizationDialect, tensor::TensorDialect>();
  }
};
} // namespace

LogicalResult mlir::bufferization::eliminateEmptyTensors(RewriterBase &rewriter,
                                                         Operation *op) {
  auto moduleOp = dyn_cast<ModuleOp>(op);
  OneShotBufferizationOptions options;
  options.allowReturnAllocsFromLoops = true;
  if (moduleOp)
    options.bufferizeFunctionBoundaries = true;
  OneShotAnalysisState state(op, options);
  if (moduleOp) {
    // Module analysis takes into account function boundaries.
    if (failed(analyzeModuleOp(moduleOp, state)))
      return failure();
  } else {
    // Regular One-Shot Bufferize ignores func.func block arguments, func.call,
    // func.return.
    if (failed(analyzeOp(op, state)))
      return failure();
  }

  return bufferization::eliminateEmptyTensors(rewriter, op, state);
}

void EmptyTensorElimination::runOnOperation() {
  IRRewriter rewriter(getOperation()->getContext());
  if (failed(bufferization::eliminateEmptyTensors(rewriter, getOperation())))
    signalPassFailure();
}
