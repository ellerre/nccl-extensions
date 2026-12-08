/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * EASL M2N — internal types.
 *
 * The subset of nccl_m2n/src/reshard_types.h and reshard_limits.h that the
 * SCATTER_ALLGATHER path uses: mesh group info, the per-pair transfer plan,
 * and the placement classifiers. Not part of the public C API.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_TYPES_H_
#define EASL_M2N_RESHARD_TYPES_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime.h"
#include "nccl.h"

#include "easl_m2n.h"

/* Placement classifiers for easlDistTensor_t::placements[i]
 * (EASL_RESHARD_REPLICATE or EASL_RESHARD_SHARD(d)). */
constexpr inline bool isShardPlacement(int p) {
  return p >= 0;
}
constexpr inline int getShardTensorDim(int p) {
  return p;
}

/* ======================================================================
 * Derived Group Information (computed from mesh)
 * ====================================================================*/

typedef struct {
  int shardMeshDim;
  int repMeshDim;
  int shardTensorDim;
  int shardCount;
  int repCount;

  int meshPos[2];
  int shardIdx;
  int repIdx;

  int shardGroupStart;
  int shardGroupStride;
  int repGroupStart;
  int repGroupStride;
} ncclReshardMeshGroupInfo;

/* ======================================================================
 * Transfer Plan
 *
 * The overlap of one (source shard, destination shard) pair: a contiguous
 * inner run of innerSize bytes repeated over numOuterLoops outer loops, with
 * each side's own strides and base offset. Walking the loops in order gives
 * the pair's packed stream.
 * ====================================================================*/

typedef struct {
  int numOuterLoops;
  size_t outerCounts[EASL_RESHARD_MAX_TENSOR_DIMS];
  size_t outerSrcStrides[EASL_RESHARD_MAX_TENSOR_DIMS];
  size_t outerDstStrides[EASL_RESHARD_MAX_TENSOR_DIMS];

  size_t srcBaseOffset;
  size_t dstBaseOffset;

  size_t innerSize;
  size_t totalInnerTransfers;

  size_t overlapStart[EASL_RESHARD_MAX_TENSOR_DIMS];
  size_t overlapEnd[EASL_RESHARD_MAX_TENSOR_DIMS];
} ncclReshardTransferPlan;

#endif /* EASL_M2N_RESHARD_TYPES_H_ */
