/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * SCATTER_ALLGATHER planning shared by the easlReshard pipeline
 * (reshard_scatter_ag.cc) and the view pipeline (reshard_sag_view.cc): the
 * (src shard, dst shard) pair list and its cache, and how a pair's chunks
 * are cut into pieces and routed between source and destination replicas.
 * Defined in reshard_scatter_ag.cc.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_SAG_PLAN_H_
#define EASL_M2N_RESHARD_SAG_PLAN_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nccl.h"
#include "reshard_types.h"

namespace sagplan {

struct SagPair {
  int srcShard;
  int dstShard;
  size_t srcOrdinal;   /* index among the pairs of srcShard */
  size_t srcPairCount; /* number of pairs of srcShard */
  size_t dstOrdinal;   /* index among the pairs of dstShard */
  size_t bytes;
  size_t chunks;
  ncclReshardTransferPlan plan;
};

/* Shard plan cache. The (src shard, dst shard) pair list depends only on the
 * tensor geometry below: no replica counts, ranks, buffers, transport or
 * chunk budget. Keyed by value, so tensors of the same geometry share an
 * entry whatever mesh objects they came with, and kept apart from SagState so
 * that discarding communication state (e.g. after a fault) keeps the plans.
 * `chunks` is left 0 here; each call sets it for its own chunk size. */
struct SagShardPlanKey {
  int ndims = 0;
  size_t srcDims[EASL_RESHARD_MAX_TENSOR_DIMS] = {}; /* last dim in bytes */
  size_t dstDims[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  int srcShardDim = 0;
  int dstShardDim = 0;
  int srcShardCount = 0;
  int dstShardCount = 0;

  bool operator==(const SagShardPlanKey& o) const {
    if (ndims != o.ndims || srcShardDim != o.srcShardDim || dstShardDim != o.dstShardDim ||
        srcShardCount != o.srcShardCount || dstShardCount != o.dstShardCount) {
      return false;
    }
    for (int d = 0; d < ndims; d++) {
      if (srcDims[d] != o.srcDims[d] || dstDims[d] != o.dstDims[d]) return false;
    }
    return true;
  }
};

struct SagShardPlan {
  SagShardPlanKey key;
  std::vector<SagPair> pairs;
  size_t maxPairsPerShard = 1; /* max over both sides; receiver fan-in included */
  size_t maxPairsPerSrc = 1;   /* a sender's own fan-out: sizes its round */
  size_t maxPairBytes = 0;     /* largest pair, i.e. an unsplit round */
  uint64_t lastUse = 0;
};

/* The cached plan of `key`. The entry stays valid until the next lookup
 * (which may evict it) or finalize; callers copy what they need right away. */
ncclResult_t getOrBuildShardPlan(const SagShardPlanKey& key, const size_t* srcStrides, const size_t* dstStrides,
                                 int worldRank, const SagShardPlan** out);

/* Byte range of piece r of chunk m of a pair, relative to the pair's stream. */
struct PieceRange {
  size_t start;
  size_t len;
};

PieceRange pieceRange(const SagPair& p, size_t chunkBytes, size_t m, int r, int k);
/* Source replica that sends piece r of chunk m of pair p. */
int senderRep(const SagPair& p, int r, size_t m, int k, int srcReps);
/* Destination replica that receives piece r of pair p. */
int receiverRep(const SagPair& p, int r, int k, int dstReps);
size_t alignUp(size_t v, size_t a);

}  // namespace sagplan

#endif /* EASL_M2N_RESHARD_SAG_PLAN_H_ */
