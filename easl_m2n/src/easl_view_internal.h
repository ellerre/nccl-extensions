/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* View internals used by easlReshardView (easl_reshard.cc). */

#ifndef EASL_M2N_VIEW_INTERNAL_H_
#define EASL_M2N_VIEW_INTERNAL_H_

#include "easl_m2n.h"

struct easlMembership;

/* True for a view returned by easlViewAcquire and not yet released. */
bool viewIsLive(easlView* v);
/* This GPU's rank in the view, or -1 when it is not part of it. */
int viewRankOf(const easlView* v);

/* The view-path reshard. `src` and `dst` are the canonical (two-axis) copies
 * with startRank 0; `dstPublicMesh` is the caller's destination mesh, checked
 * against the job's replica mesh. The call starts after `callerStream`.
 * Called under the M2N API lock on the device the pipeline uses. */
ncclResult_t viewRunReshard(easlView* v, const easlMesh_t* dstPublicMesh, const easlDistTensor_t* src,
                            const easlDistTensor_t* dst, cudaStream_t callerStream);

#endif /* EASL_M2N_VIEW_INTERNAL_H_ */
