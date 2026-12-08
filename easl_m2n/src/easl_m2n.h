/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * EASL M2N — Public C API
 *
 * The SCATTER_ALLGATHER resharding mode of NCCL M2N as a standalone library
 * (libeasl_m2n.so). The API mirrors nccl_m2n.h with an easl/EASL_ prefix in
 * place of nccl/NCCL_ (easlReshard for ncclReshard, easlDistTensor_t for
 * ncclDistTensor_t, EASL_RESHARD_SHARD for NCCL_RESHARD_SHARD, ...), and the
 * descriptor layouts are identical. No name collides with NCCL M2N, so both
 * headers can be included, and both libraries linked, in one program.
 *
 * Every reshard runs SCATTER_ALLGATHER: NCCL_RESHARD_COPY_ALGORITHM and
 * NCCL_RESHARD_PIPE_NET_MODE are ignored.
 ************************************************************************/

#ifndef EASL_M2N_H_
#define EASL_M2N_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "cuda_runtime.h"
#include "nccl.h"

// EASL M2N release version. Distinct from EASL_M2N_API_VERSION below, which
// guards the public struct ABI and moves only when that layout changes.
#define EASL_M2N_MAJOR 0
#define EASL_M2N_MINOR 1
#define EASL_M2N_PATCH 0

// Packed version code: MAJOR*10000 + MINOR*100 + PATCH. Mirrors NCCL_VERSION_CODE.
#define EASL_M2N_VERSION_CODE (EASL_M2N_MAJOR * 10000 + EASL_M2N_MINOR * 100 + EASL_M2N_PATCH)

/** EASL M2N public struct ABI version, equal to NCCL M2N's. Not the library
 * release version. */
#define EASL_M2N_API_VERSION 2u

/** Oldest NCCL release supported by EASL M2N. */
#define EASL_M2N_MIN_NCCL_VERSION_CODE NCCL_VERSION(2, 30, 5)

#if NCCL_VERSION_CODE < EASL_M2N_MIN_NCCL_VERSION_CODE
#error "EASL M2N requires NCCL 2.30.5 or newer"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define EASL_M2N_API __attribute__((visibility("default")))
#else
#define EASL_M2N_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================
 * Mesh Specification
 * ====================================================================*/

/** Maximum mesh rank accepted by this implementation. The public descriptors
 * use pointer-backed arrays so this implementation limit can grow without
 * another struct-layout change. */
#define EASL_RESHARD_MAX_MESH_DIMS 2

/** Compatibility alias for code that used the former fixed array extent. */
#define EASL_RESHARD_MESH_NDIMS EASL_RESHARD_MAX_MESH_DIMS

/**
 * N-D mesh descriptor for one side of a reshard — pure topology, no
 * tensor placement.  Analogous to PyTorch DTensor's `DeviceMesh` or
 * JAX's `Mesh` (the per-tensor placement spec lives on the distributed
 * tensor, see easlDistTensor_t::placements[]).  The mesh owns ranks
 * [startRank, startRank + product(dims[0..ndims))).
 *
 * dims is borrowed host memory. It must remain valid until the reshard call
 * returns. Grouped calls copy it while the entry is recorded, so it need not
 * remain valid until easlM2nGroupEnd().
 */
typedef struct easlMesh_v2 {
  /** Struct size; initialized by EASL_M2N_MESH_INITIALIZER. */
  size_t size;
  /** EASL M2N public struct ABI version. */
  unsigned int version;
  /** Number of active entries in dims (currently 1 or 2). */
  int ndims;
  /** Caller-owned positive mesh dimensions; host array of length ndims. */
  int* dims;
  /** First world rank in this side's contiguous rank interval.  Must be
   * non-negative, and the interval end must not exceed the communicator. */
  int startRank;
} easlMesh_t;

/** Static initializer for a caller-owned mesh descriptor. */
#define EASL_M2N_MESH_INITIALIZER \
  {                               \
    sizeof(easlMesh_t),           \
    EASL_M2N_API_VERSION,         \
    0,                            \
    NULL,                         \
    0,                            \
  }

/** Placement helper for replicated easlDistTensor_t::placements[] entries. */
#define EASL_RESHARD_REPLICATE (-1)

/** Placement helper for sharded easlDistTensor_t::placements[] entries. */
#define EASL_RESHARD_SHARD(td) (td)

/* ======================================================================
 * Distributed Tensor Descriptor
 * ====================================================================*/

/** Maximum tensor rank handled by easlReshard. */
#define EASL_RESHARD_MAX_TENSOR_DIMS 3

/**
 * Distributed tensor descriptor — the per-rank tile + the topology +
 * the placement of the global tensor over the mesh.  Modeled after
 * PyTorch DTensor's (local_tensor, DeviceMesh, placements) and JAX's
 * (jax.Array, NamedSharding(mesh, spec)) — the mesh is topology only;
 * placements[] describes how the global tensor maps onto mesh axes.
 */
typedef struct easlDistTensor_v2 {
  /** Struct size; initialized by EASL_M2N_DIST_TENSOR_INITIALIZER. */
  size_t size;
  /** EASL M2N public struct ABI version. */
  unsigned int version;
  /** Local buffer for this rank.  Must be non-NULL when this rank belongs to
   * this side's mesh; may be NULL when it does not participate as this side. */
  void* dataPtr;
  /** Per-axis element count on this rank. This is borrowed host memory with
   * `ndims` entries. Inactive ranks must still provide the side's local shape
   * metadata so every rank derives identical transfer geometry. */
  size_t* localShape;
  /** Number of tensor dimensions (1, 2, or 3). */
  int ndims;
  /** Element data type.  Supported: ncclInt8, ncclUint8, ncclFloat8e4m3,
   * ncclFloat8e5m2, ncclFloat16, ncclBfloat16, ncclInt32, ncclUint32,
   * ncclFloat32, ncclInt64, ncclUint64, ncclFloat64. */
  ncclDataType_t dtype;
  /** Caller-owned mesh descriptor — topology only.  Required on every rank,
   * including ranks where dataPtr is NULL: the library uses both meshes
   * everywhere to compute who-talks-to-whom. */
  const easlMesh_t* mesh;
  /** Per-mesh-axis tensor placements; required on every rank. This is
   * borrowed host memory with mesh->ndims entries and the same lifetime as
   * mesh->dims.
   * placements[i] is one of:
   *     EASL_RESHARD_REPLICATE   Axis replicates the tensor slice.
   *     EASL_RESHARD_SHARD(d)    Axis shards tensor dimension d.
   * A sharded layout must have exactly one SHARD axis.  A fully replicated
   * layout uses REPLICATE on every active axis. */
  int* placements;
} easlDistTensor_t;

/** Static initializer for a caller-owned distributed-tensor descriptor. */
#define EASL_M2N_DIST_TENSOR_INITIALIZER \
  {                                      \
    sizeof(easlDistTensor_t),            \
    EASL_M2N_API_VERSION,                \
    NULL,                                \
    NULL,                                \
    0,                                   \
    (ncclDataType_t)0,                   \
    NULL,                                \
    NULL,                                \
  }

/* ======================================================================
 * Library Configuration
 * ====================================================================*/

/** Sentinel for config fields left at the library default. */
#define EASL_M2N_CONFIG_UNDEF_INT INT_MIN

/** ABI guard value set by EASL_M2N_CONFIG_INITIALIZER. */
#define EASL_M2N_API_MAGIC 0x4d324e32u /* 'M2N2' */

/**
 * Modeled after ncclConfig_t.  Callers fill an easlM2nConfig_t with
 * EASL_M2N_CONFIG_INITIALIZER, optionally override fields, and pass
 * a pointer to easlM2nInit() along with an output handle pointer.  The handle
 * stores a copy of the config for future API growth.  Process-global runtime
 * state is resolved on the first init call in an init/finalize epoch from
 * env vars.  Passing NULL config is equivalent to passing an
 * all-default-initialized config.  EASL M2N validates the config but uses
 * none of its fields: maxCta only applies to NCCL M2N's kernel modes.
 */
typedef struct easlM2nConfig_v2 {
  /** Struct size; initialized by EASL_M2N_CONFIG_INITIALIZER. */
  size_t size;
  /** ABI guard; initialized by EASL_M2N_CONFIG_INITIALIZER. */
  unsigned int magic;
  /** EASL M2N API version used by this config. */
  unsigned int version;
  /** Max number of CTAs used by reshard kernel. Ignored by EASL M2N. */
  int maxCta;
} easlM2nConfig_t;

/** Static initializer for easlM2nConfig_t. */
#define EASL_M2N_CONFIG_INITIALIZER \
  {                                 \
    sizeof(easlM2nConfig_t),        \
    EASL_M2N_API_MAGIC,             \
    EASL_M2N_API_VERSION,           \
    EASL_M2N_CONFIG_UNDEF_INT,      \
  }

/* ======================================================================
 * Library Lifecycle
 * ====================================================================*/

/** Opaque handle returned by easlM2nInit and passed to EASL M2N calls. */
typedef struct easlM2nHandle* easlM2nHandle_t;

/**
 * Initialize EASL M2N and return an explicit handle.
 *
 * The handle records the caller's configuration (or defaults when `config` is
 * NULL) and serves as the runtime context for subsequent EASL M2N calls.
 * Implementation-owned runtime state, including environment-derived settings
 * and internal caches, is initialized once on the first successful init call in
 * an init/finalize epoch and released when the last handle is finalized.  Later
 * handles in the same epoch keep their own config copy but do not reconfigure
 * the shared runtime state.  Environment variables may override matching
 * configuration fields at runtime.
 *
 * @param[out] handle Pointer that receives the newly initialized handle.  Must
 *                    be non-NULL.  The output slot is set to NULL before any
 *                    work is performed and receives a valid handle on success.
 * @param[in] config  Optional configuration.  NULL means all defaults.
 *
 * @return ncclSuccess on success, ncclInvalidArgument for a NULL output pointer
 *         or malformed config, and ncclSystemError if the handle allocation
 *         fails.
 */
EASL_M2N_API ncclResult_t easlM2nInit(easlM2nHandle_t* handle, const easlM2nConfig_t* config);

/**
 * Finalize a handle returned by easlM2nInit.
 *
 * Passing NULL finalizes the internal default handle used by reshard calls that
 * receive a NULL handle.  Repeated NULL finalization is allowed.  A non-NULL
 * handle must not be reused after this call returns; finalizing an unknown or
 * already-finalized non-NULL handle returns ncclInvalidArgument.  Internal
 * process-global caches (replica-set communicators, streams and staging
 * buffers) are released when the last active handle is finalized.
 * Caller-owned comms, streams, and buffers are not destroyed.  Reshard calls enqueue asynchronous CUDA work;
 * this function does not synchronize caller streams.  Before finalizing a
 * handle, callers must complete all M2N work submitted with that handle.  Before
 * finalizing the last explicit or default handle in an init/finalize epoch,
 * callers must complete all M2N work submitted in that epoch.  Communicators,
 * streams, and buffers used by that work must remain valid until it
 * completes.  Callers must also not race finalization with a host reshard call
 * using the same handle or the internal default handle. Finalization while a
 * group is active on the calling host thread returns ncclInvalidArgument.
 *
 * @param[in] handle Handle returned by easlM2nInit, or NULL for the internal
 *                   default handle.
 *
 * @return ncclSuccess on success, or ncclInvalidArgument for an unknown or
 *         already-finalized non-NULL handle.
 */
EASL_M2N_API ncclResult_t easlM2nFinalize(easlM2nHandle_t handle);

/**
 * Return detail for the most recent EASL M2N error on the calling host thread.
 *
 * The returned string is owned by the library and remains valid until the next
 * EASL M2N API call on the same thread.  Returns an empty string when no detail
 * is available.  The numeric ncclResult_t remains the authoritative status.
 */
EASL_M2N_API const char* easlM2nGetLastError(void);

/* ======================================================================
 * Group Submission
 * ====================================================================*/

/**
 * Begin recording reshard calls on the calling host thread.
 *
 * Calls to easlReshard made before the matching
 * easlM2nGroupEnd are recorded instead of issued immediately.  One group may
 * span handles, communicators, and streams. Calls are bucketed by handle,
 * communicator, and normalized stream.
 * `NULL` and `cudaStreamLegacy` identify the same execution context;
 * `cudaStreamPerThread` remains distinct.  Buckets are submitted sequentially
 * in first-occurrence order and entries keep submission order within a bucket;
 * EASL M2N does not fuse grouped calls.
 * Nested groups are flattened into the outer group; only the outermost
 * easlM2nGroupEnd issues the recorded calls.
 *
 * The library copies tensor descriptors and their meshes while recording.
 * Tensor storage remains caller-owned and must remain valid and unmodified
 * until easlM2nGroupEnd has issued the group and the normal stream-ordered
 * completion contract has been satisfied.  Cross-entry aliases are not
 * validated, so callers must avoid overlap involving a destination.
 *
 * Each context bucket is a collective contract: every rank in its communicator
 * must record the same bucket entries in the same order, with identical
 * descriptor metadata.  Within each connected component of context buckets
 * whose communicator memberships overlap, callers must define one common total
 * order; each rank records its participating buckets in that order.  This
 * includes distinct contexts on the same communicator.  Consistent ordering
 * across ranks avoids cyclic collective-order deadlock; the library cannot
 * detect or prevent a mismatch.  Inactive ranks still provide the same meshes,
 * placements, local shapes, tensor ranks, and dtypes as active ranks.  A group
 * must start and end on the same host thread and must not span other M2N
 * lifecycle operations.  Callers must serialize concurrent easlM2nGroupEnd
 * calls that target the same communicator; use separate communicators for
 * independently concurrent groups.
 *
 * @return ncclSuccess.
 */
EASL_M2N_API ncclResult_t easlM2nGroupStart(void);

/**
 * Close one group level and, at the outermost level, issue and clear the
 * reshard group recorded by easlM2nGroupStart.
 *
 * Calls are partitioned by handle, communicator, and normalized stream.
 * Buckets are submitted sequentially on the calling host thread in
 * first-occurrence order; buckets on distinct streams may execute concurrently
 * on the device.  Within each bucket, calls are issued one by one in
 * submission order.  Cross-entry aliases are not checked, so callers must
 * avoid overlap involving a destination.
 * Validation and execution errors that cannot be detected while recording are
 * returned here with the original group entry index.  Remaining entries in that
 * bucket and all later buckets are not issued.  An empty group succeeds.
 *
 * @return ncclSuccess when all recorded calls are issued, ncclInvalidUsage
 *         when no group is active, ncclInvalidArgument for incompatible calls,
 *         any deferred recorded group error (for example ncclSystemError), or
 *         the first error returned while issuing a recorded reshard call.
 */
EASL_M2N_API ncclResult_t easlM2nGroupEnd(void);

/* ======================================================================
 * Group Abort
 * ====================================================================*/

/**
 * Discard an active M2N group on the calling host thread.
 *
 * Clears all nested levels of a group begun by easlM2nGroupStart without
 * issuing its recorded reshard calls.  The operation is idempotent when no
 * group is active.  It does not destroy M2N handles, abort an NCCL
 * communicator, or cancel CUDA/NCCL work that has already been submitted.
 *
 * @return ncclSuccess.
 */
EASL_M2N_API ncclResult_t easlM2nGroupAbort(void);

/* ======================================================================
 * Resharding Entry Points
 * ====================================================================*/

/**
 * Reshard with SCATTER_ALLGATHER: each (source shard, destination shard)
 * overlap is cut into chunks, each chunk is scattered over the destination
 * replicas with ncclSend/ncclRecv on `comm`, then shared inside each
 * destination replica set with one ncclBroadcast per receiving replica, and every
 * replica unpacks it. Collective over `comm`: every rank calls it with the
 * same descriptors, in the same order.
 *
 * A communicator created with `ncclConfig_t.blocking = 0` is supported. The
 * library waits for it before accessing communicator metadata or resources and
 * returns any terminal asynchronous NCCL error.
 * The source and destination mesh rank intervals must be disjoint.
 *
 * @param[in] handle  EASL M2N handle returned by easlM2nInit, or NULL for the
 *                    internal default handle.
 * @param[in] comm    NCCL communicator containing all ranks (src + dst).
 * @param[in] src     Source-side tensor descriptor (non-NULL on every rank).
 * @param[in] dst     Destination-side tensor descriptor (non-NULL on every rank).
 * @param[in] stream  CUDA stream (explicit or default).
 *
 * @return ncclSuccess on success, ncclInvalidArgument if a precondition is
 *         violated, or another ncclResult_t reported by setup or transport
 *         operations. A pre-entry validation error enqueues no transfer work.
 *         An error after NCCL operations were enqueued leaves peers in a
 *         collective sequence that no longer matches: all ranks must stop
 *         issuing work on this communicator.
 */
EASL_M2N_API ncclResult_t easlReshard(easlM2nHandle_t handle, ncclComm_t comm,
                                      const easlDistTensor_t* src, const easlDistTensor_t* dst,
                                      cudaStream_t stream);

/* ======================================================================
 * Destination Membership (fault tolerance)
 * ====================================================================*/

/**
 * Destination GPUs join and leave a job individually. A destination
 * *replica* is one complete copy of the model on the destination side, for
 * example one inference engine; a *member* is one GPU of a replica. Each GPU
 * registers itself with ids it already has from its framework: which replica
 * it belongs to (e.g. verl's replica_rank) and its rank inside that replica
 * (e.g. its TP rank). Every replica has the shape `replicaMesh`, fixed for the
 * job. The library derives each tensor's shards from the tensor's placements
 * on that mesh, so callers never name a shard.
 *
 * Membership lives in etcd (v3.4+, reached over its HTTP/JSON gateway, plain
 * http only) under
 *
 *     <keyPrefix>/<jobId>/config                                job settings
 *     <keyPrefix>/<jobId>/members/<replicaId>/<rankInReplica>  one key per GPU
 *
 * Each membership handle holds one etcd lease, refreshed by a background
 * thread, and its member key is attached to that lease: when the process dies
 * the key expires after the lease TTL. An etcd outage does not expire leases
 * (etcd extends them when it regains a leader), so the handle keeps retrying
 * through an outage; it is declared lost only when etcd reports the lease
 * gone. A membership change takes effect at the next transfer boundary.
 */
typedef struct easlMembership* easlMembership_t;

/** Configuration for easlMembershipCreate. Fill it with
 * EASL_MEMBERSHIP_CONFIG_INITIALIZER and set at least jobId and replicaMesh.
 * All fields are copied during the call. */
typedef struct easlMembershipConfig_v2 {
  /** Struct size; initialized by EASL_MEMBERSHIP_CONFIG_INITIALIZER. */
  size_t size;
  /** ABI guard; initialized by EASL_MEMBERSHIP_CONFIG_INITIALIZER. */
  unsigned int magic;
  /** EASL M2N API version used by this config. */
  unsigned int version;
  /** Comma-separated etcd endpoints ("host:port" or "http://host:port").
   * NULL uses the EASL_ETCD_ENDPOINTS environment variable, then
   * "127.0.0.1:2379". */
  const char* endpoints;
  /** Root of this library's keys: starts with '/', no trailing '/'.
   * NULL means "/easl_m2n". */
  const char* keyPrefix;
  /** Job name, unique per running job; non-empty, without '/'. Required. */
  const char* jobId;
  /** Shape of ONE destination replica (startRank is ignored). Required.
   * Every process of the job must pass the same shape; the first one to
   * create a handle records it. A rank inside a replica is the row-major
   * index of its mesh coordinate. */
  const easlMesh_t* replicaMesh;
  /** Number of source GPUs (e.g. trainer ranks); each joins with
   * easlSourceJoin. Required (> 0) and recorded job-wide like replicaMesh. */
  int sourceCount;
  /** Lease TTL in seconds: how long a dead process stays listed.
   * EASL_M2N_CONFIG_UNDEF_INT means 10. */
  int leaseTtlSec;
  /** Timeout of one etcd request in milliseconds.
   * EASL_M2N_CONFIG_UNDEF_INT means 5000. */
  int opTimeoutMs;
  /** How long a view, metadata exchange or replica-comm setup waits for its
   * peers, in milliseconds. EASL_M2N_CONFIG_UNDEF_INT means 120000. */
  int syncTimeoutMs;
  /** easlViewComplete declares a GPU's transfer stalled when it makes no
   * progress for this long, in milliseconds, and starts the failure
   * protocol. EASL_M2N_CONFIG_UNDEF_INT means 30000. */
  int stallTimeoutMs;
  /** Extra isolation domains of the destination GPUs, as a bit mask over the
   * axes of replicaMesh (bit i = axis i). Without any mask, a tensor sharded on
   * an axis is already isolated per shard: each shard's replicas get their own
   * delivery and lane, so a failed GPU only holds up the shards it holds and the
   * replicated tensors (which every GPU shares). The mask adds isolation for the
   * replicated tensors too, by duplicating them: a GPU's domain is its
   * coordinate inside its replica on the masked axes; GPUs of different replicas
   * with the same such coordinate share a domain, and every tensor is delivered
   * to each domain separately.
   * Example, replicaMesh [TP2] with 4 replicas (TP2 x DP4): domains are
   * {TP rank 0 of every replica} and {TP rank 1 of every replica}; a
   * replicated tensor (a layernorm) goes to each half separately instead of
   * as one 8-way broadcast. Costs source bandwidth only for tensors that span
   * several domains (here the replicated ones, sent twice).
   * Usually 0 is fastest: it isolates every sharded tensor at no cost.
   * 0 = no extra domains; EASL_M2N_CONFIG_UNDEF_INT = 0. The caller chooses this
   * mask before membership creation; the library performs no automatic
   * selection. The mask and domain topology remain fixed across all views
   * and recovery generations. Failures change membership within domains,
   * not the configured isolation axes or domain count.
   * Every process of the job must pass the same value. */
  int isolationAxes;
} easlMembershipConfig_t;

/** Static initializer for easlMembershipConfig_t. */
#define EASL_MEMBERSHIP_CONFIG_INITIALIZER \
  {                                        \
    sizeof(easlMembershipConfig_t),        \
    EASL_M2N_API_MAGIC,                    \
    EASL_M2N_API_VERSION,                  \
    NULL,                                  \
    NULL,                                  \
    NULL,                                  \
    NULL,                                  \
    0,                                     \
    EASL_M2N_CONFIG_UNDEF_INT,             \
    EASL_M2N_CONFIG_UNDEF_INT,             \
    EASL_M2N_CONFIG_UNDEF_INT,             \
    EASL_M2N_CONFIG_UNDEF_INT,             \
    EASL_M2N_CONFIG_UNDEF_INT,             \
  }

/** One live destination GPU, as listed by easlMemberList. */
typedef struct easlMemberInfo_v2 {
  /** Replica (e.g. inference engine) the GPU belongs to. */
  uint64_t replicaId;
  /** Row-major rank of the GPU inside its replica's mesh. */
  int rankInReplica;
} easlMemberInfo_t;

/**
 * Connect to etcd, check or record the job's replica mesh, and take a lease.
 * Independent of easlM2nInit; needs no GPU. One handle represents at most one
 * member, so a process hosting several GPUs creates one handle per GPU.
 * @param[in]  config Required configuration.
 * @param[out] out    Receives the handle; set to NULL first.
 * @return ncclSuccess; ncclInvalidArgument for a malformed config or a
 *         replicaMesh that differs from the one the job recorded;
 *         ncclRemoteError if etcd cannot be reached or rejects a request.
 */
EASL_M2N_API ncclResult_t easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out);

/**
 * Revoke the handle's lease, which removes its member at once, and free the
 * handle. The handle must not be in use on another thread. Succeeds even when
 * etcd is unreachable (the member then expires after the lease TTL).
 * @return ncclSuccess, or ncclInvalidArgument for an unknown handle.
 */
EASL_M2N_API ncclResult_t easlMembershipDestroy(easlMembership_t membership);

/**
 * Register the calling GPU as source rank `sourceRank` (in [0, sourceCount)).
 * Sources are not elastic: every view waits for all sourceCount of them.
 * Source rank 0 also coordinates the views (see easlViewAcquire).
 * @return ncclSuccess; ncclInvalidArgument for a rank out of range;
 *         ncclInvalidUsage if this handle already joined or another process
 *         holds the rank; ncclRemoteError on an etcd error.
 */
EASL_M2N_API ncclResult_t easlSourceJoin(easlMembership_t membership, int sourceRank);

/**
 * Register the calling GPU as rank `rankInReplica` of destination replica
 * `replicaId`. Called by the process that drives the GPU; the GPU stays a
 * member while the handle keeps its lease. A handle joins at most once at a
 * time; call easlMemberLeave before joining again.
 * @return ncclSuccess; ncclInvalidArgument for a rankInReplica outside the
 *         replica mesh; ncclInvalidUsage if this handle has already joined or
 *         another process holds the same (replicaId, rankInReplica);
 *         ncclRemoteError on an etcd error or after the lease was lost.
 */
EASL_M2N_API ncclResult_t easlMemberJoin(easlMembership_t membership, uint64_t replicaId, int rankInReplica);

/**
 * Remove the calling GPU (source or destination) from the job (graceful leave). Takes effect at the
 * next transfer boundary. Leaving a handle that has not joined succeeds.
 * @return ncclSuccess, or ncclRemoteError on an etcd error.
 */
EASL_M2N_API ncclResult_t easlMemberLeave(easlMembership_t membership);

/**
 * List the job's live destination GPUs, sorted by (replicaId, rankInReplica),
 * read at one etcd revision. For inspection and tests; transfers take their
 * membership from the per-transfer view instead.
 * @param[out] members  Array of `capacity` entries (may be NULL when capacity
 *                      is 0).
 * @param[out] count    Number of live members; when it exceeds capacity, only
 *                      the first `capacity` are written.
 * @param[out] revision Optional (NULL allowed): etcd revision of the listing.
 * @return ncclSuccess; ncclInvalidArgument for bad arguments;
 *         ncclRemoteError on an etcd error.
 */
EASL_M2N_API ncclResult_t easlMemberList(easlMembership_t membership, easlMemberInfo_t* members, int capacity,
                                         int* count, uint64_t* revision);


/* ======================================================================
 * Per-Version Views and Elastic Resharding
 * ====================================================================*/

/**
 * A view fixes who takes part in the transfer of one weight version: all
 * sourceCount sources and the destination GPUs that were members when source
 * rank 0 took the snapshot. GPUs that join later wait for the next version.
 * In a view, sources are ranks [0, sourceCount) and destination GPUs follow,
 * sorted by (replicaId, rankInReplica); the replicas of a destination shard
 * are ordered the same way.
 */
typedef struct easlView* easlView_t;

/**
 * Get the view of weight version `version`. Every source and every
 * destination GPU calls it before transferring that version. Source rank 0
 * waits until all sources have joined, snapshots the members and publishes
 * the view; the others wait for it (up to syncTimeoutMs). Versions must
 * increase; asking again for an already published version returns that view.
 * The view must be released before its membership handle is destroyed.
 * @return ncclSuccess; ncclInvalidUsage if the handle has not joined, or for
 *         a version older than the newest published one; ncclRemoteError on
 *         an etcd error or timeout.
 */
EASL_M2N_API ncclResult_t easlViewAcquire(easlMembership_t membership, uint64_t version, easlView_t* out);

/**
 * Describe a view. Any output pointer may be NULL.
 * @param[out] numSources  Source GPUs in the view (= sourceCount).
 * @param[out] numMembers  Destination GPUs in the view.
 * @param[out] viewRank    This GPU's rank in the view, or -1 when it is not
 *                         part of it (joined after the snapshot); such a GPU
 *                         may call easlReshardView, which then does nothing.
 */
EASL_M2N_API ncclResult_t easlViewGetInfo(easlView_t view, uint64_t* version, int* numSources, int* numMembers,
                                          int* viewRank);

/**
 * Finish the version: block until every easlReshardView call made with this
 * view has been delivered, recovering from destination GPUs that fail on
 * the way. Every GPU of the view calls it after its last easlReshardView of
 * the version; it is a barrier through etcd.
 *
 * A GPU that stops making progress for stallTimeoutMs, or whose transfer or
 * replica comm reports an error, reports how many rounds of each call it had
 * fully received. Source rank 0 then decides, once every GPU has reported or
 * lost its lease:
 *   - commit:  everything arrived; every GPU returns ncclSuccess;
 *   - recover: the GPUs whose lease expired are dropped; every surviving GPU
 *              aborts what is in flight, the replica comms that lost a member
 *              are revoked and shrunk, and each unfinished call is replayed
 *              from the first round a surviving destination is missing, with
 *              the pieces re-routed over the remaining replicas; then the
 *              barrier repeats;
 *   - abort:   a source failed, some destination shard lost its last replica,
 *              or the transfer stalled without any GPU failing; every GPU
 *              returns ncclRemoteError and easlM2nGetLastError says why.
 * A GPU that is not part of the view returns ncclSuccess at once.
 * @return ncclSuccess once the version is delivered; ncclRemoteError on
 *         abort, timeout or etcd error; other errors from the recovery.
 */
EASL_M2N_API ncclResult_t easlViewComplete(easlView_t view);

/**
 * Fence the view's calls issued so far (since the previous fence), so a
 * destination may reuse their dst buffers, and a source free their src buffers,
 * before easlViewComplete. Collective
 * over the view like easlReshardView: every GPU calls it at the same point of
 * its call sequence. Enqueues only. *fence names it for easlViewFenceSettled.
 */
EASL_M2N_API ncclResult_t easlViewFence(easlView_t view, uint64_t* fence);

/**
 * Has `fence` settled? *settled = 1: on this GPU every call before the fence
 * has landed, and every surviving GPU that shares a replica set with this one
 * had unpacked them too, so no recovery of this version writes their dst
 * buffers again: this GPU may consume and then overwrite them. On a source:
 * every destination GPU of the version acked that it had unpacked them, so no
 * recovery reads their src buffers again: the source may free or overwrite
 * them. *settled = 0: not yet (wait = 0), or not without easlViewComplete (a
 * GPU died, a recovery ran, the transport failed or the fence stalled); then
 * keep the buffers until it returns. GPUs not in this version report 1.
 */
EASL_M2N_API ncclResult_t easlViewFenceSettled(easlView_t view, uint64_t fence, int wait, int* settled);

/**
 * After easlViewComplete: did it recover (replay calls) for this version? If
 * so, dst buffers read before Complete returned may be stale; read them again.
 */
EASL_M2N_API ncclResult_t easlViewRecovered(easlView_t view, int* recovered);

/** Release a view returned by easlViewAcquire. */
EASL_M2N_API ncclResult_t easlViewRelease(easlView_t view);

/**
 * Reshard one tensor from the sources to the destination GPUs of a view, with
 * SCATTER_ALLGATHER over NIXL (the library must be built with NIXL_HOME).
 * Collective over the view: every GPU in it makes the same calls, in the same
 * order, with the same descriptor metadata. No NCCL communicator is passed:
 * transfers go through NIXL and the library forms one NCCL communicator per
 * destination replica set itself, shrinking or growing it when membership
 * changes between versions.
 *
 *  - src->mesh describes the sources (product of dims = sourceCount;
 *    startRank is ignored), as in easlReshard.
 *  - dst->mesh must have the shape of the job's replicaMesh (startRank is
 *    ignored); dst->placements say how the tensor maps onto ONE replica. A
 *    GPU's shard follows from its rankInReplica, and the replicas of a shard
 *    are all GPUs in the view that hold it, so their number may differ
 *    between shards. Every shard needs at least one live replica.
 *
 * Like easlReshard this only enqueues work. The call is also recorded so it
 * can be replayed if a destination GPU fails: src and dst buffers must stay
 * valid and unmodified (src) until easlViewComplete returns, and dst holds
 * the version only once easlViewComplete has returned ncclSuccess.
 *
 * Not supported inside easlM2nGroupStart/End.
 * @return ncclSuccess; ncclInvalidArgument for bad descriptors;
 *         ncclInvalidUsage for a shard without a live replica, a view of a
 *         destroyed membership, or a build without NIXL; ncclRemoteError
 *         for etcd errors and timeouts; other errors from setup or transport.
 */
EASL_M2N_API ncclResult_t easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src,
                                          const easlDistTensor_t* dst, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* EASL_M2N_H_ */
