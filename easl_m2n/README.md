# EASL M2N: elastic resharding with views

EASL M2N moves weights from a fixed set of **source** GPUs (for example,
trainer ranks) to a changing set of **destination** GPUs (for example,
inference engines). Destination GPUs can join, leave or die between and
during weight updates. A transfer still completes as long as every
destination shard keeps at least one live replica.

The unit of work is a **view**: a snapshot of who takes part in the
transfer of one weight version. Membership is kept in etcd. Data moves
over NIXL from sources to destinations, and over NCCL inside each set of
destination replicas. A failed destination GPU only stalls the flows into
its own replica set. Everything else runs to the end, and then the missing
pieces are replayed over the surviving replicas.

The library also exports the plain, non-elastic `easlReshard` (SCATTER_ALLGATHER
over one NCCL communicator). This README covers only the view path.

## Concepts

| Term | Meaning |
|---|---|
| Source | One GPU holding the weights to send. There are `sourceCount` of them. They are not elastic: every view waits for all of them. |
| Replica | One complete copy of the model on the destination side, for example one inference engine. Every replica has the same shape, `replicaMesh`. |
| Member | One destination GPU, identified by `(replicaId, rankInReplica)`. `rankInReplica` is the row-major index of the GPU's coordinate in `replicaMesh` (for example, its TP rank). |
| Shard / replica set | A tensor's placements on `replicaMesh` decide which shard each `rankInReplica` holds. The live GPUs of all replicas that hold the same shard form its replica set, and they share one NCCL communicator. |
| View | The membership fixed for one weight version: all sources (view ranks `[0, S)`), then the members sorted by `(replicaId, rankInReplica)`. GPUs that join later wait for the next version. |
| Epoch | A version plus a recovery generation: `(version << 8) \| generation`. Each recovery of a version moves to the next epoch. |

Callers never name shards or build communicators. They pass the ids their
framework already has (for example, verl's `replica_rank` and the TP rank),
and the library derives the rest.

## Lifecycle

```c
/* Once per GPU */
easlMembershipConfig_t cfg = EASL_MEMBERSHIP_CONFIG_INITIALIZER;
cfg.jobId       = "my-job";
cfg.replicaMesh = &replicaMesh;     /* shape of ONE destination replica */
cfg.sourceCount = numTrainerGpus;
easlMembership_t m;
easlMembershipCreate(&cfg, &m);

if (isSource) easlSourceJoin(m, sourceRank);
else          easlMemberJoin(m, replicaId, rankInReplica);

/* Once per weight version */
easlView_t view;
easlViewAcquire(m, version, &view);           /* source rank 0 publishes the snapshot */
for (each tensor)
  easlReshardView(handle, view, &src, &dst, stream);   /* enqueue only */
easlViewComplete(view);                        /* barrier + failure recovery */
int recovered; easlViewRecovered(view, &recovered);   /* if 1, read dst again */
easlViewRelease(view);

/* Shutdown */
easlMemberLeave(m);           /* graceful leave, effective at the next version */
easlMembershipDestroy(m);
```

- **`easlViewAcquire`**: source rank 0 waits until all sources have
  joined, snapshots the live members and publishes the view. Every other
  GPU waits for it, up to `syncTimeoutMs`. A GPU that joined after the
  snapshot gets `viewRank = -1` from `easlViewGetInfo`. Its
  `easlReshardView` calls do nothing, and its `easlViewComplete` returns
  at once.
- **`easlReshardView`**: collective over the view. Every GPU in the view
  makes the same calls in the same order. `src->mesh` describes the
  sources. `dst->mesh` has the shape of `replicaMesh`, and
  `dst->placements` say how the tensor maps onto one replica. No NCCL
  communicator is passed in. The call is recorded so it can be replayed,
  so the `src` and `dst` buffers must stay valid (and `src` unmodified)
  until `easlViewComplete` returns.
- **`easlViewComplete`**: blocks until every call of the version has been
  delivered, and recovers from failed destinations along the way (see
  [Failures](#failures-and-recovery)). `dst` holds the version only after
  it returns `ncclSuccess`.

## Data path

Each `easlReshardView` call runs SCATTER_ALLGATHER, split into
**deliveries**. A delivery is one destination shard going to one set of
replicas. For each delivery:

1. **Scatter (NIXL).** The overlap between the source shards and the
   destination shard is cut into rounds. Each round is cut into pieces,
   one per replica. Sources pack the pieces and write them with NIXL
   straight into the receivers' registered gather staging.
2. **Broadcast (NCCL).** The replicas of the set share their pieces with
   `ncclBroadcast` on the set's own communicator.
3. **Unpack.** Every replica copies the full round into its `dst` buffer.

The work is split into independent **lanes**. A lane is a flow with its
own round tokens, its own completion order and its own staging:

- a source has one lane per destination replica set it feeds;
- a destination has one lane per class of tensor: sharded on mesh axis 0,
  sharded on mesh axis 1, or replicated.

A lane that stalls, because its receivers include a dead GPU, never holds
up another lane. Staging is fixed for an epoch: gather regions are
registered and exchanged once when the epoch is bound, so a running
version never allocates, drains or synchronizes. NIXL metadata is
exchanged through etcd rather than through a parent communicator.

### Replica set communicators

A replica set is identified by its **lineage**: the replica-mesh axis
that shards the tensor, the number of shards and the shard index. When a
lineage's members change between epochs, its members agree on one of
three steps:

| Change | Action |
|---|---|
| Members left | `ncclCommShrink` by the survivors |
| Members joined, and they sort after the survivors | `ncclCommGrow` |
| Anything else | a new communicator with `ncclCommInitRank` |

Shrink keeps the order of the survivors and grow appends, so a GPU's rank
in the communicator always equals its order in the view.

## Isolation domains

Without extra configuration, every sharded tensor is already isolated per
shard. Each shard's replicas get their own delivery and lane, so a failed
GPU only holds up the shards it holds, plus the replicated tensors (for
example, layernorms) that every GPU shares.

`easlMembershipConfig_t::isolationAxes` also isolates the replicated
tensors, by duplicating them. It is a bit mask over the axes of
`replicaMesh`. A GPU's domain is its coordinate on the masked axes, and
every tensor is delivered to each domain separately.

> Example: `replicaMesh = [TP2]` with 4 replicas (TP2 × DP4) and the TP
> axis masked. The domains are {TP rank 0 of every replica} and {TP rank 1
> of every replica}. A replicated tensor goes to each half separately
> instead of as one 8-way broadcast, so a dead TP-0 GPU no longer stalls
> the TP-1 GPUs.

The cost is source bandwidth: tensors that span several domains are sent
once per domain. Usually `0` (no extra domains) is fastest.

The library never chooses the mask. The caller sets it before
`easlMembershipCreate`, every process must pass the same value, and it
stays fixed for every version and every recovery generation. Failures
change which members are live inside a domain, never the domains
themselves.

## Failures and recovery

### Detection

- **Leases.** Each membership handle holds an etcd lease, refreshed by a
  background thread, and its member key is attached to that lease. A dead
  process's key expires after `leaseTtlSec`. An etcd outage does not
  expire leases, so handles keep retrying through it.
- **Liveness ring.** Each destination listens on a TCP port and keeps
  connections to the next two destinations in the view, ordered by
  isolation domain. A connection that ends without a goodbye (EOF, reset,
  or a TCP keepalive timeout of about 3 s for a lost node) means the peer
  is gone. The GPU that notices revokes the dead GPU's lease, which
  removes its member key at once. A GPU that was fenced by mistake finds
  its lease gone and drops out.
- **Watch.** Every handle, sources included, watches `members/` for
  deleted keys, so all GPUs learn of a death within milliseconds of the
  fence.
- **Stalls.** A lane that makes no progress for `stallTimeoutMs`, or whose
  transport or replica communicator reports an error, is declared
  stalled. Once a death is known, the shorter `EASL_DEATH_STALL_MS`
  (250 ms) applies instead.

Sources are not part of the ring. A source failure is caught by its lease
and aborts the version.

### Decision

In `easlViewComplete`, each GPU first waits until every one of its lanes
has finished or stalled, so the healthy flows complete before anything is
reported. It then reports, for each unfinished call, how many rounds it had
fully unpacked. Source rank 0 collects the reports from every GPU whose
lease is still alive and publishes one decision:

| Decision | When | Result |
|---|---|---|
| **commit** | every surviving GPU has everything | all GPUs return `ncclSuccess` |
| **recover** | some replica set lost a GPU and is unfinished | dead GPUs are dropped, the lost pieces are replayed (below), then the barrier repeats in the next epoch |
| **abort** | a source died, a shard lost its last replica, or a stall that no failure explains | all GPUs return `ncclRemoteError`; `easlM2nGetLastError` says why |

To recover, every surviving GPU:

1. aborts what is still in flight (only the stalled lanes);
2. revokes the replica communicators that contain a dead GPU, and waits
   for its streams to drain;
3. resets the transport and binds the next epoch;
4. replays only the affected `(call, shard)` pairs, starting at the first
   round a survivor is missing, with the pieces re-routed over the
   remaining replicas. The affected communicators are shrunk on the way.

After `easlViewComplete`, `easlViewRecovered` reports whether a replay
happened. If it did, any `dst` data read before `Complete` returned may be
stale.

### Fences: reusing buffers before `Complete`

By default, buffers must be kept until `easlViewComplete` returns. To
stream a large model through a few reusable buckets instead:

- `easlViewFence(view, &fence)` marks the calls issued so far. It is
  collective (every GPU calls it at the same point of its call sequence)
  and only enqueues work.
- `easlViewFenceSettled(view, fence, wait, &settled)` returns
  `settled = 1` once no recovery of this version can touch those buffers
  again:
  - on a destination, every call before the fence has landed here and in
    every surviving GPU of the same replica set, so `dst` may be consumed
    and overwritten;
  - on a source, every destination acked those calls, so `src` may be
    freed or overwritten.

`settled = 0` with `wait = 1` means a GPU died, a recovery ran, or the
fence stalled. In that case keep the buffers until `easlViewComplete`
returns.

## etcd layout

Membership and coordination use etcd v3.4 or newer through its HTTP/JSON
gateway (plain HTTP only):

```
<keyPrefix>/<jobId>/config                                job settings (replicaMesh, sourceCount, isolationAxes)
<keyPrefix>/<jobId>/members/<replicaId>/<rankInReplica>  one key per GPU, attached to its lease
<keyPrefix>/<jobId>/views/<epoch>                         published view
<keyPrefix>/<jobId>/x/<epoch>/...                         NIXL metadata exchange
<keyPrefix>/<jobId>/comms/<lineage>/...                   replica communicator records and unique ids
<keyPrefix>/<jobId>/rep/<epoch>/<rank>, dec/<epoch>       failure reports and the decision
```

`keyPrefix` defaults to `/easl_m2n`. Keys of the last 4 versions are kept.

## Build

```bash
cd easl_m2n
NIXL_HOME=/path/to/nixl make         # build/lib/libeasl_m2n.so, build/include/easl_m2n.h
NIXL_HOME=/path/to/nixl make bench   # build/bin/reshard_model_bench (needs MPI)
```

The view path needs a NIXL build: without `NIXL_HOME`, `easlReshardView`
returns `ncclInvalidUsage`. You also need CUDA 12.8 or newer and NCCL
2.30.5 or newer, for `ncclCommShrink` and `ncclCommGrow`. `NCCL_HOME`,
`CUDA_HOME`, `MPI_HOME`, `NVCC_GENCODE` and `DEBUG` work as for `nccl_m2n`.
Outputs go to `easl_m2n/build/`; set `EASL_BUILDDIR` to change that.

## Configuration

`easlMembershipConfig_t` fields. Unset integers are
`EASL_M2N_CONFIG_UNDEF_INT`.

| Field | Default | Meaning |
|---|---|---|
| `endpoints` | `EASL_ETCD_ENDPOINTS`, then `127.0.0.1:2379` | Comma-separated etcd endpoints |
| `keyPrefix` | `/easl_m2n` | Root of the library's keys |
| `jobId` | required | Unique per running job |
| `replicaMesh` | required | Shape of one destination replica; the same everywhere |
| `sourceCount` | required | Number of source GPUs |
| `leaseTtlSec` | 10 | How long a dead process stays listed if nobody fences it |
| `opTimeoutMs` | 5000 | Timeout of one etcd request |
| `syncTimeoutMs` | 120000 | Wait for peers in a view, metadata exchange or communicator setup |
| `stallTimeoutMs` | 30000 | No-progress time before a lane is declared stalled |
| `isolationAxes` | 0 | Extra isolation domains (see above) |

Environment variables:

| Variable | Default | Effect |
|---|---|---|
| `EASL_ETCD_ENDPOINTS` | `127.0.0.1:2379` | etcd endpoints when `endpoints` is NULL |
| `EASL_LIVENESS` | `1` | `0` disables the liveness ring; the etcd watch stays on |
| `EASL_LIVENESS_ADDR` | address that routes to etcd | Address to publish for the ring |
| `EASL_LIVENESS_PORT` | any | Port for the ring listener |
| `EASL_DEATH_STALL_MS` | `250` | Stall timeout once a death is known |
| `NCCL_RESHARD_VIEW_ROUND_BYTES` | library choice | Bytes per round of a view transfer |
| `NCCL_RESHARD_PIPE_SAG_NIXL_BACKEND` | `LIBFABRIC` | NIXL backend plugin |
| `NCCL_RESHARD_PIPE_SAG_NIXL_MAX_ROUND` | 16 MiB for `LIBFABRIC`, else `0` | Cap on bytes one sender posts per round; `0` disables it |
| `NCCL_RESHARD_PIPE_SAG_NIXL_PROGRESS_THREAD` | `0` | Use NIXL's progress thread |
| `NCCL_RESHARD_VIEW_DOMAIN_RECOVERY` | `0` | Opt-in, domain-local recovery |
| `NCCL_RESHARD_VIEW_STALL_MS` | unset | Dump lane state after this long without progress (debugging) |
| `NCCL_RESHARD_LOG_LEVEL` | `WARN` | `NONE`, `WARN`, `INFO`, `DEBUG`, `TRACE` |

## Benchmark and fault tests

`reshard_model_bench --view` runs the model benchmark through the view
path. Every warmup, validation and timed iteration is one weight version:
`easlViewAcquire`, then `easlReshardView` for each tensor, then
`easlViewComplete`. It needs PP = 1 on both sides, and a generator with
TP × DP or EP × DP: one replica is one TP or EP group, and `rankInReplica`
is the TP or EP index.

```bash
mpirun -np 16 -H host1:8,host2:8 --map-by ppr:8:node \
  easl_m2n/build/bin/reshard_model_bench \
    --model-config <model.json> --system-config <system.json> \
    --view --etcd <host:2379> --iterations 5 --warmup 2 --validate
```

View-specific flags:

| Flag | Effect |
|---|---|
| `--view` | Use the view path |
| `--etcd <endpoints>`, `--view-job <id>` | etcd endpoints and job id (a unique id per run by default) |
| `--isolation-axes <mask>` | Override the benchmark's choice; `0` disables isolation |
| `--lease-ttl`, `--stall-ms`, `--sync-ms` | Override the membership timeouts |
| `--fence-mb <M>` | Fence every M MiB and reuse two buckets |
| `--fault-kill-rank <R>`, `--fault-kill-ms <T>` | Fault test: one clean version, then a version during which rank R sends itself SIGKILL after T ms. Survivors report what `easlViewComplete` returned and validate. Run `mpirun` with `--mca orte_enable_recovery 1`. |
| `--fault-kill-also <r@ms,...>` | More victims for the fault test |

The benchmark picks a default isolation mask once, before membership is
created. For its `[1, TP-or-EP]` replica mesh it isolates the TP/EP axis
when the extra bytes sent for replicated tensors are at most
`NCCL_RESHARD_VIEW_ISOLATION_MAX_EXTRA` (default `0.25`) of the total. Only
the benchmark reads that variable. The policy has a host-only test:

```bash
g++ -std=c++17 benchmarks/tests/view_isolation_test.cc -o /tmp/view_isolation_test
/tmp/view_isolation_test
```

## Source map

| File | Role |
|---|---|
| `src/easl_m2n.h` | Public API |
| `src/easl_membership.cc`, `src/easl_membership_internal.h` | Membership handles, leases, join and leave |
| `src/m2n_etcd.{h,cc}` | etcd v3 HTTP/JSON client |
| `src/easl_liveness.{h,cc}` | Liveness ring, fencing and the watch on deleted keys |
| `src/easl_view.cc`, `src/easl_view_internal.h` | Views, routing, replica set communicators, failure reports, decisions and replay |
| `src/reshard_sag_view.{h,cc}` | SCATTER_ALLGATHER over deliveries and lanes |
| `src/reshard_sag_lanes.h`, `src/reshard_sag_nixl_lanes.cc` | NIXL lane transport |
| `src/reshard_sag_plan.h`, `src/reshard_copy_range.{h,cc}` | Chunk planning, pack and unpack |
| `benchmarks/reshard_model_bench.cu`, `benchmarks/view_isolation.h` | Benchmark, fault tests and the isolation policy |
