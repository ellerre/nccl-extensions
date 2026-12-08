# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""Membership and views: the fault-tolerant path of EASL M2N (easl_m2n.h).

One weight update is one view::

    m = Membership.create("job", replica_dims=[1, 8], source_count=8)
    m.source_join(rank)              # trainers; inference GPUs: m.member_join(replica, rank)
    with m.acquire(version) as view:
        for each tensor: reshard(src, dst, view, stream, ...)   # a View where the comm goes
        view.complete()              # delivery barrier; recovers from destination failures
"""

from __future__ import annotations

from collections.abc import Sequence

from nccl._extensions.bindings import easl_m2n as _b


class View:
    """One weight version (``easlView_t``). Pass it as ``comm`` to :func:`reshard` /
    :func:`xdtensor_reshard`; buffers stay in use until :meth:`complete` returns."""

    def __init__(self, ptr: int) -> None:
        self.ptr = int(ptr)

    @property
    def info(self) -> tuple[int, int, int, int]:
        """(version, num_sources, num_members, view_rank); view_rank -1 = not in this version."""
        return _b.view_get_info(self.ptr)

    def complete(self) -> None:
        _b.view_complete(self.ptr)

    def recovered(self) -> bool:
        """After complete(): was the version recovered? Then dst read before it may be stale."""
        return _b.view_recovered(self.ptr)

    def fence(self) -> int:
        """Fence the calls issued so far (collective, like reshard); returns its id."""
        return _b.view_fence(self.ptr)

    def fence_settled(self, fence: int, wait: bool = False) -> bool:
        """True: the fenced calls' dst buffers are this GPU's to consume and overwrite.
        False: not yet, or only complete() can settle them; keep them until then."""
        return _b.view_fence_settled(self.ptr, int(fence), bool(wait))

    def release(self) -> None:
        if self.ptr:
            _b.view_release(self.ptr)
            self.ptr = 0

    def __enter__(self) -> "View":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class Membership:
    """A process's handle on a job's membership (``easlMembership_t``)."""

    def __init__(self, ptr: int) -> None:
        self.ptr = int(ptr)

    @classmethod
    def create(cls, job_id: str, replica_dims: Sequence[int], source_count: int, *,
               endpoints: str | None = None, key_prefix: str | None = None,
               lease_ttl_sec: int | None = None, op_timeout_ms: int | None = None,
               sync_timeout_ms: int | None = None, stall_timeout_ms: int | None = None,
               isolation_axes: int | None = None) -> "Membership":
        undef = _b.MEMBERSHIP_CONFIG_UNDEF
        pick = lambda v: undef if v is None else int(v)
        return cls(_b.membership_create(job_id, list(replica_dims), int(source_count), endpoints, key_prefix,
                                        pick(lease_ttl_sec), pick(op_timeout_ms), pick(sync_timeout_ms),
                                        pick(stall_timeout_ms), pick(isolation_axes)))

    def source_join(self, source_rank: int) -> None:
        _b.source_join(self.ptr, int(source_rank))

    def member_join(self, replica_id: int, rank_in_replica: int) -> None:
        _b.member_join(self.ptr, int(replica_id), int(rank_in_replica))

    def member_leave(self) -> None:
        _b.member_leave(self.ptr)

    def members(self) -> tuple[list[tuple[int, int]], int]:
        """([(replica_id, rank_in_replica), ...], etcd revision)."""
        return _b.member_list(self.ptr)

    def acquire(self, version: int) -> View:
        return View(_b.view_acquire(self.ptr, int(version)))

    def destroy(self) -> None:
        if self.ptr:
            _b.membership_destroy(self.ptr)
            self.ptr = 0

    def __enter__(self) -> "Membership":
        return self

    def __exit__(self, *exc: object) -> None:
        self.destroy()
