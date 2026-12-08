# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""EASL M2N: Pythonic wrappers for ``libeasl_m2n.so``.

The SCATTER_ALLGATHER resharding of NCCL M2N as its own library. The API is
``nccl.m2n``'s without ``reshard_with_window``; it wraps the easl* C API from
``easl_m2n.h`` and reuses NCCL4Py communicator, stream, and buffer
conventions. It can be imported alongside ``nccl.m2n``. The fault-tolerant path
(membership, views, recovery from GPU failures) is :class:`Membership` / :class:`View`.
"""

from nccl._extensions.bindings.easl_m2n import (
    FunctionNotFoundError,
    EASLReshardError as EaslReshardError,
)
from nccl.easl_m2n.api import (
    finalize,
    group,
    group_abort,
    group_end,
    group_start,
    init,
    reshard,
    xdtensor_reshard,
)
from nccl.easl_m2n.config import Config
from nccl.easl_m2n.constants import MAX_TENSOR_DIMS, MESH_NDIMS
from nccl.easl_m2n.handle import Handle
from nccl.easl_m2n.mesh import Mesh
from nccl.easl_m2n.placement import Replicate, Shard
from nccl.easl_m2n.tensor import DistTensor
from nccl.easl_m2n.view import Membership, View

__all__ = [
    "MAX_TENSOR_DIMS",
    "MESH_NDIMS",
    "Config",
    "DistTensor",
    "FunctionNotFoundError",
    "Handle",
    "Membership",
    "Mesh",
    "EaslReshardError",
    "Replicate",
    "Shard",
    "View",
    "finalize",
    "group",
    "group_abort",
    "group_end",
    "group_start",
    "init",
    "reshard",
    "xdtensor_reshard",
]
