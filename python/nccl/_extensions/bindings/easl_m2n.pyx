# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the cybind-generated nccl_m2n bindings (cybind output version
# 0.2.0) for libeasl_m2n: easl names, no window entry point.

cimport cython  # NOQA
from libc.stdint cimport intptr_t, uint64_t
from libcpp.vector cimport vector

from ._internal.utils cimport (nested_resource, nullable_unique_ptr, get_buffer_pointer,
                              get_resource_ptr, get_nested_resource_ptr)

from enum import IntEnum as _IntEnum

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

from libc.stdlib cimport calloc, free, malloc
from cython cimport view
cimport cpython.buffer
cimport cpython.memoryview
cimport cpython
from libc.string cimport memcmp, memcpy
import numpy as _numpy


cdef __from_data(data, dtype_name, expected_dtype, lowpp_type):
    # _numpy.recarray is a subclass of _numpy.ndarray, so implicitly handled here.
    if isinstance(data, lowpp_type):
        return data
    if not isinstance(data, _numpy.ndarray):
        raise TypeError("data argument must be a NumPy ndarray")
    if data.size != 1:
        raise ValueError("data array must have a size of 1")
    if data.dtype != expected_dtype:
        raise ValueError(f"data array must be of dtype {dtype_name}")
    return lowpp_type.from_ptr(data.ctypes.data, not data.flags.writeable, data)


cdef __from_buffer(buffer, size, lowpp_type):
    cdef Py_buffer view
    if cpython.PyObject_GetBuffer(buffer, &view, cpython.PyBUF_SIMPLE) != 0:
        raise TypeError("buffer argument does not support the buffer protocol")
    try:
        if view.itemsize != 1:
            raise ValueError("buffer itemsize must be 1 byte")
        if view.len != size:
            raise ValueError(f"buffer length must be {size} bytes")
        return lowpp_type.from_ptr(<intptr_t><void *>view.buf, view.readonly, buffer)
    finally:
        cpython.PyBuffer_Release(&view)


cdef __getbuffer(object self, cpython.Py_buffer *buffer, void *ptr, int size, bint readonly):
    buffer.buf = <char *>ptr
    buffer.format = 'b'
    buffer.internal = NULL
    buffer.itemsize = 1
    buffer.len = size
    buffer.ndim = 1
    buffer.obj = self
    buffer.readonly = readonly
    buffer.shape = &buffer.len
    buffer.strides = &buffer.itemsize
    buffer.suboffsets = NULL


###############################################################################
# POD
###############################################################################

cdef _get_mesh_dtype_offsets():
    cdef easlMesh_t pod = easlMesh_t()
    return _numpy.dtype({
        'names': ['size', 'version', 'ndims', 'dims', 'startRank'],
        'formats': [_numpy.uintp, _numpy.uint32, _numpy.int32, _numpy.intp, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ndims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.startRank)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(easlMesh_t),
    })

mesh_dtype = _get_mesh_dtype_offsets()

cdef class Mesh:
    """Empty-initialize an instance of `easlMesh_t`.


    .. seealso:: `easlMesh_t`
    """
    cdef:
        easlMesh_t *_ptr
        object _owner
        object _dims_owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <easlMesh_t *>calloc(1, sizeof(easlMesh_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Mesh")
        self._owner = None
        self._dims_owner = None
        self._owned = True
        self._readonly = False
        self._ptr[0].size = sizeof(easlMesh_t)
        self._ptr[0].version = EASL_M2N_API_VERSION

    def __dealloc__(self):
        cdef easlMesh_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.Mesh object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Mesh other_
        if not isinstance(other, Mesh):
            return False
        other_ = other
        return (
            self._ptr[0].size == other_._ptr[0].size
            and self._ptr[0].version == other_._ptr[0].version
            and self._ptr[0].ndims == other_._ptr[0].ndims
            and self._ptr[0].startRank == other_._ptr[0].startRank
            and self.dims == other_.dims
        )

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(easlMesh_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <easlMesh_t *>malloc(sizeof(easlMesh_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Mesh")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(easlMesh_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def dims(self):
        cdef int ndims = self._ptr[0].ndims
        if self._ptr[0].dims == NULL:
            return ()
        if ndims < 1 or ndims > EASL_RESHARD_MAX_MESH_DIMS:
            raise ValueError(
                f"mesh.ndims must be in [1, {EASL_RESHARD_MAX_MESH_DIMS}], got {ndims}"
            )
        return tuple(self._ptr[0].dims[d] for d in range(ndims))

    @dims.setter
    def dims(self, values):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        if len(values) < 1 or len(values) > EASL_RESHARD_MAX_MESH_DIMS:
            raise ValueError(f"dims must have length 1..{EASL_RESHARD_MAX_MESH_DIMS}")
        dims = _numpy.ascontiguousarray(values, dtype=_numpy.int32)
        self._dims_owner = dims
        self._ptr[0].ndims = len(values)
        self._ptr[0].dims = <int*><intptr_t>dims.ctypes.data

    @property
    def ndims(self):
        return self._ptr[0].ndims

    @property
    def startRank(self):
        """int: """
        return self._ptr[0].startRank

    @startRank.setter
    def startRank(self, val):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        self._ptr[0].startRank = val

    @staticmethod
    def from_buffer(buffer):
        """Create an Mesh instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(easlMesh_t), Mesh)

    @staticmethod
    def from_data(data):
        """Create an Mesh instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `mesh_dtype` holding the data.
        """
        return __from_data(data, "mesh_dtype", mesh_dtype, Mesh)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Mesh instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef int d
        cdef int ndims
        cdef object dims
        cdef Mesh obj = Mesh.__new__(Mesh)
        obj._dims_owner = None
        if owner is None:
            obj._ptr = <easlMesh_t *>malloc(sizeof(easlMesh_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Mesh")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(easlMesh_t))
            obj._owner = None
            obj._owned = True
            ndims = obj._ptr[0].ndims
            if obj._ptr[0].dims != NULL and 1 <= ndims <= EASL_RESHARD_MAX_MESH_DIMS:
                dims = _numpy.empty(ndims, dtype=_numpy.int32)
                for d in range(ndims):
                    dims[d] = obj._ptr[0].dims[d]
                obj._dims_owner = dims
                obj._ptr[0].dims = <int*><intptr_t>dims.ctypes.data
            elif ndims < 1 or ndims > EASL_RESHARD_MAX_MESH_DIMS:
                obj._ptr[0].dims = NULL
        else:
            obj._ptr = <easlMesh_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_config_dtype_offsets():
    cdef easlM2nConfig_t pod = easlM2nConfig_t()
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'maxCta'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.maxCta)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(easlM2nConfig_t),
    })

config_dtype = _get_config_dtype_offsets()

cdef class Config:
    """Initialize an instance of `easlM2nConfig_t` using configured defaults.


    .. seealso:: `easlM2nConfig_t`
    """
    cdef:
        easlM2nConfig_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <easlM2nConfig_t *>calloc(1, sizeof(easlM2nConfig_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Config")
        self._owner = None
        self._owned = True
        self._readonly = False

        self._ptr[0].size = sizeof(easlM2nConfig_t)
        self._ptr[0].magic = EASL_M2N_API_MAGIC
        self._ptr[0].version = EASL_M2N_API_VERSION
        self._ptr[0].maxCta = EASL_M2N_CONFIG_UNDEF_INT

    def __dealloc__(self):
        cdef easlM2nConfig_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.Config object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Config other_
        if not isinstance(other, Config):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(easlM2nConfig_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(easlM2nConfig_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <easlM2nConfig_t *>malloc(sizeof(easlM2nConfig_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Config")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(easlM2nConfig_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].version = val

    @property
    def maxCta(self):
        """int: """
        return self._ptr[0].maxCta

    @maxCta.setter
    def maxCta(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].maxCta = val

    @staticmethod
    def from_buffer(buffer):
        """Create an Config instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(easlM2nConfig_t), Config)

    @staticmethod
    def from_data(data):
        """Create an Config instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `config_dtype` holding the data.
        """
        return __from_data(data, "config_dtype", config_dtype, Config)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Config instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Config obj = Config.__new__(Config)
        if owner is None:
            obj._ptr = <easlM2nConfig_t *>malloc(sizeof(easlM2nConfig_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Config")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(easlM2nConfig_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <easlM2nConfig_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_dist_tensor_dtype_offsets():
    cdef easlDistTensor_t pod = easlDistTensor_t()
    return _numpy.dtype({
        'names': ['size', 'version', 'dataPtr', 'localShape', 'ndims', 'dtype', 'mesh', 'placements'],
        'formats': [_numpy.uintp, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.int32,
                    _numpy.dtype(('V', sizeof(ncclDataType_t))), _numpy.intp, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dataPtr)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.localShape)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ndims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dtype)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.mesh)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.placements)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(easlDistTensor_t),
    })

dist_tensor_dtype = _get_dist_tensor_dtype_offsets()

cdef class DistTensor:
    """Empty-initialize an instance of `easlDistTensor_t`.


    .. seealso:: `easlDistTensor_t`
    """
    cdef:
        easlDistTensor_t *_ptr
        object _owner
        object _local_shape_owner
        object _mesh_owner
        object _placements_owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <easlDistTensor_t *>calloc(1, sizeof(easlDistTensor_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating DistTensor")
        self._owner = None
        self._local_shape_owner = None
        self._mesh_owner = None
        self._placements_owner = None
        self._owned = True
        self._readonly = False
        self._ptr[0].size = sizeof(easlDistTensor_t)
        self._ptr[0].version = EASL_M2N_API_VERSION

    def __dealloc__(self):
        cdef easlDistTensor_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.DistTensor object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DistTensor other_
        if not isinstance(other, DistTensor):
            return False
        other_ = other
        return (
            self._ptr[0].size == other_._ptr[0].size
            and self._ptr[0].version == other_._ptr[0].version
            and self.dataPtr == other_.dataPtr
            and self.localShape == other_.localShape
            and self.ndims == other_.ndims
            and self.dtype == other_.dtype
            and self.mesh == other_.mesh
            and self.placements == other_.placements
        )

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(easlDistTensor_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <easlDistTensor_t *>malloc(sizeof(easlDistTensor_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating DistTensor")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(easlDistTensor_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def dataPtr(self):
        """int: """
        return <intptr_t>(self._ptr[0].dataPtr)

    @dataPtr.setter
    def dataPtr(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].dataPtr = <void *><intptr_t>val

    @property
    def localShape(self):
        cdef int ndims = self._ptr[0].ndims
        if self._ptr[0].localShape == NULL:
            return ()
        if ndims < 1 or ndims > EASL_RESHARD_MAX_TENSOR_DIMS:
            raise ValueError(
                f"ndims must be in [1, {EASL_RESHARD_MAX_TENSOR_DIMS}], got {ndims}"
            )
        return tuple(self._ptr[0].localShape[d] for d in range(ndims))

    @localShape.setter
    def localShape(self, values):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        if len(values) < 1 or len(values) > EASL_RESHARD_MAX_TENSOR_DIMS:
            raise ValueError(f"localShape must have length 1..{EASL_RESHARD_MAX_TENSOR_DIMS}")
        local_shape = _numpy.ascontiguousarray(values, dtype=_numpy.uintp)
        self._local_shape_owner = local_shape
        self._ptr[0].localShape = <size_t*><intptr_t>local_shape.ctypes.data
        self._ptr[0].ndims = len(values)

    @property
    def ndims(self):
        """int: """
        return self._ptr[0].ndims

    @ndims.setter
    def ndims(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].ndims = val

    @property
    def dtype(self):
        """: """
        return self._ptr[0].dtype

    @dtype.setter
    def dtype(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].dtype = val

    @property
    def mesh(self):
        return <intptr_t>(self._ptr[0].mesh)

    @mesh.setter
    def mesh(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._mesh_owner = None
        self._ptr[0].mesh = <const easlMesh_t*><intptr_t>val

    @property
    def placements(self):
        cdef int mesh_ndims
        if self._ptr[0].placements == NULL:
            return ()
        if self._placements_owner is not None:
            return tuple(int(value) for value in self._placements_owner)
        if self._ptr[0].mesh == NULL:
            return ()
        mesh_ndims = self._ptr[0].mesh.ndims
        if mesh_ndims < 1 or mesh_ndims > EASL_RESHARD_MAX_MESH_DIMS:
            raise ValueError(
                f"mesh.ndims must be in [1, {EASL_RESHARD_MAX_MESH_DIMS}], got {mesh_ndims}"
            )
        return tuple(self._ptr[0].placements[d] for d in range(mesh_ndims))

    @placements.setter
    def placements(self, values):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        if len(values) < 1 or len(values) > EASL_RESHARD_MAX_MESH_DIMS:
            raise ValueError(f"placements must have length 1..{EASL_RESHARD_MAX_MESH_DIMS}")
        placements = _numpy.ascontiguousarray(values, dtype=_numpy.int32)
        self._placements_owner = placements
        self._ptr[0].placements = <int*><intptr_t>placements.ctypes.data

    @staticmethod
    def from_buffer(buffer):
        """Create an DistTensor instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(easlDistTensor_t), DistTensor)

    @staticmethod
    def from_data(data):
        """Create an DistTensor instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dist_tensor_dtype` holding the data.
        """
        return __from_data(data, "dist_tensor_dtype", dist_tensor_dtype, DistTensor)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an DistTensor instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef int d
        cdef int tensor_ndims
        cdef int mesh_ndims
        cdef Mesh mesh_owner
        cdef object local_shape
        cdef object placements
        cdef DistTensor obj = DistTensor.__new__(DistTensor)
        obj._local_shape_owner = None
        obj._mesh_owner = None
        obj._placements_owner = None
        if owner is None:
            obj._ptr = <easlDistTensor_t *>malloc(sizeof(easlDistTensor_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating DistTensor")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(easlDistTensor_t))
            obj._owner = None
            obj._owned = True
            tensor_ndims = obj._ptr[0].ndims
            if obj._ptr[0].localShape != NULL and 1 <= tensor_ndims <= EASL_RESHARD_MAX_TENSOR_DIMS:
                local_shape = _numpy.empty(tensor_ndims, dtype=_numpy.uintp)
                for d in range(tensor_ndims):
                    local_shape[d] = obj._ptr[0].localShape[d]
                obj._local_shape_owner = local_shape
                obj._ptr[0].localShape = <size_t*><intptr_t>local_shape.ctypes.data
            elif tensor_ndims < 1 or tensor_ndims > EASL_RESHARD_MAX_TENSOR_DIMS:
                obj._ptr[0].localShape = NULL
            if obj._ptr[0].mesh != NULL:
                mesh_ndims = obj._ptr[0].mesh.ndims
                if obj._ptr[0].placements != NULL and 1 <= mesh_ndims <= EASL_RESHARD_MAX_MESH_DIMS:
                    placements = _numpy.empty(mesh_ndims, dtype=_numpy.int32)
                    for d in range(mesh_ndims):
                        placements[d] = obj._ptr[0].placements[d]
                    obj._placements_owner = placements
                    obj._ptr[0].placements = <int*><intptr_t>placements.ctypes.data
                elif mesh_ndims < 1 or mesh_ndims > EASL_RESHARD_MAX_MESH_DIMS:
                    obj._ptr[0].placements = NULL
                mesh_owner = Mesh.from_ptr(<intptr_t>obj._ptr[0].mesh, readonly, None)
                obj._mesh_owner = mesh_owner
                obj._ptr[0].mesh = mesh_owner._ptr
            else:
                obj._ptr[0].placements = NULL
        else:
            obj._ptr = <easlDistTensor_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


MESH_NDIMS = EASL_RESHARD_MAX_MESH_DIMS
MAX_TENSOR_DIMS = EASL_RESHARD_MAX_TENSOR_DIMS
REPLICATE = EASL_RESHARD_REPLICATE


###############################################################################
# Error handling
###############################################################################

from nccl.bindings.nccl import NCCLError as _NCCLError
from nccl._extensions._runtime import NATIVE_CALL_LOCK as _NATIVE_CALL_LOCK
from ._internal.utils import FunctionNotFoundError


class EASLReshardError(_NCCLError):

    def __init__(self, status, detail=None):
        self.status = int(status)
        self.detail = detail
        message = f"EASL Reshard error code {self.status}"
        if detail:
            message += f": {detail}"
        Exception.__init__(self, message)

    def __reduce__(self):
        return (type(self), (self.status, self.detail))


@cython.profile(False)
cpdef inline check_status(int status):
    cdef const char* detail = NULL
    cdef bytes detail_bytes
    cdef object detail_text = None
    if status != 0:
        detail = easlM2nGetLastError()
        if detail != NULL:
            detail_bytes = <bytes>detail
            if detail_bytes:
                detail_text = detail_bytes.decode("utf-8", "replace")
        raise EASLReshardError(status, detail_text)


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t init(intptr_t config) except? 0:
    cdef Handle handle
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlM2nInit(&handle, <const easlM2nConfig_t*>config)
        check_status(status)
    return <intptr_t>handle


cpdef finalize(intptr_t handle):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlM2nFinalize(<Handle>handle)
        check_status(status)


cpdef group_start():
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlM2nGroupStart()
        check_status(status)


cpdef group_end():
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlM2nGroupEnd()
        check_status(status)


cpdef group_abort():
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlM2nGroupAbort()
        check_status(status)


cpdef reshard(intptr_t handle, intptr_t comm, intptr_t src, intptr_t dst, intptr_t stream):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlReshard(<Handle>handle, <Comm>comm, <const easlDistTensor_t*>src, <const easlDistTensor_t*>dst, <Stream>stream)
        check_status(status)


###############################################################################
# Membership and views (the fault-tolerant path, see easl_m2n.h)
###############################################################################

MEMBERSHIP_CONFIG_UNDEF = EASL_M2N_CONFIG_UNDEF_INT


def membership_create(job_id, replica_dims, int source_count, endpoints=None, key_prefix=None,
                      int lease_ttl_sec=EASL_M2N_CONFIG_UNDEF_INT, int op_timeout_ms=EASL_M2N_CONFIG_UNDEF_INT,
                      int sync_timeout_ms=EASL_M2N_CONFIG_UNDEF_INT, int stall_timeout_ms=EASL_M2N_CONFIG_UNDEF_INT,
                      int isolation_axes=EASL_M2N_CONFIG_UNDEF_INT):
    """easlMembershipCreate. `replica_dims` is the shape of one destination replica
    (1 or 2 dims); the library copies it and the strings. Returns the handle."""
    cdef easlMembershipConfig_t cfg
    cdef easlMesh_t mesh
    cdef int dims[EASL_RESHARD_MAX_MESH_DIMS]
    cdef easlMembership_t out = NULL
    cdef ncclResult_t status
    dims_list = list(replica_dims)
    if not 1 <= len(dims_list) <= EASL_RESHARD_MAX_MESH_DIMS:
        raise ValueError(f"replica_dims must have 1 to {EASL_RESHARD_MAX_MESH_DIMS} entries")
    for i, d in enumerate(dims_list):
        dims[i] = d
    mesh.size = sizeof(easlMesh_t)
    mesh.version = EASL_M2N_API_VERSION
    mesh.ndims = len(dims_list)
    mesh.dims = dims
    mesh.startRank = 0
    job_b = job_id.encode()
    end_b = endpoints.encode() if endpoints is not None else None
    pre_b = key_prefix.encode() if key_prefix is not None else None
    cfg.size = sizeof(easlMembershipConfig_t)
    cfg.magic = EASL_M2N_API_MAGIC
    cfg.version = EASL_M2N_API_VERSION
    cfg.endpoints = <const char*>end_b if end_b is not None else NULL
    cfg.keyPrefix = <const char*>pre_b if pre_b is not None else NULL
    cfg.jobId = <const char*>job_b
    cfg.replicaMesh = &mesh
    cfg.sourceCount = source_count
    cfg.leaseTtlSec = lease_ttl_sec
    cfg.opTimeoutMs = op_timeout_ms
    cfg.syncTimeoutMs = sync_timeout_ms
    cfg.stallTimeoutMs = stall_timeout_ms
    cfg.isolationAxes = isolation_axes
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlMembershipCreate(&cfg, &out)
        check_status(status)
    return <intptr_t>out


def membership_destroy(intptr_t membership):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlMembershipDestroy(<easlMembership_t>membership)
        check_status(status)


def source_join(intptr_t membership, int source_rank):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlSourceJoin(<easlMembership_t>membership, source_rank)
        check_status(status)


def member_join(intptr_t membership, uint64_t replica_id, int rank_in_replica):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlMemberJoin(<easlMembership_t>membership, replica_id, rank_in_replica)
        check_status(status)


def member_leave(intptr_t membership):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlMemberLeave(<easlMembership_t>membership)
        check_status(status)


def member_list(intptr_t membership, int capacity=4096):
    """easlMemberList: ([(replica_id, rank_in_replica), ...], etcd revision)."""
    cdef vector[easlMemberInfo_t] buf
    cdef int count = 0
    cdef uint64_t revision = 0
    cdef ncclResult_t status
    buf.resize(capacity)
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlMemberList(<easlMembership_t>membership, buf.data(), capacity, &count, &revision)
        check_status(status)
    return [(buf[i].replicaId, buf[i].rankInReplica) for i in range(min(count, capacity))], revision


def view_acquire(intptr_t membership, uint64_t version):
    cdef easlView_t out = NULL
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewAcquire(<easlMembership_t>membership, version, &out)
        check_status(status)
    return <intptr_t>out


def view_get_info(intptr_t view):
    """easlViewGetInfo: (version, num_sources, num_members, view_rank); view_rank -1 = not in it."""
    cdef uint64_t version = 0
    cdef int num_sources = 0, num_members = 0, view_rank = -1
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewGetInfo(<easlView_t>view, &version, &num_sources, &num_members, &view_rank)
        check_status(status)
    return version, num_sources, num_members, view_rank


def view_complete(intptr_t view):
    """easlViewComplete: blocks until the version committed (recovering from failures) or aborted."""
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewComplete(<easlView_t>view)
        check_status(status)


def view_recovered(intptr_t view):
    """easlViewRecovered: after view_complete, True if the version was recovered (replayed)."""
    cdef int recovered = 0
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewRecovered(<easlView_t>view, &recovered)
        check_status(status)
    return recovered != 0


def view_fence(intptr_t view):
    """easlViewFence: fence the view's calls issued so far; returns the fence id."""
    cdef uint64_t fence = 0
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewFence(<easlView_t>view, &fence)
        check_status(status)
    return fence


def view_fence_settled(intptr_t view, uint64_t fence, bint wait=False):
    """easlViewFenceSettled: True once no recovery of this version writes the fenced calls' dst
    buffers again; False if not yet (wait=False) or only Complete can settle them."""
    cdef int settled = 0
    cdef int c_wait = 1 if wait else 0
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewFenceSettled(<easlView_t>view, fence, c_wait, &settled)
        check_status(status)
    return settled != 0


def view_release(intptr_t view):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlViewRelease(<easlView_t>view)
        check_status(status)


def reshard_view(intptr_t handle, intptr_t view, intptr_t src, intptr_t dst, intptr_t stream):
    cdef ncclResult_t status
    with _NATIVE_CALL_LOCK:
        with nogil:
            status = easlReshardView(<Handle>handle, <easlView_t>view, <const easlDistTensor_t*>src,
                                     <const easlDistTensor_t*>dst, <Stream>stream)
        check_status(status)
