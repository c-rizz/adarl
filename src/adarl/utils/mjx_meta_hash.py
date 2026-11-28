"""Faster hashing of the numpy arrays in mjx's pytree metadata.

mjx registers its dataclasses (Model, Data, ...) as pytrees whose numpy fields go into the static metadata, wrapped
in mujoco.mjx._src.dataclasses._NumPyArrayHashWrapper, which hashes the whole array content with zlib.crc32 every
time the pytree is flattened. That happens at every jit call that takes the model: with meshes the model holds
megabytes of numpy data, and crc32 runs at about 1.5 GB/s. xxh3 gives the same content-based hash about 15x faster.
"""
from __future__ import annotations
import numpy as np
import adarl.utils.dbg.ggLog as ggLog


def install_fast_mjx_meta_hash():
    """Make mjx hash its numpy pytree metadata with xxh3 instead of crc32. Does nothing if xxhash is not installed or
    mjx does not have the expected wrapper."""
    try:
        import mujoco.mjx._src.dataclasses as mjx_dataclasses
    except ImportError:
        return
    wrapper_cls = getattr(mjx_dataclasses, "_NumPyArrayHashWrapper", None)
    if wrapper_cls is None or getattr(wrapper_cls, "_adarl_xxh3", False):
        return
    if tuple(getattr(wrapper_cls, "__slots__", ())) != ("_hash_key", "array"):
        ggLog.warn(f"mjx's _NumPyArrayHashWrapper has an unexpected layout, keeping its crc32 metadata hashing")
        return
    try:
        import xxhash
    except ImportError:
        ggLog.warn(f"xxhash is not installed, mjx will hash its pytree metadata with the slower crc32")
        return

    def __init__(self, arr : np.ndarray):
        if arr.size == 0:
            h = 0
        else:
            h = xxhash.xxh3_64_intdigest(np.ascontiguousarray(arr).data)
        self._hash_key = (h, arr.dtype, arr.shape)
        self.array = arr

    wrapper_cls.__init__ = __init__
    wrapper_cls._adarl_xxh3 = True
