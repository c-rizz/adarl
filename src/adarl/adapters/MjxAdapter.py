from __future__ import annotations
import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
# appended, not assigned: overwriting drops whatever the caller set, which makes XLA flags such as
# --xla_dump_to impossible to pass to a run from the outside
if "--xla_gpu_triton_gemm_any" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=true").strip()

from adarl.adapters.mujoco_utils import (add_arrow_to_renderer, aggregate_models, apply_opt_preset, compute_collision_masks, 
                                         get_renderdata_into, log_largest_dataclass_fields,
                                         model_element_separator, print_mj_model, apply_dof_overrides)
from adarl.adapters.BaseVecAdapter import JointProperties, JointType, Renderings
from adarl.adapters.BaseVecSimulationAdapter import BaseVecSimulationAdapter, _is_self_collision_pair
from adarl.adapters.BaseVecJointEffortAdapter import BaseVecJointEffortAdapter
from adarl.adapters.BaseSimulationAdapter import ModelSpawnDef
from adarl.utils.utils import th_quat_rotate, quat_mul_xyzw
from adarl.utils.warp_capture import install_gc_safe_capture
from adarl.utils.mjx_meta_hash import install_fast_mjx_meta_hash
from adarl.utils.utils import pkgutil_get_path, exc_to_str, build_pose, to_string_tensor, quat_xyzw_between_vecs_py, DistributionDef
from typing import Any
import jax
import jax.tree_util
import mujoco
from mujoco import mjx
import mujoco.viewer
import time
from typing_extensions import override
from typing import overload, Sequence, Mapping, Literal
import torch as th
import jax.numpy as jnp
import jax.scipy.spatial.transform
import adarl.utils.dbg.ggLog as ggLog
import torch.utils.dlpack as thdlpack
import numpy as np
import copy
import collections
from typing import Iterable, ClassVar
import math
from functools import partial, wraps
import dataclasses
from dataclasses import dataclass 
import pprint
from adarl.utils.tensor_trees import map_tensor_tree
from packaging.version import Version
import faulthandler
from adarl.utils.base_utils import record_time, print_recorded_times, record_region_start, record_region_end
from adarl.utils.session import default_session

faulthandler.enable()

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_enable_compilation_cache", True)
# jax.config.update("jax_log_compiles", True)
# jax.config.update("jax_transfer_guard_device_to_host", "log") # Should log implicit device-to-host transfers
jax.config.update("jax_debug_nans", False) # May have a performance impact?
# jax.config.update("jax_debug_infs", True) # May have a performance impact?
# jax.config.update("jax_disable_jit", True)  # 
# jax.config.update("jax_check_tracer_leaks", True) # May have a performance impact
# jax.config.update("jax_explain_cache_misses", True) # May have a performance impact
# jax.config.update("jax_enable_x64",True)
# jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
jax.config.update('jax_default_matmul_precision', "highest")

# def inplace_deepcopy(dst, src, strict = False, exclude : Iterable = []):
#     if type(src) != type(dst):
#         raise RuntimeError(f"src and dst should be of same class, but they are respectively {type(src)} {type(dst)}")
#     exclude = set(exclude)
#     attrs = [a for a in dir(src) if not a.startswith('__') and not callable(getattr(src, a))]
#     src_copy = copy.deepcopy(src) # deepcopy fails if copying the attibutes one by one
#     for attr in attrs:
#         if attr not in exclude:
#             try:
#                 setattr(dst, attr, getattr(src_copy, attr))
#             except AttributeError as e:
#                 if not strict:
#                     ggLog.warn(f"Error setting attribute '{attr}': {e}")
#                 else:
#                     raise e

from mujoco.mjx._src.forward import euler, forward, fwd_acceleration, fwd_actuation, fwd_position, fwd_velocity
from adarl.adapters.mjx_inertial_constants import (InertialConstantsModel, build_inertial_constants_model,
                                                   compute_invweight0, compute_subtreemass, scale_body_inertia)
from mujoco.mjx._src import sensor
from mujoco.mjx._src import solver
from packaging.version import Version


import adarl.adapters.mujoco_utils as mjutils


def _patch_mjx_warp_tileset_pytree_metadata():
    """Make mjx's warp-backend ``TileSet`` safe to use as JAX pytree metadata.

    With the warp backend, ``Model._impl`` is a ``ModelWarp`` whose field
    ``qM_tiles: Tuple[TileSet, ...]`` is NOT a jax.Array-bearing type, so mjx's
    pytree registration places it in the *static metadata* (aux_data) partition.
    mjx only content-hash-wraps bare ``np.ndarray`` / ``Tuple[np.ndarray, ...]``
    metadata, so the ``TileSet`` instances are stored raw. ``TileSet`` is a
    frozen dataclass holding ``adr: np.ndarray``, so its auto-generated
    ``__eq__``/``__hash__`` operate on numpy arrays: when JAX compares two Model
    treedefs for a jit cache lookup it hits ``np.ndarray == np.ndarray`` and
    raises "The truth value of an array with more than one element is
    ambiguous". This patches ``TileSet`` with array-safe equality/hashing.

    This is backend-specific (only the warp Model triggers it) and version
    independent. No-op if the warp types aren't importable, or if a mujoco build
    that already fixes this upstream is installed (see
    https://github.com/google-deepmind/mujoco/pull/3299).
    """
    try:
        from mujoco.mjx.warp import types as _mjxw_types  # type: ignore
    except Exception:
        return
    TileSet = getattr(_mjxw_types, "TileSet", None)
    if TileSet is None or getattr(TileSet, "_adarl_array_safe", False):
        return

    # Skip if TileSet already has array-safe eq/hash (e.g. mujoco PR #3299 landed).
    try:
        _probe_a = TileSet(adr=np.array([1, 2, 3]), size=4)
        _probe_b = TileSet(adr=np.array([1, 2, 3]), size=4)
        if (_probe_a == _probe_b) is True and hash(_probe_a) == hash(_probe_b):
            return
    except Exception:
        pass  # current methods are broken (the bug we're fixing) -> patch below

    def _eq(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return self.size == other.size and np.array_equal(self.adr, other.adr)

    def _hash(self):
        a = np.ascontiguousarray(self.adr)
        return hash((self.size, a.shape, a.dtype.str, a.tobytes()))

    TileSet.__eq__ = _eq
    TileSet.__hash__ = _hash
    TileSet._adarl_array_safe = True


_patch_mjx_warp_tileset_pytree_metadata()

if Version(jax.__version__) < Version("0.8.0"):
    def th2jax(tensor : th.Tensor, jax_device : mjutils.jax_Device):
        # apparently there are issues with non-contiguous tensors, should be fixed in 0.8.0 (https://github.com/jax-ml/jax/issues/7657)
        # and with CPU tensors, should be fixed since Jan 2025 (https://github.com/jax-ml/jax/issues/25066#issuecomment-2494697463)
        return jnp.from_dlpack(tensor.contiguous().cuda(non_blocking=False)).to_device(jax_device)
    
    def jax2th(array : jnp.ndarray, th_device : th.device):
        return thdlpack.from_dlpack(array.to_device(jax_Devices("gpu")[0])).to(th_device, non_blocking=th_device.type=="cuda")
else:
    def th2jax(tensor : th.Tensor, jax_device : mjutils.jax_Device):
        return jnp.from_dlpack(tensor.contiguous()).to_device(jax_device)
                                                    
    def jax2th(array : jnp.ndarray, th_device : th.device):
        return thdlpack.from_dlpack(array).to(th_device)


# jax arrays whose memory torch is still reading, each with the event that reports the read done.
# It would be nicer to invert the ownership instead: let jax write into torch-allocated memory and mark
# it with Tensor.record_stream, which would make torch's own caching allocator defer the reuse and the
# hazard below structurally impossible. That needs the handle of the stream jax performs its writes on,
# and jax exposes none: Device.get_stream_for_external_ready_events() is the stream jax passes to a
# producer when *importing* a dlpack buffer, not its compute stream, so an allocation marked with it
# would be handed out again while jax is still writing.
_jax2th_pending : list[tuple[th.cuda.Event, jnp.ndarray]] = []


def jax2th_copy(array : jnp.ndarray, th_device : th.device) -> th.Tensor:
    """Like jax2th, but hands torch memory of its own, that jax cannot recycle under it.

    Use it for buffers of the simulation state. 
    A simple JAX copy is not sufficient to guarantee correctness. A jax copy followed by the handing of the memory would do this:
     * jax copies in a region of its own memory tracked via A
     * torch receives a view over A
     * jax drops the reference to A, considers that memory as freed.
     * jax potentially overwrites memory handed to torch.
    A simple torch copy is not enough:
     * jax has an object tracked via A
     * torch receives a view over A
     * torch schedules the copy of A into its own memory
     * jax drops the reference to A, considers that memory as freed.
     * jax may modify the memory before the copy is done
    Keeping a reference to A is not enough either, if A is donated to a later jax call:
     * jax hands A's memory to the donating call regardless of the reference, and writes its outputs into it
     * the write is ordered after jax's own work only, so it may land before torch's queued copy has run
    So we do the following:
     * jax copies A into a new array B, on its stream, so before any later call that may donate A
     * jax gives a view of B to torch
     * torch schedules a copy from B into its own memory
     * torch schedules a cuda event after the copy
     * we save the jax reference B, until the event is passed (we check this on subsequent calls). Nothing else
       references B, so it can be neither donated nor freed while torch reads it.

    It would be nice to handle this better, for example having torch monitor the JAX stream. But jax does not a give
    a handle of its CUDA stream.
    """
    if any(d.platform == "gpu" for d in array.devices()):
        array = array.copy() # B: only _jax2th_pending will reference it
    out = jax2th(array, th_device)
    if out.device.type == "cuda": # a copy to anything else is a blocking transfer, already done reading
        out = out.clone()
        ev = th.cuda.Event()
        ev.record()
        _jax2th_pending.append((ev, array))
        # Check if jax arrays from previous calls can be released.
        while _jax2th_pending and _jax2th_pending[0][0].query(): # one stream: they complete in order
            _jax2th_pending.pop(0)
        if len(_jax2th_pending) > 64: # torch is falling behind, wait instead of growing without bound
            _jax2th_pending[0][0].synchronize()
    return out


def jit_th_synced(fun = None, **jit_kwargs):
    """jax.jit that makes torch's current CUDA stream wait for each call to finish, without a host sync.

    Torch memory handed to jax through th2jax is released as soon as jax drops it, which can happen at
    dispatch (e.g. when the call donates it) while the call's kernels still have to read it. Torch's
    caching allocator only tracks torch's streams, so it would hand that memory out again right away.
    Waiting on one of the call's outputs, which all become ready together at the end of the call, orders
    every later torch operation after the whole call.

    Takes the same arguments as jax.jit. When called inside an outer trace it behaves as plain jax.jit."""
    if fun is None:
        return partial(jit_th_synced, **jit_kwargs)
    jitted = jax.jit(fun, **jit_kwargs)
    @wraps(fun)
    def wrapper(*args, **kwargs):
        out = jitted(*args, **kwargs)
        for leaf in jax.tree_util.tree_leaves(out):
            if isinstance(leaf, jax.core.Tracer):
                break # traced inside an outer jit: that outer call is the one to wait on
            if isinstance(leaf, jax.Array):
                if next(iter(leaf.devices())).platform == "gpu":
                    thdlpack.from_dlpack(leaf) # the DLPack handshake makes torch's stream wait for this output
                break
        return out
    for attr in ("_cache_size", "lower", "trace", "eval_shape", "clear_cache"):
        if hasattr(jitted, attr):
            setattr(wrapper, attr, getattr(jitted, attr))
    return wrapper


jitted_scan = jax.jit(jax.lax.scan, static_argnames=("length", "reverse", "unroll"))
devices_th2jax = {}
devices_jax2th = {}

def _build_th2jax_dev_mapping():
    global devices_th2jax
    global devices_jax2th
    th_devs : Sequence[th.device] = [th.device("cuda", i) for i in range(th.cuda.device_count())]
    th_devs.append(th.device("cpu"))
    devices_th2jax = {}
    for dev in th_devs:
        z = th.zeros((1,), device=dev, dtype=th.float32)
        jz = jnp.from_dlpack(z)
        devices_th2jax[dev] = jz.device
    devices_jax2th = {v:k for k,v in devices_th2jax.items()}

_build_th2jax_dev_mapping()

def _forward_pre(mjx_model : mjx.Model, mjx_data : mjx.Data):
    # Some values in mjData depend on qfrc_applied, and must be recomputed befor the step
    # see for example what happens in fwd_acceleration.
    # To have these correctly set we have to compute at least a part of the forward pass before the step,
    # but after we have decided qfrc_applied.
    # To avoid doing operations twice
    # A forward pass is also done after the step to have updated values for computing observations (e.g. forward kinematics).
    # To avoid doing redundant work, and avoiding to compute force/acceleratons with inproper torque inputs, actuation-dependant
    # forward will only be computed before the physics integration, here in this method.

    # The following is adapted from mjx.forward
    # some of these steps can be pointed to the pipeline at https://mujoco.readthedocs.io/en/stable/computation/index.html#simulation-pipeline
    mjx_data = fwd_actuation(mjx_model, mjx_data) # pipeline step 19
    mjx_data = fwd_acceleration(mjx_model, mjx_data) # pipeline step 20

    if mjx_data.efc_J.size == 0:
        mjx_data = mjx_data.replace(qacc=mjx_data.qacc_smooth)
        return mjx_data

    with jax.named_scope("MjxAdapter._act_forward"):
        mjx_data = solver.solve(mjx_model, mjx_data) # pipeline step 21, writes in to qacc, qacc_warmstart, qfrc_constraint, efc_force
    
    mjx_data = sensor.sensor_acc(mjx_model, mjx_data) # pipeline step 22

    return mjx_data

def _forward_post(mjx_model: mjx.Model, mjx_data: mjx.Data) -> mjx.Data:
    # See comment on _forward_pre
    mjx_data = fwd_position(mjx_model, mjx_data)
    mjx_data = sensor.sensor_pos(mjx_model, mjx_data)
    mjx_data = fwd_velocity(mjx_model, mjx_data)
    mjx_data = sensor.sensor_vel(mjx_model, mjx_data)
    mjx_data = sensor.sensor_acc(mjx_model, mjx_data) # Also comutes cacc. This ends up being done two times, maybe I don't need to do it before the step?
    return mjx_data

def mjx_integrate_and_forward_split(m: mjx.Model, d: mjx.Data) -> mjx.Data:
    """First integrate the physics, then compute forward kinematics/dynamics.
        This is a flipped-around version of mjx.step(), essentially doing mj_step2 and then mj_step1.
        By doing so, the simulation state is already updated after the step, however it is important
        to call forward once before calling this for the first time. I believe dm_control does
        something similar.
        This is correct only if using the Euler integrator."""
    # see: https://github.com/google-deepmind/mujoco/issues/430#issuecomment-1208489785
    #TODO: Check if it is the same to call mjx.step2 and then mjx.step1
    d = _forward_pre(m,d) # compute values that depend on qfrc_applied
    d = euler(m, d)
    # d = forward(m,d) # compute forward, so that we have an up-to-date sim state for computing observation
    d = _forward_post(m, d) # compute forward, so that we have an up-to-date sim state for computing observation
    return d

def mjx_integrate_and_forward_full(m: mjx.Model, d: mjx.Data) -> mjx.Data:
    """ use the MJX functions to first step the sim and then forward the dynamics. This ensures the simlation state is updated
        after the step. However, it is slighlty wasteful as the underlying forward functions are called twice, after the step and also
        at the beginnign of the next one. However, this is needed when using non-euler integrator, and right now is necessary when using Warp, 
        as step1/step2 and the necessary forwward functions are not exposed."""
    d = mjx.step(m, d)
    d = mjx.forward(m,d)
    return d

def set_rows_cols(array : jnp.ndarray,
                  index_arrs : Sequence[jnp.ndarray],
                  vals : jnp.ndarray):
    """Sets values in the specified subarray. index_arrs indicates which indexes of each dimension to set
       the values in. For example you can write in a 2D array at the rows [2,3,4] and columns [0,3,5,7] 
       (which identify a 3x4 array) by setting index_arrs=(jnp.array([2,3,4]), jnp.array([0,3,5,7])) and
       passing a 3x4 array in vals.

    Parameters
    ----------
    array : jnp.ndarray
        The array to be modified (Will not be written to)
    index_arrs : Sequence[jnp.ndarray]
        The indexes in each dimension.
    vals : jnp.ndarray
        The values to write

    Returns
    -------
    jnp.ndarray
        The edited array
    """
    # ggLog.info(f"set_rows_cols(\n"
    #            f"{array}\n"
    #            f"{index_arrs}\n"
    #            f"{vals}\n"
    #            f")")
    index_arrs = [ia if ia.dtype!=bool else jnp.nonzero(ia)[0]    for ia in index_arrs]
    return array.at[jnp.ix_(*index_arrs)].set(vals)

@jit_th_synced
def set_rows_cols_masks(array : jnp.ndarray,
                        masks : Sequence[jnp.ndarray],
                        vals : jnp.ndarray):
    """Write ``vals`` into the sub-block of ``array`` selected by one ``masks`` entry per leading
    dimension. Each selector is either:

      * an **integer index array** -> selects those positions in that dimension; ``vals`` is
        *compacted* to ``len(indices)`` along it (positions are taken as a cross-product, via ix_).
      * a **boolean mask** (length ``array.shape[dim]``) -> overwrites only the ``True`` positions;
        ``vals`` is **full-size** (``array.shape[dim]``) along that dimension, and ``False`` rows keep
        their current value.

    Boolean dims are a masked overwrite, NOT a compacting scatter: rows are never moved, so a sparse
    mask is handled correctly. (A previous ``jnp.nonzero(mask, size=vals.shape[dim])`` version padded
    the missing entries with index 0, which clobbered row 0 and misassigned values whenever the mask
    was sparse.)

    Example: to zero rows 1,3 at columns 0,2 of a (4, n) array, pass
    ``masks=(jnp.array([F,T,F,T]), jnp.array([0,2]))`` and ``vals`` of shape ``(4, 2)`` (full-size in
    the boolean dim, compacted in the index dim).

    Parameters
    ----------
    array : jnp.ndarray
        The array to read from (not modified in place).
    masks : Sequence[jnp.ndarray]
        One selector per leading dimension (boolean mask or integer index array).
    vals : jnp.ndarray
        The values to write, sized per the rules above.

    Returns
    -------
    jnp.ndarray
        A new array with the selected sub-block overwritten.
    """
    index_arrs = []
    bool_dims : list[tuple[int, jnp.ndarray]] = []
    for dim, m in enumerate(masks):
        if m.dtype == bool:
            # Address every position in this dim; the boolean mask decides overwrite vs keep below.
            index_arrs.append(jnp.arange(array.shape[dim]))
            bool_dims.append((dim, m))
        else:
            index_arrs.append(m)
    grid = jnp.ix_(*index_arrs)
    current = array[grid]
    new_vals = vals
    for dim, m in bool_dims:
        mask_shape = [1] * current.ndim
        mask_shape[dim] = m.shape[0]
        new_vals = jnp.where(m.reshape(mask_shape), new_vals, current)
    return array.at[grid].set(new_vals)

# def set_masks(  array : jnp.ndarray,
#                 masks : Sequence[jnp.ndarray],
#                 vals : jnp.ndarray):
#     """Sets values in the specified subarray. index_arrs indicates which indexes of each dimension to set
#        the values in. For example you can write in a 2D array at the rows [2,3] and columns [0,2,3] 
#        (which identify a 2x3 array) by setting index_arrs=(jnp.array([False, False, True, True]), jnp.array([True, False, True, True])) and
#        passing a 2x3 array in vals.

#     Parameters
#     ----------
#     array : jnp.ndarray
#         The array to be modified (Will not be written to)
#     index_arrs : Sequence[jnp.ndarray]
#         The indexes in each dimension.
#     vals : jnp.ndarray
#         The values to write

#     Returns
#     -------
#     jnp.ndarray
#         The edited array
#     """
#     if len(masks) == 1:
#         return array.at[masks[0]].set(vals)
#     # ggLog.info(f"set_rows_cols(\n"
#     #            f"{array}\n"
#     #            f"{index_arrs}\n"
#     #            f"{vals}\n"
#     #            f")")
#     # index_arrs = [jnp.full(ia.shape[i],-1,device=ia.device).at([])[0]    for i,ia in enumerate(masks)]
#     index_arrs = [mask if mask.dtype!=bool else jnp.where(mask, jnp.arange(mask.shape[0]), mask.shape[0]+1) for mask in masks]
#     print(f"index_arrs = {index_arrs}")
#     return array.at[jnp.ix_(*index_arrs)].set(vals)



def get_rows_cols(array : jnp.ndarray,
                  index_arrs : Sequence[jnp.ndarray | Sequence[int] | int]):
    """Gets values of the specified subarray. index_arrs indicates which indexes of each dimension to get
       the values from. For example you can read from a 2D array at the rows [2,3,4] and columns [0,3,5,7] 
       (which identify a 3x4 array) by setting index_arrs=(jnp.array([2,3,4]), jnp.array([0,3,5,7])). Or you
       for example:
            get_rows_cols(jnp.arange(0,24).reshape(2,3,4),
                         (jnp.array([0]), jnp.array([1,2]), jnp.array([0,4])))
            Gives:
            Array([[[ 4,  7],
                    [ 8, 11]]], dtype=int32)

    Parameters
    ----------
    array : jnp.ndarray
        The array to be read
    index_arrs : Sequence[jnp.ndarray]
        The indexes in each dimension.

    Returns
    -------
    jnp.ndarray
        The selected array
    """
    index_arrs = [ia if isinstance(ia, jnp.ndarray) else jnp.array(ia)  for ia in index_arrs]
    zerodim_axes = [i for i in range(len(index_arrs)) if index_arrs[i].ndim==0]
    index_arrs = [ia if ia.ndim>0 else jnp.expand_dims(ia,0)            for ia in index_arrs]
    index_arrs = [ia if ia.dtype!=bool else jnp.nonzero(ia)[0]          for ia in index_arrs]
    return array[jnp.ix_(*index_arrs)].squeeze(zerodim_axes)


from mujoco.mjx._src.io import mjwp, types

from typing import Optional, Dict, Union
from mujoco.mjx._src.io import types, _resolve_impl_and_device, _put_data_jax, _put_data_cpp, _check_warp_installed, _wp_to_np_type, _put_data_public_fields, _get_nested_attr

def _put_data_warp(
    m: mjutils._MjModel,
    d: mjutils.MjData,
    device: Optional[mjutils.jax_Device] = None,
    naconmax: Optional[int] = None,
    naccdmax: Optional[int] = None,
    njmax: Optional[int] = None,
) -> types.Data:
  """Puts mujoco_MjData onto a device, resulting in mjx.Data."""

  from mujoco.mjx.warp import warp as wp
  import mujoco.mjx.warp as mjxw
  
  with wp.ScopedDevice('cpu'):  # pylint: disable=undefined-variable
    dw = mjwp.put_data(m, d, nworld=1, naconmax=naconmax, njmax=njmax, naccdmax=naccdmax)  # pylint: disable=undefined-variable

  fields = _put_data_public_fields(d)
  for k in fields:
    if not hasattr(dw, k):
      continue
    field = _wp_to_np_type(getattr(dw, k))
    if mjxw.types._BATCH_DIM['Data'][k]:  # pylint: disable=protected-access
      field = field.reshape(field.shape[1:])
    fields[k] = field

  impl_fields = {}
  for k in mjxw.types.DataWarp.__annotations__.keys():
    if k == '_jax_token':  # custom token to force sequential calls in JAX
      continue
    field = _get_nested_attr(dw, k, split='__')
    field = _wp_to_np_type(field)
    if mjxw.types._BATCH_DIM['Data'][k]:  # pylint: disable=protected-access
      field = field.reshape(field.shape[1:])
    impl_fields[k] = field

  data = types.Data(
      **fields,
      _impl=mjxw.types.DataWarp(**impl_fields),
  )

  data = jax.device_put(data, device=device)
  return data

def put_data(
    m: mjutils._MjModel,
    d: mjutils.MjData,
    device: Optional[mjutils.jax_Device] = None,
    impl: Optional[Union[str, types.Impl]] = None,
    naconmax: Optional[int] = None,
    naccdmax: Optional[int] = None,
    njmax: Optional[int] = None,
    dummy_arg_for_batching: Optional[jax.Array] = None,
    keepalive_refs: Optional[Dict[int, Any]] = None,
) -> types.Data:
  """Puts mujoco_MjData onto a device, resulting in mjx.Data.

  Args:
    m: the model to use
    d: the data to put on device
    device: which device to use - if unspecified picks the default device
    impl: implementation to use ('jax', 'warp')
    nconmax: maximum number of contacts to allocate for warp
    naconmax: maximum number of contacts to allocate for warp across all worlds
      Since the number of worlds is **not** pre-defined in JAX, we use the
      `naconmax` argument to set the upper bound for the number of contacts
      across all worlds, rather than the `nconmax` argument from MuJoCo Warp.
    njmax: maximum number of constraints to allocate for warp
    dummy_arg_for_batching: dummy argument to use for batching in cpp
      implementation
    keepalive_refs: optional dict to store references to underlying MuJoCo
      objects, preventing them from being garbage collected.

  Returns:
    an mjx.Data placed on device
  """

  impl, device = _resolve_impl_and_device(impl, device)
  if impl == types.Impl.JAX:
    return _put_data_jax(m, d, device)
  elif impl == types.Impl.CPP:
    return _put_data_cpp(
        m,
        d,
        device,
        dummy_arg_for_batching=dummy_arg_for_batching,
        keepalive_refs=keepalive_refs,
    )
  elif impl == types.Impl.WARP:
    _check_warp_installed()
    naconmax = nconmax if naconmax is None else naconmax
    return _put_data_warp(m, d, device, naconmax, naccdmax, njmax)

  raise NotImplementedError(
      f'put_data for implementation "{impl}" not implemented yet.'
  )




@jit_th_synced
def jax_mat_to_quat_xyzw(matrices):
    return jax.scipy.spatial.transform.Rotation.from_matrix(matrices).as_quat(scalar_first=False)

def quat_wxyz_to_rotmat(quat_wxyz : jnp.ndarray) -> jnp.ndarray:
    """Convert a MuJoCo-style quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = quat_wxyz
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return jnp.array([[1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),     2.0 * (xz + wy)],
                      [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                      [2.0 * (xz - wy),       2.0 * (yz + wx),     1.0 - 2.0 * (xx + yy)]],
                     dtype=quat_wxyz.dtype)


LIGHT_COLOR_FIELDS = tuple(name for name in ("light_ambient", "light_diffuse", "light_specular")
                           if name in {field.name for field in dataclasses.fields(mjx.Model)})
"""The model's light colors, older mujoco versions do not have them: their renderer uses fixed lighting."""


@jax.tree_util.register_dataclass
@dataclass
class SimState:
    mjx_data : mjx.Data
    mjx_model : mjx.Model
    requested_qfrc_applied : jnp.ndarray
    sim_time : jnp.ndarray  # (vec_size,) simulation time of each env, always sim_substeps*sim_step_dt
    sim_substeps : jnp.ndarray  # (vec_size,) int32, substeps each env has simulated since startup
    stats_step_count : jnp.ndarray
    mon_joint_stats_arr_pvaeep : jnp.ndarray
    mon_links_stats_arr_v : jnp.ndarray
    mon_joint_state_pveae : jnp.ndarray  # precomputed joint states for monitored joints
    mon_link_state : jnp.ndarray  # precomputed link states for monitored links
    """ pose and velocity state in format (pos_x,pos_y,pos_z, quat_w,quat_x,quat_y,quat_z, linvel_x,linvel_y,linvel_z, angvel_x,angvel_y,angvel_z)
    """
    mon_link_acceleration : jnp.ndarray  # precomputed local linear acceleration for monitored links
    mon_collision_mask : jnp.ndarray  # precomputed collision mask for monitored pairs (vec_size, num_pairs)
    impulse_startends_stime : jnp.ndarray
    impulses_xfrc : jnp.ndarray

    def replace_v(self, name : str, value : Any):
        return self.replace_d({name:value})

        return SimState(mjx_data=value if name=="mjx_data" else self.mjx_data,
                        requested_qfrc_applied=value if name=="requested_qfrc_applied" else self.requested_qfrc_applied,
                        sim_time=value if name=="sim_time" else self.sim_time)

    def replace_d(self, name_values : dict[str,Any]):
        # ggLog.info(f"rd0 type(self.mjx_data) = {type(self.mjx_data)}")
        # d = dataclasses.asdict(self) # Recurses into dataclesses and deepcopies
        d = {"mjx_data" : self.mjx_data,
             "mjx_model" : self.mjx_model,
             "requested_qfrc_applied" : self.requested_qfrc_applied,
             "sim_time" : self.sim_time,
             "sim_substeps" : self.sim_substeps,
             "stats_step_count" : self.stats_step_count,
             "impulse_startends_stime" : self.impulse_startends_stime,
             "impulses_xfrc" : self.impulses_xfrc,
             "mon_joint_stats_arr_pvaeep" : self.mon_joint_stats_arr_pvaeep,
             "mon_links_stats_arr_v" : self.mon_links_stats_arr_v,
             "mon_joint_state_pveae" : self.mon_joint_state_pveae,
             "mon_link_state" : self.mon_link_state,
             "mon_link_acceleration" : self.mon_link_acceleration,
             "mon_collision_mask" : self.mon_collision_mask}
        # ggLog.info(f"d0 = "+str({k:type(v) for k,v in d.items()}))
        d.update(name_values)
        # ggLog.info(f"d1 = "+str({k:type(v) for k,v in d.items()}))
        ret = SimState(**d)
        # ggLog.info(f"type(self.mjx_data) = {type(self.mjx_data)}")
        return ret
    
CAMERA_FRAME_FIELDS = ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir", "flexvert_xpos",
                       "xpos", "xmat")
"""The mjx.Data fields a camera frame keeps: those the warp renderer reads, and the body poses, which the original
poses of cameras and lights are rebuilt from (get_original_visuals_camera_images)."""
_NEVER_SUBSTEP = int(np.iinfo(np.int32).max)
"""Arrival substep of an empty frame slot."""


def _parse_latency_distr(name : str, distr : DistributionDef) -> tuple[str, tuple[float, ...], float, float]:
    """Type and parameters of a latency distribution, and the lowest and highest value it counts for. The lowest of
    a normal one is its mean: its draws can reach below zero, where the latency of a frame is clipped."""
    if isinstance(distr, (int, float, th.Tensor, np.ndarray)) or not isinstance(distr[0], str):
        distr_type, params = "constant", (float(th.as_tensor(distr)),)
    else:
        distr_type, params = distr[0], tuple(float(th.as_tensor(p)) for p in distr[1])
    if distr_type == "constant":
        low = high = params[0]
    elif distr_type in ("uniform", "loguniform"):
        low, high = params
        if distr_type == "loguniform" and low <= 0:
            raise ValueError(f"A loguniform {name} needs a positive low, got {distr}")
    elif distr_type == "normal":
        if len(params) == 2:
            params = params + (5.0,) # the clamp width sample_distr uses by default
        mean, std, clamp_width = params
        low, high = mean, mean + clamp_width*std
    else:
        raise ValueError(f"Unsupported {name} distribution '{distr_type}'")
    return distr_type, params, low, high


def _sample_latency_sec(key : jnp.ndarray, shape : tuple[int, ...], distr_type : str, params : tuple[float, ...]) -> jnp.ndarray:
    """Draws of a latency distribution parsed by _parse_latency_distr, in seconds."""
    if distr_type == "constant":
        return jnp.full(shape, params[0])
    if distr_type == "uniform":
        return jax.random.uniform(key, shape, minval=params[0], maxval=params[1])
    if distr_type == "loguniform":
        return jnp.exp(jax.random.uniform(key, shape, minval=math.log(params[0]), maxval=math.log(params[1])))
    return jnp.clip(jax.random.normal(key, shape), -params[2], params[2])*params[1] + params[0]


@dataclass(frozen=True)
class DelayTiming:
    """When a delay stream samples its elements and how long its samples take to arrive, see MjxAdapter.define_delay."""
    period_substeps : int
    latency_type : Literal["constant", "uniform", "loguniform", "normal"]
    latency_params : tuple[float, ...] # for normal: (mean, std, clamp_width)
    latency_offset_type : Literal["constant", "uniform", "loguniform", "normal"]
    latency_offset_params : tuple[float, ...]
    max_latency_substeps : int
    in_order : bool
    seed : int

    @property
    def slots(self) -> int:
        """The most samples an env has to keep: those that have not arrived yet, plus the newest one that has.
        A sample arrives at most max_latency_substeps after its capture, also when samples are kept in order, so at
        most ceil(max_latency_substeps/period_substeps) of them have not arrived yet."""
        return -(-self.max_latency_substeps//self.period_substeps) + 1

    def sample_latency_offset(self, key : jnp.ndarray, shape : tuple[int, ...]) -> jnp.ndarray:
        """The seconds an env adds to the latency of each of its samples, drawn when its samples are reset."""
        return _sample_latency_sec(key, shape, self.latency_offset_type, self.latency_offset_params)

    def sample_latency_substeps(self, key : jnp.ndarray, shape : tuple[int, ...], sim_step_dt : float,
                                latency_offset : jnp.ndarray) -> jnp.ndarray:
        latency = latency_offset + _sample_latency_sec(key, shape, self.latency_type, self.latency_params)
        # Clipped at zero, where a normal latency can reach, and so that float32 rounding cannot go past the bound
        # the slots are sized for
        return jnp.clip(jnp.round(latency/sim_step_dt), 0, self.max_latency_substeps).astype(jnp.int32)


@dataclass(frozen=True)
class DelayMembers:
    """The elements a delay stream samples, resolved to simulation indexes when startup allocates its samples."""
    joints : tuple[tuple[str,str], ...]
    links : tuple[tuple[str,str], ...] # the bodies first, then the sites, as DelayFrames.link_state keeps them
    cameras : tuple[str, ...]
    qpadr : jnp.ndarray # (joints,) int32
    qvadr : jnp.ndarray # (joints,) int32
    body_ids : jnp.ndarray # int32, the mujoco body ids of the links that are bodies
    site_ids : jnp.ndarray # int32, the mujoco site ids of the links that are sites
    render_paths : tuple[str, ...] # the mjx.Data fields the cameras are rendered from, none without cameras


@jax.tree_util.register_dataclass
@dataclass
class DelayFrames:
    """The samples of a delay stream, in a ring of slots per env. A sample is what the elements of the stream were at
    its capture: the render state for its cameras, the state of its joints and links."""
    render_fields : dict[str, jnp.ndarray] # mjx.Data path -> (slots, vec_size, ...), empty without cameras
    joint_state_pveae : jnp.ndarray # (slots, vec_size, joints, 5), ordered as DelayMembers.joints
    link_state : jnp.ndarray # (slots, vec_size, links, 13), world frame, ordered as DelayMembers.links
    capture_substep : jnp.ndarray # (slots, vec_size) int32
    available_substep : jnp.ndarray # (slots, vec_size) int32, the substep the sample arrives at, _NEVER_SUBSTEP if empty
    next_slot : jnp.ndarray # (vec_size,) int32, the slot the next capture overwrites, which holds the oldest sample
    next_capture_substep : jnp.ndarray # (vec_size,) int32
    last_available_substep : jnp.ndarray # (vec_size,) int32, the arrival of the last captured sample
    latency_offset : jnp.ndarray # (vec_size,) float32, seconds added to the latency of each sample, drawn at the reset
    rng_key : jnp.ndarray


def _get_data_path(data : Any, path : str) -> Any:
    for name in path.split("."):
        data = getattr(data, name)
    return data


def _write_delay_frame(frames : DelayFrames, mask : jnp.ndarray,
                       sample : tuple[dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray],
                       capture_substep : jnp.ndarray, available_substep : jnp.ndarray) -> DelayFrames:
    """Store a sample (render fields, joint states, link states, see MjxAdapter._delay_sample) as the newest one of the
    envs in mask, in the slot of their oldest sample."""
    render_values, joint_state, link_state = sample
    envs = jnp.arange(mask.shape[0])
    slot = frames.next_slot
    def put(buffer, value):
        value_mask = mask.reshape(mask.shape + (1,)*(value.ndim-1))
        return buffer.at[slot, envs].set(jnp.where(value_mask, value.astype(buffer.dtype), buffer[slot, envs]))
    return dataclasses.replace(frames,
                               render_fields = {path : put(buffer, render_values[path])
                                                for path, buffer in frames.render_fields.items()},
                               joint_state_pveae = put(frames.joint_state_pveae, joint_state),
                               link_state = put(frames.link_state, link_state),
                               capture_substep = put(frames.capture_substep, capture_substep),
                               available_substep = put(frames.available_substep, available_substep),
                               next_slot = jnp.where(mask, (slot+1) % frames.capture_substep.shape[0], slot),
                               last_available_substep = jnp.where(mask, available_substep, frames.last_available_substep))


mj_jnt_type_to_adarl = {
    mjutils._mjtJoint.mjJNT_FREE  : JointType.FLOATING,
    mjutils._mjtJoint.mjJNT_HINGE : JointType.REVOLUTE,
    mjutils._mjtJoint.mjJNT_SLIDE : JointType.PRISMATIC,
    mjutils._mjtJoint.mjJNT_BALL : JointType.SPHERICAL
}







@jax.tree_util.register_dataclass
@dataclass
class StaticSimConf:
    vec_size : int

    def __hash__(self) -> int:
        return self.vec_size.__hash__()


@jax.tree_util.register_dataclass
@dataclass
class SimConf:
    monitored_qpadr : jnp.ndarray
    monitored_qvadr : jnp.ndarray
    monitored_lids : jnp.ndarray
    monitored_jids : jnp.ndarray
    body_rootid : jnp.ndarray  # maps all bodies to their root body (for acceleration computation)
    monitored_collision_pairs : jnp.ndarray  # (num_pairs, 2) body id pairs to check for collision (JAX backend path)
    pair_sensor_adrs : jnp.ndarray  # (num_pairs,) sensordata adrs of __pair_i__ contact sensors (warp backend path)
    geom_bodyid : jnp.ndarray  # maps geom ids to body ids
    sim_dt : jnp.ndarray
    jnt_qposadr : jnp.ndarray
    jnt_dofadr : jnp.ndarray
    monitored_sids : jnp.ndarray  # site IDs (in MuJoCo space) to monitor as links
    site_bodyid : jnp.ndarray  # maps site id -> parent body id (for velocity derivation)



    def replace_d(self, name_values : dict[str,Any], non_strict : bool = False):
        # ggLog.info(f"rd0 type(self.mjx_data) = {type(self.mjx_data)}")
        # d = dataclasses.asdict(self) # Recurses into dataclesses and deepcopies
        d = {"monitored_qpadr" : self.monitored_qpadr,
            "monitored_qvadr" : self.monitored_qvadr,
            "monitored_lids" : self.monitored_lids,
            "monitored_jids" : self.monitored_jids,
            "body_rootid" : self.body_rootid,
            "monitored_collision_pairs" : self.monitored_collision_pairs,
            "pair_sensor_adrs" : self.pair_sensor_adrs,
            "geom_bodyid" : self.geom_bodyid,
            "sim_dt" : self.sim_dt,
            "jnt_qposadr" : self.jnt_qposadr,
            "jnt_dofadr" : self.jnt_dofadr,
            "monitored_sids" : self.monitored_sids,
            "site_bodyid" : self.site_bodyid}
        if non_strict:
            name_values = {k:v for k,v in name_values.items() if k in d}
        # ggLog.info(f"d0 = "+str({k:type(v) for k,v in d.items()}))
        d.update(name_values)
        # ggLog.info(f"d1 = "+str({k:type(v) for k,v in d.items()}))
        ret = SimConf(**d)
        # ggLog.info(f"type(self.mjx_data) = {type(self.mjx_data)}")
        return ret





class PublicCommand:
    def build_internal_command(self, adapter : MjxAdapter) -> _InternalCommand:
        raise NotImplementedError()

@dataclass(frozen=True)
class ForwardCommand(PublicCommand):
    def build_internal_command(self, adapter : MjxAdapter) -> _InternalCommand:
        return _InternalForwardCommand()


@dataclass(frozen=True)
class SetJointsStateDirectCommand(PublicCommand):
    joint_names : Sequence[tuple[str, str]]
    joint_states_pve : th.Tensor
    vec_mask : th.Tensor | None = None

    def build_internal_command(self, adapter : MjxAdapter) -> _InternalCommand:
        joint_qpadr_qvadr, joint_states_pve_jnp = adapter._prepare_joint_set_data(
            self.joint_names,
            self.joint_states_pve,
        )
        return _InternalSetJointsStateDirectCommand(
            vec_mask=adapter._vec_mask_to_jax(self.vec_mask),
            joint_qpadr_qvadr=joint_qpadr_qvadr,
            joint_states_pve=joint_states_pve_jnp,
        )


@dataclass(frozen=True)
class SetLinksStateDirectCommand(PublicCommand):
    link_names : Sequence[tuple[str, str]]
    link_states_pose_vel : th.Tensor
    vec_mask : th.Tensor | None = None

    def build_internal_command(self, adapter : MjxAdapter) -> _InternalCommand:
        (mjmodel_lids,
         mjmodel_pose_xyz_xyzw,
         mjdata_qpadrs_qvadrs,
         mjdata_poses_xyzxyzw_vel_xyzxyz,
         mjmodel_geom_ids,
         mjmodel_geom_slot,
         mjmodel_geom_local_pos,
         mjmodel_geom_local_mat) = adapter._prepare_links_set_data(
            self.link_names,
            self.link_states_pose_vel,
        )
        return _InternalSetLinksStateDirectCommand(
            vec_mask=adapter._vec_mask_to_jax(self.vec_mask),
            mjmodel_lids=mjmodel_lids,
            mjmodel_pose_xyz_xyzw=mjmodel_pose_xyz_xyzw,
            mjdata_qpadrs_qvadrs=mjdata_qpadrs_qvadrs,
            mjdata_poses_xyzxyzw_vel_xyzxyz=mjdata_poses_xyzxyzw_vel_xyzxyz,
            mjmodel_geom_ids=mjmodel_geom_ids,
            mjmodel_geom_slot=mjmodel_geom_slot,
            mjmodel_geom_local_pos=mjmodel_geom_local_pos,
            mjmodel_geom_local_mat=mjmodel_geom_local_mat,
        )


@dataclass(frozen=True)
class AlterModelCommand(PublicCommand):
    link_masses : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    link_frictions : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    joint_armature_ratios : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    joint_damping_ratios : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    joint_frictionloss_ratios : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    com_position_diffs : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    com_quatxyzw_diffs : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    link_scales : tuple[Sequence[int] | np.ndarray | jnp.ndarray, th.Tensor] | None = None
    vec_mask : th.Tensor | None = None
    reset_first : bool = True

    def build_internal_command(self, adapter : MjxAdapter) -> _InternalCommand:

        if self.link_masses is not None:
            link_masses_body_ids = adapter._to_jax_ids(self.link_masses[0])
            body_masses_ratio_change = th2jax(self.link_masses[1], jax_device=adapter._jax_device)
        else:
            link_masses_body_ids = adapter._empty_jax_array((0,), jnp.int32)
            body_masses_ratio_change = adapter._empty_jax_array((adapter._vec_size, 0), jnp.float32)

        if self.link_frictions is not None:
            frictions_body_ids = adapter._to_jax_ids(self.link_frictions[0])
            body_frictions_ratio_change = th2jax(self.link_frictions[1], jax_device=adapter._jax_device)
        else:
            frictions_body_ids = adapter._empty_jax_array((0,), jnp.int32)
            body_frictions_ratio_change = adapter._empty_jax_array((adapter._vec_size, 0, 3), jnp.float32)

        if self.joint_armature_ratios is not None:
            dof_armatures_dof_ids = adapter._to_jax_ids(self.joint_armature_ratios[0], to_dof_adr=True)
            dof_armatures_ratio_change = th2jax(self.joint_armature_ratios[1], jax_device=adapter._jax_device)
        else:
            dof_armatures_dof_ids = adapter._empty_jax_array((0,), jnp.int32)
            dof_armatures_ratio_change = adapter._empty_jax_array((adapter._vec_size, 0), jnp.float32)

        if self.joint_damping_ratios is not None:
            dof_dampings_dof_ids = adapter._to_jax_ids(self.joint_damping_ratios[0], to_dof_adr=True)
            dof_dampings_ratio_change = th2jax(self.joint_damping_ratios[1], jax_device=adapter._jax_device)
        else:
            dof_dampings_dof_ids = adapter._empty_jax_array((0,), jnp.int32)
            dof_dampings_ratio_change = adapter._empty_jax_array((adapter._vec_size, 0), jnp.float32)

        if self.joint_frictionloss_ratios is not None:
            dof_frictionloss_dof_ids = adapter._to_jax_ids(self.joint_frictionloss_ratios[0], to_dof_adr=True)
            dof_frictionloss_ratio_change = th2jax(self.joint_frictionloss_ratios[1], jax_device=adapter._jax_device)
        else:
            dof_frictionloss_dof_ids = adapter._empty_jax_array((0,), jnp.int32)
            dof_frictionloss_ratio_change = adapter._empty_jax_array((adapter._vec_size, 0), jnp.float32)

        if self.com_position_diffs is not None:
            com_body_pos_ids = adapter._to_jax_ids(self.com_position_diffs[0])
            com_position_diff_xyz = th2jax(self.com_position_diffs[1], jax_device=adapter._jax_device)
        else:
            com_body_pos_ids = adapter._empty_jax_array((0,), jnp.int32)
            com_position_diff_xyz = adapter._empty_jax_array((adapter._vec_size, 0, 3), jnp.float32)

        if self.com_quatxyzw_diffs is not None:
            com_body_quat_ids = adapter._to_jax_ids(self.com_quatxyzw_diffs[0])
            com_quat_diff_xyzw = th2jax(self.com_quatxyzw_diffs[1], jax_device=adapter._jax_device)
        else:
            com_body_quat_ids = adapter._empty_jax_array((0,), jnp.int32)
            com_quat_diff_xyzw = adapter._empty_jax_array((adapter._vec_size, 0, 4), jnp.float32)

        if self.link_scales is not None:
            scales_body_ids = adapter._to_jax_ids(self.link_scales[0])
            adapter._check_scalable_links(scales_body_ids)
            body_scales = th2jax(self.link_scales[1], jax_device=adapter._jax_device)
            adapter._geometry_altered = True
        else:
            scales_body_ids = adapter._empty_jax_array((0,), jnp.int32)
            body_scales = adapter._empty_jax_array((adapter._vec_size, 0, 3), jnp.float32)
        adapter._host_geometry = None # the alteration resets the geometry of the selected envs

        return _InternalAlterModelCommand(
            vec_mask=adapter._vec_mask_to_jax(self.vec_mask),
            link_masses_body_ids=link_masses_body_ids,
            body_masses_ratio_change=body_masses_ratio_change,
            frictions_body_ids=frictions_body_ids,
            body_frictions_ratio_change=body_frictions_ratio_change,
            dof_armatures_dof_ids=dof_armatures_dof_ids,
            dof_armatures_ratio_change=dof_armatures_ratio_change,
            dof_dampings_dof_ids=dof_dampings_dof_ids,
            dof_dampings_ratio_change=dof_dampings_ratio_change,
            dof_frictionloss_dof_ids=dof_frictionloss_dof_ids,
            dof_frictionloss_ratio_change=dof_frictionloss_ratio_change,
            com_body_pos_ids=com_body_pos_ids,
            com_position_diff_xyz=com_position_diff_xyz,
            com_body_quat_ids=com_body_quat_ids,
            com_quat_diff_xyzw=com_quat_diff_xyzw,
            scales_body_ids=scales_body_ids,
            body_scales=body_scales,
        )


class _InternalCommand:
    def has_effect(self) -> bool:
        raise NotImplementedError()

    def marks_forward_needed(self) -> bool:
        return self.has_effect()

    def runs_forward(self) -> bool:
        return False

    def run_jax(self, adapter : MjxAdapter, sim_state : SimState, sim_conf : SimConf, static_sim_conf : StaticSimConf) -> SimState:
        raise NotImplementedError()


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _InternalForwardCommand(_InternalCommand):
    def has_effect(self) -> bool:
        return True

    def marks_forward_needed(self) -> bool:
        return False

    def runs_forward(self) -> bool:
        return True

    def run_jax(self, adapter : MjxAdapter, sim_state : SimState, sim_conf : SimConf, static_sim_conf : StaticSimConf) -> SimState:
        return adapter._forward_all(sim_state, sim_conf)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _InternalSetJointsStateDirectCommand(_InternalCommand):
    vec_mask : jnp.ndarray
    joint_qpadr_qvadr : jnp.ndarray
    joint_states_pve : jnp.ndarray

    def has_effect(self) -> bool:
        return self.joint_qpadr_qvadr.shape[1] > 0

    def run_jax(self, adapter : MjxAdapter, sim_state : SimState, sim_conf : SimConf, static_sim_conf : StaticSimConf) -> SimState:
        if not self.has_effect():
            return sim_state
        return adapter._set_joint_state_data(
            sim_state=sim_state,
            sim_conf=sim_conf,
            vec_mask_jnp=self.vec_mask,
            qpadr_qvadr=self.joint_qpadr_qvadr,
            js_pve=self.joint_states_pve,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _InternalSetLinksStateDirectCommand(_InternalCommand):
    vec_mask : jnp.ndarray
    mjmodel_lids : jnp.ndarray
    mjmodel_pose_xyz_xyzw : jnp.ndarray
    mjdata_qpadrs_qvadrs : jnp.ndarray
    mjdata_poses_xyzxyzw_vel_xyzxyz : jnp.ndarray
    mjmodel_geom_ids : jnp.ndarray
    mjmodel_geom_slot : jnp.ndarray
    mjmodel_geom_local_pos : jnp.ndarray
    mjmodel_geom_local_mat : jnp.ndarray

    def has_effect(self) -> bool:
        return (self.mjmodel_lids.shape[0] > 0
                or self.mjdata_qpadrs_qvadrs.shape[1] > 0)

    def run_jax(self, adapter : MjxAdapter, sim_state : SimState, sim_conf : SimConf, static_sim_conf : StaticSimConf) -> SimState:
        if not self.has_effect():
            return sim_state
        return adapter._set_link_poses(
            sim_state=sim_state,
            vec_size=static_sim_conf.vec_size,
            mjmodel_lids=self.mjmodel_lids,
            mjmodel_pose_xyz_xyzw=self.mjmodel_pose_xyz_xyzw,
            mjdata_qpadrs_qvadrs=self.mjdata_qpadrs_qvadrs,
            mjdata_poses_xyzxyzw_vel_xyzxyz=self.mjdata_poses_xyzxyzw_vel_xyzxyz,
            vec_mask_jnp=self.vec_mask,
            mjmodel_geom_ids=self.mjmodel_geom_ids,
            mjmodel_geom_slot=self.mjmodel_geom_slot,
            mjmodel_geom_local_pos=self.mjmodel_geom_local_pos,
            mjmodel_geom_local_mat=self.mjmodel_geom_local_mat,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _InternalAlterModelCommand(_InternalCommand):
    vec_mask : jnp.ndarray
    link_masses_body_ids : jnp.ndarray
    body_masses_ratio_change : jnp.ndarray
    frictions_body_ids : jnp.ndarray
    body_frictions_ratio_change : jnp.ndarray
    dof_armatures_dof_ids : jnp.ndarray
    dof_armatures_ratio_change : jnp.ndarray
    dof_dampings_dof_ids : jnp.ndarray
    dof_dampings_ratio_change : jnp.ndarray
    dof_frictionloss_dof_ids : jnp.ndarray
    dof_frictionloss_ratio_change : jnp.ndarray
    com_body_pos_ids : jnp.ndarray
    com_position_diff_xyz : jnp.ndarray
    com_body_quat_ids : jnp.ndarray
    com_quat_diff_xyzw : jnp.ndarray
    scales_body_ids : jnp.ndarray
    body_scales : jnp.ndarray

    def has_effect(self) -> bool:
        return (   self.link_masses_body_ids.shape[0] > 0
                or self.frictions_body_ids.shape[0] > 0
                or self.dof_armatures_dof_ids.shape[0] > 0
                or self.dof_dampings_dof_ids.shape[0] > 0
                or self.dof_frictionloss_dof_ids.shape[0] > 0
                or self.com_body_pos_ids.shape[0] > 0
                or self.com_body_quat_ids.shape[0] > 0
                or self.scales_body_ids.shape[0] > 0)

    def run_jax(self, adapter : MjxAdapter, sim_state : SimState, sim_conf : SimConf, static_sim_conf : StaticSimConf) -> SimState:
        if not self.has_effect():
            return sim_state
        apply_link_masses = self.link_masses_body_ids.shape[0] > 0
        apply_link_frictions = self.frictions_body_ids.shape[0] > 0
        apply_dof_armature_ratios = self.dof_armatures_dof_ids.shape[0] > 0
        apply_dof_damping_ratios = self.dof_dampings_dof_ids.shape[0] > 0
        apply_dof_frictionloss_ratios = self.dof_frictionloss_dof_ids.shape[0] > 0
        apply_com_position_diffs = self.com_body_pos_ids.shape[0] > 0
        apply_com_quatxyzw_diffs = self.com_body_quat_ids.shape[0] > 0
        apply_link_scales = self.scales_body_ids.shape[0] > 0
        mjx_model = adapter._alter_model_jax(
            mjx_model=sim_state.mjx_model,
            vec_size=static_sim_conf.vec_size,
            geom_bodyid=sim_conf.geom_bodyid,
            vec_mask=self.vec_mask,
            apply_link_masses=apply_link_masses,
            link_masses_body_ids=self.link_masses_body_ids,
            body_masses_ratio_change=self.body_masses_ratio_change,
            apply_link_frictions=apply_link_frictions,
            frictions_body_ids=self.frictions_body_ids,
            body_frictions_ratio_change=self.body_frictions_ratio_change,
            apply_dof_armature_ratios=apply_dof_armature_ratios,
            dof_armatures_dof_ids=self.dof_armatures_dof_ids,
            dof_armatures_ratio_change=self.dof_armatures_ratio_change,
            apply_dof_damping_ratios=apply_dof_damping_ratios,
            dof_dampings_dof_ids=self.dof_dampings_dof_ids,
            dof_dampings_ratio_change=self.dof_dampings_ratio_change,
            apply_dof_frictionloss_ratios=apply_dof_frictionloss_ratios,
            dof_frictionloss_dof_ids=self.dof_frictionloss_dof_ids,
            dof_frictionloss_ratio_change=self.dof_frictionloss_ratio_change,
            apply_com_position_diffs=apply_com_position_diffs,
            com_body_pos_ids=self.com_body_pos_ids,
            com_position_diff_xyz=self.com_position_diff_xyz,
            apply_com_quatxyzw_diffs=apply_com_quatxyzw_diffs,
            com_body_quat_ids=self.com_body_quat_ids,
            com_quat_diff_xyzw=self.com_quat_diff_xyzw,
            apply_link_scales=apply_link_scales,
            scales_body_ids=self.scales_body_ids,
            body_scales=self.body_scales,
            geom_axis_perm=adapter._geom_axis_perm,
            geom_rbound_is_norm=adapter._geom_rbound_is_norm,
            reset_first=True,
            original_mjx_model=adapter._original_mjx_model,
            inertial_constants=adapter._inertial_constants,
        )
        return sim_state.replace_v("mjx_model", mjx_model)


@dataclass
class SimElementsState:
    """Aggregated state of monitored sim elements, returned by MjxAdapter.get_sim_elements_state().

    All tensors are on the adapter's output torch device.
    Shapes use: V = vec_size, J = num_requested_joints, L = num_requested_links, P = num_monitored_collision_pairs.
    """
    joint_state_pveae  : th.Tensor | None 
    """(V, J, 5)  pos, vel, cmd_effort, acc, actual_effort"""
    link_state         : th.Tensor | None
    """(V, L, 13) pos_xyz, quat_xyzw, linvel_xyz, angvel_xyz"""
    link_linacc        : th.Tensor | None
    """(V, L, 3)  local linear acceleration"""
    collision_mask     : th.Tensor | None
    """(V, P)     bool, True if pair is in contact"""
    joint_stats_pvaeep  : th.Tensor | None
    """(V, 4, J, 6) step stats [min,max,avg,std] of joint quantities (reordered to position,velocity,acceleration,cmd_effort,actual_effort,cmd_power)"""
    link_stats_v       : th.Tensor | None
    """(V, 4, L, 6) step stats [min,max,avg,std] of link linear+angular velocity"""


@dataclass
class HeightfieldSensor:
    """The sensor of MjxAdapter.get_heightfield, in the "warp_camera" mode: a downward orthographic
    camera whose depth image is the terrain height. The camera pose is written per env at each read."""
    CAMERA_NAME : ClassVar[str] ="heightfield_sensor#heightfield_sensor_camera" # one '#', as all the model names
    size_xy : tuple[float,float]
    resolution_xy : tuple[int,int]
    ignored_links : tuple[tuple[str,str] | str, ...]
    camera_z : float
    """World z the camera sits at, it must be above all the terrain."""
    max_depth : float
    """Largest distance from the camera that gets measured."""
    camera_id : int = -1
    render_context : Any = None # kept alive, the pytree only refers to it
    render_context_pytree : Any = None


class MjxAdapter(BaseVecSimulationAdapter, BaseVecJointEffortAdapter):
    """ Adapter that uses Mujoco MJX as the underlying simulation engine, and provides a vectorized interface to it. 
    This is the most mature and feature-complete adapter in the ADARL suite.
    """

    @dataclass
    class DebugInfo():
        wtime_running : float = 0.0
        wtime_running_since_build : float = 0.0
        wtime_simulating : float = 0.0
        wtime_simulating_since_build : float = 0.0
        wtime_controlling : float = 0.0
        rt_factor_vec : float = 0.0
        rt_factor_single : float = 0.0
        stime_ran : float = 0.0
        stime : float = 0.0
        fps_vec : float = 0.0
        fps_single : float = 0.0
        iterations : int = 0
        run_fps_vec : float = 0.0
        avg_render_time : float = 0.0
        avg_render_update_time : float = 0.0

    def __init__(self, vec_size : int,
                        enable_rendering : bool,
                        jax_device : mjutils.jax_Device,
                        output_th_device : th.device,
                        sim_step_dt : float = 2/1024,
                        step_length_sec : float = 10/1024,
                        realtime_factor : float | None = None,
                        show_gui : bool = False,
                        gui_frequency : float = 15,
                        gui_env_index : int = 0,
                        add_ground : bool = True,
                        add_sky : bool = True,
                        add_ground_light : bool = True,
                        ground_rgba : tuple[float,float,float,float] | None = None,
                        render_znear : float | None = 0.025,
                        render_zfar : float | None = 100.0,
                        log_freq : int = -1,
                        opt_preset : Literal["fast","faster","fastest","mujoco_default","slow","slower"] | None = "fast",
                        log_folder : str = "./",
                        record_whole_joint_trajectories : bool = False,
                        log_freq_joints_trajectories : int = 1000,
                        safe_revolute_dof_armature = 0.01,
                        revolute_dof_armature_override = None,
                        revolute_dof_damping_override = None,
                        revolute_dof_frictionloss_override = None,
                        opt_override : dict[str,Any] | None = None,
                        render_backend : Literal["cpu", "warp"] = "cpu",
                        render_shadows : bool = False,
                        mjx_impl : Literal["jax","warp"] = "jax",
                        disable_builtin_actuators : bool = True,
                        geom_overrides : dict[str,Any] | None = None,
                        warp_nccdmax : int = 10,
                        warp_nconmax : int = 20,
                        warp_njmax : int = 100,
                        warp_graph_mode : Literal["WARP","WARP_STAGED","WARP_STAGED_EX"] = "WARP",
                        warp_disabled_overflow_warnings : int = 0):
        """_summary_

        Parameters
        ----------
        vec_size : int
            _description_
        enable_rendering : bool
            _description_
        jax_device : mjutils.jax_Device
            _description_
        output_th_device : th.device
            _description_
        sim_step_dt : float, optional
            _description_, by default 2/1024
        step_length_sec : float, optional
            _description_, by default 10/1024
        realtime_factor : float | None, optional
            _description_, by default None
        show_gui : bool, optional
            _description_, by default False
        gui_frequency : float, optional
            _description_, by default 15
        gui_env_index : int, optional
            _description_, by default 0
        add_ground : bool, optional
            _description_, by default True
        add_sky : bool, optional
            _description_, by default True
        add_ground_light : bool, optional
            If False the ground comes without its directional light, for scenarios that define their
            own lighting, by default True
        ground_rgba : tuple[float,float,float,float] | None, optional
            Flat color of the ground, None for the checker texture, by default None
        log_freq : int, optional
            _description_, by default -1
        opt_preset : Literal[&quot;fast&quot;,&quot;faster&quot;,&quot;fastest&quot;,&quot;mujoco_default&quot;,&quot;slow&quot;,&quot;slower&quot;] | None, optional
            _description_, by default "fast"
        log_folder : str, optional
            _description_, by default "./"
        record_whole_joint_trajectories : bool, optional
            _description_, by default False
        log_freq_joints_trajectories : int, optional
            _description_, by default 1000
        safe_revolute_dof_armature : float, optional
            _description_, by default 0.01
        revolute_dof_armature_override : float | dict | None, optional
            Float for all hinge joints, or dict per joint (key None for the default), see resolve_dof_override. By default None
        revolute_dof_damping_override : float | dict | None, optional
            Float for all hinge joints, or dict per joint (key None for the default), see resolve_dof_override. By default None
        revolute_dof_frictionloss_override : float | dict | None, optional
            Float for all hinge joints, or dict per joint (key None for the default), see resolve_dof_override. By default None
        opt_override : dict[str,Any] | None, optional
            _description_, by default None
        render_backend : Literal[&quot;cpu&quot;, &quot;warp&quot;], optional
            _description_, by default "cpu"
        render_shadows : bool, optional
            Render cast shadows with the warp backend, at a cost in rendering time, by default False
        mjx_impl : Literal[&quot;jax&quot;,&quot;warp&quot;], optional
            _description_, by default "jax"
        disable_builtin_actuators : bool, optional
            _description_, by default True
        geom_overrides : dict[str,Any] | None, optional
            _description_, by default None
        warp_njmax : int, optional
            max number of constraints, by default 100
        warp_nccdmax : int, optional
            per-world max number of mesh contacts (handled by the CCD collider), by default 10
        warp_nconmax : int, optional
            per-world max number of overall contacts, by default 20
        warp_graph_mode : Literal["WARP","WARP_STAGED","WARP_STAGED_EX"], optional
            How Warp captures its CUDA graphs. "WARP" captures a new graph for each set of buffer addresses it gets, the
            staged ones copy to and from fixed buffers so that a graph is captured once. Before mujoco 3.17 the staged
            ones render unlit images, so they cannot be used with rendering. By default "WARP"
        warp_disabled_overflow_warnings : int, optional
            Overflow warnings Warp must not print, as a bitwise or of mujoco_warp's OverflowType flags, turned into an int.
            They get removed from opt.warn_overflow. Needs a mujoco version that has it, 3.17 does. By default 0
        """
        super().__init__(vec_size=vec_size,
                         output_th_device=output_th_device)
        self._disable_builtin_actuators = disable_builtin_actuators
        self._enable_rendering = enable_rendering
        self._render_backend : Literal["cpu", "warp"] = render_backend
        self._render_shadows = render_shadows
        self._jax_device = jax_device
        self._sim_step_dt = sim_step_dt
        self._sim_step_dt_th = th.as_tensor(sim_step_dt, device=output_th_device)
        self._step_length_sec = step_length_sec
        self._simTime = th.zeros((vec_size,), dtype=th.float64) # per-env simulated time, CPU mirror of sim_state.sim_substeps
        self._env_iterations_cache : tuple[th.Tensor, jnp.ndarray] | None = None
        self._inertial_constants : InertialConstantsModel | None = None # built in build_scenario
        # link_scales alterations, set up in build_scenario
        self._geom_axis_perm : jnp.ndarray | None = None # (ngeom,3): the body axis each geom axis lies along
        self._geom_rbound_is_norm : jnp.ndarray | None = None # (ngeom,): bounding radius = |size| (boxes), else max(size)
        self._body_unscalable_reason : dict[int, str] = {}
        self._geometry_altered = False # whether alter_model ever scaled a link
        self._host_geometry : dict[str, np.ndarray] | None = None # CPU copy of the per-env geometry, None when stale
        self._delays : dict[str, DelayTiming] = {} # define_delay, fixed once startup compiles the step
        self._joint_delays : dict[tuple[str,str], str] = {} # joint -> its delay stream, see set_monitored_joints
        self._link_delays : dict[tuple[str,str], str] = {} # link -> its delay stream, see set_monitored_links
        self._camera_delays : dict[str, str] = {} # camera -> its delay stream, see set_monitored_cameras
        self._delay_members : dict[str, DelayMembers] = {} # the elements of each delay stream, resolved in startup
        self._delay_frames : dict[str, DelayFrames] = {} # the samples of each delay stream, allocated in startup
        self._delay_frames_reset_mask : jnp.ndarray | None = None # envs whose samples reset_delays has yet to drop
        self._delayed_columns_cache : dict[str, dict[str, tuple[th.Tensor, th.Tensor]]] = {} # see _delayed_columns
        self._started_up = False
        self._must_init_step = True # so that run() also works before the first step(), starting from cleared stats
        self._total_iterations = 0
        self._sim_step_count_since_build = 0
        self._add_ground = add_ground
        self._add_sky = add_sky
        self._add_ground_light = add_ground_light
        self._ground_rgba = ground_rgba
        self._render_znear = render_znear
        self._render_zfar = render_zfar
        self._log_freq = log_freq
        self._log_folder = log_folder
        self._last_log_iters = -log_freq 
        self._opt_preset = opt_preset
        self._safe_revolute_dof_armature = safe_revolute_dof_armature
        self._safe_revolute_dof_damping = 1.0
        self._safe_revolute_dof_frictionloss = 0.2
        self._revolute_dof_armature_override = revolute_dof_armature_override #0.5
        self._revolute_dof_damping_override = revolute_dof_damping_override
        self._revolute_dof_frictionloss_override = revolute_dof_frictionloss_override
        self._discardvisual = False
        self._opt_override = opt_override
        self._geom_overrides = geom_overrides
        self._mjx_impl = mjx_impl
        self._jax_float_dtype = jnp.float32
        self._out_cuda = self._out_th_device.type == "cuda"
        self._warp_nccdmax = warp_nccdmax
        self._warp_nconmax = warp_nconmax
        self._warp_njmax = warp_njmax
        self._warp_graph_mode = warp_graph_mode
        self._warp_disabled_overflow_warnings = warp_disabled_overflow_warnings
        if warp_graph_mode != "WARP" and enable_rendering and tuple(int(v) for v in mujoco.__version__.split(".")[:2]) < (3,17):
            raise ValueError(f"warp_graph_mode='{warp_graph_mode}' renders unlit images before mujoco 3.17, use 'WARP' with rendering")
        if mjx_impl == "warp" or render_backend == "warp":
            install_gc_safe_capture()
        install_fast_mjx_meta_hash()

        self._realtime_factor = realtime_factor
        self._sim_state = SimState( mjx_data=jnp.empty((0,), device = jax_device), # type: ignore
                                    mjx_model=jnp.empty((0,), device = jax_device), # type: ignore
                                    requested_qfrc_applied=jnp.empty((0,), device = jax_device),
                                    sim_time=jnp.empty((0,), device = jax_device),
                                    sim_substeps=jnp.empty((0,), dtype=jnp.int32, device = jax_device),
                                    stats_step_count=jnp.zeros((1,), device = jax_device),
                                    mon_joint_stats_arr_pvaeep=jnp.empty((self._vec_size,0,6), device = jax_device),
                                    mon_links_stats_arr_v=jnp.empty((self._vec_size,0,6), device = jax_device),
                                    mon_joint_state_pveae=jnp.empty((self._vec_size,0,5), device = jax_device),
                                    mon_link_state=jnp.empty((self._vec_size,0,13), device = jax_device),
                                    mon_link_acceleration=jnp.empty((self._vec_size,0,3), device = jax_device),
                                    mon_collision_mask=jnp.empty((self._vec_size,0), device = jax_device, dtype=jnp.bool_),
                                    impulse_startends_stime=jnp.empty((0,), device = jax_device),
                                    impulses_xfrc=jnp.empty((0,), device = jax_device))
        self._static_sim_conf = StaticSimConf(vec_size=vec_size)
        self._sim_conf = SimConf(   monitored_qpadr=jnp.empty((0,), device = jax_device),
                                    monitored_qvadr=jnp.empty((0,), device = jax_device),
                                    monitored_jids=jnp.empty((0,),  device = jax_device, dtype=jnp.int32),
                                    monitored_lids=jnp.empty((0,),  device = jax_device, dtype=jnp.int32),
                                    body_rootid=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    monitored_collision_pairs=jnp.empty((0,2), device = jax_device, dtype=jnp.int32),
                                    pair_sensor_adrs=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    geom_bodyid=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    sim_dt=jnp.array(sim_step_dt, device = self._jax_device),
                                    jnt_qposadr=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    jnt_dofadr=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    monitored_sids=jnp.empty((0,), device = jax_device, dtype=jnp.int32),
                                    site_bodyid=jnp.empty((0,), device = jax_device, dtype=jnp.int32))
        self._renderer : mujoco.Renderer | None = None
        self._check_sizes = True
        self._show_gui = show_gui
        self._gui_env_index = gui_env_index
        self._last_gui_update_wtime = 0.0
        self._gui_freq = gui_frequency
        self._prev_step_end_wtime = 0.0
        self._viewer = None
        self._warp_render_context_objs : dict[str, Any] = {}    # per-camera warp render contexts (kept alive)
        self._warp_render_context_pytrees : dict[str, Any] = {} # per-camera warp render context pytrees (render index 0)
        self._warp_render_has_rgb = False
        self._warp_render_has_depth = False
        # camera_name -> sorted list of geom groups that camera must render (None = no per-camera
        # visibility set; render everything). Populated by set_body_camera_visibility(), consumed
        # by the render / render-context init code.
        self._camera_enabled_geom_groups : dict[str, list[int]] | None = None
        self._visualize_xfrc_applied = True
        self._all_vecs = jnp.ones((vec_size,), dtype=bool, device=self._jax_device)
        self._no_vecs = jnp.zeros((vec_size,), dtype=bool, device=self._jax_device)
        self._empty_jax_arrays : dict[tuple, jnp.ndarray] = {}
        self._jax_ids_cache : collections.OrderedDict[tuple[int, bool], tuple[jax.Array, jnp.ndarray, jnp.ndarray]] = collections.OrderedDict()
        self._all_vecs_th = th.ones((vec_size,), dtype=th.bool, device=self._out_th_device)
        self._no_vecs_th = th.zeros((vec_size,), dtype=th.bool, device=self._out_th_device)
        self._all_vecs_thcpu = th.ones((vec_size,), dtype=th.bool, device="cpu")
        self._no_vecs_thcpu = th.zeros((vec_size,), dtype=th.bool, device="cpu")

        self._dbg_info = MjxAdapter.DebugInfo()

        self._mon_body_count = 0
        self._mon_site_count = 0
        self._mon_link_jax_to_user = th.empty((0,), dtype=th.long, device=self._out_th_device)
        self._scenario_built = False
        self._heightfield_sensor : HeightfieldSensor | None = None
        self._monitored_collision_pairs : list[tuple[tuple[str,str], tuple[str,str]] | tuple[str,str]] = []
        self._monitored_collision_pair_to_idx : dict[tuple[int,int], int] = {}
        self._monitored_self_collision_to_idx : dict[str, int] = {}
        self._self_collision_models : list[str] = []
        self._self_collision_excluded_pairs : list[tuple[tuple[str,str], tuple[str,str]]] = []
        self._record_joint_hist = record_whole_joint_trajectories
        ggLog.info(f"MjxAdapter initialized with record_whole_joint_trajectories={record_whole_joint_trajectories}")
        self._joints_pveae_history = []
        self._log_freq_joints_trajcetories = log_freq_joints_trajectories

    @override
    def sim_step_duration(self):
        return self._sim_step_dt_th

    def _mj_name_to_pair(self, mjid : int, objtype):
        mjname = mjutils._mj_id2name(self._mj_model, objtype, mjid)
        if mjname is None:
            if objtype == mjutils._mjtObj.mjOBJ_BODY:
                objtype_name = "body"
            elif objtype == mjutils._mjtObj.mjOBJ_JOINT:
                objtype_name = "joint"
            elif objtype == mjutils._mjtObj.mjOBJ_GEOM:
                objtype_name = "geom"
            elif objtype == mjutils._mjtObj.mjOBJ_CAMERA:
                objtype_name = "camera"
            elif objtype == mjutils._mjtObj.mjOBJ_SITE:
                objtype_name = "site"
            else:
                raise RuntimeError(f"Unsupported objtype {objtype}")
            mjname = f"unknownmodel#{objtype_name}_{mjid}"
        if mjname == "world":
            return mjname,mjname
        sep = mjname.find(model_element_separator)
        if mjname.count(model_element_separator) != 1:
            raise RuntimeError(f"Invalid mjName: must contain one and only one '{model_element_separator}' substring, but it's {mjname}")
        return mjname[:sep],mjname[sep+len(model_element_separator):]

    def _init_link_scaling(self):
        """For alter_model's link_scales: the body axis each geom axis lies along, and why bodies cannot be scaled."""
        m = self._mj_model
        axis_perm = np.tile(np.arange(3, dtype=np.int32), (m.ngeom, 1))
        geom_aligned = np.zeros((m.ngeom,), dtype=bool)
        for g in range(m.ngeom):
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            rot = np.abs(rot.reshape(3, 3))
            if np.allclose(rot, np.round(rot), atol=1e-6):
                axis_perm[g] = np.argmax(rot, axis=0) # geom axis i (column i) lies along body axis axis_perm[g, i]
                geom_aligned[g] = True
        scalable_types = (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID))
        reasons = {}
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if m.body_weldid[b] == 0:
                reasons[b] = f"body '{name}' is fixed to the world"
            elif np.any(m.body_parentid[b+1:] == b): # children always come after their parent
                reasons[b] = f"body '{name}' has child bodies, whose joints would not move with its geometry"
            else:
                for g in np.nonzero(m.geom_bodyid == b)[0]:
                    gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}"
                    if int(m.geom_type[g]) not in scalable_types:
                        reasons[b] = (f"geom '{gname}' of body '{name}' is a {mujoco.mjtGeom(int(m.geom_type[g])).name},"
                                      f" only boxes and ellipsoids can be scaled per axis")
                        break
                    if not geom_aligned[g]:
                        reasons[b] = f"geom '{gname}' of body '{name}' is not aligned with the body's axes"
                        break
        self._geom_axis_perm = jnp.array(axis_perm, device=self._jax_device)
        self._geom_rbound_is_norm = jnp.array(m.geom_type == mujoco.mjtGeom.mjGEOM_BOX, device=self._jax_device)
        self._body_unscalable_reason = reasons

    def _check_scalable_links(self, body_ids):
        reasons = [self._body_unscalable_reason[b] for b in np.asarray(body_ids).reshape(-1).tolist()
                   if b in self._body_unscalable_reason]
        if len(reasons) > 0:
            raise ValueError(f"alter_model: link_scales cannot scale these links: {'; '.join(reasons)}")

    def _sync_mj_model_geometry(self, env : int):
        """Copy env's geometry, which alter_model's link_scales alter per env, into the MjModel the CPU renderer and the
        viewer draw every env with."""
        if not self._geometry_altered:
            return
        if self._host_geometry is None:
            m = self._sim_state.mjx_model
            self._host_geometry = {name : np.asarray(getattr(m, name))
                                   for name in ("geom_size", "geom_pos", "geom_rbound", "geom_aabb")}
        for name, values in self._host_geometry.items():
            dst = getattr(self._mj_model, name)
            dst[:] = values[env].reshape(dst.shape)

    def _recompute_mjxmodel_inaxes(self, mjx_model):
        # ggLog.info(f"jax.tree.structure(mjx_model) = {jax.tree.structure(mjx_model)}")
        out_axes = jax.tree_util.tree_map(lambda l:None, mjx_model)
        out_axes = out_axes.tree_replace({"body_mass":0,
                                          "geom_friction":0,
                                          "body_ipos":0,
                                          "body_iquat":0,
                                          "dof_armature":0,
                                          "dof_frictionloss":0,
                                          "dof_damping":0,
                                          "body_pos":0,
                                          "body_quat":0,
                                          "body_inertia":0,
                                          # constants derived from the inertial parameters, recomputed by alter_model
                                          "body_invweight0":0,
                                          "dof_invweight0":0,
                                          "body_subtreemass":0,
                                          # geometry, scaled per env by alter_model's link_scales
                                          "geom_size":0,
                                          "geom_pos":0,
                                          "geom_rbound":0,
                                          "geom_aabb":0,
                                          # appearance, set per env by alter_visuals
                                          "geom_rgba":0,
                                          "geom_matid":0,
                                          "mat_rgba":0,
                                          "light_dir":0,
                                          "cam_pos":0,
                                          "cam_quat":0,
                                          **{name:0 for name in LIGHT_COLOR_FIELDS},
                                          "opt.timestep":0}) # model fields to be vmapped. Per-env timestep: run() sets it to 0 to freeze an env
        # out_axes = map_tensor_tree(mjx_model, lambda l:None)
        # out_axes = out_axes.tree_replace({"body_mass":0,
        #             "geom_friction":0,
        #             "body_ipos":0,
        #             "body_iquat":0})
        self._mjx_model_in_axes = out_axes

    def _rebuild_lower_funcs(self):
        # ggLog.info(f"Rebuilding with self._mjx_model_in_axes= {self._mjx_model_in_axes}")
        self._mjx_forward = jax.jit(jax.vmap(mjx.forward, in_axes=(self._mjx_model_in_axes, 0)))
        # self._mjx_forward_post = jax.jit(jax.vmap(_forward_post, in_axes=(self._mjx_model_in_axes, 0)))
        if self._mjx_impl == "jax":
            if self._mj_model.opt.integrator == mjutils._mjtIntegrator.mjINT_EULER:
                stepping_func = mjx_integrate_and_forward_split
            else:
                stepping_func = mjx_integrate_and_forward_full
        elif self._mjx_impl == "warp":
            stepping_func = mjx_integrate_and_forward_full
        self._mjx_integrate_and_forward = jax.jit(jax.vmap(stepping_func, in_axes=(self._mjx_model_in_axes, 0))) #, donate_argnames=["d"]) donating args make it crash
        self._mjx_ray_vec = jax.jit(jax.vmap(
                                fun=jax.vmap(mjx.ray,
                                             in_axes=(None, None, 0, 0, None)), # map over number of rays
                                in_axes=((self._mjx_model_in_axes, 0, 0, 0, None)) # map over sims and per-env rays positions/directions
                            ))

    def _init_warp_render_context(self, resolutions : dict[str, tuple[int,int]] | None = None):
        if not self._enable_rendering or self._render_backend != "warp":
            return
        missing_symbols = [
            name for name in ("create_render_context", "refit_bvh", "render", "get_rgb", "get_depth")
            if not hasattr(mjx, name)
        ]
        if missing_symbols:
            raise RuntimeError(
                f"render_backend='warp' requested, but mujoco.mjx is missing rendering symbols: {missing_symbols}"
            )

        # One render context per monitored camera: a warp context bakes a single enabled_geom_groups
        # (and the current geom_group) into its BVH at creation, so per-camera visibility
        # (set_body_camera_visibility) needs a context per camera. Each context has exactly that one
        # camera active, so the camera's render index within it is always 0.
        self._warp_render_context_objs = {}
        self._warp_render_context_pytrees = {}
        for cam in self._monitored_cameras:
            cid = self._cname2cid[cam]
            cam_active = [ci == cid for ci in range(self._mj_model.ncam)]
            cam_res_wh = [(self._camera_sizes_hw[cam][1], self._camera_sizes_hw[cam][0])]
            enabled_groups = (list(self._camera_enabled_geom_groups.get(cam, [0, 1, 2]))
                              if self._camera_enabled_geom_groups is not None else [0, 1, 2])
            ctx = mjx.create_render_context(
                self._mj_model,
                nworld=self._vec_size,
                cam_res=cam_res_wh,
                render_rgb=True,
                render_depth=True,
                cam_active=cam_active,
                enabled_geom_groups=enabled_groups,
                use_shadows=self._render_shadows,
            )
            self._warp_render_context_objs[cam] = ctx
            self._warp_render_context_pytrees[cam] = ctx.pytree()
            ggLog.info(f"Warp render context for camera '{cam}' initialized with enabled_geom_groups={enabled_groups}, res={cam_res_wh}")
        self._warp_render_has_rgb = True
        self._warp_render_has_depth = True

    @staticmethod
    @partial(jax.vmap, in_axes=(None, None, 0))
    def _vec_get_rgb(render_context, cidx, pixels):
        return mjx.get_rgb(render_context, cidx, pixels)

    @staticmethod
    @partial(jax.vmap, in_axes=(None, None, 0))
    def _vec_get_depth(render_context, cidx, pixels, max_depth = 10.0):
        return mjx.get_depth(render_context, cidx, pixels, max_depth)*max_depth

    @staticmethod
    def _arrived_slot(frames : DelayFrames, sim_substeps : jnp.ndarray) -> jnp.ndarray:
        """The slot of the newest sample of a delay stream that has arrived, in each env."""
        arrived = frames.available_substep <= sim_substeps[None, :]
        return jnp.argmax(jnp.where(arrived, frames.capture_substep, -1), axis=0)

    @staticmethod
    @partial(jit_th_synced)
    def _delay_frame_data_jax(frames : DelayFrames, mjx_data : mjx.Data, sim_substeps : jnp.ndarray) -> tuple[mjx.Data, jnp.ndarray]:
        """The data to render the newest sample that has arrived in each env, and the substep it was captured at."""
        slot = MjxAdapter._arrived_slot(frames, sim_substeps)
        envs = jnp.arange(slot.shape[0])
        data = mjx_data.tree_replace({path : buffer[slot, envs] for path, buffer in frames.render_fields.items()})
        return data, frames.capture_substep[slot, envs]

    @staticmethod
    @partial(jit_th_synced)
    def _delayed_states_jax(frames : DelayFrames, sim_substeps : jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """The joint states and the link states of the newest sample that has arrived in each env."""
        slot = MjxAdapter._arrived_slot(frames, sim_substeps)
        envs = jnp.arange(slot.shape[0])
        return frames.joint_state_pveae[slot, envs], frames.link_state[slot, envs]

    @staticmethod
    @partial(jit_th_synced, static_argnames=["render_context","cam_indexes","want_rgb","want_depth"])
    def _render_warp_rgbd_jax(sim_state : SimState, render_context : Any, cam_indexes : tuple[int],
                              want_rgb : bool = True, want_depth : bool = False):
        """Render rgb and/or depth in a single pass.

        mjx.render() computes both the color and the depth buffer, so asking for them with two
        separate calls repeats the bvh refit and the rasterization for nothing.
        """
        if render_context is None:
            raise RuntimeError("Warp render context not initialized")
        mjx_data = mjx.refit_bvh(sim_state.mjx_model, sim_state.mjx_data, render_context)
        rgb_data, depth_data = mjx.render(sim_state.mjx_model, mjx_data, render_context)[:2]
        rgbs = [MjxAdapter._vec_get_rgb(render_context, cidx, rgb_data)
                for cidx in cam_indexes] if want_rgb else []
        depths = [MjxAdapter._vec_get_depth(render_context, cidx, depth_data)
                  for cidx in cam_indexes] if want_depth else []
        return rgbs, depths

    def _aggregate_models(self, models, log_folder):
        """Aggregate models into a single MuJoCo model. Override in subclasses to modify the model before compilation."""
        # Build post-attach body-name pairs for contact sensors. Sensors are warp-only;
        # the JAX backend keeps reading mjx_data.contact, so no sensors get injected for it.
        def _to_body_name(p):
            if p == ("world", "world"):
                return "world"
            return p[0] + model_element_separator + p[1]
        contact_pairs : list[tuple[str, str] | str] | None = None
        if self._mjx_impl == "warp" and len(self._monitored_collision_pairs) > 0:
            # A model's contacts with itself are one sensor on its whole subtree, given by the model name
            contact_pairs = [a if _is_self_collision_pair((a, b)) else (_to_body_name(a), _to_body_name(b))
                             for a, b in self._monitored_collision_pairs]
        elif any(_is_self_collision_pair(p) for p in self._monitored_collision_pairs):
            raise NotImplementedError(f"Monitoring a model's contacts with itself needs mjx_impl='warp', "
                                      f"got '{self._mjx_impl}'")
        excluded_body_pairs = [(_to_body_name(a), _to_body_name(b)) for a, b in self._self_collision_excluded_pairs]
        orthographic_camera = None
        if self._heightfield_sensor is not None:
            orthographic_camera = (HeightfieldSensor.CAMERA_NAME,
                                   self._heightfield_sensor.size_xy[1],
                                   self._heightfield_sensor.resolution_xy)
        return aggregate_models(models,
                                add_ground=self._add_ground,
                                add_sky=self._add_sky,
                                add_ground_light=self._add_ground_light,
                                ground_rgba=self._ground_rgba,
                                render_znear=self._render_znear,
                                render_zfar=self._render_zfar,
                                uneven_ground=self._uneven_ground,
                                discardvisual=self._discardvisual,
                                log_folder=log_folder,
                                geom_overrides=self._geom_overrides,
                                contact_pairs=contact_pairs,
                                excluded_body_pairs=excluded_body_pairs,
                                opt_preset=self._opt_preset,
                                opt_overrides=self._opt_override,
                                revolute_dof_armature_override=self._revolute_dof_armature_override,
                                revolute_dof_damping_override=self._revolute_dof_damping_override,
                                revolute_dof_frictionloss_override=self._revolute_dof_frictionloss_override,
                                safe_revolute_dof_armature=self._safe_revolute_dof_armature,
                                safe_revolute_dof_damping=self._safe_revolute_dof_damping,
                                safe_revolute_dof_frictionloss=self._safe_revolute_dof_frictionloss,
                                orthographic_camera=orthographic_camera)

    @override
    def build_scenario(self, models : list[ModelSpawnDef],
                       default_link_group_collisions : list[tuple[tuple[str,str] | str, list[tuple[str,str] | str]]] | None = None,
                       add_ground : bool | None = None):
        """Build and setup the environment scenario. Should be called by the environment before startup()."""
        if add_ground is not None:
            self._add_ground = add_ground
        ggLog.info(f"MjxAdapter building scenario")
        scenario_logs_folder = self._log_folder+"/MjxAdapter/scenario_logs"
        # jax.profiler.start_server(9999)
        self._uneven_ground = False
        self._mj_model, big_speck = self._aggregate_models(models, scenario_logs_folder)
        self._mj_model.opt.timestep = self._sim_step_dt
        if self._disable_builtin_actuators:
            self._mj_model.opt.disableactuator = -1 # disable all built-in actuators, we will apply forces/torques directly to the joints in the control step
            # MJX and warp actually seem to ignore disableactuator, so we also set the corresponding disable flag to be sure:
            self._mj_model.opt.disableflags |= mjutils._mjtDisableBit.mjDSBL_ACTUATION
        
        os.makedirs(scenario_logs_folder, exist_ok=True)
        with open(scenario_logs_folder+"/mujoco_opt.txt", "w") as text_file:
            text_file.write(str(self._mj_model.opt))

        self._jid2jname : dict[int, tuple[str,str]] = {jid:self._mj_name_to_pair(jid, mjutils._mjtObj.mjOBJ_JOINT)
                           for jid in range(self._mj_model.njnt)}
        self._jname2jid = {jn:jid for jid,jn in self._jid2jname.items()}
        self._lid2lname : dict[int, tuple[str,str]] = {lid:self._mj_name_to_pair(lid, mjutils._mjtObj.mjOBJ_BODY)
                           for lid in range(self._mj_model.nbody)}
        self._lname2lid = {ln:lid for lid,ln in self._lid2lname.items()}
        # Sites are exposed as links with IDs offset by nbody
        self._nbody = self._mj_model.nbody
        self._sid2sname : dict[int, tuple[str,str]] = {sid:self._mj_name_to_pair(sid, mjutils._mjtObj.mjOBJ_SITE)
                           for sid in range(self._mj_model.nsite)}
        self._sname2sid = {sn:sid for sid,sn in self._sid2sname.items()}
        # Merge sites into the link namespace (site unified lid = nbody + sid)
        for sid, sname in self._sid2sname.items():
            if sname in self._lname2lid:
                ggLog.warn(f"Site name {sname} collides with an existing body name, skipping site. "
                           f"Rename the site in the MJCF to make it addressable as a link.")
                continue
            unified_lid = self._nbody + sid
            self._lid2lname[unified_lid] = sname
            self._lname2lid[sname] = unified_lid
        self._cid2cname : dict[int, str] = {cid:self._mj_name_to_pair(cid, mjutils._mjtObj.mjOBJ_CAMERA)[1]
                           for cid in range(self._mj_model.ncam)}
        self._cname2cid = {cn:cid for cid,cn in self._cid2cname.items()}

        # Caches of name-derived, device-resident address arrays for state-setting commands.
        # Keyed by the (normalized) joint/link name tuple; the model and device are frozen
        # after build, so entries never need invalidation (a rebuild rebuilds these too).
        self._joint_addr_cache : dict[tuple[tuple[str,str], ...], jnp.ndarray] = {}
        self._link_addr_cache : dict[tuple[tuple[str,str], ...],
                                     tuple[jnp.ndarray, th.Tensor, th.Tensor, jnp.ndarray]] = {}

        # Resolve buffered monitored collision pairs once lname2lid is available.
        # The JAX backend uses the (P,2) body-id array; the warp backend uses the
        # sensor adrs recovered from the __pair_<i>__ sensors injected at compile time.
        if len(self._monitored_collision_pairs) > 0:
            # A model's contacts with itself have no body pair: they only exist as a warp sensor (see _aggregate_models)
            lid_pairs = [ (-1, -1) if _is_self_collision_pair((la, lb)) else (self._lname2lid[la], self._lname2lid[lb])
                          for la,lb in self._monitored_collision_pairs]
            self._monitored_collision_pair_to_idx = {}
            self._monitored_self_collision_to_idx = {}
            for idx, ((la, lb), (a, b)) in enumerate(zip(self._monitored_collision_pairs, lid_pairs)):
                if _is_self_collision_pair((la, lb)):
                    self._monitored_self_collision_to_idx[la] = idx
                    continue
                self._monitored_collision_pair_to_idx[(a, b)] = idx
                self._monitored_collision_pair_to_idx[(b, a)] = idx
            self._sim_conf.monitored_collision_pairs = jnp.array(lid_pairs, device=self._jax_device, dtype=jnp.int32)
            if self._mjx_impl == "warp":
                pair_adrs = []
                for i in range(len(self._monitored_collision_pairs)):
                    sname = f"__pair_{i}__"
                    sid = mjutils._mj_name2id(self._mj_model, mjutils._mjtObj.mjOBJ_SENSOR, sname)
                    if sid < 0:
                        raise RuntimeError(f"Internal error: contact sensor '{sname}' missing after compile")
                    pair_adrs.append(int(self._mj_model.sensor_adr[sid]))
                self._sim_conf.pair_sensor_adrs = jnp.array(pair_adrs, device=self._jax_device, dtype=jnp.int32)

        if default_link_group_collisions is not None or len(self._self_collision_models) > 0:
            # the size of some internal fields in mjx_data (e.g. nefc) are determined by the number of possible collisions
            # So it may be necessary to set the collisions masks before creatign mjx_data
            geom_contype, geom_conaffinity, body_contype, body_conaffinity = self._compute_collision_masks(
                                                                                default_link_group_collisions or [])
            self._mj_model.geom_contype = geom_contype
            self._mj_model.geom_conaffinity = geom_conaffinity
            self._mj_model.body_contype = body_contype
            self._mj_model.body_conaffinity = body_conaffinity

        print_mj_model(self._mj_model, full_dump=True, file=scenario_logs_folder+"/mj_model_full.txt")

        self._mj_data = mjutils.MjData(self._mj_model)
        mjutils._mj_resetData(self._mj_model, self._mj_data)

        if self._mjx_impl == "warp":
            import mujoco.mjx.warp as mjxw
            mjx_model = mjx.put_model(self._mj_model, device = self._jax_device, impl=self._mjx_impl,
                                      graph_mode=getattr(mjxw.types.GraphMode, self._warp_graph_mode))
            if self._warp_disabled_overflow_warnings != 0:
                if not hasattr(mjx_model.opt._impl, "warn_overflow"):
                    raise ValueError(f"mujoco {mujoco.__version__} has no opt.warn_overflow, it needs a newer version")
                warn_overflow = int(mjx_model.opt._impl.warn_overflow) & ~self._warp_disabled_overflow_warnings
                mjx_model = mjx_model.tree_replace({"opt._impl.warn_overflow" : warn_overflow})
        else:
            mjx_model = mjx.put_model(self._mj_model, device = self._jax_device, impl=self._mjx_impl)
        try:
            # To recompute the constraint inverse weights when alter_model changes the inertial parameters
            self._inertial_constants = build_inertial_constants_model(big_speck, self._mj_model, self._jax_device)
        except Exception as e:
            self._inertial_constants = None
            ggLog.warn(f"MjxAdapter: could not build the model to recompute body/dof_invweight0 ({type(e).__name__}: {e}). "
                       f"alter_model will leave them at their nominal values, so the constraints of bodies whose "
                       f"mass, inertia, armature or COM are altered will be softer or stiffer than intended.")
        self._init_link_scaling()
        self._body_rootid = jax.device_put(self._mj_model.body_rootid, device=self._jax_device) # maps bodies to their root body
        self._sim_conf.body_rootid = self._body_rootid
        self._sim_conf.site_bodyid = jax.device_put(jnp.array(self._mj_model.site_bodyid, dtype=jnp.int32), device=self._jax_device)
        # mjx_model.opt.timestep.at[:].set(self._sim_step_dt)
        import operator
        model_nbytes = jax.tree_util.tree_map(lambda x: x.nbytes, mjx_model)
        single_mjmodel_nbytes = jax.tree.reduce(operator.add, model_nbytes)
        self._recompute_mjxmodel_inaxes(mjx_model)
        mjx_model = jax.vmap(lambda: mjx_model, in_axes=None, axis_size=self._vec_size, out_axes=self._mjx_model_in_axes)()
        # mjx_model = jax.vmap(lambda: mjx_model, axis_size=self._vec_size, in_axes=None)()
        model_nbytes = jax.tree_util.tree_map(lambda x: x.nbytes, mjx_model)
        vec_mjmodel_nbytes = jax.tree.reduce(operator.add, model_nbytes)
        
        self._geom_bodyid_jax = jnp.array(mjx_model.geom_bodyid, device = self._jax_device) # for some reason it's a numpy array, so I cannot use it properly in jit
        self._sim_conf.geom_bodyid = self._geom_bodyid_jax
        self._sim_conf.jnt_qposadr = jnp.array(mjx_model.jnt_qposadr, device = self._jax_device, dtype=jnp.int32) # for some reason it's a numpy array, so I cannot use it properly in jit
        self._sim_conf.jnt_dofadr = jnp.array(mjx_model.jnt_dofadr, device = self._jax_device, dtype=jnp.int32) # for some reason it's a numpy array, so I cannot use it properly in jit

        if self._mjx_impl == "warp":
            mjx_data = put_data(self._mj_model, self._mj_data, device = self._jax_device, impl=self._mjx_impl,
                                    naconmax = self._vec_size*self._warp_nconmax, njmax = self._warp_njmax, naccdmax = self._vec_size*self._warp_nccdmax)
        else:
            mjx_data = mjx.put_data(self._mj_model, self._mj_data, device = self._jax_device, impl=self._mjx_impl)
        data_nbytes = jax.tree_util.tree_map(lambda x: x.nbytes, mjx_data)
        single_mjdata_nbytes = jax.tree.reduce(operator.add, data_nbytes)
        mjx_data = jax.vmap(lambda: mjx_data, axis_size=self._vec_size)()
        data_nbytes = jax.tree_util.tree_map(lambda x: x.nbytes, mjx_data)
        vec_mjdata_nbytes = jax.tree.reduce(operator.add, data_nbytes)

        ggLog.info(f"mjx_data size = {single_mjdata_nbytes} bytes")
        ggLog.info(f"vectorized ({self._vec_size}) mjx_data size = {vec_mjdata_nbytes/1024**2} MB")
        ggLog.info(f"mjx_model size = {single_mjmodel_nbytes} bytes")
        ggLog.info(f"vectorized ({self._vec_size}) mjx_model size = {vec_mjmodel_nbytes/1024**2} MB")
        log_largest_dataclass_fields(mjx_model, f"vectorized mjx_model (vec_size={self._vec_size})")
        log_largest_dataclass_fields(mjx_data, f"vectorized mjx_data (vec_size={self._vec_size})")

        # mjx_data = jax.vmap(lambda _, x: x, in_axes=(0, None))(jnp.arange(self._vec_size), mjx_data)
        # ggLog.info(f"mjx_data.qpos.shape = {mjx_data.qpos.shape}")
        # ggLog.info(f"mjx_data.qLD.shape = {mjx_data.qLD.shape}")
        # ggLog.info(f"mj_data.qLD.shape = {self._mj_data.qLD.shape}")
        # ggLog.info(f"mjx_model.nM = {mjx_model.nM}")
        # ggLog.info(f"self._mj_model.nM = {self._mj_model.nM}")
        # mujoco.mj_forward(self._mj_model, self._mj_data) # Compute all fields

        self._original_mjx_data = copy.deepcopy(mjx_data)
        self._original_mjx_model = copy.deepcopy(mjx_model)
        self._original_mj_data = copy.deepcopy(self._mj_data)
        self._original_mj_model = copy.deepcopy(self._mj_model)

        # _ = self._mjx_step(mjx_model, copy.deepcopy(mjx_data)) # trigger jit compile
        self._rebuild_lower_funcs()
        
        requested_qfrc_applied = jnp.copy(mjx_data.qfrc_applied)
        sim_substeps = jnp.zeros((self._vec_size,), jnp.int32, device=self._jax_device)
        sim_time = jnp.zeros((self._vec_size,), jnp.float32, device=self._jax_device)
        self._sim_state = self._sim_state.replace_d({   "mjx_data":mjx_data,
                                                        "mjx_model":mjx_model,
                                                        "requested_qfrc_applied":requested_qfrc_applied,
                                                        "sim_time":sim_time,
                                                        "sim_substeps":sim_substeps,
                                                        "impulses_xfrc" : jnp.zeros_like(mjx_data.xfrc_applied),
                                                        "impulse_startends_stime" : jnp.full(shape=(self._vec_size, mjx_model.nbody, 2), fill_value=-1.0, dtype=jnp.float32) })
        
        # self._check_model_inaxes()        
        # ggLog.info(f"compiled")
        # self._check_model_inaxes()        
        
        self.set_monitored_joints([])
        self.set_monitored_links([])
        self._sim_state = self._reset_monitored_data_and_stats(self._sim_state, self._sim_conf)

        if self._show_gui:
            self._viewer_mj_data : mjutils.MjData = mjx.get_data(self._mj_model, jax.tree_util.tree_map(lambda l: l[self._gui_env_index], self._sim_state.mjx_data))
            mjx.get_data_into(self._viewer_mj_data,self._mj_model, jax.tree_util.tree_map(lambda l: l[self._gui_env_index], self._sim_state.mjx_data))
            self._viewer = mujoco.viewer.launch_passive(self._mj_model, self._viewer_mj_data)

        self._camera_sizes_hw_by_id : dict[int,tuple[int,int]] = {cid:(self._mj_model.cam_resolution[cid][1],self._mj_model.cam_resolution[cid][0]) for cid in self._cid2cname}
        self._camera_sizes_hw :dict[str,tuple[int,int]] = {self._cid2cname[cid]:hw for cid, hw in self._camera_sizes_hw_by_id.items()}

        self._lid2geoms : dict[int,jnp.ndarray] = {}
        all_links = list(self._lname2lid.keys())
        for lname in all_links:
            body_id = self._lname2lid[lname]
            if body_id >= self._nbody:
                continue  # sites have no geoms
            self._lid2geoms[body_id] = self._sim_state.mjx_model.body_geomadr[body_id:body_id+self._sim_state.mjx_model.body_geomnum[body_id]]
        self._is_geom_visual = jnp.logical_and(self._mj_model.geom_contype==0, self._mj_model.geom_conaffinity==0)


        ggLog.info(f"MJXAdapter: links  lname2lid = {pprint.pformat(self._lname2lid)}")
        ggLog.info(f"MJXAdapter: joints jname2jid = {pprint.pformat(self._jname2jid)}")
        ggLog.info(f"MJXAdapter: {self._mj_model.ncam} cameras cname2cid = {pprint.pformat(self._cname2cid)}")

        ggLog.info(f"MJXAdapter: Joint limits:\n"+("\n".join([f" - {jn}: {r}" for jn,r in {jname:self._mj_model.jnt_range[jid] for jid,jname in self._jid2jname.items()}.items()])))
        ggLog.info(f"MJXAdapter: Joint child bodies:\n"+("\n".join([f" - {jn}: {r}" for jn,r in {jname:self._mj_model.jnt_bodyid[jid] for jid,jname in self._jid2jname.items()}.items()])))
        ggLog.info(f"MJXAdapter: dof armatures:{self._mj_model.dof_armature}")
        
        ggLog.info(f"MJXAdapter: Bodies parentid:\n"+("\n".join([f" - body_parentid[{lid}({self._lid2lname[lid]})]= {self._mj_model.body_parentid[lid]}" for lid in self._lid2lname.keys() if lid < self._nbody])))
        ggLog.info(f"MJXAdapter: Bodies jnt_num:\n"+("\n".join([f" - body_jntnum[{lid}({self._lid2lname[lid]})]= {self._mj_model.body_jntnum[lid]}" for lid in self._lid2lname.keys() if lid < self._nbody])))
        
        # print(f"got cam resolutions {self._camera_sizes}")
        # self._check_model_inaxes()        
        # ggLog.info(f"self._sim_state.mj_model.nconmax = {self._mj_model.nconmax}")
        # ggLog.info(f"self._sim_state.mjx_model.nconmax = {self._sim_state.mjx_model.nconmax}")
        # ggLog.info(f"self._sim_state.mjx_data.contact.geom.shape = {self._sim_state.mjx_data.contact.geom.shape}")

        self._scenario_built = True

    def _init_renderers(self):
        if self._enable_rendering:
            cam_details = {}
            for cid, cname in self._cid2cname.items():
                cam_details[cname] = {
                    "resolution": self._camera_sizes_hw_by_id[cid],
                    "fovy": self._mj_model.cam_fovy[cid],
                    "projection": self._mj_model.cam_projection[cid],
                    "intrinsic": self._mj_model.cam_intrinsic[cid],
                    "cam_sensorsize": self._mj_model.cam_sensorsize[cid],
                }
            ggLog.info(f"Initializing renderers for backend '{self._render_backend}'\n"
                       f"Detected cameras:\n{pprint.pformat(cam_details)}\n"
                       f"Monitored cameras: {self._monitored_cameras}\n")
            if self._render_backend == "cpu":
                def make_renderer(h,w):
                    ggLog.info(f"Making CPU renderer for size {h}x{w} MUJOCO_GL='{os.environ['MUJOCO_GL']}' MUJOCO_EGL_DEVICE_ID='{os.environ.get('MUJOCO_EGL_DEVICE_ID', None)}' (set this to select manually the device)")
                    # If you are having issues with the renderer trying to use a card that it cannot access 
                    # (e.g. an integrated GPU without proper permissions), you can try somthing like this:
                    # sudo setfacl -m u:crizz:rw /dev/dri/renderD128
                    # To be sure what exact device path to use you can navigate the folders
                    # Otherwise you can alsoe set MUJOCO_EGL_DEVICE_ID to force egl to use a certain device
                    # You can see the egl devices with eglinfo -B
                    # If things get stuck you may need : apt-get install -y   libegl1-mesa-dev libgl1-mesa-dri mesa-utils mesa-utils-bin
                    return mujoco.Renderer(self._mj_model,height=h,width=w)
                self._render_scene_option = mjutils._MjvOption()
                # self._render_scene_option.flags[mjutils._mjtVisFlag.mjVIS_CONTACTPOINT] = 1
                # self._render_scene_option.flags[mujoco.mjtVisFlag.mjVIS_COM] = 1
                # self._render_scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
                self._renderers : dict[tuple[int,int],mujoco.Renderer]= {resolution:make_renderer(resolution[0],resolution[1])
                                for resolution in set(self._camera_sizes_hw.values())}
                self._renderers_mj_datas : list[mjutils.MjData] = [copy.deepcopy(self._mj_data) for _ in range(self.vec_size())]
            elif self._render_backend == "warp":
                self._renderers = {}
                self._renderers_mj_datas = []
                self._init_warp_render_context()
            else:
                raise RuntimeError(f"Unknown render backend '{self._render_backend}'")
        else:
            self._renderers = {}
        self._precompute_depth_cam_params()
        self._init_heightfield_sensor()


    def startup(self):
        self._init_renderers()
        ggLog.info(f"Compiling mjx.forward....")
        data = self._mjx_forward(self._sim_state.mjx_model, self._sim_state.mjx_data)
        ggLog.info(f"Compiled forward.")
        self._sim_state = self._sim_state.replace_v("mjx_data", data) # compute initial mjData
        ggLog.info(f"Compiling mjx_integrate_and_forward....")
        _ = self._mjx_integrate_and_forward(self._sim_state.mjx_model, copy.deepcopy(self._sim_state.mjx_data)) # trigger jit compile
        ggLog.info(f"Compiled.")
        self._forward_needed = True
        self._init_delay_frames()
        self._started_up = True

    @override
    def define_delay(self, name : str,
                           fps : float,
                           latency : DistributionDef = 0.0,
                           latency_offset : DistributionDef = 0.0,
                           in_order : bool = True,
                           seed : int = 0):
        """Define a delay stream, which samples the joints, links and cameras assigned to it (the delays of
        set_monitored_joints, set_monitored_links and set_monitored_cameras) at a rate of its own, each sample arriving
        after a latency, as from a real sensor. With use_delayed, getJointsState, getExtendedJointsState,
        getLinksState, getLinksPose and get_camera_images return for these elements the newest sample that has arrived
        instead of the current state. The elements of the same stream share their samples: they are what those elements
        were at the same instant, and they arrive together.

        The stream samples every 1/fps seconds, rounded to whole substeps, at a phase of its own in each env.
        Each sample arrives after a latency drawn from `latency` for that sample and env, plus the `latency_offset` its
        env drew when its samples were last reset. The sum is rounded to whole substeps and is never less than zero.
        A camera renders a sample from where the geoms, cameras and lights were, and Renderings.times reports when it
        was captured: the model is the current one, so alter_model and alter_visuals changes show at once.

        After resetWorld, and in the envs passed to reset_delays, the samples taken so far are dropped and the state at
        the reset becomes a sample that has already arrived. Setting the state of joints or links does not drop
        samples, as environments also move links during an episode (e.g. markers): call reset_delays when an episode
        starts.

        Must be called after build_scenario and before startup. A stream with cameras needs the warp render backend.

        Parameters
        ----------
        name : str
            Name of the stream, which the delays of set_monitored_* refer to. Defining it again replaces it.
        fps : float
            Sampling rate of the stream, at most one sample per substep.
        latency : DistributionDef
            Time from the capture of a sample to its arrival, in seconds: a constant, or a ("uniform", (low, high)),
            ("loguniform", (low, high)) or ("normal", (mean, std[, clamp_width])) distribution. The normal one is
            clamped at clamp_width standard deviations, 5 by default, as in sample_distr. Its draws can reach below
            zero, where the latency of a sample is clipped, as long as its mean plus the lowest latency_offset does not.
        latency_offset : DistributionDef
            Seconds added to the latency of every sample of an env, a distribution as `latency`. Each env draws its own
            when its samples are reset (resetWorld, reset_delays), so once per episode. With a zero-mean normal
            `latency` it is the mean latency of the episode, and `latency` the spread of the samples around it.
        in_order : bool
            If True a sample never arrives before the one taken before it, as through a single pipeline: it waits
            for the previous one. If False a sample can overtake the previous one, which is then never returned.
        seed : int
            Seed of the latency and phase draws of this stream.
        """
        if not self._scenario_built:
            raise RuntimeError("define_delay must be called after build_scenario")
        if self._started_up:
            raise RuntimeError("define_delay must be called before startup, which compiles the simulation step")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        latency_type, params, low, high = _parse_latency_distr("latency", latency)
        offset_type, offset_params, offset_low, offset_high = _parse_latency_distr("latency_offset", latency_offset)
        if low + offset_low < 0:
            raise ValueError(f"The latency must not be negative: only the draws of a normal distribution can reach below "
                             f"zero, not its mean. Got latency={latency}, latency_offset={latency_offset}")
        timing = DelayTiming(period_substeps = max(1, round(1/(fps*self._sim_step_dt))),
                             latency_type = latency_type, # type: ignore
                             latency_params = params,
                             latency_offset_type = offset_type, # type: ignore
                             latency_offset_params = offset_params,
                             max_latency_substeps = round((high + offset_high)/self._sim_step_dt),
                             in_order = in_order,
                             seed = seed)
        self._delays[name] = timing
        ggLog.info(f"Delay '{name}' samples every {timing.period_substeps} substeps "
                   f"({1/(timing.period_substeps*self._sim_step_dt):.2f} Hz), latency {latency_type}{params} "
                   f"plus a per-reset offset {offset_type}{offset_params}, "
                   f"up to {timing.max_latency_substeps} substeps, {timing.slots} samples kept per env")

    def _assign_delays(self, element_delays : dict, delays : Mapping[Any, str | None], known : Mapping, kind : str):
        """Record in element_delays the delay stream of each element of delays, or remove it where it is None."""
        if self._started_up:
            raise RuntimeError(f"The delays of the {kind}s must be assigned before startup, which allocates their samples")
        unknown = [element for element in delays if element not in known]
        if unknown:
            raise ValueError(f"Unknown {kind}s {unknown}, cannot assign them a delay")
        for element, delay_name in delays.items():
            if delay_name is None:
                element_delays.pop(element, None)
            else:
                element_delays[element] = delay_name

    @override
    def reset_delays(self, vec_mask : th.Tensor | None = None):
        """Drop the samples the delay streams (define_delay) have taken so far, in the envs of vec_mask (all if None).
        The state these envs are next simulated or read from becomes a sample that has already arrived, so the first
        delayed values of an episode show its start and not the end of the previous one. These envs also draw their
        latency_offset again."""
        if len(self._delays) == 0:
            return
        mask = jnp.array(self._vec_mask_to_jax(vec_mask), copy=True) # the caller may change its mask before the reset
        if self._delay_frames_reset_mask is not None:
            mask = jnp.logical_or(mask, self._delay_frames_reset_mask)
        self._delay_frames_reset_mask = mask

    def _init_delay_frames(self):
        """Resolve the elements of the delay streams and allocate their samples, all to be reset at the first
        forwarded state."""
        self._delay_members = {}
        self._delay_frames = {}
        self._delayed_columns_cache = {}
        assigned = set(self._joint_delays.values()) | set(self._link_delays.values()) | set(self._camera_delays.values())
        undefined = sorted(assigned - set(self._delays.keys()))
        if undefined:
            raise RuntimeError(f"Delays {undefined} are assigned to some elements but never defined with define_delay")
        unmonitored_cameras = [cam for cam in self._camera_delays if cam not in self._monitored_cameras]
        if unmonitored_cameras:
            raise RuntimeError(f"Cameras {unmonitored_cameras} have a delay but are not monitored, "
                               f"monitored cameras are {self._monitored_cameras}")
        data = self._sim_state.mjx_data
        top_fields = {f.name for f in dataclasses.fields(data)}
        impl = getattr(data, "_impl", None)
        impl_fields = {f.name for f in dataclasses.fields(impl)} if dataclasses.is_dataclass(impl) else set()
        render_paths = tuple(name if name in top_fields else "_impl."+name
                             for name in CAMERA_FRAME_FIELDS if name in top_fields or name in impl_fields)
        def ids(values : list[int]) -> jnp.ndarray:
            return jnp.array(values, dtype=jnp.int32, device=self._jax_device)
        def full(shape, dtype, value):
            return jnp.full(shape, value, dtype=dtype, device=self._jax_device)
        for name, timing in self._delays.items():
            joints = tuple(j for j, d in self._joint_delays.items() if d == name)
            links = [l for l, d in self._link_delays.items() if d == name]
            cameras = tuple(c for c, d in self._camera_delays.items() if d == name)
            if not (joints or links or cameras):
                ggLog.warn(f"Delay '{name}' has no joints, links or cameras assigned: it takes no samples")
                continue
            if cameras and (not self._enable_rendering or self._render_backend != "warp"):
                raise NotImplementedError(f"Delay '{name}' has the cameras {list(cameras)}, which need rendering with the "
                                          f"warp render backend, got enable_rendering={self._enable_rendering}, "
                                          f"render_backend='{self._render_backend}'")
            body_links = [l for l in links if self._lname2lid[l] < self._nbody]
            site_links = [l for l in links if self._lname2lid[l] >= self._nbody]
            jids = ids([self._jname2jid[j] for j in joints])
            members = DelayMembers(joints = joints,
                                   links = tuple(body_links + site_links),
                                   cameras = cameras,
                                   qpadr = self._sim_conf.jnt_qposadr[jids],
                                   qvadr = self._sim_conf.jnt_dofadr[jids],
                                   body_ids = ids([self._lname2lid[l] for l in body_links]),
                                   site_ids = ids([self._lname2lid[l] - self._nbody for l in site_links]),
                                   render_paths = render_paths if cameras else ())
            self._delay_members[name] = members
            self._delay_frames[name] = DelayFrames(
                render_fields = {path : jnp.zeros((timing.slots,)+_get_data_path(data, path).shape,
                                                  dtype=_get_data_path(data, path).dtype, device=self._jax_device)
                                 for path in members.render_paths},
                joint_state_pveae = full((timing.slots, self._vec_size, len(members.joints), 5), self._jax_float_dtype, 0.0),
                link_state = full((timing.slots, self._vec_size, len(members.links), 13), self._jax_float_dtype, 0.0),
                capture_substep = full((timing.slots, self._vec_size), jnp.int32, 0),
                available_substep = full((timing.slots, self._vec_size), jnp.int32, _NEVER_SUBSTEP),
                next_slot = full((self._vec_size,), jnp.int32, 0),
                next_capture_substep = full((self._vec_size,), jnp.int32, 0),
                last_available_substep = full((self._vec_size,), jnp.int32, 0),
                latency_offset = full((self._vec_size,), jnp.float32, 0.0),
                rng_key = jax.device_put(jax.random.PRNGKey(timing.seed), self._jax_device))
            ggLog.info(f"Delay '{name}' samples the joints {list(members.joints)}, the links {list(members.links)} and "
                       f"the cameras {list(members.cameras)}")
        self._delay_frames_reset_mask = self._all_vecs if self._delay_frames else None

    def _delay_sample(self, members : DelayMembers, mjx_data : mjx.Data, sim_conf : SimConf
                      ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray]:
        """The elements of a delay stream in mjx_data: the render fields of its cameras, the states of its joints, of
        shape (vec_size, joints, 5), and those of its links, of shape (vec_size, links, 13)."""
        vec_size = mjx_data.qpos.shape[0]
        render_values = {path : _get_data_path(mjx_data, path) for path in members.render_paths}
        if len(members.joints) > 0:
            joint_state = MjxAdapter._get_vec_joint_states_raw_pveae(members.qpadr, members.qvadr, mjx_data)
        else:
            joint_state = jnp.zeros((vec_size, 0, 5))
        link_states = []
        if members.body_ids.shape[0] > 0:
            link_states.append(MjxAdapter._get_links_state_jax(members.body_ids, sim_conf.body_rootid, mjx_data))
        if members.site_ids.shape[0] > 0:
            link_states.append(MjxAdapter._get_sites_state_jax(members.site_ids, sim_conf.site_bodyid, sim_conf.body_rootid,
                                                               mjx_data))
        link_state = jnp.concatenate(link_states, axis=1) if link_states else jnp.zeros((vec_size, 0, 13))
        return render_values, joint_state, link_state

    def _reset_delay_frames_if_needed(self):
        """Apply reset_delays. Must run on a forwarded state, the one the envs are next simulated or read from."""
        if self._delay_frames_reset_mask is not None:
            if self._delay_frames:
                self._delay_frames = self._reset_delay_frames_jax(self._delay_frames,
                                                                  self._sim_state.mjx_data,
                                                                  self._sim_conf,
                                                                  self._sim_state.sim_substeps,
                                                                  self._delay_frames_reset_mask)
            self._delay_frames_reset_mask = None

    @partial(jit_th_synced, static_argnames=("self",), donate_argnames=("delay_frames",))
    def _reset_delay_frames_jax(self, delay_frames : dict[str, DelayFrames], mjx_data : mjx.Data, sim_conf : SimConf,
                                sim_substeps : jnp.ndarray, vec_mask : jnp.ndarray) -> dict[str, DelayFrames]:
        reset = {}
        for name, frames in delay_frames.items():
            timing = self._delays[name]
            rng_key, phase_key = jax.random.split(frames.rng_key)
            frames = dataclasses.replace(frames,
                                         available_substep = jnp.where(vec_mask[None, :], _NEVER_SUBSTEP, frames.available_substep),
                                         rng_key = rng_key)
            frames = _write_delay_frame(frames, vec_mask, self._delay_sample(self._delay_members[name], mjx_data, sim_conf),
                                        sim_substeps, sim_substeps)
            phase = jax.random.randint(phase_key, sim_substeps.shape, 1, timing.period_substeps+1, dtype=jnp.int32)
            latency_offset = timing.sample_latency_offset(jax.random.fold_in(phase_key, 1), sim_substeps.shape)
            reset[name] = dataclasses.replace(frames,
                                              next_capture_substep = jnp.where(vec_mask, sim_substeps+phase,
                                                                               frames.next_capture_substep),
                                              latency_offset = jnp.where(vec_mask,
                                                                         latency_offset.astype(frames.latency_offset.dtype),
                                                                         frames.latency_offset))
        return reset

    def _capture_delay_frames(self, delay_frames : dict[str, DelayFrames], mjx_data : mjx.Data, sim_conf : SimConf,
                              sim_substeps : jnp.ndarray, active : jnp.ndarray) -> dict[str, DelayFrames]:
        """Take a sample of each delay stream, in the envs that have reached their next capture. Runs after each substep."""
        captured = {}
        for name, frames in delay_frames.items():
            timing = self._delays[name]
            capture = jnp.logical_and(active, sim_substeps >= frames.next_capture_substep)
            rng_key, latency_key = jax.random.split(frames.rng_key)
            available = sim_substeps + timing.sample_latency_substeps(latency_key, sim_substeps.shape, self._sim_step_dt,
                                                                      frames.latency_offset)
            if timing.in_order:
                available = jnp.maximum(available, frames.last_available_substep)
            frames = _write_delay_frame(frames, capture, self._delay_sample(self._delay_members[name], mjx_data, sim_conf),
                                        sim_substeps, available)
            captured[name] = dataclasses.replace(frames,
                                                 rng_key = rng_key,
                                                 next_capture_substep = jnp.where(capture,
                                                                                  frames.next_capture_substep+timing.period_substeps,
                                                                                  frames.next_capture_substep))
        return captured

    def _delayed_columns(self, kind : Literal["joints", "links"]) -> dict[str, tuple[th.Tensor, th.Tensor]]:
        """For each delay stream that samples some of the monitored joints (or links): their indexes among the
        monitored ones, and among those of the stream. Cached until the monitored joints (or links) change."""
        cached = self._delayed_columns_cache.get(kind)
        if cached is not None:
            return cached
        monitored = self._monitored_joints if kind == "joints" else self._monitored_links
        columns = {}
        for name, members in self._delay_members.items():
            stream_elements = members.joints if kind == "joints" else members.links
            pairs = [(i, stream_elements.index(tuple(element))) for i, element in enumerate(monitored)
                     if tuple(element) in stream_elements]
            if pairs:
                columns[name] = (th.tensor([p[0] for p in pairs], dtype=th.long, device=self._out_th_device),
                                 th.tensor([p[1] for p in pairs], dtype=th.long, device=self._out_th_device))
        self._delayed_columns_cache[kind] = columns
        return columns

    def _apply_delays(self, kind : Literal["joints", "links"], monitored_state : th.Tensor) -> th.Tensor:
        """monitored_state, the state of all the monitored joints (or links) in their monitored order, with that of
        those with a delay replaced by the newest arrived sample of their delay stream. Writes into monitored_state,
        which must be owned by the caller."""
        self._reset_delay_frames_if_needed()
        for name, (monitored_idxs, stream_idxs) in self._delayed_columns(kind).items():
            joint_state, link_state = MjxAdapter._delayed_states_jax(self._delay_frames[name], self._sim_state.sim_substeps)
            delayed = jax2th_copy(joint_state if kind == "joints" else link_state, th_device=self._out_th_device)
            monitored_state[:, monitored_idxs] = delayed[:, stream_idxs].to(monitored_state.dtype)
        return monitored_state

    def _camera_frame_times(self, capture_substep : jnp.ndarray, vec_mask : th.Tensor, out_th_device : th.device,
                            use_fixed_shapes : bool) -> th.Tensor:
        """Capture times of the rendered frames of one camera, shape (nvecs,), the rows _render_times has."""
        times = jax2th_copy(capture_substep, out_th_device).to(th.float64)*self._sim_step_dt
        if not use_fixed_shapes:
            times = times[vec_mask.to(device=times.device, non_blocking=times.device.type=="cuda")]
        return times.to(th.float32)

    def _compute_collision_masks(self,  link_group_collisions : list[tuple[tuple[str,str] | str, list[tuple[str,str] | str]]],
                                        explicit_groups : list[tuple[tuple[str,str] | str,...]] = []) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """_summary_

        Parameters
        ----------
        link_group_collisions : list[tuple[tuple[str,str], list[tuple[str,str]]]]
            List of pairs (link, colliding_links) specifying what links each single links collides with
        explicit_groups : list[tuple[tuple[str,str],...]], optional
            List of explicitly defined collision groups

        Returns
        -------
        tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]
            _description_

        Raises
        ------
        RuntimeError
            _description_
        """
        # A bare model name stands for all of that model's links (e.g. a whole world/terrain model)
        link_group_collisions, explicit_groups = self.expand_link_group_collisions(link_group_collisions,
                                                                                  self._lname2lid.keys(),
                                                                                  explicit_groups)
        # The models set with set_self_collisions keep colliding with themselves through any mask change
        self_colliding_links = [l for l, lid in self._lname2lid.items()
                                if l[0] in self._self_collision_models and lid < self._nbody]
        geom_contype, geom_conaffinity, body_contype, body_conaffinity, self._linkgroup_to_id = \
            compute_collision_masks(self._mj_model, self._lname2lid, link_group_collisions, explicit_groups,
                                    self_colliding_links=self_colliding_links)
        return geom_contype, geom_conaffinity, body_contype, body_conaffinity

    @override
    def set_self_collisions(self, models : Sequence[str],
                            excluded_link_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]] = ()):
        if self._scenario_built:
            raise RuntimeError("Self collisions cannot be changed after build_scenario has been called.")
        self._self_collision_models = list(models)
        self._self_collision_excluded_pairs = [(tuple(a), tuple(b)) for a, b in excluded_link_pairs]

    @override
    def set_body_collisions(self,   link_group_collisions : list[tuple[tuple[str,str], list[tuple[str,str]]]],
                                    explicit_groups : list[tuple[tuple[str,str],...]] = []):
        geom_contype, geom_conaffinity, body_contype, body_conaffinity = self._compute_collision_masks(link_group_collisions, explicit_groups)
        self._mj_model.geom_contype = geom_contype
        self._mj_model.geom_conaffinity = geom_conaffinity
        self._mj_model.body_contype = body_contype
        self._mj_model.body_conaffinity = body_conaffinity
        ggLog.info(f"Previous geom_contype =     {self._sim_state.mjx_model.geom_contype}")
        ggLog.info(f"Previous geom_conaffinity = {self._sim_state.mjx_model.geom_conaffinity}")
        self._sim_state = self._sim_state.replace_v("mjx_model" , self._sim_state.mjx_model.replace(  
                                                                                            geom_contype = geom_contype,
                                                                                            geom_conaffinity = geom_conaffinity,
                                                                                            body_contype = body_contype,
                                                                                            body_conaffinity = body_conaffinity))
        self._original_mjx_model = self._original_mjx_model.replace(geom_contype = geom_contype,
                                                  geom_conaffinity = geom_conaffinity,
                                                  body_contype = body_contype,
                                                  body_conaffinity = body_conaffinity)
        # print(f"self._mj_model.geom_contype =     {self._mj_model.geom_contype}")
        # print(f"self._mj_model.geom_conaffinity = {self._mj_model.geom_conaffinity}")
        ggLog.info(f"New geom_contype =     {self._sim_state.mjx_model.geom_contype}")
        ggLog.info(f"New geom_conaffinity = {self._sim_state.mjx_model.geom_conaffinity}")
        new_mjxdata = mjx.put_data(self._mj_model, self._mj_data, device = self._jax_device, impl=self._mjx_impl)
        if jnp.any(new_mjxdata.nefc > self._sim_state.mjx_data.nefc):
            # maybe something could be done here by regenereating the mjx_data and coping values from the old one
            raise RuntimeError(f"New collision setup requires a higher number of efc constraints than"
                               f" the initial one ({new_mjxdata.nefc} > {self._sim_state.mjx_data.nefc}), this is not supported yet. ")
        self._mark_forward_needed()
        self._recompute_mjxmodel_inaxes(self._sim_state.mjx_model)
        self._rebuild_lower_funcs()
        self._check_model_inaxes()        

    def set_link_camera_visibility(self, link_group_cameras : list[tuple[str,list[tuple[str,str] | str]]]) -> dict[str, list[int]]:
        """Restrict which cameras can see which links, by assigning MuJoCo geom groups.

        A camera that appears in ``link_group_cameras`` sees ONLY its listed links (a listed model
        name expands to all its links); it is hidden from every other detected link. A camera that
        does not appear sees everything, and geoms not on a detected link (e.g. worldbody/ground) stay
        visible to all. Links visible to the same set of cameras share a geom group; their geoms are
        reassigned to it and each camera's renderable groups are recorded.

        This method only defines the groups and the camera->groups mapping; applying it at render
        time is done elsewhere (classic renderer: per-camera ``MjvOption.geomgroup``; warp:
        ``enabled_geom_groups`` when creating each camera's render context). The mapping is stored in
        ``self._camera_enabled_geom_groups`` and also returned.

        Must be called after ``build_scenario()`` and before ``startup()`` / the first render (so the
        geom-group edit is picked up when the render context is created). MuJoCo only has geom groups
        0-5 (``mjNGROUP``), and groups already used by always-visible geoms are reserved, so the
        number of distinct visibility patterns is limited accordingly.

        Parameters
        ----------
        link_group_cameras : list[tuple[str,list[tuple[str,str] | str]]]
            List of ``(camera_name, visible_items)`` pairs: the ONLY items that camera may see (a
            camera with no entry sees everything). Each item is a ``(model, link)`` pair or a bare
            model-name string (expanded to all of that model's links).

        Returns
        -------
        dict[str, list[int]]
            Mapping ``camera_name -> sorted list of geom groups`` that camera must render.
        """
        if not self._scenario_built:
            raise RuntimeError("set_body_camera_visibility must be called after build_scenario() (and before startup/rendering)")
        self._camera_enabled_geom_groups = mjutils.assign_camera_visibility_geom_groups(
            mj_model=self._mj_model,
            lname2lid=self._lname2lid,
            cameras=list(self._cname2cid.keys()),
            link_group_cameras=link_group_cameras)
        # The classic renderer reads geom_group live and applies per-camera MjvOption.geomgroup at
        # render time, but a warp render context bakes geom_group + enabled_geom_groups at creation,
        # so rebuild the warp contexts to pick up the new visibility.
        if self._enable_rendering and self._render_backend == "warp":
            self._init_warp_render_context()
        return self._camera_enabled_geom_groups


    @override
    def get_detected_joints(self):
        return list(self._jname2jid.keys())
    
    @override
    def get_detected_joints_properties(self) -> dict[tuple[str,str],JointProperties]:
        return {jn:JointProperties(joint_type=mj_jnt_type_to_adarl[self._mj_model.jnt_type[self._jname2jid[jn]]])
                for jn in self.get_detected_joints()}
    
    @override
    def get_detected_links(self):
        return list(self._lname2lid.keys())
    
    @override
    def get_detected_cameras(self):
        return list(self._cname2cid.keys())

    @override
    def set_monitored_joints(self, jointsToObserve: Sequence[tuple[str,str]],
                                   delays : Mapping[tuple[str,str], str | None] | None = None):
        if delays:
            self._assign_delays(self._joint_delays, delays, self._jname2jid, "joint")
        super().set_monitored_joints(jointsToObserve)
        self._delayed_columns_cache.pop("joints", None)
        # Cache Python versions to avoid JAX->numpy sync in getters
        monitored_jids_list = [self._jname2jid[jn] for jn in self._monitored_joints]
        self._monitored_jid_to_idx = {jid: idx for idx, jid in enumerate(monitored_jids_list)}
        self._sim_conf.monitored_jids = jnp.array(monitored_jids_list, device=self._jax_device, dtype=jnp.int32)
        self._sim_conf.monitored_qpadr = self._sim_conf.jnt_qposadr[self._sim_conf.monitored_jids]
        self._sim_conf.monitored_qvadr = self._sim_conf.jnt_dofadr[self._sim_conf.monitored_jids]
        self._rebuild_step_stats_arrs()
        self._sim_state = self._reset_monitored_data_and_stats(self._sim_state, self._sim_conf)
        if self._record_joint_hist:
            self._full_history_labels = to_string_tensor(sum([[f"{jn[1]}.{v}" for v in ["pos","vel","cmd_eff","acc","eff","constr_eff"]] 
                                                              for jn in self._monitored_joints],[])).unsqueeze(0)

    @override
    def set_monitored_links(self, linksToObserve: Sequence[tuple[str,str]],
                                  delays : Mapping[tuple[str,str], str | None] | None = None):
        if delays:
            self._assign_delays(self._link_delays, delays, self._lname2lid, "link")
        super().set_monitored_links(linksToObserve)
        self._delayed_columns_cache.pop("links", None)
        # Cache Python versions to avoid JAX->numpy sync in getters
        # Unified lid includes both bodies (lid < nbody) and sites (lid = nbody + sid)
        monitored_lids_list = [self._lname2lid[ln] for ln in self._monitored_links]
        # Partition into body IDs and site IDs (in MuJoCo space), preserving relative order
        monitored_body_ids = [lid for lid in monitored_lids_list if lid < self._nbody]
        monitored_site_ids = [lid - self._nbody for lid in monitored_lids_list if lid >= self._nbody]
        self._sim_conf.monitored_lids = jnp.array(monitored_body_ids, device=self._jax_device, dtype=jnp.int32)
        self._sim_conf.monitored_sids = jnp.array(monitored_site_ids, device=self._jax_device, dtype=jnp.int32)
        self._mon_body_count = len(monitored_body_ids)
        self._mon_site_count = len(monitored_site_ids)
        # JAX internally stores [bodies|sites]. Build permutation from JAX layout -> user order.
        # For each user-order index, find its position in the JAX [bodies|sites] layout.
        body_idx = 0  # running index into the bodies portion
        site_idx = 0  # running index into the sites portion
        jax_to_user = [0] * len(monitored_lids_list)  # jax_layout_idx -> user_idx
        user_to_jax = [0] * len(monitored_lids_list)  # user_idx -> jax_layout_idx
        for user_idx, lid in enumerate(monitored_lids_list):
            if lid < self._nbody:
                jax_idx = body_idx
                body_idx += 1
            else:
                jax_idx = self._mon_body_count + site_idx
                site_idx += 1
            user_to_jax[user_idx] = jax_idx
            jax_to_user[jax_idx] = user_idx
        self._mon_link_jax_to_user = th.tensor(jax_to_user, dtype=th.long, device=self._out_th_device)
        # _monitored_lid_to_idx maps unified lid -> user-order index (for get_monitored_links_ids)
        self._monitored_lid_to_idx = {lid: idx for idx, lid in enumerate(monitored_lids_list)}
        # _monitored_links stays in user order (set by super())
        self._rebuild_step_stats_arrs()

    @override
    def set_monitored_cameras(self, camera_names : Sequence[str] = [],
                                    delays : Mapping[str, str | None] | None = None):
        if delays:
            self._assign_delays(self._camera_delays, delays, self._cname2cid, "camera")
        super().set_monitored_cameras(camera_names)

    @override
    def set_monitored_collision_pairs(self, collision_pairs: Sequence[tuple[tuple[str,str], tuple[str,str]]]):
        """Set collision pairs to monitor. Must be called before build_scenario.

        Pairs are buffered here and resolved to body ids / sensor adrs inside build_scenario,
        once the model is compiled and the lname2lid map exists. The warp backend additionally
        gets one mjSENS_CONTACT sensor per pair injected into the spec.

        Parameters
        ----------
        collision_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]]
            List of link name pairs to monitor for collisions.
            Each pair is ((model_a, link_a), (model_b, link_b)).
        """
        if self._scenario_built:
            raise RuntimeError("Monitored collision pairs cannot be changed after build_scenario has been called.")
        self._monitored_collision_pairs = list(collision_pairs)

    @override
    def get_collision_pair_ids(self, collision_pairs: Sequence[tuple[tuple[str,str], tuple[str,str]]]) -> th.Tensor:
        indices = []
        for pair in collision_pairs:
            if _is_self_collision_pair(pair):
                idx = self._monitored_self_collision_to_idx.get(pair[0])
            else:
                body_a = self._lname2lid[pair[0]]
                body_b = self._lname2lid[pair[1]]
                # Try both directions
                idx = self._monitored_collision_pair_to_idx.get((body_a, body_b))
            if idx is None:
                raise KeyError(f"Collision pair {pair} is not in monitored collision pairs")
            indices.append(idx)
        return th.as_tensor(indices, dtype=th.long).to(self._out_th_device, non_blocking=self._out_cuda)

    def get_collision_pair_names(self, pair_ids: th.Tensor) -> list[tuple[tuple[str,str], tuple[str,str]]]:
        """Get collision pair names from indices.
        
        Parameters
        ----------
        pair_ids : th.Tensor
            Indices into monitored collision pairs array.
            
        Returns
        -------
        list[tuple[tuple[str,str], tuple[str,str]]]
            List of link name pairs.
        """
        return [self._monitored_collision_pairs[idx] for idx in pair_ids.tolist()]

    @override
    def initialize_for_step(self):
        self._must_init_step = True

    @override
    def step(self) -> th.Tensor:
        """Run a simulation step.

        Returns
        -------
        th.Tensor
            Duration of the step in simulation time (in seconds) for each environment, CPU float32 tensor of shape (vec_size,)"""
        record_region_start("MjxAdapter.step")
        self.initialize_for_step()
        record_time("MjxAdapter.step: initialized for step")
        stepLength = self.run(self._step_length_sec)
        # ggLog.info(f"Mjx.step duration = {tf-t0}s, run = {tf-t1}s")
        record_region_end("MjxAdapter.step")
        return stepLength
    
    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _apply_commands(self, sim_state : SimState) -> SimState:
        sim_state = self._apply_torque_cmds(sim_state)
        return sim_state

    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _apply_torque_cmds(self, sim_state : SimState) -> SimState:
        return sim_state.replace_v( "mjx_data", sim_state.mjx_data.replace(qfrc_applied=sim_state.requested_qfrc_applied))


    # @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state"))
    def _sim_step_fast_for_scan_full_pveae(self, sim_state_conf : tuple[SimState,SimConf], _) -> tuple[tuple[SimState,SimConf], jnp.ndarray | None]:
        sim_state, sim_conf = sim_state_conf
        if self._record_joint_hist:
            # Save pre-forward kinematics (the state the controller acted on)
            pre_pos = sim_state.mjx_data.qpos[:, sim_conf.monitored_qpadr]
            pre_vel = sim_state.mjx_data.qvel[:, sim_conf.monitored_qvadr]
        # Full step: apply_commands, apply_impulses, integrate_and_forward, update caches/stats
        sim_state = self._apply_commands(sim_state)
        sim_state = self._apply_impulses(sim_state)
        new_mjx_data = self._mjx_integrate_and_forward(sim_state.mjx_model, sim_state.mjx_data)
        sim_state = sim_state.replace_d({"mjx_data": new_mjx_data}) # the clock is advanced by _run_fast_save_full_jpveae
        sim_state = self._update_monitored_data_cache(sim_state, sim_conf)
        sim_state = MjxAdapter._update_step_stats(sim_state, sim_conf)
        if self._record_joint_hist:
            joint_state = self._assemble_base_joint_history(sim_state.mjx_data, sim_conf, pre_pos, pre_vel)
        else:
            joint_state = None
        return (sim_state, sim_conf), joint_state

    def _assemble_base_joint_history(self, mjx_data, sim_conf : SimConf, pre_pos : jnp.ndarray, pre_vel : jnp.ndarray) -> jnp.ndarray:
        """Assemble 6-column joint history (pveaec) from pre-forward pos/vel and post-forward real forces."""
        qvadr = sim_conf.monitored_qvadr
        qpadr = sim_conf.monitored_qpadr

        current_pveaec = self._get_vec_joint_states_raw_pveaec(qpadr, qvadr, mjx_data)
        pveaec = current_pveaec.at[..., 0].set(pre_pos)
        pveaec = pveaec.at[..., 1].set(pre_vel)

        return pveaec
    
    @staticmethod
    def _set_sim_timestep(sim_state : SimState, timesteps : jnp.ndarray) -> SimState:
        """Set the integration timestep of each env, shape (vec_size,). A zero timestep freezes the env:
        the integration becomes an identity, so its state is kept exactly, velocities included."""
        opt = sim_state.mjx_model.opt
        return sim_state.replace_d({"mjx_model" : sim_state.mjx_model.replace(opt=opt.replace(timestep=timesteps.astype(opt.timestep.dtype)))})

    def _substep(self, sim_state_conf : tuple[SimState, SimConf, jnp.ndarray, dict[str, DelayFrames]], i : jnp.ndarray):
        sim_state, sim_conf, env_iterations, delay_frames = sim_state_conf
        active = i < env_iterations
        sim_state = MjxAdapter._set_sim_timestep(sim_state, jnp.where(active, self._sim_step_dt, 0.0))
        (sim_state, sim_conf), joint_state = self._sim_step_fast_for_scan_full_pveae((sim_state, sim_conf), None)
        sim_substeps = sim_state.sim_substeps + active.astype(sim_state.sim_substeps.dtype)
        sim_state = sim_state.replace_d({"sim_substeps" : sim_substeps,
                                            "sim_time" : sim_substeps.astype(sim_state.sim_time.dtype)*self._sim_step_dt})
        delay_frames = self._capture_delay_frames(delay_frames, sim_state.mjx_data, sim_conf, sim_substeps, active)
        return (sim_state, sim_conf, env_iterations, delay_frames), joint_state

    @partial(jit_th_synced, static_argnames=("self","iterations","must_init_step"), donate_argnames=("sim_state","delay_frames"))
    def _run_fast_save_full_jpveae(self, sim_state : SimState, iterations : int, sim_conf : SimConf, must_init_step : bool,
                                   env_iterations : jnp.ndarray, delay_frames : dict[str, DelayFrames]
                                   ) -> tuple[SimState, dict[str, DelayFrames], jnp.ndarray | None]:
        """Run `iterations` substeps, of which env i only simulates the first env_iterations[i].

        Once past its own count an env is frozen: its timestep is set to 0, and neither its clock nor its step
        statistics advance, so what it reports does not depend on how long the other envs are simulated.
        The delay streams take their samples along the way.
        """
        if must_init_step:
            sim_state = MjxAdapter._clear_step_stats(sim_state)
        (sim_state, sim_conf, _, delay_frames), joints_state_history = jax.lax.scan(self._substep,
                                                  init = (sim_state, sim_conf, env_iterations, delay_frames),
                                                  xs = jnp.arange(iterations, dtype=jnp.int32),
                                                  length = iterations)
        # sim_state, joint_stats_arr  = jax.lax.fori_loop(lower=0, upper=iterations,
        #                                                 body_fun=self._sim_step_fast,
        #                                                 init_val=(sim_state, joint_stats_arr))
        # Put every env back to the nominal timestep, so that computations outside run() (e.g. forward) are unaffected
        sim_state = MjxAdapter._set_sim_timestep(sim_state, jnp.full(env_iterations.shape, self._sim_step_dt))
        # An env that has not simulated a single substep since the stats were cleared reports its current state,
        # rather than empty (+-inf) statistics
        sim_state = MjxAdapter._update_step_stats(sim_state, sim_conf, sim_state.stats_step_count == 0)
        return sim_state, delay_frames, joints_state_history

    def _get_joint_state_for_history(self, sim_state : SimState) -> jnp.ndarray:
        return MjxAdapter._get_vec_joint_states_raw_pveaec( self._sim_conf.monitored_qpadr,
                                                            self._sim_conf.monitored_qvadr,
                                                            sim_state.mjx_data)
    
    def _log_joints_pveae_history(self):
        full_history = jnp.concat(self._joints_pveae_history)
        full_history = jnp.reshape(full_history,shape=(full_history.shape[0],-1))
        # convert to torch and save as hdf5
        dir = f"{self._log_folder}/MjxAdapter_joint_hist"
        os.makedirs(dir, exist_ok=True)
        run_id = default_session.run_info["run_id"]
        out_filename = f"{dir}/MjxAdapter_{run_id}_{self._total_iterations}.hdf5"
        import h5py
        with h5py.File(out_filename, "w") as f:
            # loop through obs, action, reward, terminated, truncation
            try:
                f.create_dataset("joints_history", data=np.array(full_history))
                f.create_dataset("joints_history_labels", data=self._full_history_labels)
            except TypeError as e:
                raise RuntimeError(f"Error saving pveae, exception={e}")

    def _duration_to_env_iterations(self, duration_sec : float | th.Tensor) -> th.Tensor:
        """Substeps each env has to simulate to cover duration_sec: CPU int64 tensor of shape (vec_size,)."""
        durations = th.as_tensor(duration_sec, dtype=th.float64)
        if durations.device.type != "cpu":
            raise RuntimeError(f"duration_sec must be a CPU tensor, got {durations.device}")
        if durations.dim() == 0:
            durations = durations.expand(self._vec_size)
        if tuple(durations.shape) != (self._vec_size,):
            raise ValueError(f"duration_sec must be a float or a tensor of shape ({self._vec_size},), got shape {tuple(durations.shape)}")
        return th.floor(durations/self._sim_step_dt).clamp(min=0).to(th.int64)

    def _env_iterations_to_jax(self, env_iterations : th.Tensor) -> jnp.ndarray:
        """Device copy of env_iterations, reused as long as it does not change (usually every run has the same duration)."""
        if self._env_iterations_cache is None or not th.equal(self._env_iterations_cache[0], env_iterations):
            self._env_iterations_cache = (env_iterations.clone(),
                                          jax.device_put(env_iterations.numpy().astype(np.int32), self._jax_device))
        return self._env_iterations_cache[1]

    @override
    def run(self, duration_sec : float | th.Tensor) -> th.Tensor:
        """Run the simulation for a duration that can be different for each environment.

        All the environments are simulated together for the longest requested duration. An environment that
        reaches its own duration is frozen for the rest of the call: its timestep is set to 0, so its state, its
        clock, its step statistics and its controller filters stay as they are, and the next run() resumes it from
        there. This decouples the environments (what an environment observes does not depend on how long the
        others had to run), but it does not save compute: frozen environments are still simulated.

        Parameters
        ----------
        duration_sec : float | th.Tensor
            Duration to simulate, either one for all the environments or one per environment (shape (vec_size,)).
            Each duration is rounded down to a whole number of substeps. Pass per-environment durations on CPU:
            a device tensor has to be read back, which synchronizes with the device.

        Returns
        -------
        th.Tensor
            Duration simulated by each environment, CPU float32 tensor of shape (vec_size,).
        """
        record_region_start("MjxAdapter.run")
        run_fast_jit_compiles = self._run_fast_save_full_jpveae._cache_size() # type: ignore
        wt0 = time.monotonic()
        # self._sent_motor_torque_commands_by_bid_jid = {}
        # ggLog.info(f"Starting run")
        env_iterations = self._duration_to_env_iterations(duration_sec)
        iterations = int(env_iterations.max()) # not a cuda sync if env_iterations is on CPU, needs to be an int for jax scan
        # The Euler stepper integrates with the forward quantities of the current state (it forwards after
        # integrating, not before), so a pending forward (after a reset or a state set) has to happen first
        self._forward_if_needed()
        self._reset_delay_frames_if_needed()
        record_time("MjxAdapter.run: before fast step")
        self._sim_state, self._delay_frames, joints_state_history = self._run_fast_save_full_jpveae(self._sim_state, iterations, self._sim_conf,
                                                                                                    self._must_init_step,
                                                                                                    self._env_iterations_to_jax(env_iterations),
                                                                                                    self._delay_frames)
        record_time("MjxAdapter.run: after fast step")
        self._must_init_step = False
        self._forward_needed = False
        if self._record_joint_hist:
            self._joints_pveae_history.append(joints_state_history)
            # ggLog.info(f"int({self._total_iterations} / {self._log_freq_joints_trajcetories}) = {int(self._total_iterations / self._log_freq_joints_trajcetories)} != {int((self._total_iterations+iterations) / self._log_freq_joints_trajcetories)} = {int(self._total_iterations / self._log_freq_joints_trajcetories) != int((self._total_iterations+iterations) / self._log_freq_joints_trajcetories)}")
            if int(self._total_iterations / self._log_freq_joints_trajcetories) != int((self._total_iterations+iterations) / self._log_freq_joints_trajcetories):
                self._log_joints_pveae_history()
                self._joints_pveae_history = []
        # self._read_new_contacts()
        wtime_simulating = time.monotonic()-wt0
        # ggLog.info(f"run done.")
        if self._run_fast_save_full_jpveae._cache_size() > run_fast_jit_compiles and run_fast_jit_compiles>0: # type: ignore
            ggLog.warn(f"run_fast was recompiled")

        self._total_iterations += iterations
        env_durations = env_iterations.to(th.float64)*self._sim_step_dt
        self._simTime += env_durations # CPU mirror of sim_state.sim_substeps, readable without touching the device

        # self._total_iterations_dev = self._total_iterations.to(device=self._out_th_device, non_blocking=self._out_cuda)


        
        # print(f"self._simTime={self._simTime}, mjData.time={self._sim_state.mjx_data.time}")

        if self._realtime_factor is not None and self._realtime_factor>0:
            sleep_time = self._sim_step_dt*(1/self._realtime_factor) - (time.monotonic()-self._prev_step_end_wtime)
            if sleep_time > 0:
                time.sleep(sleep_time)
        self._prev_step_end_wtime = time.monotonic()
        self._update_gui()
        # self._last_sent_torques_by_name = {self._bodyAndJointIdToJointName[bid_jid]:torque 
        #                                     for bid_jid,torque in self._sent_motor_torque_commands_by_bid_jid.items()}
        tf = time.monotonic()
        self._dbg_info.wtime_running =     tf-wt0
        self._dbg_info.wtime_running_since_build +=     tf-wt0
        self._dbg_info.wtime_simulating =   wtime_simulating
        self._dbg_info.wtime_simulating_since_build +=   wtime_simulating
        self._dbg_info.wtime_controlling =  0
        self._dbg_info.iterations = iterations
        self._dbg_info.rt_factor_vec =      float(env_durations.sum())/wtime_simulating
        self._dbg_info.rt_factor_single =   float(env_durations.max())/wtime_simulating
        self._dbg_info.stime_ran =          float(env_durations.max())
        self._dbg_info.stime =              float(self._simTime.max())
        self._dbg_info.fps_vec =            int(env_iterations.sum())/wtime_simulating
        self._dbg_info.fps_single =         iterations/wtime_simulating
        self._dbg_info.run_fps_vec =        self._dbg_info.fps_vec/max(iterations,1)
        if self._log_freq > 0 and self._sim_step_count_since_build - self._last_log_iters >= self._log_freq:
            self._last_log_iters = self._sim_step_count_since_build
            ggLog.info( "MjxAdapter:\n"+"\n".join(["    "+str(k)+' : '+str(v) for k,v in self.get_debug_info().items()]))
        self._sim_step_count_since_build += iterations
        record_region_end("MjxAdapter.run")
        return env_durations.to(th.float32)
    
    
    def get_debug_info(self) -> dict[str,th.Tensor]:
        return {k:th.as_tensor(v) for k,v in dataclasses.asdict(self._dbg_info).items()}


    def _render_rgb(self,   requestedCameras : list[str],
                            vec_mask : th.Tensor,
                            out_th_device : th.device,
                            out : list[th.Tensor] | None = None,
                            use_fixed_shapes : bool = False):
        if use_fixed_shapes:
            selected_vecs = list(range(self._vec_size))
            nvecs = self._vec_size
            active_vecs = vec_mask.to(device="cpu", non_blocking=False).tolist()
        else:
            selected_vecs = th.nonzero(vec_mask, as_tuple=True)[0].to("cpu").tolist()
            nvecs = len(selected_vecs)
            active_vecs = [] # made into a list just for typing
        t0 = time.monotonic()
        
        # mj_data_batch = mjx.get_data(self._mj_model, self._sim_state.mjx_data)
        # print(f"mj_data_batch = {mj_data_batch}")
        times = self._render_times(vec_mask, len(requestedCameras), out_th_device, use_fixed_shapes)
        cam_shapes_hw = [(int(self._camera_sizes_hw[cam][0]),int(self._camera_sizes_hw[cam][1])) for cam in requestedCameras]
        arr_shapes = [(nvecs,)+cam_shapes_hw[i]+(3,) for i in range(len(requestedCameras))]
        if out is not None:
            if len(out) != len(requestedCameras):
                raise RuntimeError(f"getRenderings: len(out)={len(out)} != len(requestedCameras)={len(requestedCameras)}")
            for i in range(len(requestedCameras)):
                if out[i].shape != arr_shapes[i]:
                    raise RuntimeError(f"getRenderings: out[{i}].shape={out[i].shape} != expected shape={arr_shapes[i]}")
                if out[i].device.type != "cpu":
                    raise RuntimeError(f"getRenderings: out[{i}].device={out[i].device} != cpu, all output tensors must be on cpu")
            image_batches_hwc = [out[i].numpy() for i in range(len(requestedCameras))]
        else:
            image_batches_hwc = [np.zeros(shape=arr_shapes[i], dtype=np.uint8) for i in range(len(requestedCameras))]
        self._forward_if_needed()
        # print(f"images.shapes = {[i.shape for i in images]}")
        # mj_datas : list[mujoco_MjData] = mjx.get_data(self._mj_model, self._sim_state.mjx_data)
        t_precopy = time.monotonic()
        # get_data_into(self._renderers_mj_datas,self._mj_model, self._sim_state.mjx_data,exclude=["qLD"])
        get_renderdata_into(self._renderers_mj_datas, self._sim_state.mjx_data)
        t_postcopy = time.monotonic()
        tot_copy_time = t_postcopy - t_precopy
        tot_render_time = 0.0
        tot_update_time = 0.0
        # ggLog.info(f"Rendering {nvecs} vecs and {len(requestedCameras)} cameras with resolutions {[self._camera_sizes_hw[cam] for cam in requestedCameras]}...")
        for env_i,env in enumerate(selected_vecs):
            if use_fixed_shapes and not active_vecs[env]:
                continue
            self._sync_mj_model_geometry(env)
            for cam_i in range(len(requestedCameras)):
                cam = requestedCameras[cam_i]
                # print(f"self._mj_model.cam_resolution[cid] = {self._mj_model.cam_resolution[self._cname2cid[cam]]}")
                renderer = self._renderers[self._camera_sizes_hw[cam]]
                mjdata = self._renderers_mj_datas[env]
                mjutils._mj_camlight(self._mj_model, mjdata) # see https://github.com/google-deepmind/mujoco/issues/1806
                t_preupdate = time.monotonic()
                # Per-camera geom-group visibility (set_body_camera_visibility): enable only this
                # camera's groups on the shared scene option before building the scene.
                if self._camera_enabled_geom_groups is not None:
                    enabled = self._camera_enabled_geom_groups.get(cam)
                    if enabled is not None:
                        self._render_scene_option.geomgroup[:] = 0
                        for _g in enabled:
                            if 0 <= _g < len(self._render_scene_option.geomgroup):
                                self._render_scene_option.geomgroup[_g] = 1
                renderer.update_scene(mjdata, self._cname2cid[cam], scene_option=self._render_scene_option)
                if self._visualize_xfrc_applied:
                    for body_id in range(0,self._mj_model.nbody):
                        if np.linalg.norm(mjdata.xfrc_applied[body_id]) != 0.0:
                            # ggLog.info(f"xfrc_applied[{body_id}] = {mjdata.xfrc_applied[body_id]}")
                            force_vec = mjdata.xfrc_applied[body_id,:3]
                            # force = np.linalg.norm(np.linalg.norm(force_vec))
                            # force_quat = quat_xyzw_between_vecs_py(th.as_tensor([1.0,0,0]), th.as_tensor(force_vec, dtype=th.float32)).numpy()
                            body_pos = mjdata.xipos[body_id]
                            # add_geom_to_renderer(renderer,
                            #                         geom_type=mujoco_mjtGeom.mjGEOM_CYLINDER,
                            #                         size_xyz=np.array([0.05, force,0.05]),
                            #                         pos_xyz=body_pos,
                            #                         quat_xyzw=force_quat,
                            #                         rgba=np.array([0.9,0.1,0.1,1.0]))
                            add_arrow_to_renderer(renderer, body_pos, body_pos+force_vec/10, radius=0.03, rgba=[0.8, 0.1, 0.1, 1])
                t_postupdate = time.monotonic()
                t_prerender = time.monotonic()
                renderer.render(out=image_batches_hwc[cam_i][env_i])
                tot_render_time += time.monotonic()-t_prerender
                tot_update_time += t_postupdate - t_preupdate
                # renderer.render(out=images[i][env])
        alpha = 0.999
        curr_avg_render_time = tot_render_time/nvecs/len(requestedCameras)
        curr_avg_render_update_time = tot_update_time/nvecs/len(requestedCameras)
        if self._dbg_info.avg_render_time < 0:
            self._dbg_info.avg_render_time = curr_avg_render_time
            self._dbg_info.avg_render_update_time = curr_avg_render_update_time
        self._dbg_info.avg_render_time = alpha*self._dbg_info.avg_render_time + (1-alpha)*curr_avg_render_time
        self._dbg_info.avg_render_update_time = alpha*self._dbg_info.avg_render_update_time + (1-alpha)*curr_avg_render_update_time
        tf = time.monotonic()
        # ggLog.info(f"getRenderings for {nvecs} vecs and {len(requestedCameras)} cameras took {(tf-t0)*1000:.3f}ms,"
        #            f" rendering took {tot_render_time*1000:.3f}ms,"
        #            f" update took {tot_update_time*1000:.3f}ms,"
        #            f" copy took {tot_copy_time*1000:.3f}ms")
        return [th.as_tensor(img_batch).to(device=out_th_device, non_blocking=out_th_device.type=="cuda") for img_batch in image_batches_hwc], times

    def _render_times(self, vec_mask : th.Tensor, n_cameras : int, out_th_device : th.device, use_fixed_shapes : bool) -> th.Tensor:
        """Simulation time of the rendered frames, shape (nvecs, n_cameras): one row per returned environment,
        i.e. every environment with use_fixed_shapes, otherwise only those selected by vec_mask."""
        times = self._simTime.to(dtype=th.float32)
        if not use_fixed_shapes:
            times = times[vec_mask.to(device="cpu")]
        return times.unsqueeze(1).repeat(1, n_cameras).to(out_th_device, non_blocking=out_th_device.type=="cuda")

    def _render_depth(self, requestedCameras : list[str],
                            vec_mask : th.Tensor,
                            out_th_device : th.device,
                            out : list[th.Tensor] | None = None,
                            use_fixed_shapes : bool = False):
        nvecs : int = self._vec_size if use_fixed_shapes else th.count_nonzero(vec_mask).item() #type: ignore
        times = self._render_times(vec_mask, len(requestedCameras), out_th_device, use_fixed_shapes)
        all_imgs = []
        for cam_i, cam in enumerate(requestedCameras):
            imgs = self._get_depth_image(cam, sim_state=self._sim_state).to(device=out_th_device, non_blocking=out_th_device.type=="cuda")
            imgs = imgs.unsqueeze(-1) # add channel dimension
            vec_mask_dev = vec_mask.to(device=imgs.device, non_blocking=imgs.device.type=="cuda")
            if use_fixed_shapes:
                imgs = imgs.clone()
                imgs[~vec_mask_dev] = 0
            else:
                imgs = imgs[vec_mask_dev]
            if out is not None:
                if out[cam_i].shape != imgs.shape:
                    raise RuntimeError(f"getRenderings: out[{cam_i}].shape={out[cam_i].shape} != expected shape={imgs.shape}")
                out[cam_i].copy_(imgs, non_blocking=out_th_device.type=="cuda")
                all_imgs.append(out[cam_i])
            else:
                all_imgs.append(imgs)
        return all_imgs, times

    def _depth_img_to_rgb(self, depth_img, maxdist=3.0):
        img_batch = (depth_img/maxdist).to(dtype=th.uint8)
        img_batch = img_batch.unsqueeze(-1).repeat((1,1,1,3))
        return img_batch
    
    @override
    def _render_rgbd_warp(self,
                          requestedCameras : list[str],
                          want_rgb : bool,
                          want_depth : bool,
                          vec_mask : th.Tensor,
                          out_th_device : th.device,
                          out_rgb : list[th.Tensor] | None = None,
                          out_depth : list[th.Tensor] | None = None,
                          use_fixed_shapes : bool = False,
                          original_visuals : bool = False,
                          use_delayed : bool = False):
        """Render rgb and/or depth for the requested cameras with a single warp pass each. With use_delayed the
        cameras with a delay render the newest arrived sample of their delay stream, without it the current state as
        the other cameras do. With original_visuals what alter_visuals changed is put back to the original."""
        if not self._warp_render_context_pytrees:
            raise RuntimeError("Warp rendering is not initialized")
        if want_rgb and not self._warp_render_has_rgb:
            raise RuntimeError("Warp RGB rendering is not initialized")
        if want_depth and not self._warp_render_has_depth:
            raise RuntimeError("Warp depth rendering is not initialized")
        for cam in requestedCameras:
            if cam not in self._warp_render_context_pytrees:
                raise RuntimeError(f"Camera {cam} is not in monitored. monitored_cameras={list(self._warp_render_context_pytrees.keys())}")
        nvecs = self._vec_size if use_fixed_shapes else int(th.count_nonzero(vec_mask).item()) #type: ignore
        times = self._render_times(vec_mask, len(requestedCameras), out_th_device, use_fixed_shapes)
        self._forward_if_needed()
        self._reset_delay_frames_if_needed()
        def _with_visuals(sim_state : SimState) -> SimState:
            if not original_visuals:
                return sim_state
            return sim_state.replace_d(MjxAdapter._original_visuals_jax(sim_state.mjx_model,
                                                                        sim_state.mjx_data,
                                                                        self._original_mjx_model,
                                                                        self._mj_model.cam_bodyid,
                                                                        self._mj_model.cam_mode == mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
                                                                        self._mj_model.light_bodyid,
                                                                        self._mj_model.light_mode == mujoco.mjtCamLight.mjCAMLIGHT_FIXED))
        current_state : SimState | None = None # for the cameras that render the current state, built when one needs it

        def _to_output(jax_img, out_list, cam_i):
            img_th = jax2th_copy(jax_img, th_device=out_th_device) # owned: the masking below is only queued
            vec_mask_dev = vec_mask.to(device=img_th.device, non_blocking=img_th.device.type=="cuda")
            if use_fixed_shapes:
                img_th[~vec_mask_dev] = 0
            else:
                img_th = img_th[vec_mask_dev]
            if out_list is not None:
                # TODO: the images are rendered into fresh buffers and then copied into out_list.
                #       Rendering straight into the provided tensors would avoid this copy.
                if out_list[cam_i].shape != img_th.shape:
                    raise RuntimeError(f"get_camera_images: out[{cam_i}].shape={out_list[cam_i].shape} != expected shape={img_th.shape}")
                out_list[cam_i].copy_(img_th, non_blocking=out_th_device.type=="cuda")
                return out_list[cam_i]
            return img_th

        rgb_imgs : list[th.Tensor] | None = [] if want_rgb else None
        depth_imgs : list[th.Tensor] | None = [] if want_depth else None
        for cam_i, cam in enumerate(requestedCameras):
            if use_delayed and self._camera_delays.get(cam) in self._delay_frames:
                frame_data, capture_substep = MjxAdapter._delay_frame_data_jax(self._delay_frames[self._camera_delays[cam]],
                                                                               self._sim_state.mjx_data,
                                                                               self._sim_state.sim_substeps)
                cam_sim_state = _with_visuals(self._sim_state.replace_v("mjx_data", frame_data))
                times[:, cam_i] = self._camera_frame_times(capture_substep, vec_mask, out_th_device, use_fixed_shapes)
            else:
                if current_state is None:
                    current_state = _with_visuals(self._sim_state)
                cam_sim_state = current_state
            # Each camera has its own single-camera context, so its render index within it is 0.
            rgbs, depths = self._render_warp_rgbd_jax(cam_sim_state,
                                                      self._warp_render_context_pytrees[cam],
                                                      (0,),
                                                      want_rgb = want_rgb,
                                                      want_depth = want_depth)
            if want_rgb:
                rgb_imgs.append(_to_output(rgbs[0], out_rgb, cam_i)) # type: ignore
            if want_depth:
                depth_imgs.append(_to_output(depths[0], out_depth, cam_i)) # type: ignore
        return rgb_imgs, depth_imgs, times

    @staticmethod
    @jax.jit
    def _original_visuals_jax(mjx_model : mjx.Model, mjx_data : mjx.Data, original_mjx_model : mjx.Model,
                              cam_bodyid, cam_fixed, light_bodyid, light_fixed) -> dict[str, Any]:
        """The given model and data, with what alter_visuals changes put back to the original.

        The geometry stays the one of the data. The world poses of cameras and lights follow from their
        bodies, so a forward pass is not needed. Those not fixed to their body are not altered by alter_visuals either."""
        model = mjx_model.replace(geom_rgba=original_mjx_model.geom_rgba,
                                  geom_matid=original_mjx_model.geom_matid,
                                  mat_rgba=original_mjx_model.mat_rgba,
                                  light_dir=original_mjx_model.light_dir,
                                  cam_pos=original_mjx_model.cam_pos,
                                  cam_quat=original_mjx_model.cam_quat,
                                  **{name:getattr(original_mjx_model, name) for name in LIGHT_COLOR_FIELDS})
        cam_body_xmat = mjx_data.xmat[:, cam_bodyid]
        cam_xpos = mjx_data.xpos[:, cam_bodyid] + jnp.einsum("vcij,vcj->vci", cam_body_xmat, original_mjx_model.cam_pos)
        cam_xmat = cam_body_xmat @ jax.vmap(jax.vmap(quat_wxyz_to_rotmat))(original_mjx_model.cam_quat)
        light_xdir = jnp.einsum("vlij,vlj->vli", mjx_data.xmat[:, light_bodyid], original_mjx_model.light_dir)
        data = mjx_data.tree_replace({"cam_xpos" : jnp.where(cam_fixed[None,:,None], cam_xpos, mjx_data.cam_xpos),
                                      "cam_xmat" : jnp.where(cam_fixed[None,:,None,None], cam_xmat, mjx_data.cam_xmat),
                                      "_impl.light_xdir" : jnp.where(light_fixed[None,:,None], light_xdir, mjx_data.light_xdir)})
        return {"mjx_model" : model, "mjx_data" : data}

    @override
    def get_original_visuals_camera_images(self, requestedCameras : list[str], rgb : bool = True, depth : bool = False,
                                           use_delayed : bool = False) -> Renderings:
        """Render as if alter_visuals had never been called, so with the original colors, lights and camera poses.
        Everything else is the same as in get_camera_images, link_scales and use_delayed included."""
        if self._render_backend != "warp":
            raise NotImplementedError(f"get_original_visuals_camera_images needs the warp render backend, got '{self._render_backend}'")
        rgb_imgs, depth_imgs, times = self._render_rgbd_warp(requestedCameras,
                                                             want_rgb = rgb,
                                                             want_depth = depth,
                                                             vec_mask = self._all_vecs_thcpu,
                                                             out_th_device = self._out_th_device,
                                                             original_visuals = True,
                                                             use_delayed = use_delayed)
        return Renderings(rgb=rgb_imgs, depth=depth_imgs, times=times)

    @override
    def get_camera_view_poses(self, camera_name : str, link_names : Sequence[tuple[str,str]] = (),
                              use_delayed : bool = False) -> tuple[th.Tensor, th.Tensor]:
        if camera_name not in self._cname2cid:
            raise RuntimeError(f"Unknown camera '{camera_name}', cameras are {list(self._cname2cid.keys())}")
        unknown_links = [ln for ln in link_names if ln not in self._lname2lid]
        if unknown_links:
            raise RuntimeError(f"Unknown links {unknown_links}")
        self._forward_if_needed()
        self._reset_delay_frames_if_needed()
        mjx_data = self._sim_state.mjx_data
        if use_delayed and self._camera_delays.get(camera_name) in self._delay_frames:
            mjx_data, _ = MjxAdapter._delay_frame_data_jax(self._delay_frames[self._camera_delays[camera_name]], mjx_data,
                                                           self._sim_state.sim_substeps)
        cam_pose, links_pose = MjxAdapter._camera_view_poses_jax(mjx_data.cam_xpos, mjx_data.cam_xmat,
                                                                 mjx_data.xpos, mjx_data.xmat,
                                                                 self._cname2cid[camera_name],
                                                                 jnp.array([self._lname2lid[ln] for ln in link_names],
                                                                           dtype=jnp.int32, device=self._jax_device))
        return jax2th_copy(cam_pose, th_device=self._out_th_device), jax2th_copy(links_pose, th_device=self._out_th_device)

    @staticmethod
    @partial(jit_th_synced, static_argnames=["cam_id"])
    def _camera_view_poses_jax(cam_xpos, cam_xmat, xpos, xmat, cam_id : int, link_ids : jnp.ndarray):
        """The optical frame of a camera and the frames of some bodies, as (vec, 7) and (vec, nlinks, 7)."""
        def to_quat_xyzw(mats):
            flat = mats.reshape(-1, 3, 3)
            return jax.scipy.spatial.transform.Rotation.from_matrix(flat).as_quat().reshape(mats.shape[:-2]+(4,))
        vec_size = cam_xpos.shape[0]
        # The MuJoCo camera looks along its -z with +y up: the optical frame is it turned by pi about its x
        optical_mat = cam_xmat[:, cam_id].reshape(vec_size, 3, 3)*jnp.array([1.0, -1.0, -1.0])
        cam_pose = jnp.concatenate([cam_xpos[:, cam_id], to_quat_xyzw(optical_mat)], axis=-1)
        links_mat = xmat[:, link_ids].reshape(vec_size, link_ids.shape[0], 3, 3)
        links_pose = jnp.concatenate([xpos[:, link_ids], to_quat_xyzw(links_mat)], axis=-1)
        return cam_pose, links_pose

    @override
    def get_camera_images(self,  requestedCameras : list[str],
                                 rgb : bool = True,
                                 depth : bool = False,
                                 vec_mask : th.Tensor | None = None,
                                 out_th_device : th.device | None = None,
                                 out_rgb : list[th.Tensor] | None = None,
                                 out_depth : list[th.Tensor] | None = None,
                                 use_fixed_shapes : bool = False,
                                 use_delayed : bool = False) -> Renderings:
        if not rgb and not depth:
            raise AttributeError(f"get_camera_images: at least one of rgb and depth must be requested")
        if self._render_backend != "warp":
            # The CPU renderers do not share a pass between rgb and depth, the generic
            # one-call-per-modality fallback is as good as it gets.
            return super().get_camera_images(requestedCameras, rgb=rgb, depth=depth, vec_mask=vec_mask,
                                             out_th_device=out_th_device, out_rgb=out_rgb,
                                             out_depth=out_depth, use_fixed_shapes=use_fixed_shapes,
                                             use_delayed=use_delayed)
        record_region_start("MjxAdapter.get_camera_images")
        if out_th_device is None:
            out_th_device = self._out_th_device
        if not self._enable_rendering:
            raise RuntimeError(f"Called get_camera_images, but rendering is not initialized. did you set enable_rendering?")
        if vec_mask is None:
            vec_mask = self._all_vecs_thcpu
        rgb_imgs, depth_imgs, times = self._render_rgbd_warp(requestedCameras,
                                                             want_rgb = rgb,
                                                             want_depth = depth,
                                                             vec_mask = vec_mask,
                                                             out_th_device = out_th_device,
                                                             out_rgb = out_rgb,
                                                             out_depth = out_depth,
                                                             use_fixed_shapes = use_fixed_shapes,
                                                             use_delayed = use_delayed)
        record_region_end("MjxAdapter.get_camera_images")
        return Renderings(rgb=rgb_imgs, depth=depth_imgs, times=times)

    def getRenderings(self,
                      requestedCameras : list[str],
                      vec_mask : th.Tensor | None = None,
                      out_th_device : th.device | None = None,
                      out : list[th.Tensor] | None = None,
                      depth : bool = False,
                      use_fixed_shapes : bool = False) -> tuple[list[th.Tensor], th.Tensor]:
        """Deprecated: use get_camera_images(), which can render rgb and depth in a single pass."""
        record_region_start("MjxAdapter.getRenderings")
        if out_th_device is None:
            out_th_device = self._out_th_device
        if not self._enable_rendering:
            raise RuntimeError(f"Called getRenderings, but rendering is not initialized. did you set enable_rendering?")
        if vec_mask is None:
            vec_mask = self._all_vecs_thcpu

        if self._render_backend == "warp":
            rgb_imgs, depth_imgs, times = self._render_rgbd_warp(requestedCameras,
                                                                 want_rgb = not depth,
                                                                 want_depth = depth,
                                                                 vec_mask = vec_mask,
                                                                 out_th_device = out_th_device,
                                                                 out_rgb = None if depth else out,
                                                                 out_depth = out if depth else None,
                                                                 use_fixed_shapes = use_fixed_shapes)
            r = (depth_imgs if depth else rgb_imgs), times
        else:
            if len(self._renderers)==0:
                raise RuntimeError("CPU rendering backend selected, but renderers were not initialized")
            if depth:
                r = self._render_depth(requestedCameras, vec_mask, out_th_device, out, use_fixed_shapes)
            else:
                r = self._render_rgb(requestedCameras, vec_mask, out_th_device, out, use_fixed_shapes)
        record_region_end("MjxAdapter.getRenderings")
        return r


    @override
    def getJointsState(self, requestedJoints : Sequence[tuple[str,str]] | th.Tensor | None = None, use_delayed : bool = False) -> th.Tensor:
        return self.getExtendedJointsState(requestedJoints, use_delayed=use_delayed)[:,:,:3] # only return pos, vel, cmd_eff, without acc and constr_eff

    
    @override
    def getExtendedJointsState(self, requestedJoints : Sequence[tuple[str,str]] | th.Tensor | None = None, use_delayed : bool = False) -> th.Tensor:
        if requestedJoints is not None and len(requestedJoints) == 0:
            return th.empty(size=(self._vec_size, 0, 5), dtype=th.float32, device=self._out_th_device)
        
        self._forward_if_needed()
        # Convert to torch first (zero-copy via DLPack), then reorder in torch (lower dispatch overhead than JAX)
        full_state = jax2th_copy(self._sim_state.mon_joint_state_pveae, th_device=self._out_th_device)
        if use_delayed:
            full_state = self._apply_delays("joints", full_state)
        if requestedJoints is None:
            return full_state
        # KeyError will propagate if joint doesn't exist or isn't monitored
        if isinstance(requestedJoints, th.Tensor):
            reorder_indices = requestedJoints
        else:
            reorder_indices = self.get_monitored_joints_ids(requestedJoints)
        return full_state[:, reorder_indices, :]

    def get_sim_elements_state(self,
                               joint_ids : Sequence[tuple[str,str]] | th.Tensor | None = None,
                               link_ids  : Sequence[tuple[str,str]] | th.Tensor | None = None,
                               return_jstates : bool = True,
                               return_lstates : bool = True,
                               return_accelerations : bool = True,
                               return_collisions : bool = True,
                               return_jstats : bool = True,
                               return_lstats : bool = True
                               ) -> SimElementsState:
        """Return the state of all monitored sim elements in a single call.

        Performs a single _forward_if_needed() and four zero-copy DLPack transfers,
        avoiding the repeated Python overhead of calling the individual getters.
        Reordering (if joint_ids / link_ids are provided) is done in torch after the transfer.

        Parameters
        ----------
        joint_ids : sequence of (model, joint) name tuples, pre-resolved th.Tensor of indices, or None.
            Subset and/or reordering of monitored joints to return.  None returns all monitored joints.
        link_ids : sequence of (model, link) name tuples, pre-resolved th.Tensor of indices, or None.
            Subset and/or reordering of monitored links to return.  None returns all monitored links.

        Returns
        -------
        SimElementsState
            joint_state_pveae  : (vec_size, J, 5)      pos, vel, cmd_effort, acc, actual_effort
            link_state         : (vec_size, L, 13)     pos_xyz, ori_xyzw, linvel_xyz, angvel_xyz
            link_acceleration  : (vec_size, L, 3)      local linear acceleration
            collision_mask     : (vec_size, P)          bool contact flags for all monitored pairs
            joint_stats_pvaee  : (vec_size, 4, J, 6)   [min,max,avg,std] of joint state over the step substeps (quantities ordered position, velocity, acceleration, command_effort, actual_effort, power)
            link_stats_v       : (vec_size, 4, L, 6)   [min,max,avg,std] of link linear+angular velocity over the step substeps
        """
        self._forward_if_needed()
        # The _sim_state arrays are donated to the jitted monitored data cache update, and jax overwrites
        # them without waiting for torch reads, so they are copied out through jax2th_copy, which keeps
        # the jax buffer alive until torch has actually read it.
        # The stats slices do allocate a new jax buffer, but an *unreferenced* one: it is freed as soon
        # as jax2th returns, while the reorder below is still only queued on torch's stream, so jax can
        # hand that memory to the next op and the reorder reads whatever landed there (this is how the
        # body absolute velocity came back holding the body position). They need the same copy.
        # Everything below works on owned buffers.
        jstate  = jax2th_copy(self._sim_state.mon_joint_state_pveae,     th_device=self._out_th_device) if return_jstates else None
        lstate  = jax2th_copy(self._sim_state.mon_link_state,            th_device=self._out_th_device) if return_lstates else None
        lacc    = jax2th_copy(self._sim_state.mon_link_acceleration,      th_device=self._out_th_device) if return_accelerations else None
        cmask   = jax2th_copy(self._sim_state.mon_collision_mask,         th_device=self._out_th_device) if return_collisions else None
        jstats  = jax2th_copy(self._sim_state.mon_joint_stats_arr_pvaeep[:, :4], th_device=self._out_th_device) if return_jstats else None  # (V,4,J,6)
        lstats  = jax2th_copy(self._sim_state.mon_links_stats_arr_v[:, :4],     th_device=self._out_th_device) if return_lstats else None  # (V,4,L,6)
        # Reorder joints in torch (avoids JAX retrace on dynamic indices)
        if joint_ids is not None:
            if not isinstance(joint_ids, th.Tensor):
                joint_ids = self.get_monitored_joints_ids(joint_ids)
            if return_jstates:
                jstate  = jstate[:,  joint_ids, :]
            if return_jstats:
                jstats  = jstats[:, :, joint_ids, :]
        # Reorder links in torch
        if link_ids is not None:
            if not isinstance(link_ids, th.Tensor):
                link_ids = self.get_monitored_links_ids(link_ids)
            if return_lstates:
                lstate  = lstate[:,  link_ids, :]
            if return_accelerations:
                lacc    = lacc[:,    link_ids, :]
            if return_lstats:
                lstats  = lstats[:, :, link_ids, :]
        return SimElementsState(joint_state_pveae=jstate,
                                link_state=lstate,
                                link_linacc=lacc,
                                collision_mask=cmask,
                                joint_stats_pvaeep=jstats,
                                link_stats_v=lstats)
    
    @staticmethod
    def _get_vec_joint_states_pveae(sim_conf : SimConf, mjx_data, jids : jnp.ndarray):
        return MjxAdapter._get_vec_joint_states_raw_pveae(  sim_conf.jnt_qposadr[jids],
                                                            sim_conf.jnt_dofadr[jids],
                                                            mjx_data)
    
    @staticmethod
    @jit_th_synced
    def _get_vec_joint_states_raw_pveae(qpadr, qvadr, mjx_data):
        # What should we use as torque readings?
        # - Emo Todorov here https://www.roboti.us/forum/index.php?threads/best-way-to-represent-robots-torque-sensors.4181 says 
        #     that qfrc_unc (now renamed to qfrc_smmooth) + qfrc_constraint shoudl give what a torque sensor would measure
        # - We also could use qfrc_applied, which is the torque we are applying, I think in most cases this should be correct
        # ggLog.info(f"qfrc_applied={mjx_data.qfrc_applied[:,qvadr]}\n"
        #            f"qfrc_smooth={mjx_data.qfrc_smooth[:,qvadr]}\n"
        #            f"qfrc_constraint={mjx_data.qfrc_constraint[:,qvadr]}"
        #            f"qfrc_passive={mjx_data.qfrc_constraint[:,qvadr]}"
        #            f"qfrc_bias={mjx_data.qfrc_constraint[:,qvadr]}")
        return MjxAdapter._get_vec_joint_states_raw_pveaec(qpadr, qvadr, mjx_data)[...,:5]
    
    @staticmethod
    @jit_th_synced
    def _get_vec_joint_states_raw_pveaec(qpadr, qvadr, mjx_data):
        # What should we use as torque readings?
        # - Emo Todorov here https://www.roboti.us/forum/index.php?threads/best-way-to-represent-robots-torque-sensors.4181 says 
        #     that qfrc_unc (now renamed to qfrc_smmooth) + qfrc_constraint shoudl give what a torque sensor would measure
        # - We also could use qfrc_applied, which is the torque we are applying, I think in most cases this should be correct
        # ggLog.info(f"qfrc_applied={mjx_data.qfrc_applied[:,qvadr]}\n"
        #            f"qfrc_smooth={mjx_data.qfrc_smooth[:,qvadr]}\n"
        #            f"qfrc_constraint={mjx_data.qfrc_constraint[:,qvadr]}"
        #            f"qfrc_passive={mjx_data.qfrc_constraint[:,qvadr]}"
        #            f"qfrc_bias={mjx_data.qfrc_constraint[:,qvadr]}")
        commanded_effort = mjx_data.qfrc_applied[:,qvadr] + mjx_data.qfrc_actuator[:,qvadr]
        # sensed_effort = mjx_data.qfrc_smooth[:,qvadr] + mjx_data.qfrc_constraint[:,qvadr]
        sensed_effort = commanded_effort + mjx_data.qfrc_passive[:,qvadr] + mjx_data.qfrc_constraint[:,qvadr]
        return jnp.stack([  mjx_data.qpos[:,qpadr],
                            mjx_data.qvel[:,qvadr],
                            commanded_effort, #commanded effort
                            mjx_data.qacc[:,qvadr],
                            sensed_effort, #actual effort
                            mjx_data.qfrc_constraint[:,qvadr]],
                            axis = 2)
    
    @staticmethod
    @jit_th_synced
    def _get_vec_joint_states_raw_pvae(qpadr, qvadr, mjx_data):
        return jnp.stack([  mjx_data.qpos[:,qpadr],
                            mjx_data.qvel[:,qvadr],
                            mjx_data.qacc[:,qvadr],
                            mjx_data.qfrc_applied[:,qvadr]], 
                            axis = 2)

    @staticmethod
    def _clear_step_stats(sim_state : SimState):
        return MjxAdapter._init_stats(sim_state)

    @staticmethod
    @partial(jit_th_synced, donate_argnames=["sim_state"])
    def _init_stats(sim_state : SimState):
        joint_stats_array = sim_state.mon_joint_stats_arr_pvaeep
        joint_stats_array = joint_stats_array.at[:,0].set(float("+inf")) # mins
        joint_stats_array = joint_stats_array.at[:,1].set(float("-inf")) # maxes
        joint_stats_array = joint_stats_array.at[:,2].set(0) # avg
        joint_stats_array = joint_stats_array.at[:,3].set(0) # std
        joint_stats_array = joint_stats_array.at[:,4].set(0)
        joint_stats_array = joint_stats_array.at[:,5].set(0)
        links_stats_array = sim_state.mon_links_stats_arr_v
        links_stats_array = links_stats_array.at[:,0].set(float("+inf")) # mins
        links_stats_array = links_stats_array.at[:,1].set(float("-inf")) # maxes
        links_stats_array = links_stats_array.at[:,2].set(0) # avg
        links_stats_array = links_stats_array.at[:,3].set(0) # std
        links_stats_array = links_stats_array.at[:,4].set(0)
        links_stats_array = links_stats_array.at[:,5].set(0)

        sim_state = sim_state.replace_d({"stats_step_count": jnp.zeros((joint_stats_array.shape[0],), dtype=jnp.float32), # per env, see _update_step_stats_arrs
                                         "mon_joint_stats_arr_pvaeep" : joint_stats_array,
                                         "mon_links_stats_arr_v" : links_stats_array})
        return sim_state

    @staticmethod
    @partial(jit_th_synced, donate_argnames=["sim_state"])
    def _update_step_stats_arrs(current_jstate_pvae : jnp.ndarray,
                                current_lstate_v : jnp.ndarray,
                                sim_state : SimState,
                                active : jnp.ndarray):
        # Only the envs in `active` (vec_size,) take this sample: a frozen env keeps the statistics of what it
        # actually simulated, however long the other envs keep running
        current_jstate_pvaee = current_jstate_pvae
        step_count = sim_state.stats_step_count + active.astype(sim_state.stats_step_count.dtype)
        count = jnp.maximum(step_count, 1)[:,None,None] # guards the envs that have no sample yet
        take = active[:,None,None]
        joint_stats_array = sim_state.mon_joint_stats_arr_pvaeep
        jvel = current_jstate_pvaee[:,:,1]
        jtorque = current_jstate_pvaee[:,:,2]
        power_spent = jnp.clip(jvel * jtorque, 0.0, 1e6)
        current_jstate_pvaeep   = jnp.concatenate([current_jstate_pvaee, power_spent[:,:,None]], axis=2)
        values_sum              = jnp.where(take, joint_stats_array[:,4] + current_jstate_pvaeep, joint_stats_array[:,4])
        values_sum_of_squares   = jnp.where(take, joint_stats_array[:,5] + jnp.square(current_jstate_pvaeep), joint_stats_array[:,5])
        values_min              = jnp.where(take, jnp.minimum(joint_stats_array[:,0], current_jstate_pvaeep), joint_stats_array[:,0])
        values_max              = jnp.where(take, jnp.maximum(joint_stats_array[:,1], current_jstate_pvaeep), joint_stats_array[:,1])
        values_avg              = values_sum/count
        values_std              = jnp.sqrt(jnp.clip(values_sum_of_squares/count-jnp.square(values_avg),min=0))
        joint_stats_array = joint_stats_array.at[:,0].set(values_min) # min
        joint_stats_array = joint_stats_array.at[:,1].set(values_max) # max
        joint_stats_array = joint_stats_array.at[:,2].set(values_avg) # average values
        joint_stats_array = joint_stats_array.at[:,3].set(values_std) # standard deviation
        joint_stats_array = joint_stats_array.at[:,4].set(values_sum) # sum of values
        joint_stats_array = joint_stats_array.at[:,5].set(values_sum_of_squares) # sum of squares

        link_stats_array = sim_state.mon_links_stats_arr_v
        link_stats_array = link_stats_array.at[:,4].set(jnp.where(take, link_stats_array[:,4] + current_lstate_v, link_stats_array[:,4])) # sum of values
        link_stats_array = link_stats_array.at[:,5].set(jnp.where(take, link_stats_array[:,5] + jnp.square(current_lstate_v), link_stats_array[:,5])) # sum of squares
        link_stats_array = link_stats_array.at[:,0].set(jnp.where(take, jnp.minimum(link_stats_array[:,0], current_lstate_v), link_stats_array[:,0])) # maybe it would be better to do this not per-component
        link_stats_array = link_stats_array.at[:,1].set(jnp.where(take, jnp.maximum(link_stats_array[:,1], current_lstate_v), link_stats_array[:,1]))
        link_stats_array = link_stats_array.at[:,2].set(link_stats_array[:,4]/count) # average values
        link_stats_array = link_stats_array.at[:,3].set(jnp.sqrt(jnp.clip(link_stats_array[:,5]/count-jnp.square(link_stats_array[:,2]),min=0))) # standard deviation


        sim_state = sim_state.replace_d({"stats_step_count" : step_count,
                                         "mon_joint_stats_arr_pvaeep" : joint_stats_array,
                                         "mon_links_stats_arr_v" : link_stats_array})
        # jax.debug.print("updated stats: count={c}, arr={arr}", c=step_count, arr=stats_array)
        return sim_state


    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _update_monitored_data_cache(self, sim_state : SimState, sim_conf : SimConf) -> SimState:
        replace = {}
        replace["mon_joint_state_pveae"] = MjxAdapter._get_vec_joint_states_raw_pveae(sim_conf.monitored_qpadr,
                                                                  sim_conf.monitored_qvadr,
                                                                  sim_state.mjx_data)
        body_link_state = MjxAdapter._get_links_state_jax(sim_conf.monitored_lids, sim_conf.body_rootid, sim_state.mjx_data)
        # Compute local link linear acceleration (only for bodies)
        body_link_acceleration = MjxAdapter._get_links_acceleration_static(
            sim_conf.monitored_lids, sim_conf.body_rootid, sim_state.mjx_data)
        # If there are monitored sites, compute their state and concatenate
        if sim_conf.monitored_sids.shape[0] > 0:
            site_link_state = MjxAdapter._get_sites_state_jax(sim_conf.monitored_sids, sim_conf.site_bodyid, sim_conf.body_rootid, sim_state.mjx_data)
            replace["mon_link_state"] = jnp.concatenate([body_link_state, site_link_state], axis=1)
            # Acceleration is unavailable for sites — fill with zeros here, replaced with NaN on the PyTorch side
            vec_size = body_link_state.shape[0]
            site_acceleration_zeros = jnp.zeros((vec_size, sim_conf.monitored_sids.shape[0], 3))
            replace["mon_link_acceleration"] = jnp.concatenate([body_link_acceleration, site_acceleration_zeros], axis=1)
        else:
            replace["mon_link_state"] = body_link_state
            replace["mon_link_acceleration"] = body_link_acceleration
        # Collision mask for monitored pairs — backend-specific path. self._mjx_impl is static
        # under jit, so the Python branch is resolved at trace time and only one path is traced.
        if self._mjx_impl == "warp":
            if sim_conf.pair_sensor_adrs.shape[0] > 0:
                replace["mon_collision_mask"] = sim_state.mjx_data.sensordata[:, sim_conf.pair_sensor_adrs] > 0
        else:
            if len(sim_conf.monitored_collision_pairs) > 0:
                replace["mon_collision_mask"] = MjxAdapter._check_collision_pairs_static(
                    sim_conf.monitored_collision_pairs, sim_conf.geom_bodyid, sim_state.mjx_data)
        # Store precomputed states
        sim_state = sim_state.replace_d(replace)
        return sim_state

    @staticmethod
    @partial(jit_th_synced, donate_argnames=["sim_state"])
    def _update_step_stats(sim_state : SimState, sim_conf : SimConf, active : jnp.ndarray | None = None) -> SimState:
        """Add the current state to the step statistics of the envs selected by `active` (vec_size,) bool,
        by default the envs being simulated, i.e. those not frozen by a zero timestep."""
        if active is None:
            active = sim_state.mjx_model.opt.timestep > 0
        jstate_pvaee = sim_state.mon_joint_state_pveae[:,:,[0,1,3,2,4]]
        lstate_v = sim_state.mon_link_state[:,:,7:13] # only linear velocity for stats
        sim_state = MjxAdapter._update_step_stats_arrs( jstate_pvaee,
                                                        lstate_v,
                                                        sim_state,
                                                        active)
        return sim_state

    @staticmethod
    @jit_th_synced
    def _check_collision_pairs_static(queried_body_pairs : jnp.ndarray, geom_bodyid : jnp.ndarray, mjx_data) -> jnp.ndarray:
        """Static version of collision pair checking for use in _update_step_stats.
        
        Parameters
        ----------
        queried_body_pairs : jnp.ndarray
            Shape (num_pairs, 2) with body id pairs to check
        geom_bodyid : jnp.ndarray
            Maps geom ids to body ids
        mjx_data : mjx.Data
            Current simulation data
            
        Returns
        -------
        jnp.ndarray
            Boolean array of shape (vec_size, num_pairs)
        """
        # Get active contacts
        active_contacts = mjx_data.contact.dist < mjx_data.contact.includemargin  # (vec_size, ncon)
        geom_pairs = mjx_data.contact.geom  # (vec_size, ncon, 2)
        geom_pairs = jnp.where(jnp.expand_dims(active_contacts, -1), geom_pairs, -1)
        colliding_body_pairs = geom_bodyid[geom_pairs]  # (vec_size, ncon, 2)
        
        # Check if any contact matches queried pairs (in either direction)
        # colliding_body_pairs: (vec_size, ncon, 2)
        # queried_body_pairs: (num_pairs, 2)
        colliding_expanded = jnp.expand_dims(colliding_body_pairs, 2)  # (vec_size, ncon, 1, 2)
        a_to_b = jnp.any(jnp.all(colliding_expanded == queried_body_pairs, axis=-1), axis=1)  # (vec_size, num_pairs)
        b_to_a = jnp.any(jnp.all(colliding_expanded == queried_body_pairs[:, [1, 0]], axis=-1), axis=1)
        return jnp.logical_or(a_to_b, b_to_a)

    @staticmethod
    @jit_th_synced
    def _get_links_acceleration_static(body_ids : jnp.ndarray, body_rootid : jnp.ndarray, mjx_data) -> jnp.ndarray:
        """Static version of local link linear acceleration computation for use in _update_step_stats."""
        @jax.vmap
        @jax.vmap
        def _transform_acceleration(com_linacc, com_angacc, com_linvel, com_angvel, com_offset_xyz, body_rotmat):
            local_angvel = body_rotmat.T @ com_angvel
            local_linvel = body_rotmat.T @ (com_linvel - jnp.cross(com_offset_xyz, com_angvel))
            acc = body_rotmat.T @ (com_linacc - jnp.cross(com_offset_xyz, com_angacc))
            correction = jnp.cross(local_angvel, local_linvel)
            return acc + correction
        
        com_linacc = mjx_data.cacc[:,body_ids,3:6]
        com_angacc = mjx_data.cacc[:,body_ids,:3]
        body_rotmat = mjx_data.xmat[:,body_ids]
        body_pos_xyz = mjx_data.xpos[:,body_ids]
        root_body_ids = body_rootid[body_ids]
        body_com_pos_xyz = mjx_data.subtree_com[:, root_body_ids]
        com_linvel = mjx_data.cvel[:,body_ids,3:6]
        com_angvel = mjx_data.cvel[:,body_ids,0:3]
        com_offset_xyz = body_pos_xyz - body_com_pos_xyz
        
        return _transform_acceleration(com_linacc, com_angacc, com_linvel, com_angvel, com_offset_xyz, body_rotmat)

    def _rebuild_step_stats_arrs(self):
        total_mon_links = self._sim_conf.monitored_lids.shape[0] + self._sim_conf.monitored_sids.shape[0]
        self._sim_state.mon_joint_stats_arr_pvaeep = jnp.zeros(shape=(self._static_sim_conf.vec_size, 6, self._sim_conf.monitored_jids.shape[0],6),
                                                        dtype=self._jax_float_dtype,
                                                        device=self._jax_device)
        self._sim_state.mon_links_stats_arr_v = jnp.zeros(shape=(self._static_sim_conf.vec_size, 6, total_mon_links, 6),
                                                        dtype=self._jax_float_dtype,
                                                        device=self._jax_device)
        # Initialize precomputed state arrays
        self._sim_state.mon_joint_state_pveae = jnp.zeros(shape=(self._static_sim_conf.vec_size, self._sim_conf.monitored_jids.shape[0], 5),
                                                        dtype=self._jax_float_dtype,
                                                        device=self._jax_device)
        self._sim_state.mon_link_state = jnp.zeros(shape=(self._static_sim_conf.vec_size, total_mon_links, 13),
                                                        dtype=self._jax_float_dtype,
                                                        device=self._jax_device)
        self._sim_state.mon_link_acceleration = jnp.zeros(shape=(self._static_sim_conf.vec_size, total_mon_links, 3),
                                                        dtype=self._jax_float_dtype,
                                                        device=self._jax_device)
        self._sim_state.mon_collision_mask = jnp.zeros(shape=(self._static_sim_conf.vec_size, self._sim_conf.monitored_collision_pairs.shape[0]),
                                                        dtype=jnp.bool_,
                                                        device=self._jax_device)

    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _reset_monitored_data_and_stats(self, sim_state : SimState, sim_conf : SimConf) -> SimState:
        # ggLog.info(f"resetting stats")
        sim_state = MjxAdapter._clear_step_stats(sim_state)
        sim_state = self._update_monitored_data_cache(sim_state, sim_conf)
        sim_state = MjxAdapter._update_step_stats(sim_state, sim_conf) # populate with current state, so that there are safe-ish values here
        return sim_state

    def get_joints_state_step_stats(self) -> th.Tensor:
        # a jax slice is not a selection: this is still a view of the donated buffer, so copy it out
        return jax2th_copy(self._sim_state.mon_joint_stats_arr_pvaeep[:,:4,:,:4], th_device=self._out_th_device)

    def get_joints_state_step_stats_extended(self) -> th.Tensor:
        return jax2th_copy(self._sim_state.mon_joint_stats_arr_pvaeep[:,:4], th_device=self._out_th_device)
    
    def get_links_state_step_stats(self) -> th.Tensor:
        # copied out before the reorder: a jax slice is a buffer nothing holds, see get_sim_elements_state
        stats = jax2th_copy(self._sim_state.mon_links_stats_arr_v[:,:4], th_device=self._out_th_device)
        return stats[:, :, self._mon_link_jax_to_user, :]

    @staticmethod
    @partial(jit_th_synced)
    def _get_links_state_jax(body_ids : jnp.ndarray, body_rootid : jnp.ndarray, mjx_data) -> jnp.ndarray:
        # cvel is com-based: its linear part is the velocity of the point that currently coincides with
        # the subtree com of the body's kinematic tree root, not of the body frame origin. Reporting it
        # as is next to xpos describes two different points, off by omega x (xpos - subtree_com): small
        # for a body near the robot com (a floating base), but meters per second for a swinging foot.
        # This is the same shift _transform_acceleration already does for the accelerations.
        com_angvel   = mjx_data.cvel[:,body_ids,0:3]
        com_linvel   = mjx_data.cvel[:,body_ids,3:6]
        body_pos     = mjx_data.xpos[:,body_ids]
        com_offset   = body_pos - mjx_data.subtree_com[:, body_rootid[body_ids]]
        frame_linvel = com_linvel + jnp.cross(com_angvel, com_offset)
        return jnp.concatenate([body_pos, # frame position
                                mjx_data.xquat[:,body_ids][:,:,[1,2,3,0]], # frame orientation
                                frame_linvel, # linear velocity of the frame origin
                                com_angvel], axis = -1) # angular velocity, the same about any point

    @staticmethod
    @partial(jit_th_synced)
    def _get_sites_state_jax(site_ids : jnp.ndarray, site_bodyid : jnp.ndarray, body_rootid : jnp.ndarray, mjx_data) -> jnp.ndarray:
        """Compute state for sites treated as links.
        Position from site_xpos, orientation from site_xmat->quat,
        velocity derived from parent body velocity via rigid body kinematics.
        """
        site_pos = mjx_data.site_xpos[:, site_ids]  # (V, S, 3)
        site_quat_xyzw = jax_mat_to_quat_xyzw(mjx_data.site_xmat[:, site_ids])  # (V, S, 4)
        # Derive velocity from parent body
        parent_body_ids = site_bodyid[site_ids]
        parent_cvel = mjx_data.cvel[:, parent_body_ids]  # (V, S, 6) = [angvel, linvel]
        parent_angvel = parent_cvel[:, :, 0:3]  # (V, S, 3)
        parent_com_linvel = parent_cvel[:, :, 3:6]  # (V, S, 3), at the subtree com, see _get_links_state_jax
        # The offset must be measured from the point cvel refers to, i.e. the subtree com of the tree
        # root, not from the parent body origin
        r = site_pos - mjx_data.subtree_com[:, body_rootid[parent_body_ids]]  # (V, S, 3)
        site_linvel = parent_com_linvel + jnp.cross(parent_angvel, r)  # (V, S, 3)
        site_angvel = parent_angvel  # same angular velocity as parent (rigidly attached)
        return jnp.concatenate([site_pos, site_quat_xyzw, site_linvel, site_angvel], axis=-1)  # (V, S, 13)
    
    @staticmethod
    @jit_th_synced
    def _get_links_com_state_jax(body_ids : jnp.ndarray, body_rootid : jnp.ndarray, mjx_data) -> jnp.ndarray:
        """ The COM orientation is aligned along the principal axes of inertia,
            as stated in https://mujoco.readthedocs.io/en/stable/XMLreference.html?#body-inertial
            I believe this means the x ends up on the highes inertia axis and so on
            So for example on the main body of a usual quadruped the x would point down, the y sideways and the z front/back
        """
        # Same shift as in _get_links_state_jax, here onto the body com (xipos) instead of the frame origin
        com_angvel  = mjx_data.cvel[:,body_ids,0:3]
        com_linvel  = mjx_data.cvel[:,body_ids,3:6]
        bodycom_pos = mjx_data.xipos[:,body_ids]
        com_offset  = bodycom_pos - mjx_data.subtree_com[:, body_rootid[body_ids]]
        return jnp.concatenate([bodycom_pos, # com position
                                jax_mat_to_quat_xyzw(mjx_data.ximat[:,body_ids]), # com orientation, see above
                                com_linvel + jnp.cross(com_angvel, com_offset), # linear velocity of the body com
                                com_angvel], axis = -1) # angular velocity, the same about any point
    
    @override
    def get_links_ids(self, link_names : Sequence[tuple[str,str]]):
        # Return the index among all links
        return jnp.array([self._lname2lid[ln] for ln in link_names], device=self._jax_device, dtype=jnp.uint16)
    
    @override
    def get_joints_ids(self, joint_names : Sequence[tuple[str,str]]):
        return jnp.array([self._jname2jid[jn] for jn in joint_names], device=self._jax_device)

    @override
    def get_monitored_links_ids(self, link_names : Sequence[tuple[str,str]]):
        # Return the index among the monitored links
        return th.as_tensor([self._monitored_lid_to_idx[self._lname2lid[ln]] for ln in link_names], dtype=th.long).to(self._out_th_device, non_blocking=self._out_cuda)

    @override
    def get_monitored_links_ids_names(self, link_ids : th.Tensor):
        # link_ids are indices into monitored links, return the corresponding names
        return [self._monitored_links[idx] for idx in link_ids.tolist()]

    @override
    def get_monitored_joints_ids(self, joint_names : Sequence[tuple[str,str]]):
        # Return the index among the monitored joints
        return th.as_tensor([self._monitored_jid_to_idx[self._jname2jid[jn]] for jn in joint_names], dtype=th.long).to(self._out_th_device, non_blocking=self._out_cuda)

    @override
    def get_monitored_joints_ids_names(self, joint_ids : th.Tensor):
        # joint_ids are indices into monitored joints, return the corresponding names
        return [self._monitored_joints[idx] for idx in joint_ids.tolist()]

    @override
    def getLinksState(self, requestedLinks : Sequence[tuple[str,str]] | th.Tensor | None = None, use_com_pose : bool = False, reference_frame : str = "world",
                      use_delayed : bool = False) -> th.Tensor:
        self._require_world_frame(reference_frame)
        if use_com_pose:
            raise ValueError(f"getLinksState: use_com_pose=True is not supported.")
        
        if requestedLinks is not None and len(requestedLinks) == 0:
            return th.empty(size=(self._vec_size, 0, 13), dtype=th.float32, device=self._out_th_device)
        
        self._forward_if_needed()
        # Convert to torch first (zero-copy via DLPack), then reorder in torch (lower dispatch overhead than JAX)
        full_state = jax2th_copy(self._sim_state.mon_link_state, th_device=self._out_th_device)
        record_time("getLinksState: got full state")
        # JAX stores [bodies|sites]; permute back to user-specified order
        full_state = full_state[:, self._mon_link_jax_to_user, :]
        if use_delayed:
            full_state = self._apply_delays("links", full_state)
        if requestedLinks is None:
            return full_state
        # Duck type: if element is tuple it's a name, otherwise assume lid
        # KeyError will propagate if link doesn't exist or isn't monitored
        if isinstance(requestedLinks, th.Tensor):
            reorder_indices = requestedLinks
        else:
            reorder_indices = self.get_monitored_links_ids(requestedLinks)
        ret = full_state[:, reorder_indices, :]
        record_time("getLinksState: reordered")

        return ret


    # @partial(jit_th_synced, static_argnums=(0,))
    # def _get_local_links_linear_acceleration_jax(self, body_ids : jnp.ndarray, mjx_data, mjx_model) -> jnp.ndarray:
    #     #Inspired by mujoco/mjx/_src/sensor.py:513
    #     @jax.vmap
    #     @jax.vmap
    #     def _transform_acceleration(com_linacc, com_angacc, com_linvel, com_angvel, com_offset_xyz, body_rotmat):
    #         local_angvel = body_rotmat.T @ com_angvel
    #         local_linvel = body_rotmat.T @ (com_linvel - jnp.cross(com_offset_xyz, com_angvel))
    #         acc = body_rotmat.T @ (com_linacc - jnp.cross(com_offset_xyz, com_angacc))
    #         correction = jnp.cross(local_angvel, local_linvel)
    #         return acc + correction
    #     com_linacc = mjx_data.cacc[:,body_ids,3:6] # com linear acceleration
    #     com_angacc = mjx_data.cacc[:,body_ids,:3] # com angular acceleration
    #     body_rotmat = mjx_data.xmat[:,body_ids]
    #     body_pos_xyz = mjx_data.xpos[:,body_ids] # body position
    #     root_body_ids = self._body_rootid[body_ids] # root body ids for each body
    #     body_com_pos_xyz = mjx_data.subtree_com[:, root_body_ids]
    #     com_linvel = mjx_data.cvel[:,body_ids,3:6]
    #     com_angvel = mjx_data.cvel[:,body_ids,0:3]
    #     com_offset_xyz = body_pos_xyz - body_com_pos_xyz

    #     frame_acc = _transform_acceleration(com_linacc, com_angacc, com_linvel, com_angvel, com_offset_xyz, body_rotmat)
    #     return frame_acc
    
    @override
    def get_local_link_linear_acceleration(self, requestedLinks : Sequence[tuple[str,str]] | th.Tensor | None = None) -> th.Tensor:
        record_region_start("MjxAdapter.get_local_link_linear_acceleration")
        if requestedLinks is not None and len(requestedLinks) == 0:
            return th.empty(size=(self._vec_size, 0, 3), dtype=th.float32, device=self._out_th_device)
        
        self._forward_if_needed()
        # Convert to torch first (zero-copy via DLPack), then reorder in torch (lower dispatch overhead than JAX)
        full_acc = jax2th_copy(self._sim_state.mon_link_acceleration, th_device=self._out_th_device)
        # Replace site entries with NaN (sites have no acceleration data, stored as zeros on JAX side to avoid jax_debug_nans)
        if self._mon_site_count > 0:
            full_acc[:, self._mon_body_count:, :] = float('nan')
        # JAX stores [bodies|sites]; permute back to user-specified order
        full_acc = full_acc[:, self._mon_link_jax_to_user, :]
        if requestedLinks is None:
            record_region_end("MjxAdapter.get_local_link_linear_acceleration")
            return full_acc
        # KeyError will propagate if link doesn't exist or isn't monitored
        if isinstance(requestedLinks, th.Tensor):
            reorder_indices = requestedLinks
        else:
            reorder_indices = self.get_monitored_links_ids(requestedLinks)
        record_region_end("MjxAdapter.get_local_link_linear_acceleration")
        return full_acc[:, reorder_indices, :]

    @override
    def resetWorld(self):
        """Reset the environmnet to its start configuration.

        Returns
        -------
        None
            Nothing is returned

        """
        # ggLog.info(f"MjxAdapter resetting")
        super().resetWorld()

        self._sim_state = self._sim_state.replace_d({   "mjx_data": copy.deepcopy(self._original_mjx_data),
                                                        "mjx_model": copy.deepcopy(self._original_mjx_model)})
        self._mj_data = copy.deepcopy(self._original_mj_data)
        self._mj_model = copy.deepcopy(self._original_mj_model)
        self._sim_state = self._reset_monitored_data_and_stats(self._sim_state, self._sim_conf)
        self._mark_forward_needed() # the restored data has not been forwarded in this configuration
        self.reset_delays()
        # self._recompute_mjxmodel_inaxes(self._sim_state.mjx_model)
        


    @override
    def getEnvTimeFromStartup(self) -> th.Tensor:
        """Simulation time of each environment since startup, float32 tensor of shape (vec_size,) on the output device.

        Environments frozen by run() report the time they actually simulated."""
        # Derived from the per-env substep counter, copied out of the (donated) simulation state on the jax side
        return jax2th_copy(self._sim_state.sim_substeps, self._out_th_device).to(th.float32)*self._sim_step_dt

    @partial(jit_th_synced, static_argnames=["self"], donate_argnames=("sim_state",))
    def _set_joint_state_data(self, sim_state : SimState, sim_conf : SimConf, vec_mask_jnp : jnp.ndarray, qpadr_qvadr : jnp.ndarray, js_pve : jnp.ndarray):
        qpadr = qpadr_qvadr[0]
        qvadr = qpadr_qvadr[1]
        new_qpos = sim_state.mjx_data.qpos.at[:, qpadr].set(
            jnp.where(vec_mask_jnp[:, None], js_pve[:, :, 0], sim_state.mjx_data.qpos[:, qpadr])
        )
        new_qvel = sim_state.mjx_data.qvel.at[:, qvadr].set(
            jnp.where(vec_mask_jnp[:, None], js_pve[:, :, 1], sim_state.mjx_data.qvel[:, qvadr])
        )
        new_qfrc_applied = sim_state.mjx_data.qfrc_applied.at[:, qvadr].set(
            jnp.where(vec_mask_jnp[:, None], js_pve[:, :, 2], sim_state.mjx_data.qfrc_applied[:, qvadr])
        )
        
        mjx_data = sim_state.mjx_data.replace(qpos=new_qpos, qvel=new_qvel, qfrc_applied=new_qfrc_applied)
        sim_state = sim_state.replace_v("mjx_data", mjx_data)
        # sim_state = MjxAdapter._reset_monitored_data_and_stats(sim_state, self._sim_conf)
        return sim_state

    # @staticmethod
    @partial(jit_th_synced, donate_argnames=["sim_state"], static_argnames=["self","vec_size","run_forward"])
    def _set_joints_and_links_state_data(   self,
                                            sim_state : SimState,
                                            sim_conf : SimConf,
                                            vec_size : int,
                                            run_forward : bool,
                                            vec_mask_jnp : jnp.ndarray,
                                            joint_qpadr_qvadr : jnp.ndarray,
                                            joint_states_pve : jnp.ndarray,
                                            mjmodel_lids : jnp.ndarray,
                                            mjmodel_pose_xyz_xyzw : jnp.ndarray,
                                            mjdata_qpadrs_qvadrs : jnp.ndarray,
                                            mjdata_poses_xyzxyzw_vel_xyzxyz : jnp.ndarray,
                                            mjmodel_geom_ids : jnp.ndarray,
                                            mjmodel_geom_slot : jnp.ndarray,
                                            mjmodel_geom_local_pos : jnp.ndarray,
                                            mjmodel_geom_local_mat : jnp.ndarray):
        sim_state = self._set_joint_state_data(sim_state,
                                               sim_conf,
                                               vec_mask_jnp,
                                               joint_qpadr_qvadr,
                                               joint_states_pve)
        sim_state = self._set_link_poses(sim_state,
                                              vec_size,
                                              mjmodel_lids,
                                              mjmodel_pose_xyz_xyzw,
                                              mjdata_qpadrs_qvadrs,
                                              mjdata_poses_xyzxyzw_vel_xyzxyz,
                                              vec_mask_jnp,
                                              mjmodel_geom_ids=mjmodel_geom_ids,
                                              mjmodel_geom_slot=mjmodel_geom_slot,
                                              mjmodel_geom_local_pos=mjmodel_geom_local_pos,
                                              mjmodel_geom_local_mat=mjmodel_geom_local_mat)
        if run_forward:
            sim_state = self._forward_all(sim_state, sim_conf)
        return sim_state

    def _resolve_joint_qpadr_qvadr(self, joint_names : Sequence[tuple[str,str]]) -> jnp.ndarray:
        """ Resolve joint names to their (2, njoints) qpos/dof address array on the jax device.

        The result depends only on the names and the (frozen) model, so it is cached per
        name-tuple: the dict lookups, the joint-type validation, and the host->device
        transfer run once per distinct name set instead of on every command build. The
        returned array must be treated as read-only (it is shared across calls).
        """
        key = tuple(map(tuple, joint_names))
        cached = self._joint_addr_cache.get(key)
        if cached is not None:
            return cached
        if len(key) == 0:
            qpadr_qvadr = jnp.array(np.empty((2, 0), dtype=np.int32), device=self._jax_device)
        else:
            jids = np.array([self._jname2jid[jn] for jn in key])
            joint_types = self._mj_model.jnt_type[jids]
            if not np.all(np.logical_or(joint_types == mjutils._mjtJoint.mjJNT_HINGE,
                                        joint_types == mjutils._mjtJoint.mjJNT_SLIDE)):
                raise RuntimeError(f"Cannot control set state for multi-dimensional joint, types = {list(zip(key, joint_types))}")
            qpadr_qvadr = jnp.array(np.stack([self._mj_model.jnt_qposadr[jids],
                                              self._mj_model.jnt_dofadr[jids]]),
                                    device=self._jax_device)
        self._joint_addr_cache[key] = qpadr_qvadr
        return qpadr_qvadr

    def _prepare_joint_set_data(self,
                                joint_names : Sequence[tuple[str,str]] | None = None,
                                joint_states_pve : th.Tensor | None = None,
                                ):
        if joint_names is None:
            if joint_states_pve is not None:
                raise ValueError("joint_states_pve was provided without joint_names")
            qpadr_qvadr = jnp.array(np.empty((2, 0), dtype=np.int32), device=self._jax_device)
            joint_states_pve_jnp = jnp.array(np.empty((self._vec_size, 0, 3), dtype=np.float32), device=self._jax_device)
            return qpadr_qvadr, joint_states_pve_jnp
        if joint_states_pve is None:
            raise ValueError("joint_names was provided without joint_states_pve")

        if self._check_sizes and joint_states_pve.size() != (self._vec_size, len(joint_names), 3):
            raise RuntimeError(f"joint_states_pve should have size {(self._vec_size, len(joint_names), 3)}, but it's {joint_states_pve.size()}")

        qpadr_qvadr = self._resolve_joint_qpadr_qvadr(joint_names)
        joint_states_pve_jnp = th2jax(joint_states_pve, jax_device=self._jax_device)
        return qpadr_qvadr, joint_states_pve_jnp

    def _resolve_link_set_addrs(self, link_names : Sequence[tuple[str,str]]):
        """ Resolve link names to the constant address/index arrays needed to set link states.

        Returns ``(mjmodel_lids, idx_without_parents, idx_connected_to_world_th,
        mjdata_qpadrs_qvadrs)``: the parentless-body ids and free-joint qpos/dof addresses
        (jax, on device) plus the torch index arrays that split the per-call state tensor into
        the two groups. These depend only on the names and the (frozen) model, so they are
        cached per name-tuple: the validation and host->device transfers run once per distinct
        name set. The returned arrays must be treated as read-only (they are shared across calls).
        """
        key = tuple(map(tuple, link_names))
        cached = self._link_addr_cache.get(key)
        if cached is not None:
            return cached

        link_ids = np.array([self._lname2lid[ln] for ln in key])
        site_mask = link_ids >= self._nbody
        if np.any(site_mask):
            site_names = np.array(key)[site_mask]
            raise RuntimeError(f"Cannot set state for sites (they are kinematic, attached to a body): {site_names.tolist()}")
        root_body_ids = self._mj_model.body_rootid[link_ids]
        body_jnt_nums = self._mj_model.body_jntnum[link_ids]
        body_parent_ids = self._mj_model.body_parentid[link_ids]

        are_all_lids_root_bodies = np.all(root_body_ids == link_ids)
        if not are_all_lids_root_bodies:
            nonroot_lids = np.array(key)[root_body_ids != link_ids]
            raise RuntimeError(f"All links in setLinksStateDirect must be root bodies, but links {nonroot_lids} are not.")
        are_links_world = link_ids == 0
        if np.any(are_links_world):
            world_lids = np.array(key)[are_links_world]
            raise RuntimeError(f"Cannot set state for world link, but links {world_lids} are among the requested ones.")

        links_without_parents_mask = np.logical_and(body_jnt_nums == 0, body_parent_ids == 0)
        idx_without_parents = th.as_tensor(np.nonzero(links_without_parents_mask)[0]).to(self._out_th_device, non_blocking=self._out_cuda)
        lids_without_parents = link_ids[links_without_parents_mask]
        mjmodel_lids = jnp.array(lids_without_parents, device=self._jax_device)

        links_conected_to_world_mask = np.logical_and(body_jnt_nums == 1, body_parent_ids == 0)
        idx_connected_to_world = np.nonzero(links_conected_to_world_mask)[0]
        idx_connected_to_world_th = th.as_tensor(idx_connected_to_world).to(self._out_th_device, non_blocking=self._out_cuda)
        lids_connected_to_world = link_ids[links_conected_to_world_mask]

        link_joint_ids = self._mj_model.body_jntadr[lids_connected_to_world]
        link_joint_types = self._mj_model.jnt_type[link_joint_ids]
        all_free_joints_mask = link_joint_types == mjutils._mjtJoint.mjJNT_FREE
        if not np.all(all_free_joints_mask):
            non_free_joints_lids = lids_connected_to_world[~all_free_joints_mask]
            raise RuntimeError(f"Cannot set state for links connected to world with non-free joint, but links {non_free_joints_lids} are among the requested ones.")

        mjdata_qpadrs_qvadrs = jnp.array(np.stack([self._mj_model.jnt_qposadr[link_joint_ids],
                                                   self._mj_model.jnt_dofadr[link_joint_ids]], axis=0),
                                         device=self._jax_device)

        uncategorized_mask = ~(links_without_parents_mask | links_conected_to_world_mask)
        if np.any(uncategorized_mask):
            uncategorized_names = np.array(key)[uncategorized_mask]
            raise RuntimeError(f"Links {uncategorized_names.tolist()} are neither parentless bodies nor free-joint bodies connected to world, cannot set their state.")

        # Geoms of the parentless (fixed) bodies, in the same slot order as mjmodel_lids /
        # mjmodel_pose_xyz_xyzw. Needed because the warp backend bakes static geoms' world
        # poses at put_model time and never recomputes geom_xpos/geom_xmat for them during
        # forward; _set_link_poses recomputes them from the target body pose so collision and
        # rendering track the moved body. (See _set_link_poses for details.)
        geom_bodyid = self._mj_model.geom_bodyid
        geom_ids_list = []
        geom_slot_list = []
        for slot, body_lid in enumerate(lids_without_parents):
            g = np.nonzero(geom_bodyid == body_lid)[0]
            geom_ids_list.append(g)
            geom_slot_list.append(np.full(g.shape, slot, dtype=np.int32))
        if len(geom_ids_list) > 0:
            geom_ids_np = np.concatenate(geom_ids_list).astype(np.int32)
            geom_slot_np = np.concatenate(geom_slot_list).astype(np.int32)
        else:
            geom_ids_np = np.empty((0,), dtype=np.int32)
            geom_slot_np = np.empty((0,), dtype=np.int32)
        geom_local_pos_np = self._mj_model.geom_pos[geom_ids_np].astype(np.float32)   # (G,3)
        geom_local_quat_np = self._mj_model.geom_quat[geom_ids_np].astype(np.float32)  # (G,4) wxyz
        gw, gx, gy, gz = (geom_local_quat_np[:, 0], geom_local_quat_np[:, 1],
                          geom_local_quat_np[:, 2], geom_local_quat_np[:, 3])
        geom_local_mat_np = np.stack([
            np.stack([1 - 2 * (gy * gy + gz * gz), 2 * (gx * gy - gw * gz),     2 * (gx * gz + gw * gy)],     axis=-1),
            np.stack([2 * (gx * gy + gw * gz),     1 - 2 * (gx * gx + gz * gz), 2 * (gy * gz - gw * gx)],     axis=-1),
            np.stack([2 * (gx * gz - gw * gy),     2 * (gy * gz + gw * gx),     1 - 2 * (gx * gx + gy * gy)], axis=-1),
        ], axis=-2).astype(np.float32)  # (G,3,3)
        mjmodel_geom_ids = jnp.array(geom_ids_np, device=self._jax_device)
        mjmodel_geom_slot = jnp.array(geom_slot_np, device=self._jax_device)
        mjmodel_geom_local_pos = jnp.array(geom_local_pos_np, device=self._jax_device)
        mjmodel_geom_local_mat = jnp.array(geom_local_mat_np, device=self._jax_device)

        resolved = (mjmodel_lids, idx_without_parents, idx_connected_to_world_th, mjdata_qpadrs_qvadrs,
                    mjmodel_geom_ids, mjmodel_geom_slot, mjmodel_geom_local_pos, mjmodel_geom_local_mat)
        self._link_addr_cache[key] = resolved
        return resolved

    def _prepare_links_set_data(self, link_names: Sequence[tuple[str, str]] | None = None,
                                link_states_pose_vel: th.Tensor | None = None):
        if link_names is None:
            if link_states_pose_vel is not None:
                raise ValueError("link_states_pose_vel was provided without link_names")
            mjmodel_lids = jnp.array(np.empty((0,), dtype=np.int32), device=self._jax_device)
            mjmodel_pose_xyz_xyzw = jnp.array(np.empty((self._vec_size, 0, 13), dtype=np.float32), device=self._jax_device)
            mjdata_qpadrs_qvadrs = jnp.array(np.empty((2, 0), dtype=np.int32), device=self._jax_device)
            mjdata_poses_xyzxyzw_vel_xyzxyz = jnp.array(np.empty((self._vec_size, 0, 13), dtype=np.float32), device=self._jax_device)
            mjmodel_geom_ids = jnp.array(np.empty((0,), dtype=np.int32), device=self._jax_device)
            mjmodel_geom_slot = jnp.array(np.empty((0,), dtype=np.int32), device=self._jax_device)
            mjmodel_geom_local_pos = jnp.array(np.empty((0, 3), dtype=np.float32), device=self._jax_device)
            mjmodel_geom_local_mat = jnp.array(np.empty((0, 3, 3), dtype=np.float32), device=self._jax_device)
            return (mjmodel_lids, mjmodel_pose_xyz_xyzw, mjdata_qpadrs_qvadrs, mjdata_poses_xyzxyzw_vel_xyzxyz,
                    mjmodel_geom_ids, mjmodel_geom_slot, mjmodel_geom_local_pos, mjmodel_geom_local_mat)
        if link_states_pose_vel is None:
            raise ValueError("link_names was provided without link_states_pose_vel")

        (mjmodel_lids,
         idx_without_parents,
         idx_connected_to_world_th,
         mjdata_qpadrs_qvadrs,
         mjmodel_geom_ids,
         mjmodel_geom_slot,
         mjmodel_geom_local_pos,
         mjmodel_geom_local_mat) = self._resolve_link_set_addrs(link_names)

        link_states_pose_vel = link_states_pose_vel.to(self._out_th_device, non_blocking=self._out_cuda)
        mjmodel_pose_xyz_xyzw = th2jax(link_states_pose_vel[:, idx_without_parents], jax_device=self._jax_device)
        mjdata_poses_xyzxyzw_vel_xyzxyz = th2jax(link_states_pose_vel[:, idx_connected_to_world_th], jax_device=self._jax_device)
        return (mjmodel_lids, mjmodel_pose_xyz_xyzw, mjdata_qpadrs_qvadrs, mjdata_poses_xyzxyzw_vel_xyzxyz,
                mjmodel_geom_ids, mjmodel_geom_slot, mjmodel_geom_local_pos, mjmodel_geom_local_mat)

    @override
    def setJointsAndLinksStateDirect(self,
                                     joint_names : Sequence[tuple[str,str]] | None = None,
                                     joint_states_pve : th.Tensor | None = None,
                                     link_names : Sequence[tuple[str,str]] | None = None,
                                     link_states_pose_vel : th.Tensor | None = None,
                                     vec_mask : th.Tensor | None = None):
        record_region_start("MjxAdapter.setJointsAndLinksStateDirect")

        

        

        if joint_names is None and link_names is None:
            record_region_end("MjxAdapter.setJointsAndLinksStateDirect")
            return

        if vec_mask is not None:
            vec_mask_jnp = th2jax(vec_mask, jax_device=self._jax_device)
        else:
            vec_mask_jnp = self._all_vecs
        record_time("MjxAdapter.setJointsAndLinksStateDirect: got vec_mask_jnp")

        joint_qpadr_qvadr, joint_states_pve_jnp = self._prepare_joint_set_data(joint_names, joint_states_pve)
        record_time("MjxAdapter.setJointsAndLinksStateDirect: prepared joint data")

        (mjmodel_lids,
         mjmodel_pose_xyz_xyzw,
         mjdata_qpadrs_qvadrs,
         mjdata_poses_xyzxyzw_vel_xyzxyz,
         mjmodel_geom_ids,
         mjmodel_geom_slot,
         mjmodel_geom_local_pos,
         mjmodel_geom_local_mat) = self._prepare_links_set_data(link_names, link_states_pose_vel)
        record_time("MjxAdapter.setJointsAndLinksStateDirect: prepared link data")

        self._sim_state = self._set_joints_and_links_state_data(sim_state = self._sim_state,
                                                                sim_conf = self._sim_conf,
                                                                vec_size = self._vec_size,
                                                                run_forward = False,
                                                                vec_mask_jnp = vec_mask_jnp,
                                                                joint_qpadr_qvadr = joint_qpadr_qvadr,
                                                                joint_states_pve = joint_states_pve_jnp,
                                                                mjmodel_lids = mjmodel_lids,
                                                                mjmodel_pose_xyz_xyzw = mjmodel_pose_xyz_xyzw,
                                                                mjdata_qpadrs_qvadrs = mjdata_qpadrs_qvadrs,
                                                                mjdata_poses_xyzxyzw_vel_xyzxyz = mjdata_poses_xyzxyzw_vel_xyzxyz,
                                                                mjmodel_geom_ids = mjmodel_geom_ids,
                                                                mjmodel_geom_slot = mjmodel_geom_slot,
                                                                mjmodel_geom_local_pos = mjmodel_geom_local_pos,
                                                                mjmodel_geom_local_mat = mjmodel_geom_local_mat)
        record_time("MjxAdapter.setJointsAndLinksStateDirect: setted data")

        self._mark_forward_needed()
        record_region_end("MjxAdapter.setJointsAndLinksStateDirect")

    def _empty_jax_array(self, shape : tuple[int, ...], dtype) -> jnp.ndarray:
        # jax arrays are immutable, so the same empty array can be handed out every time
        key = (tuple(shape), jnp.dtype(dtype))
        arr = self._empty_jax_arrays.get(key)
        if arr is None:
            arr = jnp.empty(shape, dtype=dtype, device=self._jax_device)
            self._empty_jax_arrays[key] = arr
        return arr

    def _to_jax_ids(self, ids : Sequence[int] | np.ndarray | jnp.ndarray, to_dof_adr : bool = False) -> jnp.ndarray:
        """ids as an int32 jax array, mapped from joint ids to dof addresses if to_dof_adr is True.
        Results for jax arrays, which are immutable, are cached by identity, so passing the same array again is free."""
        if not isinstance(ids, jax.Array):
            jids = jnp.array(ids, dtype=jnp.int32, device=self._jax_device)
            return self._sim_conf.jnt_dofadr[jids] if to_dof_adr else jids
        key = (id(ids), to_dof_adr)
        cached = self._jax_ids_cache.get(key)
        if cached is not None and cached[0] is ids and cached[1] is self._sim_conf.jnt_dofadr:
            self._jax_ids_cache.move_to_end(key)
            return cached[2]
        jids = jnp.asarray(ids, dtype=jnp.int32, device=self._jax_device)
        if to_dof_adr:
            jids = self._sim_conf.jnt_dofadr[jids]
        self._jax_ids_cache[key] = (ids, self._sim_conf.jnt_dofadr, jids) # holding ids keeps its id() from being reused
        if len(self._jax_ids_cache) > 64:
            self._jax_ids_cache.popitem(last=False)
        return jids

    def _vec_mask_to_jax(self, vec_mask : th.Tensor | None) -> jnp.ndarray:
        if vec_mask is None:
            return self._all_vecs
        return th2jax(vec_mask, jax_device=self._jax_device)

    def run_command_sequence(self, command_sequence : Sequence[PublicCommand | None],
                                    forward_if_needed : bool = True):
        record_region_start("MjxAdapter.run_command_sequence")
        if len(command_sequence) == 0:
            record_region_end("MjxAdapter.run_command_sequence")
            return

        internal_commands = []
        has_effects = False
        forward_needed = self._forward_needed

        for command in command_sequence:
            if command is None:
                continue
            internal_command = command.build_internal_command(self)
            record_time(f"MjxAdapter.run_command_sequence: built internal command {type(internal_command).__name__}") 
            internal_commands.append(internal_command)
            has_effects = has_effects or internal_command.has_effect()
            if internal_command.runs_forward():
                forward_needed = False
            if internal_command.marks_forward_needed():
                forward_needed = True
        if forward_needed and forward_if_needed:
            internal_commands.append(ForwardCommand().build_internal_command(self))
            record_time(f"MjxAdapter.run_command_sequence: built internal command forward") 
            forward_needed = False

        record_time("MjxAdapter.run_command_sequence: built internal commands") 
        if not has_effects:
            record_region_end("MjxAdapter.run_command_sequence")
            return

        self._sim_state = self._run_command_sequence_jax(
            sim_state=self._sim_state,
            sim_conf=self._sim_conf,
            static_sim_conf=self._static_sim_conf,
            internal_commands=tuple(internal_commands)
        )
        self._forward_needed = forward_needed
        record_region_end("MjxAdapter.run_command_sequence")

    @partial(jit_th_synced, static_argnames=("self","static_sim_conf"), donate_argnames=("sim_state",))
    def _run_command_sequence_jax(self,
                                  sim_state : SimState,
                                  sim_conf : SimConf,
                                  static_sim_conf : StaticSimConf,
                                  internal_commands : tuple[_InternalCommand, ...]) -> SimState:
        for internal_command in internal_commands:
            sim_state = internal_command.run_jax(self,
                                                 sim_state=sim_state,
                                                 sim_conf=sim_conf,
                                                 static_sim_conf=static_sim_conf)
        return sim_state

    @override    
    def setJointsStateDirect(self, joint_names : list[tuple[str,str]], joint_states_pve : th.Tensor, vec_mask : th.Tensor | None = None):
        # ggLog.info(f"setJointsStateDirect(\n{joint_names}, \n{joint_states_pve}, \n{vec_mask})")

        record_region_start("MjxAdapter.setJointsStateDirect")
        vec_mask_jnp = self._vec_mask_to_jax(vec_mask)
        qpadr_qvadr, js_pve = self._prepare_joint_set_data(joint_names, joint_states_pve)
        record_time("MjxAdapter.setJointsStateDirect: prepared data")
        self._sim_state = self._set_joint_state_data(self._sim_state, self._sim_conf, vec_mask_jnp, qpadr_qvadr, js_pve)
        record_time("MjxAdapter.setJointsStateDirect: setted data")

        # self._sim_state = MjxAdapter._reset_step_stats(self._sim_state, self._sim_conf)
        self._mark_forward_needed()
        record_region_end("MjxAdapter.setJointsStateDirect")

        # self._update_gui(force=True)
        # ggLog.info(f"setted_jstate Simtime [{self._simTime:.9f}] step [{self._sim_step_count_since_build}] monitored jstate:\n{self._get_vec_joint_states_raw_pvea(self._monitored_qpadr, self._monitored_qvadr, self._sim_state.mjx_data)}")


    def _update_gui(self, force : bool = False):
        if self._show_gui and (time.monotonic() - self._last_gui_update_wtime > 1/self._gui_freq or force):
            self._forward_if_needed()
            mjx.get_data_into(self._viewer_mj_data,self._mj_model, jax.tree_util.tree_map(lambda l: l[self._gui_env_index], self._sim_state.mjx_data))
            self._sync_mj_model_geometry(self._gui_env_index)
            self._last_gui_update_wtime = time.monotonic()
            self._viewer.sync()

    @staticmethod
    @partial(jit_th_synced, donate_argnames=["sim_state"], static_argnames=["vec_size"])
    def _set_link_poses(sim_state : SimState,
                        vec_size : int,
                        mjmodel_lids : jnp.ndarray,
                        mjmodel_pose_xyz_xyzw : jnp.ndarray,
                        mjdata_qpadrs_qvadrs : jnp.ndarray,
                        mjdata_poses_xyzxyzw_vel_xyzxyz : jnp.ndarray,
                        vec_mask_jnp : jnp.ndarray,
                        mjmodel_geom_ids : jnp.ndarray,
                        mjmodel_geom_slot : jnp.ndarray,
                        mjmodel_geom_local_pos : jnp.ndarray,
                        mjmodel_geom_local_mat : jnp.ndarray):
        """ Set the state of links by changing both mjmodel (for bodies with no parent joint) and mjdata (for bodies with a parent joint), using the same vec_mask_jnp to decide which envs to update in either case.
            Referenced MjData joints are assumed to be free joints.

        Parameters
        ----------
        sim_state : SimState
            The current simulation state to update
        mjmodel_lids : jnp.ndarray
            The link ids corresponding to the bodies to update, used for updating the mjmodel
        mjmodel_body_pos : jnp.ndarray
            The new body positions to set in the mjmodel, for bodies with no parent joint
        mjmodel_body_quat_xyzw : jnp.ndarray
            The new body quaternions to set in the mjmodel, for bodies with no parent joint
        mjdata_qpadrs : jnp.ndarray
            The joint position ids to set in the mjdata, for bodies with a parent joint
        mjdata_qvadrs : jnp.ndarray
            The joint velocities ids to set in the mjdata, for bodies with a parent joint
        mjdata_poses_xyz_xyzw : jnp.ndarray
            The new joint poses to set in the mjdata, for bodies with a parent joint, in xyz+xyzw format (will be converted to qpos format within the function)
        mjdata_vels : jnp.ndarray
            The new joint velocities to set in the mjdata, for bodies with a parent joint, in xyz+rpy format (will be converted to qvel format within the function)
        vec_mask_jnp : jnp.ndarray
            Mask of shape (vec_size,) indicating which environments to update

        """
        new_model_body_pos = sim_state.mjx_model.body_pos.at[:,mjmodel_lids].set(
            jnp.where(vec_mask_jnp[:, None, None], mjmodel_pose_xyz_xyzw[:,:,:3], sim_state.mjx_model.body_pos[:, mjmodel_lids])
        )
        # Normalize the incoming body quaternions like C mujoco's mj_kinematics does (mju_normalize4):
        # mjx does not normalize body_quat, so a near-zero quat would silently produce a degenerate
        # (all-zero) rotation matrix. Match mujoco's semantics: near-zero -> identity, else unit-normalize.
        new_quats_wxyz = mjmodel_pose_xyz_xyzw[:,:,[6,3,4,5]]
        quat_norms = jnp.linalg.norm(new_quats_wxyz, axis=-1, keepdims=True)
        new_quats_wxyz = jnp.where(quat_norms < 1e-15,
                                   jnp.array([1.0, 0.0, 0.0, 0.0]),
                                   new_quats_wxyz / jnp.maximum(quat_norms, 1e-15))
        new_model_body_quat = sim_state.mjx_model.body_quat.at[:,mjmodel_lids].set(
            jnp.where(vec_mask_jnp[:, None, None], new_quats_wxyz, sim_state.mjx_model.body_quat[:, mjmodel_lids])
        )
        
        qpadrs = mjdata_qpadrs_qvadrs[0]
        qvadrs = mjdata_qpadrs_qvadrs[1]

        njoints = qpadrs.shape[0]
        all_qpadrs = (qpadrs[:,None] + jnp.arange(7)).flatten() # free joints have 7 dof, flatten for all dof ids
        mjdata_poses_xyz_wxyz = mjdata_poses_xyzxyzw_vel_xyzxyz[:,:,[0,1,2,6,3,4,5]] # convert to wxyz for free joints
        all_poses = mjdata_poses_xyz_wxyz.reshape(vec_size, njoints*7) # flatten within each env
        new_qpos = sim_state.mjx_data.qpos.at[:, all_qpadrs].set(
            jnp.where(vec_mask_jnp[:, None], all_poses, sim_state.mjx_data.qpos[:, all_qpadrs])
        )
        
        all_qvadrs = (qvadrs[:,None] + jnp.arange(6)).flatten() # free joints have 6 dof, flatten for all dof ids
        mjdata_vels_xyzxyz = mjdata_poses_xyzxyzw_vel_xyzxyz[:,:,7:]
        all_vels = mjdata_vels_xyzxyz.reshape(vec_size, njoints*6) # flatten within each env
        new_qvel = sim_state.mjx_data.qvel.at[:, all_qvadrs].set(
            jnp.where(vec_mask_jnp[:, None], all_vels, sim_state.mjx_data.qvel[:, all_qvadrs])
        )

        # Keep the moved fixed bodies' geom WORLD poses (geom_xpos/geom_xmat) in sync with the
        # new body_pos/body_quat. The warp backend bakes world-attached (DoF-less) geoms at
        # put_model time and does NOT recompute geom_xpos/geom_xmat for them during forward, so
        # without this the body xpos moves but its collision geometry and the render BVH stay at
        # the original pose (object falls through / renders at the origin). We recompute them here
        # from the target body pose. Harmless under the jax backend (forward recomputes them).
        # mjmodel_geom_ids/slot/local_* are empty when no fixed body is being set, in which case
        # this is a no-op (the branch is on a static shape, so it is jit-safe).
        if mjmodel_geom_ids.shape[0] > 0:
            body_xyz = mjmodel_pose_xyz_xyzw[:, :, :3]                       # (V, F, 3) target pos
            bw = new_quats_wxyz[..., 0]; bx = new_quats_wxyz[..., 1]
            by = new_quats_wxyz[..., 2]; bz = new_quats_wxyz[..., 3]
            body_mat = jnp.stack([
                jnp.stack([1 - 2 * (by * by + bz * bz), 2 * (bx * by - bw * bz),     2 * (bx * bz + bw * by)],     axis=-1),
                jnp.stack([2 * (bx * by + bw * bz),     1 - 2 * (bx * bx + bz * bz), 2 * (by * bz - bw * bx)],     axis=-1),
                jnp.stack([2 * (bx * bz - bw * by),     2 * (by * bz + bw * bx),     1 - 2 * (bx * bx + by * by)], axis=-1),
            ], axis=-2)                                                      # (V, F, 3, 3)
            g_body_xyz = body_xyz[:, mjmodel_geom_slot]                      # (V, G, 3)
            g_body_mat = body_mat[:, mjmodel_geom_slot]                      # (V, G, 3, 3)
            g_xpos = g_body_xyz + jnp.einsum("vgij,gj->vgi", g_body_mat, mjmodel_geom_local_pos)
            g_xmat = jnp.einsum("vgij,gjk->vgik", g_body_mat, mjmodel_geom_local_mat)
            new_geom_xpos = sim_state.mjx_data.geom_xpos.at[:, mjmodel_geom_ids].set(
                jnp.where(vec_mask_jnp[:, None, None], g_xpos, sim_state.mjx_data.geom_xpos[:, mjmodel_geom_ids])
            )
            new_geom_xmat = sim_state.mjx_data.geom_xmat.at[:, mjmodel_geom_ids].set(
                jnp.where(vec_mask_jnp[:, None, None, None], g_xmat, sim_state.mjx_data.geom_xmat[:, mjmodel_geom_ids])
            )
        else:
            new_geom_xpos = sim_state.mjx_data.geom_xpos
            new_geom_xmat = sim_state.mjx_data.geom_xmat

        mjx_data = sim_state.mjx_data.replace(qpos=new_qpos, qvel=new_qvel,
                                              geom_xpos=new_geom_xpos, geom_xmat=new_geom_xmat)
        mjx_model = sim_state.mjx_model.replace(body_pos=new_model_body_pos, body_quat=new_model_body_quat)
        sim_state = sim_state.replace_d({"mjx_data": mjx_data, "mjx_model": mjx_model})
        return sim_state
        

    @override
    def setLinksStateDirect(self, link_names : list[tuple[str,str]], link_states_pose_vel : th.Tensor, vec_mask : th.Tensor | None = None):

        record_region_start("mjxAdapter.setLinksStateDirect")
        vec_mask_jnp = self._vec_mask_to_jax(vec_mask)

        # - bodies with no parents must be moved changing the mjmodel,
        #   these can be set directly by knowing the lid
        # - bodies attached with one joint to the world must be moved changing mjdata,
        #   these can be set by knowing the lid and the parent joint id
        (mjmodel_lids,
         mjmodel_pose_xyz_xyzw,
         mjdata_qpadrs_qvadrs,
         mjdata_poses_xyzxyzw_vel_xyzxyz,
         mjmodel_geom_ids,
         mjmodel_geom_slot,
         mjmodel_geom_local_pos,
         mjmodel_geom_local_mat) = self._prepare_links_set_data(link_names, link_states_pose_vel)
        record_time("prepared data")
        self._sim_state = self._set_link_poses( self._sim_state,
                                                self._static_sim_conf.vec_size,
                                                mjmodel_lids = mjmodel_lids,
                                                mjmodel_pose_xyz_xyzw = mjmodel_pose_xyz_xyzw,
                                                mjdata_qpadrs_qvadrs = mjdata_qpadrs_qvadrs,
                                                mjdata_poses_xyzxyzw_vel_xyzxyz = mjdata_poses_xyzxyzw_vel_xyzxyz,
                                                vec_mask_jnp = vec_mask_jnp,
                                                mjmodel_geom_ids = mjmodel_geom_ids,
                                                mjmodel_geom_slot = mjmodel_geom_slot,
                                                mjmodel_geom_local_pos = mjmodel_geom_local_pos,
                                                mjmodel_geom_local_mat = mjmodel_geom_local_mat)
        record_region_end("mjxAdapter.setLinksStateDirect")

        self._mark_forward_needed()
    
    def _mark_forward_needed(self):
        self._forward_needed = True

    @partial(jit_th_synced, static_argnames=("self",), donate_argnames=("sim_state",))
    def _forward_all(self, sim_state : SimState, sim_conf: SimConf) -> SimState:
        data = self._mjx_forward(sim_state.mjx_model, sim_state.mjx_data)
        sim_state = sim_state.replace_v("mjx_data", data)
        sim_state = self._update_monitored_data_cache(sim_state, sim_conf)
        return sim_state

    def _forward_if_needed(self):
        record_region_start("MjxAdapter._forward_if_needed")
        if self._forward_needed:
            # self._check_model_inaxes()
            self._sim_state = self._forward_all(self._sim_state, self._sim_conf)
            record_time("MjxAdapter._forward_if_needed: forward done")
            self._forward_needed = False
        record_region_end("MjxAdapter._forward_if_needed")

    def _check_model_inaxes(self):
        # from jax._src.tree_util import prefix_errors
        # all_errors = prefix_errors(self._mjx_model_in_axes, self._sim_state.mjx_model)
        # print(f"{get_caller_info()} prefix check= {all_errors[0]('in_axes')}")
        pass

    @override
    def setupLight(self):
        raise NotImplementedError()

    @override
    def spawn_models(self, models : Sequence[ModelSpawnDef]) -> list[str]:
        raise NotImplementedError("Cannot spawn after simulation setup")

    @override
    def delete_model(self, model_name : str):
        """Remove a model from all of the simulations
        Parameters
        ----------
        model_name : str
            Name of the model to be removed
        """
        raise NotImplementedError()
    
    @override
    def destroy_scenario(self, **kwargs):
        if self._viewer is not None:
            self._viewer.close()

    @override
    def setJointsEffortCommand(self, joint_names : Sequence[tuple[str,str]] | None, efforts : th.Tensor, vec_mask : th.Tensor | None = None) -> None:
        jids = jnp.array([self._jname2jid[jn] for jn in joint_names])
        qeff = th2jax(efforts, jax_device=self._jax_device)
        if vec_mask is not None:
            vec_mask_jax = th2jax(vec_mask, jax_device=self._jax_device)
        else:
            vec_mask_jax = None
        self._sim_state = self._set_effort_command(self._sim_state, jids,qeff, sims_mask=vec_mask_jax)
        # ggLog.info(f"self._sim_state.requested_qfrc_applied = {self._sim_state.requested_qfrc_applied}")


    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _set_effort_command(self,   sim_state : SimState,
                                    jids : jnp.ndarray,
                                    qefforts : jnp.ndarray,
                                    sims_mask : jnp.ndarray | None = None) -> SimState:
        """Set the efforts to be applied on a set of joints.

        Effort means either a torque or a force, depending on the type of joint.

        Parameters
        ----------
        joint_names : jnp.ndarray
            Array with the joint ids for each effort command, 1-dimensional
        efforts : th.Tensor
            Tensor of shape (vec_size, len(jids)) containing the effort for each joint in each environment.
        """
        qvadr = self._sim_conf.jnt_dofadr[jids]
        if sims_mask is None:
            sim_state = sim_state.replace_v( "requested_qfrc_applied",
                                  sim_state.requested_qfrc_applied.at[:,qvadr].set(qefforts[:,:]))
            # sim_state.requested_qfrc_applied = sim_state.requested_qfrc_applied.at[:,qvadr].set(qefforts[:,:])
        else:
            sim_state = sim_state.replace_v( "requested_qfrc_applied",
                                  set_rows_cols_masks(sim_state.requested_qfrc_applied, [sims_mask, qvadr], qefforts[:,:]))
            # sim_state.requested_qfrc_applied = set_rows_cols_masks(sim_state.requested_qfrc_applied, [sims_mask, qvadr], qefforts[:,:])
        return sim_state

    def reset_model_alterations(self, vec_mask : th.Tensor | None = None):
        # ggLog.info(f"setJointsStateDirect(\n{link_names}, \n{link_states_pose_vel}, \n{vec_mask})")
        if vec_mask is not None:
            vec_mask_jnp = th2jax(vec_mask, jax_device=self._jax_device)
        else:
            vec_mask_jnp = self._all_vecs
        # print(f"r0 self._sim_state.mjx_model.body_ipos.shape {self._sim_state.mjx_model.body_ipos.shape}")
        # print(f"r0 self._sim_state.mjx_model.body_mass.shape {self._sim_state.mjx_model.body_mass.shape}")
        self._sim_state.mjx_model = self._reset_model_alterations(vec_mask_jnp, self._sim_state.mjx_model, self._original_mjx_model)
        self._host_geometry = None
        self._mark_forward_needed() # geom_pos may have changed
        # print(f"r1 self._sim_state.mjx_model.body_mass.shape {self._sim_state.mjx_model.body_mass.shape}")
        # print(f"r1 self._sim_state.mjx_model.body_ipos.shape {self._sim_state.mjx_model.body_ipos.shape}")

    @staticmethod
    @partial(jit_th_synced, donate_argnames=["mjx_model"])
    def _reset_model_alterations(vec_mask : jnp.ndarray, mjx_model : mjx.Model, original_mjx_model : mjx.Model) -> mjx.Model:
        resetted_body_mass = jnp.where(jnp.expand_dims(vec_mask,1),
                                       original_mjx_model.body_mass, mjx_model.body_mass)
        resetted_geom_friction = jnp.where(jnp.expand_dims(vec_mask,(1,2)),
                                          original_mjx_model.geom_friction, mjx_model.geom_friction)
        resetted_body_ipos = jnp.where(jnp.broadcast_to(vec_mask, original_mjx_model.body_ipos.shape[::-1]).T,
                                       original_mjx_model.body_ipos, mjx_model.body_ipos)
        resetted_dof_armature = jnp.where(jnp.expand_dims(vec_mask, 1),
                                       original_mjx_model.dof_armature, mjx_model.dof_armature)
        resetted_dof_damping = jnp.where(jnp.expand_dims(vec_mask, 1),
                                       original_mjx_model.dof_damping, mjx_model.dof_damping)
        resetted_dof_frictionloss = jnp.where(jnp.expand_dims(vec_mask, 1),
                                       original_mjx_model.dof_frictionloss, mjx_model.dof_frictionloss)
        resetted_body_iquat = jnp.where(jnp.broadcast_to(vec_mask, original_mjx_model.body_iquat.shape[::-1]).T,
                                        original_mjx_model.body_iquat, mjx_model.body_iquat)
        reset = lambda name: jnp.where(vec_mask.reshape((-1,) + (1,)*(getattr(mjx_model, name).ndim - 1)),
                                       getattr(original_mjx_model, name), getattr(mjx_model, name))
        resetted_model = mjx_model.replace( body_inertia = reset("body_inertia"),
                                            body_invweight0 = reset("body_invweight0"),
                                            dof_invweight0 = reset("dof_invweight0"),
                                            body_subtreemass = reset("body_subtreemass"),
                                            geom_size = reset("geom_size"),
                                            geom_pos = reset("geom_pos"),
                                            geom_rbound = reset("geom_rbound"),
                                            geom_aabb = reset("geom_aabb"),
                                            body_mass = resetted_body_mass,
                                            body_ipos = resetted_body_ipos,
                                            body_iquat = resetted_body_iquat,
                                            geom_friction = resetted_geom_friction,
                                            dof_armature = resetted_dof_armature,
                                            dof_damping = resetted_dof_damping,
                                            dof_frictionloss = resetted_dof_frictionloss)
        return resetted_model

    @staticmethod
    @partial(jit_th_synced, static_argnames=[ "vec_size",
                                        "apply_link_masses", "apply_link_frictions",
                                       "apply_dof_armature_ratios", "apply_dof_damping_ratios", "apply_dof_frictionloss_ratios",
                                       "apply_com_position_diffs", "apply_com_quatxyzw_diffs", "apply_link_scales",
                                       "reset_first"],
                        donate_argnames=["mjx_model"])
    def _alter_model_jax(mjx_model : mjx.Model,
                         vec_size : int,
                         geom_bodyid : jnp.ndarray,
                         vec_mask : jnp.ndarray,
                         apply_link_masses : bool,
                         link_masses_body_ids : jnp.ndarray | None,
                         body_masses_ratio_change : jnp.ndarray | None,
                         apply_link_frictions : bool,
                         frictions_body_ids : jnp.ndarray | None,
                         body_frictions_ratio_change : jnp.ndarray | None,
                         apply_dof_armature_ratios : bool,
                         dof_armatures_dof_ids : jnp.ndarray | None,
                         dof_armatures_ratio_change : jnp.ndarray | None,
                         apply_dof_damping_ratios : bool,
                         dof_dampings_dof_ids : jnp.ndarray | None,
                         dof_dampings_ratio_change : jnp.ndarray | None,
                         apply_dof_frictionloss_ratios : bool,
                         dof_frictionloss_dof_ids : jnp.ndarray | None,
                         dof_frictionloss_ratio_change : jnp.ndarray | None,
                         apply_com_position_diffs : bool,
                         com_body_pos_ids : jnp.ndarray | None,
                         com_position_diff_xyz : jnp.ndarray | None,
                         apply_com_quatxyzw_diffs : bool,
                         com_body_quat_ids : jnp.ndarray | None,
                         com_quat_diff_xyzw : jnp.ndarray | None,
                         apply_link_scales : bool = False,
                         scales_body_ids : jnp.ndarray | None = None,
                         body_scales : jnp.ndarray | None = None,
                         geom_axis_perm : jnp.ndarray | None = None,
                         geom_rbound_is_norm : jnp.ndarray | None = None,
                         reset_first : bool = True,
                         original_mjx_model : mjx.Model | None = None,
                         inertial_constants : InertialConstantsModel | None = None) -> mjx.Model:
        if reset_first:
            mjx_model = MjxAdapter._reset_model_alterations(vec_mask, mjx_model, original_mjx_model)
        if apply_link_scales:
            if (scales_body_ids is None or body_scales is None
                    or geom_axis_perm is None or geom_rbound_is_norm is None):
                raise ValueError("To apply link scales, scales_body_ids, body_scales, geom_axis_perm and "
                                 "geom_rbound_is_norm must be provided")
            # Applied first, so that the other alterations act on the scaled links: a mass ratio scales the scaled
            # inertia, a COM diff shifts the scaled COM
            body_scaled = jnp.zeros((mjx_model.nbody,), dtype=jnp.bool).at[scales_body_ids].set(True)
            geom_scaled = body_scaled[geom_bodyid]
            body_scale = jnp.ones((vec_size, mjx_model.nbody, 3), dtype=mjx_model.body_ipos.dtype)
            body_scale = body_scale.at[:, scales_body_ids].set(body_scales)
            geom_scale = body_scale[:, geom_bodyid] # (vec_size, ngeom, 3), along the body axes
            geom_scale_local = geom_scale[:, jnp.arange(geom_axis_perm.shape[0])[:, None], geom_axis_perm] # along the geom axes
            geom_size = mjx_model.geom_size*geom_scale_local
            aabb = mjx_model.geom_aabb # (center, half-size) in the geom frame: (vec, ngeom, 6) on jax, (vec, ngeom, 2, 3) on warp
            geom_aabb = (aabb.reshape(aabb.shape[:2] + (2, 3))*geom_scale_local[:, :, None, :]).reshape(aabb.shape)
            geom_rbound = jnp.where(geom_rbound_is_norm, jnp.linalg.norm(geom_size, axis=-1), jnp.max(geom_size, axis=-1))
            body_inertia, body_iquat = scale_body_inertia(mjx_model.body_inertia, mjx_model.body_iquat, body_scale)
            env_geom = vec_mask[:, None] & geom_scaled[None, :]
            env_body = vec_mask[:, None] & body_scaled[None, :]
            mjx_model = mjx_model.replace(
                geom_size=jnp.where(env_geom[..., None], geom_size, mjx_model.geom_size),
                geom_pos=jnp.where(env_geom[..., None], mjx_model.geom_pos*geom_scale, mjx_model.geom_pos),
                geom_aabb=jnp.where(env_geom.reshape(env_geom.shape + (1,)*(aabb.ndim - 2)), geom_aabb, aabb),
                geom_rbound=jnp.where(env_geom, geom_rbound, mjx_model.geom_rbound),
                body_ipos=jnp.where(env_body[..., None], mjx_model.body_ipos*body_scale, mjx_model.body_ipos),
                body_inertia=jnp.where(env_body[..., None], body_inertia, mjx_model.body_inertia),
                body_iquat=jnp.where(env_body[..., None], body_iquat, mjx_model.body_iquat))
        replacements = {}
        if apply_link_masses:
            if body_masses_ratio_change is None or link_masses_body_ids is None:
                raise ValueError("To apply link mass changes, both body_masses_ratio_change and link_masses_body_ids must be provided")
            # The floor applies only to the altered bodies: a moving body needs a positive mass, while untouched
            # bodies keep theirs (the world and static bodies have mass 0)
            old_mass = mjx_model.body_mass[:, link_masses_body_ids]
            altered_mass = jnp.clip(old_mass*body_masses_ratio_change, min=0.0001)
            new_body_mass = mjx_model.body_mass.at[:, link_masses_body_ids].set(altered_mass)
            replacements["body_mass"] = jnp.where(vec_mask[:, None], new_body_mass, mjx_model.body_mass)
            # Same geometry and uniform density: the inertia scales with the mass
            effective_ratio = altered_mass/jnp.where(old_mass > 0, old_mass, 1.0)
            new_body_inertia = mjx_model.body_inertia.at[:, link_masses_body_ids].multiply(effective_ratio[..., None])
            replacements["body_inertia"] = jnp.where(vec_mask[:, None, None], new_body_inertia, mjx_model.body_inertia)

        if apply_link_frictions:
            frictions_body_ids_mask = jnp.zeros_like(mjx_model.geom_bodyid, shape=(mjx_model.nbody,), dtype=jnp.bool)
            frictions_body_ids_mask = frictions_body_ids_mask.at[frictions_body_ids].set(True)
            frictions_geoms_ids_mask = frictions_body_ids_mask[geom_bodyid] # which geoms to alter, geom_bodyid is shape (ngeom,), so frictions_geoms_ids_mask is shape (ngeom,)
            all_body_frictions_ratio_change = jnp.ones_like(mjx_model.body_mass, shape=(vec_size, mjx_model.nbody, 3), dtype=jnp.float32)
            all_body_frictions_ratio_change = all_body_frictions_ratio_change.at[:, frictions_body_ids].set(
                                                        body_frictions_ratio_change)
            all_geom_friction_ratios = all_body_frictions_ratio_change[:, geom_bodyid] # ratio for each geom
            new_allsim_allgeom_frictions = mjx_model.geom_friction * all_geom_friction_ratios
            new_allsim_allgeom_frictions = jnp.clip(new_allsim_allgeom_frictions, min=0.0)
            new_allsim_geom_frictions = jnp.where(
                jnp.expand_dims(frictions_geoms_ids_mask, 1).repeat(repeats=3, axis=1),
                new_allsim_allgeom_frictions,
                mjx_model.geom_friction,
            )
            replacements["geom_friction"] = jnp.where(
                vec_mask[:, None, None], new_allsim_geom_frictions, mjx_model.geom_friction
            )

        if apply_dof_armature_ratios:
            if dof_armatures_ratio_change is None or dof_armatures_dof_ids is None:
                raise ValueError("To apply joint armature changes, both dof_armatures_ratio_change and dof_armatures_dof_ids must be provided")
            # Armature, damping and frictionloss can be zero: only negative values are excluded, and only on the
            # altered dofs, so that a ratio of 1 leaves the model unchanged
            new_armatures = mjx_model.dof_armature.at[:, dof_armatures_dof_ids].set(
                jnp.clip(mjx_model.dof_armature[:, dof_armatures_dof_ids]*dof_armatures_ratio_change, min=0.0))
            replacements["dof_armature"] = jnp.where(vec_mask[:, None], new_armatures, mjx_model.dof_armature)

        if apply_dof_damping_ratios:
            if dof_dampings_ratio_change is None or dof_dampings_dof_ids is None:
                raise ValueError("To apply joint damping changes, both dof_dampings_ratio_change and dof_dampings_dof_ids must be provided")
            new_dampings = mjx_model.dof_damping.at[:, dof_dampings_dof_ids].set(
                jnp.clip(mjx_model.dof_damping[:, dof_dampings_dof_ids]*dof_dampings_ratio_change, min=0.0))
            replacements["dof_damping"] = jnp.where(vec_mask[:, None], new_dampings, mjx_model.dof_damping)

        if apply_dof_frictionloss_ratios:
            if dof_frictionloss_ratio_change is None or dof_frictionloss_dof_ids is None:
                raise ValueError("To apply joint frictionloss changes, both dof_frictionloss_ratio_change and dof_frictionloss_dof_ids must be provided")
            new_frictionloss = mjx_model.dof_frictionloss.at[:, dof_frictionloss_dof_ids].set(
                jnp.clip(mjx_model.dof_frictionloss[:, dof_frictionloss_dof_ids]*dof_frictionloss_ratio_change, min=0.0))
            replacements["dof_frictionloss"] = jnp.where(vec_mask[:, None], new_frictionloss, mjx_model.dof_frictionloss)

        if apply_com_position_diffs:
            new_body_ipos = mjx_model.body_ipos.at[:, com_body_pos_ids].add(com_position_diff_xyz)
            replacements["body_ipos"] = jnp.where(vec_mask[:, None, None], new_body_ipos, mjx_model.body_ipos)

        if apply_com_quatxyzw_diffs:
            if com_quat_diff_xyzw is None or com_body_quat_ids is None:
                raise ValueError("To apply COM orientation changes, both com_quat_diff_xyzw and com_body_quat_ids must be provided")
            # mjx's quat_mul takes single (4,) quaternions: vectorize it over the (vec_size, n_bodies) leading axes
            quat_mul = jnp.vectorize(mjx._src.math.quat_mul, signature="(4),(4)->(4)")
            altered_quat = quat_mul(
                com_quat_diff_xyzw[:, :, [3, 0, 1, 2]],
                mjx_model.body_iquat[:, com_body_quat_ids],
            )
            new_body_iquat = mjx_model.body_iquat.at[:, com_body_quat_ids].set(altered_quat)
            replacements["body_iquat"] = jnp.where(vec_mask[:, None, None], new_body_iquat, mjx_model.body_iquat)

        altered_model = mjx_model.replace(**replacements)
        if inertial_constants is not None and (apply_link_masses or apply_dof_armature_ratios
                                               or apply_com_position_diffs or apply_com_quatxyzw_diffs
                                               or apply_link_scales):
            # The mass matrix changed: recompute what MuJoCo derives from it at compile time (mj_setConst), which
            # sets the softness of every constraint, and the subtree masses
            body_iw, dof_iw = jax.vmap(partial(compute_invweight0, inertial_constants))(
                                        altered_model.body_mass, altered_model.body_inertia, altered_model.body_ipos,
                                        altered_model.body_iquat, altered_model.body_pos, altered_model.body_quat,
                                        altered_model.dof_armature)
            subtreemass = compute_subtreemass(inertial_constants.model.body_parentid, altered_model.body_mass)
            altered_model = altered_model.replace(
                body_invweight0=jnp.where(vec_mask[:, None, None], body_iw, altered_model.body_invweight0),
                dof_invweight0=jnp.where(vec_mask[:, None], dof_iw, altered_model.dof_invweight0),
                body_subtreemass=jnp.where(vec_mask[:, None], subtreemass, altered_model.body_subtreemass))
        return altered_model

    def alter_model(self, link_masses : tuple[jnp.ndarray, th.Tensor] | None = None,
                              link_frictions : tuple[jnp.ndarray, th.Tensor] | None = None,
                              joint_armature_ratios : tuple[jnp.ndarray, th.Tensor] | None = None,
                              joint_damping_ratios : tuple[jnp.ndarray, th.Tensor] | None = None,
                              joint_frictionloss_ratios : tuple[jnp.ndarray, th.Tensor] | None = None,
                              com_position_diffs : tuple[jnp.ndarray, th.Tensor] | None = None,
                              com_quatxyzw_diffs : tuple[jnp.ndarray, th.Tensor] | None = None,
                              link_scales : tuple[jnp.ndarray, th.Tensor] | None = None,
                              vec_mask : th.Tensor | None = None,
                              reset_first : bool = True):
        """_summary_

        Parameters
        ----------
        link_masses : tuple[jnp.ndarray, th.Tensor]
            tuple containing  alist of link ids (from get_link_id) and corresponding
            body masses, body masses should be in a tensor of size (vec_size, len(link_ids))
            body mass will be set to old_mass*ratio (a ratio of 1 leaves it unchanged)
        link_frictions : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            body friction ratios, where the new friction will be computed as old_friction*ratio.
        joint_armature_ratios : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint armature ratios, where the new armature will be computed as old_armature*ratio.
        joint_damping_ratios : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint damping ratios, where the new damping will be computed as old_damping*ratio.
        joint_frictionloss_ratios : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint frictionloss ratios, where the new frictionloss will be computed as old_frictionloss*ratio.
        com_position_diffs : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            COM position differences, where the new COM position will be computed as old_COM_position + diff
        com_quatxyzw_diffs : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            COM orientation differences in quatxyzw format, where the new COM orientation is the quaternion product diff*old_COM_orientation
            (Hamilton product, diff on the left; the identity quaternion leaves it unchanged)
        link_scales : tuple[jnp.ndarray, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding scale factors along the link
            frame's x, y and z axes, in a tensor of size (vec_size, len(link_ids), 3) (a scale of 1 leaves the link
            unchanged). The link's geometry (shape sizes and positions, collision bounds) is stretched about the link
            frame, and its inertia and COM position follow it at constant mass and uniform density: use link_masses
            to change the mass too (e.g. a ratio of sx*sy*sz keeps the density). Applied before the other
            alterations, which act on the scaled link. Only links not fixed to the world, without child links, and
            whose geoms are boxes or ellipsoids aligned with the link frame can be scaled. Sites, cameras and lights
            on the link are not moved.
        vec_mask : th.Tensor
            Mask of shape (vec_size,) indicating which environments to update, if None all environments will be updated
        reset_first : bool
            Whether to reset the previous alterations before applying the new ones. If False, new alterations will
            be applied on top of the current model parameters, which might lead to compounding effects if
            the same parameters are altered multiple times.
        """
        record_region_start("MjxAdapter.alter_model")
        if link_scales is not None:
            scales_body_ids = self._to_jax_ids(link_scales[0])
            self._check_scalable_links(scales_body_ids)
            body_scales = th2jax(link_scales[1], jax_device=self._jax_device)
            self._geometry_altered = True
        else:
            scales_body_ids, body_scales = None, None
        self._host_geometry = None # the alteration resets the geometry of the selected envs
        # We need to be able to alter:
        #    body masses (body_mass)
        #    body frictions (geom_friction, in the xml there are sliding, torsional and rolling friction, where are they in mjmodel?)
        #    joint coulomb friction (dof_frictionloss, see https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint)
        #    joint rotational inertia (dof_armature, see https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint)
        #    some world parameters? e.g. gravity
        if vec_mask is not None:
            vec_mask_jnp = th2jax(vec_mask, jax_device=self._jax_device)
        else:
            vec_mask_jnp = self._all_vecs
        
        record_time("MjxAdapter.alter_model: reset done")
        body_masses_ratio_change=th2jax(link_masses[1], jax_device=self._jax_device) if link_masses is not None else None
        body_frictions_ratio_change=th2jax(link_frictions[1], jax_device=self._jax_device) if link_frictions is not None else None
        dof_armatures_ratio_change=th2jax(joint_armature_ratios[1], jax_device=self._jax_device) if joint_armature_ratios is not None else None
        dof_frictionloss_ratio_change=th2jax(joint_frictionloss_ratios[1], jax_device=self._jax_device) if joint_frictionloss_ratios is not None else None
        dof_dampings_ratio_change=th2jax(joint_damping_ratios[1], jax_device=self._jax_device) if joint_damping_ratios is not None else None
        com_position_diff_xyz=th2jax(com_position_diffs[1], jax_device=self._jax_device) if com_position_diffs is not None else None
        com_quat_diff_xyzw=th2jax(com_quatxyzw_diffs[1], jax_device=self._jax_device) if com_quatxyzw_diffs is not None else None

        record_time("MjxAdapter.alter_model: data prepared")
        self._sim_state.mjx_model = MjxAdapter._alter_model_jax(
            mjx_model=self._sim_state.mjx_model,
            vec_size=self._static_sim_conf.vec_size,
            geom_bodyid=self._sim_conf.geom_bodyid,
            vec_mask=vec_mask_jnp,
            apply_link_masses=link_masses is not None,
            link_masses_body_ids=link_masses[0] if link_masses is not None else None,
            body_masses_ratio_change=body_masses_ratio_change,
            apply_link_frictions=link_frictions is not None,
            frictions_body_ids=link_frictions[0] if link_frictions is not None else None,
            body_frictions_ratio_change=body_frictions_ratio_change,

            apply_dof_armature_ratios=joint_armature_ratios is not None,
            dof_armatures_dof_ids=self._sim_conf.jnt_dofadr[joint_armature_ratios[0]] if joint_armature_ratios is not None else None,
            dof_armatures_ratio_change=dof_armatures_ratio_change,
            
            apply_dof_frictionloss_ratios=joint_frictionloss_ratios is not None,
            dof_frictionloss_dof_ids=self._sim_conf.jnt_dofadr[joint_frictionloss_ratios[0]] if joint_frictionloss_ratios is not None else None,
            dof_frictionloss_ratio_change=dof_frictionloss_ratio_change,

            apply_dof_damping_ratios=joint_damping_ratios is not None,
            dof_dampings_dof_ids=self._sim_conf.jnt_dofadr[joint_damping_ratios[0]] if joint_damping_ratios is not None else None,
            dof_dampings_ratio_change=dof_dampings_ratio_change,

            apply_com_position_diffs=com_position_diffs is not None,
            com_body_pos_ids=com_position_diffs[0] if com_position_diffs is not None else None,
            com_position_diff_xyz=com_position_diff_xyz,
            apply_com_quatxyzw_diffs=com_quatxyzw_diffs is not None,
            com_body_quat_ids=com_quatxyzw_diffs[0] if com_quatxyzw_diffs is not None else None,
            com_quat_diff_xyzw=com_quat_diff_xyzw,
            apply_link_scales=link_scales is not None,
            scales_body_ids=scales_body_ids,
            body_scales=body_scales,
            geom_axis_perm=self._geom_axis_perm,
            geom_rbound_is_norm=self._geom_rbound_is_norm,
            reset_first=reset_first,
            original_mjx_model=self._original_mjx_model,
            inertial_constants=self._inertial_constants
        )
        if self._geometry_altered:
            self._mark_forward_needed() # geom_pos changes the geoms' world poses
        record_time("MjxAdapter.alter_model: model altered")
        # ggLog.info(f"altering model with {replacements}")
        # self._recompute_mjxmodel_inaxes() # Is it really necessary?
        record_region_end("MjxAdapter.alter_model")

    @override
    def alter_visuals(self, link_colors : tuple[Any, th.Tensor] | None = None,
                            link_material_tints : tuple[Any, th.Tensor] | None = None,
                            lights_rotation_quatxyzw : th.Tensor | None = None,
                            lights_intensity_ratios : th.Tensor | None = None,
                            lights_ambient_ratios : th.Tensor | None = None,
                            camera_offset : tuple[str, th.Tensor, th.Tensor] | None = None):
        """Change how the scene looks, per environment, without affecting the physics. Every value is relative to
        the original model, so repeating a call does not compound, and what is left out keeps its current value.
        alter_model leaves all of this untouched. Only the warp renderer sees it: it reads the model of each
        environment, while the cpu renderer draws all of them from one.

        Parameters
        ----------
        link_colors : tuple[Any, th.Tensor] | None
            Link ids (from get_links_ids) and the rgb of each, of size (vec_size, len(link_ids), 3). The link's geoms
            stop using their material, so that they do not share the color with whatever else uses it.
        link_material_tints : tuple[Any, th.Tensor] | None
            Link ids (from get_links_ids) and the factors the rgb of their materials is multiplied by, of size
            (vec_size, len(link_ids), 3). A material's texture is kept. Everything using the material gets tinted.
        lights_rotation_quatxyzw : th.Tensor | None
            Rotation applied to the direction of all the lights, of size (vec_size, 4).
        lights_intensity_ratios : th.Tensor | None
            Factors the r, g, b of the diffuse and specular color of all the lights are multiplied by, of size
            (vec_size, 3). Needs a mujoco version with per-model light colors, 3.17 has them.
        lights_ambient_ratios : th.Tensor | None
            Factors the r, g, b of the ambient color of all the lights are multiplied by, of size (vec_size, 3).
            Needs a mujoco version with per-model light colors, 3.17 has them.
        camera_offset : tuple[str, th.Tensor, th.Tensor] | None
            Camera name, position offset of size (vec_size, 3) and rotation of size (vec_size, 4) as a quatxyzw,
            both expressed in the frame of the link the camera is attached to.
        """
        if self._render_backend != "warp":
            raise NotImplementedError(f"alter_visuals needs the warp render backend, got '{self._render_backend}'")
        m = self._mj_model
        replacements = {}
        # Copied through the host: these are small, and th2jax's memory could be released before jax is done with it
        to_jax = lambda t: jnp.array(t.detach().cpu().numpy(), device=self._jax_device)
        if link_colors is not None:
            colors = to_jax(link_colors[1])
            geom_rgba, geom_matid = self._sim_state.mjx_model.geom_rgba, self._sim_state.mjx_model.geom_matid
            for i, link_id in enumerate(np.asarray(link_colors[0]).tolist()):
                geoms = np.flatnonzero(m.geom_bodyid == link_id)
                geom_rgba = geom_rgba.at[:, geoms, :3].set(colors[:, i:i+1, :])
                geom_matid = geom_matid.at[:, geoms].set(-1)
            replacements.update(geom_rgba=geom_rgba, geom_matid=geom_matid)
        if link_material_tints is not None:
            tints = to_jax(link_material_tints[1])
            mat_rgba = self._sim_state.mjx_model.mat_rgba
            for i, link_id in enumerate(np.asarray(link_material_tints[0]).tolist()):
                materials = np.unique(m.geom_matid[m.geom_bodyid == link_id])
                materials = materials[materials >= 0]
                if len(materials) == 0:
                    raise ValueError(f"Link {self._lid2lname[link_id]} has no material to tint")
                nominal = jnp.array(m.mat_rgba[materials, :3], device=self._jax_device)
                mat_rgba = mat_rgba.at[:, materials, :3].set(nominal[None]*tints[:, i:i+1, :])
            replacements.update(mat_rgba=mat_rgba)
        if lights_rotation_quatxyzw is not None:
            nominal = th.as_tensor(m.light_dir, device=lights_rotation_quatxyzw.device, dtype=lights_rotation_quatxyzw.dtype)
            rotation = lights_rotation_quatxyzw.unsqueeze(1).expand(self._vec_size, m.nlight, 4)
            light_dirs = to_jax(th_quat_rotate(nominal.expand(self._vec_size, m.nlight, 3), rotation))
            replacements.update(light_dir=self._sim_state.mjx_model.light_dir.at[:].set(light_dirs))
        if (lights_intensity_ratios is not None or lights_ambient_ratios is not None) and len(LIGHT_COLOR_FIELDS) < 3:
            raise NotImplementedError(f"mujoco {mujoco.__version__} has no per-model light colors, it needs a newer version")
        if lights_intensity_ratios is not None:
            ratios = to_jax(lights_intensity_ratios)[:, None, :]
            replacements.update(light_diffuse=jnp.array(m.light_diffuse, device=self._jax_device)[None]*ratios,
                                light_specular=jnp.array(m.light_specular, device=self._jax_device)[None]*ratios)
        if lights_ambient_ratios is not None:
            ratios = to_jax(lights_ambient_ratios)[:, None, :]
            replacements.update(light_ambient=jnp.array(m.light_ambient, device=self._jax_device)[None]*ratios)
        if camera_offset is not None:
            camera_name, pos_offset, quatxyzw_offset = camera_offset
            cam_id = next(cid for cid, name in self._cid2cname.items() if name == camera_name)
            nominal_pos = th.as_tensor(m.cam_pos[cam_id], device=pos_offset.device, dtype=pos_offset.dtype)
            nominal_quat = th.as_tensor(m.cam_quat[cam_id][[1,2,3,0]], device=pos_offset.device, dtype=pos_offset.dtype)
            quatxyzw = quat_mul_xyzw(quatxyzw_offset, nominal_quat.expand(self._vec_size, 4))
            replacements.update(cam_pos=self._sim_state.mjx_model.cam_pos.at[:, cam_id].set(to_jax(nominal_pos + pos_offset)),
                                cam_quat=self._sim_state.mjx_model.cam_quat.at[:, cam_id].set(to_jax(quatxyzw[:, [3,0,1,2]])))
        self._sim_state.mjx_model = self._sim_state.mjx_model.replace(**replacements)
        if lights_rotation_quatxyzw is not None or camera_offset is not None:
            self._mark_forward_needed() # the world poses of cameras and lights come from the forward kinematics

    @override
    def check_colliding_links(self, requested_pairs: Sequence[tuple[tuple[str,str], tuple[str,str]]] | th.Tensor | None = None) -> th.Tensor:
        """Check if link pairs are colliding.
        
        Parameters
        ----------
        requested_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]] | th.Tensor | None
            If None, returns mask for all monitored pairs.
            If th.Tensor, indices into monitored pairs array.
            If Sequence, link name pairs to look up (must be monitored).
        
        Returns
        -------
        th.Tensor
            Boolean tensor of shape (vec_size, num_pairs) indicating collision status.
        """
        if requested_pairs is not None and len(requested_pairs) == 0:
            return th.empty(size=(self._vec_size, 0), dtype=th.bool, device=self._out_th_device)
        
        self._forward_if_needed()
        full_mask = jax2th_copy(self._sim_state.mon_collision_mask, th_device=self._out_th_device)

        if requested_pairs is None:
            return full_mask

        if isinstance(requested_pairs, th.Tensor):
            reorder_indices = requested_pairs
        else:
            reorder_indices = self.get_collision_pair_ids(requested_pairs)
        return full_mask[:, reorder_indices]
    
    # def get_current_contacts_num(self) -> th.Tensor:
    #     """Gets the number of contacts in this instant.
    #
    #     Returns
    #     -------
    #     th.Tensor
    #         Tensor of size (self.vec_size,) with the number of contacts in each environment
    #     """
    #     self._forward_if_needed()
    #     return jax2th(self._sim_state.mjx_data.ncon, th_device=self._out_th_device)
    #
    # @partial(jit_th_synced, static_argnames=["self"])
    # def _get_current_colliding_link_id_pairs(self, sim_state : SimState) -> jnp.ndarray:
    #     # ggLog.info(f"self._sim_state.mjx_data.contact.geom.shape = {self._sim_state.mjx_data.contact.geom.shape}")
    #     # self._forward_if_needed()
    #     if self._mjx_impl == "warp":
    #         raise NotImplementedError("")

    #     active_contacts = sim_state.mjx_data.contact.dist < sim_state.mjx_data.contact.includemargin # size (vec_size, ncon)
    #     # print(f"sim_state.mjx_data.contact.dist = {sim_state.mjx_data.contact.dist}")
    #     # print(f"sim_state.mjx_data.contact.includemargin = {sim_state.mjx_data.contact.includemargin}")
    #     # print(f"active_contacts = {active_contacts}")
    #     geom_pairs = sim_state.mjx_data.contact.geom # size (vec_size, ncon, 2)
    #     geom_pairs = jnp.where(jnp.expand_dims(active_contacts,-1), geom_pairs, -1)
    #     # print(f"geom_pairs = {geom_pairs}")
    #     body_pairs = self._geom_bodyid_jax[geom_pairs]
    #     # print(f"body_pairs = {body_pairs}")
    #     # body_pairs = body_pairs.at[:,sim_state.mjx_data.ncon:].set(-1)
    #     # print(f"ncon = {sim_state.mjx_data.ncon}")
    #     # print(f"body_pairs = {body_pairs}")
    #     return body_pairs # size (vec_size, ncon, 2)

    #     print(f"ncon = {sim_state.mjx_data.ncon}")
    #     geom_pairs = sim_state.mjx_data.contact.geom
    #     print(f"geom_pairs = {geom_pairs}, size = {geom_pairs.shape}")
    #     body_pairs = self._geom_bodyid_jax[geom_pairs]
    #     body_pairs = body_pairs.at[:,self._sim_state.mjx_data.ncon:].set(-1)
    #     return body_pairs
    
    # @partial(jit_th_synced, static_argnames=["self"])
    # def _check_links_colliding(self, sim_state : SimState, queried_body_pairs : jnp.ndarray) -> jnp.ndarray:
    #     """Returns a boolean array of shape (vec_size, queried_body_pairs.shape[0]).

    #     Parameters
    #     ----------
    #     sim_state : SimState
    #         _description_
    #     queried_body_pairs : jnp.ndarray
    #         The body pairs to check for, array of shape (number_of_pairs,2)

    #     Returns
    #     -------
    #     jnp.ndarray
    #         Boolean array of shape (vec_size, queried_body_pairs.shape[0])
    #     """
    #     colliding_body_pairs = self._get_current_colliding_link_id_pairs(sim_state)
    #     # print(f"colliding_body_pairs = {colliding_body_pairs}")
    #     # colliding_body_pairs is of shape (vec_size, collision_num, 2)
    #     # body_pairs is of shape (num_queried_pairs, 2)
    #     a_to_b = jnp.any(jnp.all(jnp.expand_dims(colliding_body_pairs,2) == queried_body_pairs, axis = -1), axis=1)
    #     b_to_a = jnp.any(jnp.all(jnp.expand_dims(colliding_body_pairs,2) == queried_body_pairs[:,[1,0]], axis = -1), axis=1)
    #     return jnp.logical_or(a_to_b,b_to_a)


    # def _get_contacts_for_pairs(self, sim_state : SimState, queried_body_pairs : jnp.ndarray) -> jnp.ndarray:
    #     """Get a mask that indicates which of the current contacts are between the queried pairs.

    #     Parameters
    #     ----------
    #     sim_state : SimState
    #         _description_
    #     queried_body_pairs : jnp.ndarray
    #         size (number_of_pairs,2)

    #     Returns
    #     -------
    #     jnp.ndarray
    #         _description_
    #     """
    #     colliding_body_pairs = self._get_current_colliding_link_id_pairs(sim_state) # (vec_size, ncon, 2)
    #     colliding_body_pairs = jnp.expand_dims(colliding_body_pairs,2)
    #     # print(f"colliding_body_pairs = {colliding_body_pairs}")
    #     # colliding_body_pairs is of shape (vec_size, collision_num, 1, 2)
    #     # body_pairs is of shape                    (num_queried_pairs, 2)
    #     # comparison is (vec_size, collision_num, num_queried_pairs, 2)
    #     a_to_b = jnp.all(colliding_body_pairs == queried_body_pairs,          axis = -1)
    #     b_to_a = jnp.all(colliding_body_pairs == queried_body_pairs[:,[1,0]], axis = -1)
    #     is_queried = jnp.any(jnp.logical_or(a_to_b,b_to_a), axis=-1) # (vec_size, collision_num)
    #     return is_queried
    #
    # @partial(jit_th_synced, static_argnames=["self"])
    # def _get_total_contact_forces_for_pairs(self, sim_state : SimState, queried_body_pairs : jnp.ndarray):
    #     """Get the total contact forces for a set of body pairs.

    #     Parameters
    #     ----------
    #     sim_state : SimState
    #         _description_
    #     queried_body_pairs : jnp.ndarray
    #         size (number_of_pairs,2)

    #     Returns
    #     -------
    #     jnp.ndarray
    #         size (vec_size, number_of_pairs, 6) with the total force:torque for each environment and each body pair.
    #         If there are no contacts for an environment and body pair, the force:torque will be zero.
    #     """
    #     total_forces = jax.vmap(lambda x: self._get_total_contact_force_for_pair(sim_state, x), in_axes=[None, 0])(queried_body_pairs) # (number_of_pairs, vec_size, 6)
    #     return jnp.transpose(total_forces, (1,0,2)) # (vec_size, number_of_pairs, 6)

    # def _get_total_contact_force_for_pair(self, sim_state : SimState, queried_body_pair : jnp.ndarray):
    #     """Get the total contact force for a specific body pair.

    #     Parameters
    #     ----------
    #     sim_state : SimState
    #         _description_
    #     queried_body_pair : jnp.ndarray
    #         size (2,)

    #     Returns
    #     -------
    #     jnp.ndarray
    #         size (vec_size, 6) with the total force:torque for each environment.
    #         If there are no contacts for an environment, the force:torque will be zero.
    #     """
    #     contacts_mask = self._get_contacts_for_pairs(sim_state, jnp.expand_dims(queried_body_pair,0)) # (vec_size, ncon)
    #     # print(f"contacts_mask = {contacts_mask}")
    #     net_force = jax.vmap(lambda x, y: self._get_net_6d_force_for_contacts(x, y), in_axes=(0, 0))(sim_state.mjx_data, contacts_mask) # (vec_size, 6)
    #     return net_force

    # def _get_net_6d_force_for_contacts(self, single_mjx_data : mjx.Data, single_contacts_mask : jnp.ndarray):
    #     """Get the net 6D force for a set of contacts, on a single simulation.

    #     Parameters
    #     ----------
    #     single_mjx_data : mjx.Data
    #         The Mujoco data object containing the contact forces. (not vectorized)
    #     single_contacts_mask : jnp.ndarray
    #         A mask indicating which contacts to consider.

    #     Returns
    #     -------
    #     jnp.ndarray
    #         The net force:torque for the specified contacts, size (6,).
    #     """
    #     forces = self._get_force(single_mjx_data, single_mjx_data.contact.efc_address) # (ncon, 10)
    #     forces : jnp.ndarray = jnp.where(jnp.expand_dims(single_contacts_mask,-1), forces, 0.0)
    #     if self._mj_model.opt.cone == mjx.ConeType.ELLIPTIC:
    #         cond_dims = single_mjx_data.contact.dim # (ncon,)
    #         invalid_components = jnp.arange(0,forces.shape[-1]) >= cond_dims # (ncon,10)
    #         forces = forces.at[:,invalid_components].set(0.0)
    #         # net_3d_force = jnp.sum(forces[:,:3], axis=0) # (3,)
    #         # net_3d_torque = jnp.sum(forces[:,3:6], axis=0) # (3,)
    #         net_6d_force = jnp.sum(forces, axis=0) # (6,) # can I sum directly?
    #         return net_6d_force
    #     else:
    #         raise NotImplementedError("Pyramidal friction cone not implemented yet")
    #         forces = __contact_force_decode_pyramid(cond_dim, efc_force_pyramid=state_sim.efc_force[efc_addr:], friction_mu=state_sim.contact.friction[contact_id])

    # @staticmethod
    # @partial(jax.vmap, in_axes=(None, 1))
    # def _get_force(single_mjx_data : mjx.Data, efc_addr : jnp.ndarray):
    #     """Get the contact force for a specific contact.

    #     Parameters
    #     ----------
    #     mjx_data : mjx.Data
    #         The Mujoco data object containing the contact forces. (not vectorized)
    #     efc_addr : jnp.ndarray
    #         The address of the contact force in the Mujoco data.

    #     Returns
    #     -------
    #     jnp.ndarray
    #         The contact force for the specified contact.
    #     """
    #     return single_mjx_data.efc_force[efc_addr:efc_addr + 10] # return the maximum size of each


    # def _get_current_colliding_link_id_pairs_and_forces(self, sim_state : SimState) -> jnp.ndarray:
    #     # ggLog.info(f"self._sim_state.mjx_data.contact.geom.shape = {self._sim_state.mjx_data.contact.geom.shape}")
    #     # self._forward_if_needed()
    #     from mujoco.mjx._src.support import contact_force


    #     mjx_data = sim_state.mjx_data

    #     cond_dims = mjx_data.contact.dim
    #     efc_addrs = mjx_data.contact.efc_address
    #     if self._mj_model.opt.cone == mjx.ConeType.PYRAMIDAL:
    #         raise NotImplementedError("Pyramidal friction cone not implemented yet")
    #         forces = __contact_force_decode_pyramid(cond_dim, efc_force_pyramid=state_sim.efc_force[efc_addr:], friction_mu=state_sim.contact.friction[contact_id])
    #     else:
    #         forces = mjx_data.efc_force[contact_ids:contact_ids + cond_dims]

    #     if transform_in_world_frame:
    #         frame_rot_mat = mjx_data.contact.frame[contact_id]
    #         assert cond_dim == 3
    #         # rotate forces into global frame
    #         # see: https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_vis_visualize.c#L230C19-L230C22
    #         forces = frame_rot_mat.T @ forces

    #     return body_pairs

    # def get_contact_force(self, sim_state : SimState,
    #                             contact_id: int,
    #                             transform_in_world_frame=False):
    #     """
    #     Get 6D force:torque for one contact, in contact frame.
    #     If con_dim of contact is just 3, this will return just the 3D forces.
    #     See: https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_support.c#L1707

    #     :param sys:
    #     :param state_sim:
    #     :param contact_id: the index of the contact e.g. in state_sim.contact.geom[contact_id, :]
    #     :param transform_in_world_frame: if true, the force will be transformed into the world frame (just works with con_dim = 3).
    #     :return:
    #     """
    #     mjx_data = sim_state.mjx_data
    #     cond_dim = mjx_data.contact.dim[contact_id]
    #     efc_addr = mjx_data.contact.efc_address[contact_id]
    #     if self._mj_model.opt.cone == mjx.ConeType.PYRAMIDAL:
    #         raise NotImplementedError("Pyramidal friction cone not implemented yet")
    #         forces = __contact_force_decode_pyramid(cond_dim, efc_force_pyramid=state_sim.efc_force[efc_addr:], friction_mu=state_sim.contact.friction[contact_id])
    #     else:
    #         forces = mjx_data.efc_force[contact_id:contact_id + cond_dim]

    #     if transform_in_world_frame:
    #         frame_rot_mat = mjx_data.contact.frame[contact_id]
    #         assert cond_dim == 3
    #         # rotate forces into global frame
    #         # see: https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_vis_visualize.c#L230C19-L230C22
    #         forces = frame_rot_mat.T @ forces
    #     return forces

    @override
    def set_link_impulses(self, link_ids : jnp.ndarray,
                                force_torque_xyzxyz : th.Tensor,
                                durations : th.Tensor, delays : th.Tensor,
                                vec_mask : th.Tensor) -> None:
        bodies_num = link_ids.shape[0]
        self._sim_state = self._set_link_impulse(self._sim_state,
                                                 link_ids,
                                                 force_torques=th2jax(force_torque_xyzxyz.view((self._vec_size,bodies_num,6)), jax_device=self._jax_device),
                                                 durations=th2jax(durations.view(self._vec_size,bodies_num), jax_device=self._jax_device),
                                                 delays=th2jax(delays.view(self._vec_size,bodies_num), jax_device=self._jax_device),
                                                 vec_mask=th2jax(vec_mask.view(self._vec_size,), jax_device=self._jax_device)
                                                 )


    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _set_link_impulse(self, sim_state : SimState,
                                body_ids : jnp.ndarray,
                                force_torques : jnp.ndarray,
                                durations : jnp.ndarray,
                                delays : jnp.ndarray,
                                vec_mask : jnp.ndarray | None):
        starts = sim_state.sim_time[:,None] + delays # (vec_size,body_ids.shape[0])
        ends = starts + durations # (vec_size,body_ids.shape[0])
        startends = jnp.stack([starts,ends], axis = -1)  # (vec_size,body_ids.shape[0],2)
        if vec_mask is None:
            impulse_startends_stime = sim_state.impulse_startends_stime.at[:,body_ids].set(startends)
            impulses_xfrc = sim_state.impulses_xfrc.at[:,body_ids].set(force_torques)
        else:
            impulse_startends_stime = set_rows_cols_masks(sim_state.impulse_startends_stime, [vec_mask,body_ids], startends)
            impulses_xfrc = set_rows_cols_masks(sim_state.impulses_xfrc, [vec_mask,body_ids], force_torques)
        sim_state = sim_state.replace_d({"impulse_startends_stime" : impulse_startends_stime,
                                         "impulses_xfrc" : impulses_xfrc})
        return sim_state


    @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    def _apply_impulses(self, sim_state : SimState):
        started_impulses = sim_state.sim_time[:,None] > sim_state.impulse_startends_stime[:,:,0] # vec_size*nbody
        ended_impulses = sim_state.sim_time[:,None] > sim_state.impulse_startends_stime[:,:,1] # vec_size*nbody
        # expand to match sizesof xfrc_applied or impulse_startends_stime (i.e. vec_size*nbody*6 and vec_size*nbody*2)
        ended_impulses = jnp.expand_dims(ended_impulses, -1) # vec_size*nbody*1
        started_impulses = jnp.expand_dims(started_impulses, -1) # vec_size*nbody*1
        xfrc_applied = jnp.where(ended_impulses, 0, sim_state.mjx_data.xfrc_applied) # clear ended impulses (vec_size*nbody*6)
        impulse_startends_stime = jnp.where(ended_impulses, -1, sim_state.impulse_startends_stime) # clear ended impulses start/ends (vec_size*nbody*2)
        impulses_xfrc =           jnp.where(ended_impulses, 0,  sim_state.impulses_xfrc) # clear ended impulses force/torques (vec_size*nbody*6)
        active_impulses = jnp.logical_and(started_impulses, jnp.logical_not(ended_impulses))
        
        xfrc_applied = jnp.where(active_impulses, sim_state.impulses_xfrc, xfrc_applied)
        # jax.debug.print("xfrc_applied={xfrc_applied}, ended_impulses={ended_impulses}, started_impulses={started_impulses}",
        #                  xfrc_applied=xfrc_applied,
        #                  started_impulses=started_impulses,
        #                  ended_impulses=ended_impulses)       
        
        mjx_data = sim_state.mjx_data.replace(xfrc_applied = xfrc_applied)
        sim_state = sim_state.replace_d({"impulse_startends_stime" : impulse_startends_stime,
                                         "impulses_xfrc" : impulses_xfrc,
                                         "mjx_data" : mjx_data})
        return sim_state



    # @partial(jit_th_synced, static_argnums=(0,), donate_argnames=("sim_state",))
    # def _apply_disturbances(self, sim_state : SimState):
    #     prng_key = sim_state.prng_key
    #     ending_disturbances = sim_state.sim_time > sim_state.disturbance_terminations_stime
    #     xfrc_applied = jnp.where(ending_disturbances, 0, sim_state.mjx_data.xfrc_applied)
    #     disturbance_terminations_stime = jnp.where(ending_disturbances, -1, sim_state.disturbance_terminations_stime)
        
    #     prng_key, subkey = jax.random.split(prng_key)
    #     starting_disturbances = jax.random.uniform(subkey, shape=ending_disturbances.shape) < self._xfrc_disturbance_probability
        
    #     prng_key, subkey = jax.random.split(prng_key)
    #     new_disturbance_durations = jax.random.normal(subkey, shape=disturbance_terminations_stime.shape) * self._disturbance_duration_std + self._disturbance_duration_mean
    #     new_xfrc_applied_disturbed = jax.random.normal(subkey, shape=xfrc_applied.shape) * self._xfrc_disturbance_std + self._xfrc_disturbance_mu
    #     xfrc_applied = jnp.where(starting_disturbances, new_xfrc_applied_disturbed, xfrc_applied)
    #     disturbance_terminations_stime = jnp.where(starting_disturbances,sim_state.stime + new_disturbance_durations, sim_state.disturbance_terminations_stime)
        
    #     mjx_data = sim_state.mjx_data.replace(xfrc_applied = xfrc_applied)
    #     sim_state = sim_state.replace_d({"prng_key":prng_key,
    #                                      "disturbance_terminations_stime":disturbance_terminations_stime,
    #                                      "mjx_data" : mjx_data})

    @override
    def setup_heightfield_sensor(self, size_xy : tuple[float,float],
                                       resolution_xy : tuple[int,int],
                                       ignored_links : Sequence[tuple[str,str] | str],
                                       options : dict[str,Any]):
        """See BaseVecSimulationAdapter.setup_heightfield_sensor. The cells must be square.

        Options
        -------
        mode : str
            Only "warp_camera" is available, it needs mjx_impl="warp".
        camera_z : float
            World z the rays start from, it must be above all the terrain. Default is 10.0.
        max_depth : float
            Largest distance from camera_z that gets measured, so where nothing is hit the height is
            camera_z-max_depth. Default is 20.0.
        """
        if self._scenario_built:
            raise RuntimeError("setup_heightfield_sensor must be called before build_scenario")
        unknown_options = set(options) - {"mode", "camera_z", "max_depth"}
        if len(unknown_options) > 0:
            raise ValueError(f"Unknown heightfield sensor options {unknown_options}")
        if options.get("mode") != "warp_camera":
            raise ValueError(f"Unknown heightfield sensor mode {options.get('mode')}, available modes are ['warp_camera']")
        if self._mjx_impl != "warp":
            raise NotImplementedError(f"Heightfield sensor mode 'warp_camera' needs mjx_impl='warp', got '{self._mjx_impl}'")
        if not math.isclose(size_xy[0]/resolution_xy[0], size_xy[1]/resolution_xy[1]):
            raise ValueError(f"The heightfield cells must be square, but size_xy={size_xy} and resolution_xy={resolution_xy}")
        self._heightfield_sensor = HeightfieldSensor(size_xy=(float(size_xy[0]), float(size_xy[1])),
                                                     resolution_xy=(int(resolution_xy[0]), int(resolution_xy[1])),
                                                     ignored_links=tuple(ignored_links),
                                                     camera_z=float(options.get("camera_z", 10.0)),
                                                     max_depth=float(options.get("max_depth", 20.0)))

    def _heightfield_hidden_geoms(self, ignored_links : Sequence[tuple[str,str] | str]) -> np.ndarray:
        """Boolean mask of the geoms the sensor does not see: the ignored links and the visual-only geoms."""
        ignored_body_ids = []
        for item in ignored_links:
            links = [l for l in self._lname2lid if l[0] == item] if isinstance(item, str) else [tuple(item)]
            if len(links) == 0 or any(l not in self._lname2lid for l in links):
                raise ValueError(f"Unknown link or model in the heightfield ignored_links: {item}")
            ignored_body_ids += [self._lname2lid[l] for l in links]
        visual_only = np.logical_and(self._mj_model.geom_contype==0, self._mj_model.geom_conaffinity==0)
        return np.logical_or(np.isin(self._mj_model.geom_bodyid, ignored_body_ids), visual_only)

    def _init_heightfield_sensor(self):
        sensor = self._heightfield_sensor
        if sensor is None:
            return
        # The render context bakes geom_group at creation, so a copy of the model can say what the
        # sensor sees without touching the groups that the cameras use.
        sensor_mj_model = copy.deepcopy(self._mj_model)
        sensor_mj_model.geom_group[:] = 0
        sensor_mj_model.geom_group[self._heightfield_hidden_geoms(sensor.ignored_links)] = 1
        sensor.camera_id = self._cname2cid[HeightfieldSensor.CAMERA_NAME.split("#")[1]]
        sensor.render_context = mjx.create_render_context(sensor_mj_model,
                                                          nworld=self._vec_size,
                                                          cam_res=[sensor.resolution_xy],
                                                          render_rgb=False,
                                                          render_depth=True,
                                                          cam_active=[cid == sensor.camera_id for cid in range(self._mj_model.ncam)],
                                                          enabled_geom_groups=[0],
                                                          use_textures=False,
                                                          use_shadows=False)
        sensor.render_context_pytree = sensor.render_context.pytree()

    @staticmethod
    @partial(jit_th_synced, static_argnames=["render_context","camera_id","camera_z","max_depth"])
    def _render_heightfield_jax(sim_state : SimState, render_context : Any, camera_id : int,
                                center_vec_xy : jnp.ndarray, yaw_vec : jnp.ndarray,
                                camera_z : float, max_depth : float):
        cos, sin = jnp.cos(yaw_vec), jnp.sin(yaw_vec)
        zeros, ones = jnp.zeros_like(yaw_vec), jnp.ones_like(yaw_vec)
        # Level and turned by yaw. A camera looks along its -z, so this one looks straight down, and
        # the image columns follow the yaw direction.
        cam_xmat = jnp.stack([jnp.stack([cos, -sin, zeros], axis=-1),
                              jnp.stack([sin,  cos, zeros], axis=-1),
                              jnp.stack([zeros, zeros, ones], axis=-1)], axis=-2)
        cam_xpos = jnp.concatenate([center_vec_xy, jnp.full_like(center_vec_xy[:,:1], camera_z)], axis=-1)
        mjx_data = sim_state.mjx_data.replace(cam_xpos=sim_state.mjx_data.cam_xpos.at[:,camera_id].set(cam_xpos),
                                              cam_xmat=sim_state.mjx_data.cam_xmat.at[:,camera_id].set(cam_xmat))
        mjx_data = mjx.refit_bvh(sim_state.mjx_model, mjx_data, render_context)
        _, depth_data = mjx.render(sim_state.mjx_model, mjx_data, render_context)[:2]
        depth_vec_hw = mjx.get_depth(render_context, 0, depth_data, max_depth)[...,0]*max_depth
        heights_vec_hw = camera_z - jnp.where(depth_vec_hw > 0, depth_vec_hw, max_depth) # depth is 0 where nothing is hit
        # Image rows go from +y to -y: flip them, and make x the first index
        return jnp.flip(heights_vec_hw, axis=1).transpose(0,2,1)

    @override
    def get_heightfield(self, center_vec_xy : th.Tensor, yaw_vec : th.Tensor) -> th.Tensor:
        sensor = self._heightfield_sensor
        if sensor is None or sensor.render_context_pytree is None:
            raise RuntimeError("The heightfield sensor is not initialized: call setup_heightfield_sensor before build_scenario, and startup")
        self._forward_if_needed()
        heights_vec_xy = self._render_heightfield_jax(self._sim_state,
                                                      sensor.render_context_pytree,
                                                      sensor.camera_id,
                                                      th2jax(center_vec_xy, jax_device=self._jax_device),
                                                      th2jax(yaw_vec, jax_device=self._jax_device),
                                                      sensor.camera_z,
                                                      sensor.max_depth)
        return jax2th_copy(heights_vec_xy, th_device=self._out_th_device)

    def _get_depth_cam_params(self, cam_id : int):
        cam_height, cam_width = self._camera_sizes_hw_by_id[cam_id]
        cam_pos_local = jnp.array(self._mj_model.cam_pos[cam_id], dtype=jnp.float32, device=self._jax_device)
        cam_rot_local = quat_wxyz_to_rotmat(jnp.array(self._mj_model.cam_quat[cam_id], dtype=jnp.float32, device=self._jax_device))
        fovy_rad = jnp.deg2rad(self._mj_model.cam_fovy[cam_id])
        return cam_height, cam_width, cam_pos_local, cam_rot_local, fovy_rad

    def _build_camera_rays(self, cam_width, cam_height, fovy_rad):
        xs = jnp.arange(cam_width, dtype=jnp.float32)
        ys = jnp.arange(cam_height, dtype=jnp.float32)
        grid_x, grid_y = jnp.meshgrid(xs, ys, indexing="xy")
        x_norm = (grid_x + 0.5 - cam_width / 2.0) / (cam_width / 2.0)
        y_norm = (grid_y + 0.5 - cam_height / 2.0) / (cam_height / 2.0)
        raydirs_camframe = jnp.stack([  x_norm * jnp.tan(fovy_rad / 2.0)* (cam_width / cam_height),
                                    -y_norm * jnp.tan(fovy_rad / 2.0),
                                    -jnp.ones_like(x_norm)], axis=-1)
        raydirs_camframe = raydirs_camframe / jnp.linalg.norm(raydirs_camframe, axis=-1, keepdims=True)
        raydirs_camframe = raydirs_camframe.reshape(cam_width*cam_height, 3)
        return raydirs_camframe
    
    def _precompute_depth_cam_params(self):
        self._depth_cam_params_by_id = {}
        for cam_id in self._camera_sizes_hw_by_id.keys():
            cam_height, cam_width, cam_pos_local, cam_rot_local, fovy_rad = self._get_depth_cam_params(cam_id)
            ggLog.info(f"MjxAdapter depth cam: cam_id {cam_id} cam_height {cam_height} cam_width {cam_width} cam_pos_local {cam_pos_local} cam_rot_local {cam_rot_local} fovy_rad {fovy_rad}")
            raydirs_camframe = self._build_camera_rays(cam_width, cam_height, fovy_rad)
            self._depth_cam_params_by_id[cam_id] = {
                "cam_height": cam_height,
                "cam_width": cam_width,
                "cam_pos_local": cam_pos_local,
                "cam_rot_local": cam_rot_local,
                "fovy_rad": fovy_rad,
                "raydirs_camframe": raydirs_camframe
            }

    @partial(jit_th_synced, static_argnums=(0,1))
    def _get_depth_image_jax(self, cam_id : int, sim_state : SimState, geom_group : jnp.ndarray | None = None) -> jnp.ndarray:
        body_id = self._mj_model.cam_bodyid[cam_id]
        depth_cam_params = self._depth_cam_params_by_id[cam_id]
        cam_height = depth_cam_params["cam_height"]
        cam_width = depth_cam_params["cam_width"]
        cam_pos_local = depth_cam_params["cam_pos_local"]
        cam_rot_local = depth_cam_params["cam_rot_local"]
        raydirs_camframe = depth_cam_params["raydirs_camframe"]

        cambody_rot = sim_state.mjx_data.xmat[:, body_id]
        cambody_pos = sim_state.mjx_data.xpos[:, body_id]

        nrays = raydirs_camframe.shape[0]
        nsims = cambody_pos.shape[0]

        cambody_rot_world = jnp.matmul(cambody_rot, cam_rot_local)
        cambody_pos_world = cambody_pos + jnp.matmul(cambody_rot, cam_pos_local)

        raydirs_world = jnp.matmul(cambody_rot_world, raydirs_camframe.T).transpose((0,2,1)) # (vec_size, nrays, 3)

        rayorigins_world = jnp.broadcast_to(cambody_pos_world[:, None, :],  (nsims, nrays, 3)) # (vec_size, nrays, 3)

        dists, geoms_ids = self._mjx_ray_vec(sim_state.mjx_model,
                                  sim_state.mjx_data,
                                  rayorigins_world,
                                  raydirs_world,
                                  geom_group)
        return dists.reshape(cambody_pos_world.shape[0], cam_height, cam_width)

    def _get_depth_image(self,
                         camera_name : str,
                         sim_state : SimState | None = None,
                         visible_linkgroups : list[tuple[tuple[str,str],...]] | None = None) -> th.Tensor:
        """
        Cast per-pixel rays from the specified camera and return depth maps for all vector environments.

        Parameters
        ----------
        camera_name : str
            Name of the camera as returned by get_detected_cameras().
        sim_state : SimState | None
            Simulation state to use; defaults to the adapter's internal state.
        visible_linkgroups : list[tuple[tuple[str,str],...]] | None
            List of linkgroups that should be visible to the camera. If None, all linkgroups are visible.

        Returns
        -------
        th.Tensor
            Depth image tensor with shape (vec_size, height, width) in meters.
        """
        if sim_state is None:
            sim_state = self._sim_state
        if sim_state is self._sim_state:
            self._forward_if_needed()
        if visible_linkgroups is not None:
            raise NotImplementedError("visible_linkgroups is not implemented yet")
        else:
            geom_group = None
        
        cam_id = self._cname2cid[camera_name]
        img = self._get_depth_image_jax(cam_id, sim_state, geom_group)
        # ggLog.info(f"Depth image from camera '{camera_name}' (id {cam_id}): shape {img.shape}, min {img.min()}, max {img.max()}")
        
        return jax2th_copy(img, th_device=self._out_th_device)
