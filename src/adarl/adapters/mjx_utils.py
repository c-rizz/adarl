"""Helpers that need jax and mjx. The ones that only need mujoco are in mujoco_utils, which is importable without jax."""
import dataclasses
from typing import Any, TypeAlias

import jax
import mujoco
from mujoco import mjx
from mujoco.mjx._src.io import _get_contact
import numpy as np
from packaging.version import Version

import adarl.adapters.mujoco_utils as mjutils
import adarl.utils.dbg.ggLog as ggLog

jax_Device : TypeAlias = jax.Device # type: ignore


def path2tstr(path):
    return tuple([n.name for n in path])


def tree_nbytes(tree: Any) -> int:
    return sum(int(getattr(leaf, "nbytes", 0)) for leaf in jax.tree_util.tree_leaves(tree))


def log_largest_dataclass_fields(obj: Any, name: str, top_k: int = 8):
    try:
        obj_fields = dataclasses.fields(obj)
    except TypeError:
        ggLog.info(f"Cannot summarize fields for {name}: object is not a dataclass")
        return

    field_infos: list[tuple[str, int, str, str]] = []
    total_nbytes = 0
    for field in obj_fields:
        value = getattr(obj, field.name)
        nbytes = tree_nbytes(value)
        total_nbytes += nbytes
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        shape_str = str(tuple(shape)) if shape is not None else "-"
        dtype_str = str(dtype) if dtype is not None else "-"
        field_infos.append((field.name, nbytes, shape_str, dtype_str))

    field_infos = [fi for fi in field_infos if fi[1] > 0]
    field_infos.sort(key=lambda x: x[1], reverse=True)
    if not field_infos:
        ggLog.info(f"No array-backed fields found for {name}")
        return

    ggLog.info(f"Largest {min(top_k, len(field_infos))} fields in {name}:")
    denom = max(total_nbytes, 1)
    for field_name, nbytes, shape_str, dtype_str in field_infos[:top_k]:
        ggLog.info(
            f"  {field_name:<24} {nbytes/1024**2:9.3f} MB"
            f"  ({100*nbytes/denom:5.1f}%)"
            f"  shape={shape_str}"
            f"  dtype={dtype_str}"
        )


@jax.jit
def get_renderdata_dict(jax_data : mjx.Data):
    """ Copy the position and orientation data from a jax mjx.Data into a dict. Just to avoid copying all fields when only these are needed."""
    d = {
        'xpos' : jax_data.xpos,
        'xquat' : jax_data.xquat,
        'geom_xpos' : jax_data.geom_xpos,
        'geom_xmat' : jax_data.geom_xmat,
        'site_xpos' : jax_data.site_xpos,
        'site_xmat' : jax_data.site_xmat,
        'xipos' : jax_data.xipos,
        'ximat' : jax_data.ximat,
        'xfrc_applied' : jax_data.xfrc_applied,
    }
    # The native contact struct only exists on the JAX/C backends. The warp backend stores
    # contacts as flattened contact__* fields and mjx itself does not extract them into MjData
    # (mjx._src.io._get_data_into_warp skips 'contact'), so there is nothing to copy for rendering.
    # hasattr is evaluated at trace time on the static pytree type, so this branch is static.
    if hasattr(jax_data._impl, "contact"):
        d['contact'] = jax_data._impl.contact
    return d


def get_renderdata_into(
    cpu_data: list[mjutils.MjData],
    jax_data
):
    """ Copy the data needed for rendering from a jax mjx.Data into a list of mujoco_MjData.
        Just to avoid copying all fields when only these are needed."""
    poses = jax.device_get(get_renderdata_dict(jax_data))
    # contact is absent on the warp backend (see get_renderdata_dict); skip contact rendering there.
    contact = poses.get('contact')
    for i in range(len(cpu_data)):
        cdata = cpu_data[i]
        cdata.xpos = poses['xpos'][i]
        cdata.xquat = poses['xquat'][i]
        cdata.geom_xpos = poses['geom_xpos'][i]
        cdata.geom_xmat = poses['geom_xmat'][i].reshape((-1,9))
        cdata.site_xpos = poses['site_xpos'][i]
        cdata.site_xmat = poses['site_xmat'][i].reshape((-1,9))
        cdata.xipos = poses['xipos'][i]
        cdata.ximat = poses['ximat'][i].reshape((-1,9))
        cdata.xfrc_applied = poses['xfrc_applied'][i]

        if contact is not None:
            # Copy active contacts so that mjVIS_CONTACTPOINT etc. can be rendered.
            # Active contacts are those with dist <= 0, same criterion as mjx.get_data_into.
            contact_i = jax.tree_util.tree_map(lambda x, i=i: x[i], contact)
            ncon = int((contact_i.dist <= 0).sum())
            if ncon != cdata.ncon or cdata.nefc != 0:
                mjutils._functions._realloc_con_efc(cdata, ncon=ncon, nefc=0)  # pylint: disable=protected-access
            _get_contact(cdata.contact, contact_i)
            # efc_address would index into an efc array we don't populate; invalidate it.
            if cdata.contact.efc_address.size:
                cdata.contact.efc_address[:] = -1


def get_data_into(
    result: mjutils.MjData | list[mjutils.MjData],
    m,
    d,
    exclude : list[str] = []
):

  if Version(mujoco.__version__) >= Version("3.3.6"):
      return mjx.get_data_into(result, m, d)

  # Copy of get_data_into from mjx, with an exclude argument added, as some useless fields were causing issues
  """Gets mjx.Data from a device into an existing mujoco_MjData or list."""
  batched = isinstance(result, list)
  if batched and len(d.qpos.shape) < 2:
    raise ValueError('dst is a list, but d is not batched.')
  if not batched and len(d.qpos.shape) >= 2:
    raise ValueError('dst is a an MjData, but d is batched.')

  from mujoco.mjx._src.io import types, _get_contact, support
  d = jax.device_get(d)

  batch_size = d.qpos.shape[0] if batched else 1

  dof_i, dof_j = [], []
  for i in range(m.nv):
    j = i
    while j > -1:
      dof_i.append(i)
      dof_j.append(j)
      j = m.dof_parentid[j]

  for i in range(batch_size):
    d_i = jax.tree_util.tree_map(lambda x, i=i: x[i], d) if batched else d
    result_i = result[i] if batched else result
    ncon = (d_i.contact.dist <= 0).sum()
    efc_active = (d_i.efc_J != 0).any(axis=1)
    nefc = int(efc_active.sum())
    result_i.nJ = nefc * m.nv
    if ncon != result_i.ncon or nefc != result_i.nefc:
      mjutils._functions._realloc_con_efc(result_i, ncon=ncon, nefc=nefc)  # pylint: disable=protected-access
    result_i.efc_J_rownnz[:] = np.repeat(m.nv, nefc)
    result_i.efc_J_rowadr[:] = np.arange(0, nefc * m.nv, m.nv)
    result_i.efc_J_colind[:] = np.tile(np.arange(m.nv), nefc)

    for field in types.Data.fields():
      restricted_to = field.metadata.get('restricted_to')
      if restricted_to == 'mjx':
        continue
      if field.name in exclude:
          continue

      if field.name == 'contact':
        _get_contact(result_i.contact, d_i.contact)
        # efc_address must be updated because rows were deleted above:
        efc_map = np.cumsum(efc_active) - 1
        result_i.contact.efc_address[:] = efc_map[result_i.contact.efc_address]
        continue

      # MuJoCo actuator_moment is sparse, MJX uses a dense representation.
      if field.name == 'actuator_moment':
        moment_rownnz = np.zeros(m.nu, dtype=np.int32)
        moment_rowadr = np.zeros(m.nu, dtype=np.int32)
        moment_colind = np.zeros(m.nJmom, dtype=np.int32)
        actuator_moment = np.zeros(m.nJmom)
        if m.nu:
          mjutils._mju_dense2sparse(
              actuator_moment,
              d_i.actuator_moment,
              moment_rownnz,
              moment_rowadr,
              moment_colind,
          )
        result_i.moment_rownnz[:] = moment_rownnz
        result_i.moment_rowadr[:] = moment_rowadr
        result_i.moment_colind[:] = moment_colind
        result_i.actuator_moment[:] = actuator_moment
        continue

      value = getattr(d_i, field.name)

      if field.name in ('nefc', 'ncon'):
        value = {'nefc': nefc, 'ncon': ncon}[field.name]
      elif field.name.endswith('xmat') or field.name == 'ximat':
        value = value.reshape((-1, 9))
      elif field.name.startswith('efc_'):
        value = value[efc_active]
        if field.name == 'efc_J':
          value = value.reshape(-1)
      elif field.name == 'qM' and not support.is_sparse(m):
        value = value[dof_i, dof_j]
      elif field.name == 'qLD' and not support.is_sparse(m):
        value = value[dof_i, dof_j]
      elif field.name == 'qLDiagInv' and not support.is_sparse(m):
        value = np.ones(m.nv)

      if isinstance(value, np.ndarray) and value.shape:
        if restricted_to in ('mujoco', 'mjx'):
          continue  # don't copy fields that are mujoco-only or MJX-only
        else:
          # print(f"copying {field.name}")
          getattr(result_i, field.name)[:] = value
      else:
        setattr(result_i, field.name, value)
