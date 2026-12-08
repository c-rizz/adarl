from __future__ import annotations
from abc import abstractmethod
from typing import Any, Iterable, Sequence
from adarl.utils.utils import Pose, build_pose, DistributionDef
from adarl.adapters.BaseVecAdapter import BaseVecAdapter
from adarl.adapters.BaseSimulationAdapter import ModelSpawnDef
import adarl.utils.dbg.ggLog as ggLog

import torch as th


def _is_self_collision_pair(pair) -> bool:
    """Whether a monitored collision pair is (model, model), a model's contacts with itself, rather than a pair of
    (model, link) links. A bare model name paired with anything else is an error."""
    a, b = pair
    if isinstance(a, str) or isinstance(b, str):
        if not (isinstance(a, str) and a == b):
            raise ValueError(f"A monitored collision pair is either two (model, link) links or the same model name "
                             f"twice, got {pair}")
        return True
    return False


class BaseVecSimulationAdapter(BaseVecAdapter):
    """ Interface for implementing vectorized simulation-backed adapters. """

    def setJointsAndLinksStateDirect(self,
                                     joint_names : Sequence[tuple[str,str]] | None = None,
                                     joint_states_pve : th.Tensor | None = None,
                                     link_names : Sequence[tuple[str,str]] | None = None,
                                     link_states_pose_vel : th.Tensor | None = None,
                                     vec_mask : th.Tensor | None = None):
        """Set joint and link state together, using a shared vec mask.

        The default implementation preserves existing behavior by delegating to
        `setLinksStateDirect()` first and `setJointsStateDirect()` second.
        Adapters can override this to fuse preprocessing or device-side updates.
        """
        if joint_names is None:
            if joint_states_pve is not None:
                raise ValueError("joint_states_pve was provided without joint_names")
        elif joint_states_pve is None:
            raise ValueError("joint_names was provided without joint_states_pve")

        if link_names is None:
            if link_states_pose_vel is not None:
                raise ValueError("link_states_pose_vel was provided without link_names")
        elif link_states_pose_vel is None:
            raise ValueError("link_names was provided without link_states_pose_vel")

        if link_names is not None:
            self.setLinksStateDirect(link_names=link_names,
                                     link_states_pose_vel=link_states_pose_vel,
                                     vec_mask=vec_mask)
        if joint_names is not None:
            self.setJointsStateDirect(joint_names=joint_names,
                                      joint_states_pve=joint_states_pve,
                                      vec_mask=vec_mask)

    @abstractmethod
    def setJointsStateDirect(self, joint_names : Sequence[tuple[str,str]], joint_states_pve : th.Tensor, vec_mask : th.Tensor | None = None):        
        """Set the state for a set of joints

        Parameters
        ----------
        joint_names : Sequence[tuple[str,str]]
            The names of the joints to set the state for
        joint_states_pve : th.Tensor
            A tensor of shape (vec_size, len(joint_names), 3) containins, position,velocity and effort for each joint
        vec_mask : th.Tensor
            Tensor of size (vec_size,), indicating which simulators to use or not use. If None, apply to all
        """
        raise NotImplementedError()
    
    @abstractmethod
    def setLinksStateDirect(self, link_names : Sequence[tuple[str,str]], link_states_pose_vel : th.Tensor, vec_mask : th.Tensor | None = None):
        """Set the state for a set of links

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            The names of the links to set the state for
        link_states_pose_vel : th.Tensor
            A tensor of shape (vec_size, len(link_names), 13), containing, for each link, position_xyz, orientation_xyzw, linear_velocity_xyz, angular_velocity_xyz
        vec_mask : th.Tensor
            Tensor of size (vec_size,), indicating which simulators to use or not use. If None, apply to all
        """
        raise NotImplementedError()

    @abstractmethod
    def setupLight(self):
        raise NotImplementedError()

    @abstractmethod
    def build_scenario(self, models : Sequence[ModelSpawnDef] = [], **kwargs):
        raise NotImplementedError()
        
    @abstractmethod
    def spawn_models(self, models : Sequence[ModelSpawnDef]) -> list[str]:
        """Spawn models in all of the simulations. Each model in the provided list will be spawned in all simulations.


        Parameters
        ----------
        models : Sequence[ModelSpawnDef]
            The models to spawn

        Returns
        -------
        list[str]
            The names of the spawned models
        """
        raise NotImplementedError()

    @abstractmethod
    def delete_model(self, model_name : str):
        """Remove a model from all of the simulations
        Parameters
        ----------
        model_name : str
            Name of the model to be removed
        """
        raise NotImplementedError()
    
    def set_body_collisions(self, link_group_collisions : list[tuple[tuple[str,str], list[tuple[str,str]]]]):
        raise NotImplementedError()

    @staticmethod
    def expand_link_group_collisions(link_group_collisions : list[tuple[tuple[str,str] | str, list[tuple[str,str] | str]]],
                                     known_links : Iterable[tuple[str,str]],
                                     explicit_groups : list[tuple[tuple[str,str] | str,...]] = []):
        """Expand bare model-name specifiers in a link_group_collisions spec into concrete links.

        A (model, link) tuple maps to itself, while a plain string names a whole model and expands to
        every link of it, so a spec can reference e.g. a whole world/terrain model in one entry. A named
        model that is not in the scene is skipped (with a warning) rather than being an error, so a
        single configuration can reference models that only some scenarios spawn.

        Returns (expanded_link_group_collisions, expanded_explicit_groups).
        """
        known_links = list(known_links)
        def expand(spec):
            if isinstance(spec, str):
                links = [ml for ml in known_links if ml[0] == spec]
                if len(links) == 0:
                    ggLog.warn(f"link_group_collisions references model '{spec}', but no links of that model "
                               f"are present; skipping it. Available models: {sorted({ml[0] for ml in known_links})}")
                return links
            return [tuple(spec)]
        expanded = []
        for group_link, colliding in link_group_collisions:
            colliding_expanded = [cl for c in colliding for cl in expand(c)]
            for link in expand(group_link):
                expanded.append((link, colliding_expanded))
        expanded_groups = [tuple(gl for l in g for gl in expand(l)) for g in explicit_groups]
        return expanded, expanded_groups
    
    def set_link_impulses(self, link_ids : Sequence[Any],
                                force_torque_xyzxyz : th.Tensor,
                                durations : th.Tensor, delays : th.Tensor,
                                vec_mask : th.Tensor) -> None:
        raise NotImplementedError()
    
    @abstractmethod
    def sim_step_duration(self) -> th.Tensor:
        raise NotImplementedError()

    def alter_visuals(self, link_colors : tuple[Any, th.Tensor] | None = None,
                            link_material_tints : tuple[Any, th.Tensor] | None = None,
                            lights_rotation_quatxyzw : th.Tensor | None = None,
                            lights_intensity_ratios : th.Tensor | None = None,
                            lights_ambient_ratios : th.Tensor | None = None,
                            camera_offset : tuple[str, th.Tensor, th.Tensor] | None = None):
        """Change how the scene looks, per environment, without affecting the physics. See MjxAdapter.alter_visuals."""
        raise NotImplementedError(f"{type(self).__name__} does not support altering the visuals")

    def get_original_visuals_camera_images(self, requestedCameras : list[str], rgb : bool = True, depth : bool = False,
                                           use_delayed : bool = False):
        """Render as if alter_visuals had never been called: the current state, or with use_delayed the frame
        get_camera_images returns with use_delayed. See MjxAdapter."""
        raise NotImplementedError(f"{type(self).__name__} does not support altering the visuals")

    # @abstractmethod
    def alter_model(self,   link_masses : tuple[Any, th.Tensor] | None = None,
                            link_frictions : tuple[Any, th.Tensor] | None = None,
                            joint_armature_ratios : tuple[Any, th.Tensor] | None = None,
                            joint_damping_ratios : tuple[Any, th.Tensor] | None = None,
                            joint_frictionloss_ratios : tuple[Any, th.Tensor] | None = None,
                            com_position_diffs : tuple[Any, th.Tensor] | None = None,
                            com_quatxyzw_diffs : tuple[Any, th.Tensor] | None = None,
                            link_scales : tuple[Any, th.Tensor] | None = None,
                            vec_mask : th.Tensor | None = None,
                            reset_first : bool = True):
        """_summary_

        Parameters
        ----------
        link_masses : tuple[Any, th.Tensor]
            tuple containing  alist of link ids (from get_link_id) and corresponding
            body masses, body masses should be in a tensor of size (vec_size, len(link_ids))
            body mass will be set to old_mass*ratio (a ratio of 1 leaves it unchanged)
        link_frictions : tuple[Any, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            body friction ratios, where the new friction will be computed as old_friction*ratio.
        joint_armature_ratios : tuple[Any, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint armature ratios, where the new armature will be computed as old_armature*ratio.
        joint_damping_ratios : tuple[Any, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint damping ratios, where the new damping will be computed as old_damping*ratio.
        joint_frictionloss_ratios : tuple[Any, th.Tensor]
            tuple containing a list of joint ids (from get_joint_id) and corresponding
            joint frictionloss ratios, where the new frictionloss will be computed as old_frictionloss*ratio.
        com_position_diffs : tuple[Any, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            COM position differences, where the new COM position will be computed as old_COM_position + diff
        com_quatxyzw_diffs : tuple[Any, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding
            COM orientation differences in quatxyzw format, where the new COM orientation is the quaternion product diff*old_COM_orientation
            (Hamilton product, diff on the left; the identity quaternion leaves it unchanged)
        link_scales : tuple[Any, th.Tensor]
            tuple containing a list of link ids (from get_link_id) and corresponding scale factors along the link
            frame's x, y and z axes, in a tensor of size (vec_size, len(link_ids), 3) (a scale of 1 leaves the link
            unchanged). The link's geometry is stretched about the link frame, and its inertia and COM position
            follow it at constant mass and uniform density: use link_masses to change the mass too (e.g. a ratio of
            sx*sy*sz keeps the density). Applied before the other alterations, which act on the scaled link.
            Adapters raise for links they cannot scale, or if they cannot scale geometry per environment at all.
        vec_mask : th.Tensor
            Mask of shape (vec_size,) indicating which environments to update, if None all environments will be updated
        reset_first : bool
            Whether to reset the previous alterations before applying the new ones. If False, new alterations will
            be applied on top of the current model parameters, which might lead to compounding effects if
            the same parameters are altered multiple times.
        """
        raise NotImplementedError()

    def setup_heightfield_sensor(self, size_xy : tuple[float,float],
                                       resolution_xy : tuple[int,int],
                                       ignored_links : Sequence[tuple[str,str] | str],
                                       options : dict[str,Any]):
        """Set up the sensor read by get_heightfield. Must be called before build_scenario.

        Parameters
        ----------
        size_xy : tuple[float,float]
            Side lengths of the sensed area, in meters.
        resolution_xy : tuple[int,int]
            Number of cells along each side.
        ignored_links : Sequence[tuple[str,str] | str]
            Links the sensor does not see, as (model, link) pairs or bare model names, which stand for
            all the links of that model. This is usually the robot.
        options : dict[str,Any]
            "mode" selects how the terrain is sensed, the others depend on the mode.
        """
        raise NotImplementedError()

    def get_heightfield(self, center_vec_xy : th.Tensor, yaw_vec : th.Tensor) -> th.Tensor:
        """Terrain height around a point of each env, from the collision geometry.

        Parameters
        ----------
        center_vec_xy : th.Tensor
            (vec_size, 2) world position of the center of the sensed area.
        yaw_vec : th.Tensor
            (vec_size,) rotation of the sensed area about the world z axis, in radians.

        Returns
        -------
        th.Tensor
            (vec_size, resolution_x, resolution_y) world z of the terrain at the cell centers. The x
            index grows along the direction given by yaw, the y index 90 degrees counterclockwise of it.
        """
        raise NotImplementedError()

    def define_delay(self, name : str,
                           fps : float,
                           latency : DistributionDef = 0.0,
                           latency_offset : DistributionDef = 0.0,
                           in_order : bool = True,
                           seed : int = 0):
        """Define a delay stream, which samples the joints, links and cameras assigned to it (the delays of
        set_monitored_joints, set_monitored_links and set_monitored_cameras) at a rate of its own, each sample arriving
        after a latency, as from a real sensor: the getters return, with use_delayed, the newest sample that has
        arrived instead of the current state. The latency of a sample is drawn from `latency`, plus the
        `latency_offset` its env drew when its samples were last reset. Adapters raise if they do not support it;
        see the implementations for the details."""
        raise NotImplementedError(f"{type(self).__name__} does not support delays")

    def get_camera_view_poses(self, camera_name : str, link_names : Sequence[tuple[str,str]] = (),
                              use_delayed : bool = False) -> tuple[th.Tensor, th.Tensor]:
        """World poses of a camera and of some links, in the state the camera's images show: with use_delayed,
        for a camera with a delay, the state the newest arrived sample of its delay stream was captured in, the
        current one otherwise. So that what is in an image can be told from where things were when it was taken.

        Returns
        -------
        tuple[th.Tensor, th.Tensor]
            The camera's optical frame (x right, y down, z forward, the OpenCV convention), shape (vec, 7), and the
            links' frames, shape (vec, len(link_names), 7), as position and xyzw quaternion. A camera offset set
            with alter_visuals is included."""
        raise NotImplementedError(f"{type(self).__name__} does not support get_camera_view_poses")

    def reset_delays(self, vec_mask : th.Tensor | None = None):
        """Drop the samples that the delay streams (define_delay) have taken so far, in the envs of vec_mask (all if
        None), so that the first delayed values of an episode show its start. Meant to be called when episodes start.
        Without delay streams there is nothing to drop."""
        pass

    def set_monitored_collision_pairs(self, collision_pairs: Sequence[tuple[tuple[str,str], tuple[str,str]] | tuple[str,str]]):
        """Set collision pairs to monitor. Must be called before build_scenario.

        Pairs are buffered here and resolved to body ids / sensor adrs inside build_scenario,
        once the model is compiled and the lname2lid map exists. The warp backend additionally
        gets one mjSENS_CONTACT sensor per pair injected into the spec.

        Parameters
        ----------
        collision_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]] | tuple[str,str]]
            List of link name pairs to monitor for collisions.
            Each pair is ((model_a, link_a), (model_b, link_b)), or (model, model), the same model name twice, for
            any contact between two links of that model (see set_self_collisions).
        """
        raise NotImplementedError()

    def set_self_collisions(self, models : Sequence[str],
                            excluded_link_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]] = ()):
        """Make the links of each of models collide with each other, except excluded_link_pairs. Must be called
        before build_scenario.

        This is on top of the collisions set with build_scenario's default_link_group_collisions or
        set_body_collisions. A link never collides with its parent, and excluded_link_pairs never collide at all,
        not even through those collisions.

        Parameters
        ----------
        models : Sequence[str]
            Names of the models that collide with themselves.
        excluded_link_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]]
            Pairs of links, ((model_a, link_a), (model_b, link_b)), that never collide, e.g. links that overlap in
            any pose.
        """
        raise NotImplementedError()
    
    def get_collision_pair_ids(self, collision_pairs: Sequence[tuple[tuple[str,str], tuple[str,str]]]) -> th.Tensor:
        """Get indices into monitored collision pairs array.
        
        Parameters
        ----------
        collision_pairs : Sequence[tuple[tuple[str,str], tuple[str,str]]]
            List of link name pairs to look up.
            
        Returns
        -------
        th.Tensor
            Long tensor of indices into the monitored collision pairs array.
        """
        raise NotImplementedError()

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
        raise NotImplementedError()