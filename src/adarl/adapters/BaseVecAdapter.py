"""This file implements the Envitronment controller class, whic is the superclass for all th environment controllers."""
#!/usr/bin/env python3
from __future__ import annotations
from typing import List, Tuple, Any, TypeVar
from typing_extensions import deprecated

from abc import ABC, abstractmethod
from threading import Thread, RLock
import torch as th
from adarl.utils.utils import JointState, LinkState, th_quat_rotate, masked_assign, th_quat_conj
from typing import overload, Sequence, Generic
from adarl.adapters.BaseAdapter import BaseAdapter
from typing_extensions import override
from dataclasses import dataclass
from enum import IntEnum
JointName = Tuple[str,str]
LinkName = Tuple[str,str]
LinkIdSequence = TypeVar("LinkIdSequence")
JointIdSequence = TypeVar("JointIdSequence")

JointType=IntEnum("JointType", ["REVOLUTE", "PRISMATIC", "FIXED", "FLOATING", "SPHERICAL"], start=0)
@dataclass
class JointProperties:
    joint_type : JointType

@dataclass
class Renderings:
    """The images produced by get_camera_images(), one tensor per requested camera."""
    rgb : list[th.Tensor] | None
    """RGB images, of shape (rendered_vecs, height, width, 3). None if rgb was not requested.
    They may be float32 or uint8, in the range [0,1] for float32 and [0,255] for uint8."""
    depth : list[th.Tensor] | None
    """Depth images, of shape (rendered_vecs, height, width, 1), float, in meters. None if depth
    was not requested."""
    times : th.Tensor
    """The sim time of each image, of shape (rendered_vecs, len(requestedCameras))."""

class BaseVecAdapter(BaseAdapter, Generic[LinkIdSequence, JointIdSequence]):
    """Base class for implementing environment adapters. Adapters allow to interface with a variety of 
    execution environments, being them real or simulated. Different capabilities may be available depending
    on the kind of environment they are implemented for, which can allow very different capabilities.
    Simulation environments can offer different ways to manipulated the environment, but also environments
    based on different control approaches can offer different ways to command robot hardware, and different
    sensor setups can give access to different sensor data.

    It is an abstract class, it is meant to be extended with sub-classes for specific environments
    """

    def __init__(self, vec_size : int,
                       output_th_device : th.device):
        """Initialize the adapter.
        """
        self._vec_size = vec_size
        self._out_th_device = output_th_device
        self._out_th_float_dtype = th.float32
        super().__init__()
        self.__episode_start_env_time = th.zeros(size=(self._vec_size,), dtype=th.float32).to(self._out_th_device, non_blocking=self._out_th_device.type=="cuda")

    def vec_size(self):
        return self._vec_size
    
    def output_th_device(self) -> th.device:
        return self._out_th_device
    
    @abstractmethod
    @deprecated("Use get_camera_images() instead: it returns rgb and depth separately and can "
                "produce both in a single rendering pass.")
    def getRenderings(self, requestedCameras : List[str],
                            vec_mask : th.Tensor | None = None,
                            out_th_device : th.device | None = None,
                            out : list[th.Tensor] | None = None,
                            depth : bool = False) -> tuple[list[th.Tensor], th.Tensor]:
        """Get the images for the specified cameras.

        Deprecated: use get_camera_images(), which can return rgb and depth together.

        Parameters
        ----------
        requestedCameras : List[str]
            List containing the names of the cameras to get the images of
        vec_mask: th.Tensor | None
            Which envirnoments to render, if None, renders all
        out_th_device : th.device | None
            The device on which to place the output tensors. If None, uses the default output device.
        out : list[th.Tensor] | None
            If provided, the list must contain len(requestedCameras) tensors of appropriate shape and dtype, 
            which will be used to store the output images. This can be used to avoid allocations. If None, 
            new tensors will be allocated.
        depth : bool
            Whether to return depth images instead of RGB images. In this case the format will be (vec_size, height, width, 1),
            with float dtype and values in meters.

        Returns
        -------
        tuple[list[th.Tensor], th.Tensor]
            A tuple with a batch of batches of images in the first element and the sim time of each image
            in the second. The order is that of the requestedCameras argument.
            The first element contains a list of length len(requestedCameras) containing tensors of shape
            (th.count_nonzero(vec_mask), image_shape) and the second has shape(th.count_nonzero(vec_mask), len(requestedCameras))
            Images are in HWC channel order.
            RGB images may be float32 or uint8, they are always in the range [0,1] for float32 and [0,255] for uint8.

        """
        raise NotImplementedError()

    def get_camera_images(self,  requestedCameras : List[str],
                                 rgb : bool = True,
                                 depth : bool = False,
                                 vec_mask : th.Tensor | None = None,
                                 out_th_device : th.device | None = None,
                                 out_rgb : list[th.Tensor] | None = None,
                                 out_depth : list[th.Tensor] | None = None,
                                 use_fixed_shapes : bool = False,
                                 use_delayed : bool = False) -> Renderings:
        """Get rgb and/or depth images for the specified cameras.

        Replaces getRenderings(): the two modalities are returned separately, and adapters whose
        renderer produces both at once can satisfy a rgb+depth request with a single pass.

        Parameters
        ----------
        requestedCameras : List[str]
            Names of the cameras to get the images of.
        rgb : bool
            Whether to render rgb images. If False, Renderings.rgb is None.
        depth : bool
            Whether to render depth images. If False, Renderings.depth is None.
        vec_mask : th.Tensor | None
            Which environments to render, if None renders all.
        out_th_device : th.device | None
            Device to place the output tensors on. If None, uses the default output device.
        out_rgb, out_depth : list[th.Tensor] | None
            If provided, each must contain len(requestedCameras) tensors of the appropriate shape
            and dtype, into which the images are written, to avoid allocations.
        use_fixed_shapes : bool
            Render all the environments and zero out the masked ones, so that the output shape does
            not depend on vec_mask.
        use_delayed : bool
            The cameras with a delay (see the delays of set_monitored_cameras) render the newest sample of their
            delay stream that has arrived, and Renderings.times reports when it was captured. The other cameras
            render the current state. Adapters without delays raise if it is set.

        Returns
        -------
        Renderings
            The requested images and their sim times.
        """
        if not rgb and not depth:
            raise AttributeError(f"get_camera_images: at least one of rgb and depth must be requested")
        self._require_no_use_delayed(use_delayed)
        # Generic fallback: one getRenderings() call per requested modality. Adapters whose renderer
        # computes rgb and depth together should override this to do it in a single pass.
        # Only the non-default arguments are forwarded, so that adapters implementing a reduced
        # getRenderings() signature keep working for the simple cases.
        common_kwargs = {}
        if vec_mask is not None:
            common_kwargs["vec_mask"] = vec_mask
        if out_th_device is not None:
            common_kwargs["out_th_device"] = out_th_device
        if use_fixed_shapes:
            common_kwargs["use_fixed_shapes"] = use_fixed_shapes
        rgb_imgs : list[th.Tensor] | None = None
        depth_imgs : list[th.Tensor] | None = None
        times : th.Tensor | None = None
        if rgb:
            kwargs = dict(common_kwargs)
            if out_rgb is not None:
                kwargs["out"] = out_rgb
            rgb_imgs, times = self.getRenderings(requestedCameras, **kwargs)
        if depth:
            kwargs = dict(common_kwargs)
            if out_depth is not None:
                kwargs["out"] = out_depth
            depth_imgs, times = self.getRenderings(requestedCameras, depth=True, **kwargs)
        return Renderings(rgb=rgb_imgs, depth=depth_imgs, times=times)


    @abstractmethod
    @overload
    def getJointsState(self, requestedJoints : Sequence[Tuple[str,str]], use_delayed : bool = False) -> th.Tensor:
        """Get the state of the requested joints.

        Parameters
        ----------
        requestedJoints : List[Tuple[str,str]]
            Joints to tget the state of. Each element of the list represents a joint in the format [model_name, joint_name]
        use_delayed : bool
            The joints with a delay (see the delays of set_monitored_joints) give the newest sample of their delay
            stream that has arrived, the others their current state. Adapters without delays raise if it is set.

        Returns
        -------
        th.Tensor
            A tensor of shape (vec_size, len(requestedJoints),3) containig respecitvely position, velocity and effort for each requested joint

        """
        ...
    @abstractmethod
    @overload
    def getJointsState(self) -> th.Tensor:
        """Get the state of the monitored joints.

        Returns
        -------
        th.Tensor
            Tensor of shape (vec_size, len(monitored_joints),3) containig respecitvely position, velocity and effort for each joint in set_monitored_joints()

        """
        ...
    @abstractmethod
    def getJointsState(self, requestedJoints : Sequence[JointName] | None = None, use_delayed : bool = False) -> th.Tensor:
        raise NotImplementedError()
    

    @abstractmethod
    @overload
    def getExtendedJointsState(self, requestedJoints : Sequence[Tuple[str,str]], use_delayed : bool = False) -> th.Tensor:
        """Get the state of the requested joints.

        Parameters
        ----------
        requestedJoints : List[Tuple[str,str]]
            Joints to tget the state of. Each element of the list represents a joint in the format [model_name, joint_name]
        use_delayed : bool
            As in getJointsState.

        Returns
        -------
        th.Tensor
            A tensor of shape (vec_size, len(requestedJoints),5) containig respecitvely position, velocity, applied effort,
             acceleration, measured effort for each requested joint

        """
        ...

    @abstractmethod
    @overload
    def getExtendedJointsState(self) -> th.Tensor:
        """Get the state of the monitored joints.

        Returns
        -------
        th.Tensor
            Tensor of shape (vec_size, len(monitored_joints),3) containig respecitvely position, velocity, applied effort,
             acceleration, measured effort for each joint in set_monitored_joints()

        """
        ...

    @abstractmethod
    def getExtendedJointsState(self, requestedJoints : Sequence[JointName] | None = None, use_delayed : bool = False) -> th.Tensor:
        raise NotImplementedError()
    

    @abstractmethod
    def get_joints_state_step_stats(self) -> th.Tensor:
        """Returns joint state statistics over the last step for the monitored joints. The value of these statistics after a call to run()
        is currently undefined.

        Returns
        -------
        th.Tensor
            Torch tensor of size (vec_size, 4,len(monitored_joints),4) containing min,max,average,std of the position,velocity,
            acceleration and effort of each monitored joint. The joints are in the order specified in set_monitored_joints.
        """
        ...

    @abstractmethod
    def get_links_state_step_stats(self) -> th.Tensor:
        """Returns link state statistics over the last step for the monitored links. The value of these statistics after a call to run()
        is currently undefined.

        Returns
        -------
        th.Tensor
            Torch tensor of size (vec_size, 4,len(monitored_links),6) containing component-wise min,max,average,std of the linear and angular velocity
            of each monitored link. The links are in the order specified in set_monitored_links.
        """
        ...

    def get_joints_state_step_stats_extended(self) -> th.Tensor:
        """Returns joint state statistics over the last step for the monitored joints. The value of these statistics after a call to run()
        is currently undefined.

        Returns
        -------
        th.Tensor
            Torch tensor of size (vec_size, 4,len(monitored_joints),5) containing min,max,average,std of
            squares of the <position,velocity, acceleration, commanded effort, sensed effort, spent power> of
            each monitored joint. The joints are in the order specified in set_monitored_joints.
        """
        raise NotImplementedError()

    @abstractmethod
    @overload
    def getLinksState(self, requestedLinks : Sequence[LinkName], use_com_pose : bool = False, reference_frame : str = "world",
                      use_delayed : bool = False) -> th.Tensor:
        """Get the state of the requested links.

        Parameters
        ----------
        linkNames : List[str]
            Names of the link to get the state of
        use_com_pose : bool
            Defines if the link pose should be the one of the frame pose or the center of mass pose. linear/angular velocity are always in the com frame
        reference_frame : str
            Frame the state is expressed in. Every adapter supports "world"; adapters raise ValueError for frames
            they cannot report in.
        use_delayed : bool
            The links with a delay (see the delays of set_monitored_links) give the newest sample of their delay
            stream that has arrived, the others their current state. Adapters without delays raise if it is set.

        Returns
        -------
        th.Tensor
            Tensor of shape (vec_size, len(linkNames),13) containig the link state of each of the requested joints.
            The link state is a concatenation of position_xyz,orientation_xyzw,linear_com_velocity_xyz,angular_velocity_xyz.

        """
        ...

    @abstractmethod
    @overload
    def getLinksState(self) -> th.Tensor:
        """Get the state of the monitored links.

        Returns
        -------
        th.Tensor
            Tensor containing the link state for each monitored link.
            The link state is a concatenation of position_xyz,orientation_xyzw,linear_com_velocity_xyz,angular_velocity_xyz.

        """
        ...
        
    @abstractmethod
    @overload
    def getLinksState(self, requestedLinks : Sequence[LinkName] | None, use_com_pose : bool = False, reference_frame : str = "world",
                      use_delayed : bool = False) -> th.Tensor:
        raise NotImplementedError()

    def getLinksPose(self, requestedLinks : Sequence[LinkName] | None = None, use_com_pose : bool = False, reference_frame : str = "world",
                     use_delayed : bool = False) -> th.Tensor:
        """Get the pose of the requested links (None: the monitored links), in reference_frame and with use_delayed
        as in getLinksState.

        The default takes it from getLinksState(). Adapters that know link poses but not link velocities
        implement this, and leave getLinksState() raising.

        Returns
        -------
        th.Tensor
            Tensor of shape (vec_size, len(requestedLinks), 7): position_xyz, orientation_xyzw of each link.
        """
        return self.getLinksState(requestedLinks, use_com_pose=use_com_pose, reference_frame=reference_frame,
                                  use_delayed=use_delayed)[..., :7]
    
    def get_local_link_linear_acceleration(self, requestedLinks : Sequence[LinkName] | None) -> th.Tensor:
        """Get the acceleration of the requested links.

        Parameters
        ----------
        requestedLinks : Sequence[LinkName] | None
            Links to get the acceleration of. If None, returns the acceleration of all links

        Returns
        -------
        th.Tensor
            A tensor of shape (vec_size, len(requestedLinks), 3) containing the acceleration of each requested link.
            The acceleration is expressed in the link frame.
        """
        raise NotImplementedError()


    def get_link_gravity_direction(self, requestedLinks : Sequence[LinkName] | None) -> th.Tensor:
        """Direction of gravity in the frame of each of the requested links, shape (vec_size, len(requestedLinks), 3).
        It is [0, 0, -1] for a level link."""
        ls = self.getLinksState(requestedLinks=requestedLinks) # (vec_size, links, 13)
        link_quats = ls[..., 3:7]
        # Gravity points down in the world frame: the inverse of each link's orientation brings it in the link's frame
        gravity_world = th.as_tensor([0., 0., -1.], device=ls.device, dtype=ls.dtype).expand(link_quats.shape[:-1]+(3,))
        return th_quat_rotate(gravity_world, th_quat_conj(link_quats))
    
    
    def get_links_ids(self, link_names : Sequence[tuple[str,str]]) -> LinkIdSequence:
        """Convert a sequence of link names to an identifier for a set of links.
           By default this is an identity operation, but some adapter may return their internal
           ids (or whatever other representation), mostly to speedup further computations.

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            A sequence of link names

        Returns
        -------
        LinkIdSequence
            An identifier for the link group, to be used in methods such as getLinksState
        """
        return link_names
    
    def get_monitored_links_ids(self, link_names : Sequence[tuple[str,str]]) -> LinkIdSequence:
        """Convert a sequence of link names to an identifier for a set of monitored links.
           By default this is an identity operation, but some adapter may return their internal
           ids (or whatever other representation), mostly to speedup further computations.

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            A sequence of link names

        Returns
        -------
        LinkIdSequence
            An identifier for the link group, to be used in methods such as getLinksState
        """
        return link_names    

    
    def get_monitored_links_ids_names(self, link_ids : LinkIdSequence) -> Sequence[tuple[str,str]]:
        """Convert an identifier for a set of links to a sequence of link names.
           By default this is an identity operation, but some adapter may use their internal
           ids (or whatever other representation), mostly to speedup further computations.

        Parameters
        ----------
        link_ids : LinkIdSequence
            An identifier for a set of links, returned by get_links_ids

        Returns
        -------
        Sequence[tuple[str,str]]
            A sequence of link names
        """
        return link_ids

    def get_joints_ids(self, joint_names : Sequence[tuple[str,str]]) -> JointIdSequence:
        """Convert a sequence of joint names to an identifier for a set of joints.
           By default this is an identity operation, but some adapter may return their internal
           ids  (or whatever other representation), so to speedup further computations.

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            A sequence of joint names

        Returns
        -------
        _type_
            An identifier for the joint group, to be used in methods such as getJointsState
        """
        return joint_names
    

    def get_monitored_joints_ids(self, joint_names : Sequence[tuple[str,str]]) -> JointIdSequence:
        """Convert a sequence of joint names to an identifier for a set of monitored joints.
           By default this is an identity operation, but some adapter may return their internal
           ids  (or whatever other representation), so to speedup further computations.

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            A sequence of joint names

        Returns
        -------
        _type_
            An identifier for the joint group, to be used in methods such as getJointsState
        """
        return joint_names
    
    def get_monitored_joints_ids_names(self, joint_ids : JointIdSequence) -> Sequence[tuple[str,str]]:
        """Convert an identifier for a set of joints to a sequence of joint names.
           By default this is an identity operation, but some adapter may use their internal
           ids (or whatever other representation), mostly to speedup further computations.

        Parameters
        ----------
        joint_ids : JointIdSequence
            An identifier for a set of joints, returned by get_joints_ids

        Returns
        -------
        Sequence[tuple[str,str]]
            A sequence of joint names
        """
        return joint_ids
    

    def get_detected_joints(self) -> Sequence[tuple[str,str]]:
        return []
    
    def get_detected_joints_properties(self) -> dict[tuple[str,str],JointProperties]:
        return {}
    
    def get_detected_links(self) -> Sequence[tuple[str,str]]:
        return []
    
    def get_detected_cameras(self) -> Sequence[tuple[str,str]]:
        return []
    
    def startup(self):
        """Called after the initail environment has been set up. It can be used to start up workers, and build resources
            that require a setup done by the environments.
            For example in MJX it is used to build functions that depend on the simulation environment definition,
            or in ros environments it can be used to start up listeners.
        """
        pass

    @override
    @abstractmethod
    def step(self) -> th.Tensor:
        """Run a simulation step, see BaseAdapter.step().

        Returns
        -------
        th.Tensor
            Duration each environment was simulated for, in seconds: CPU float32 tensor of shape (vec_size,).
            Adapters whose step can last differently for each environment (e.g. stepping until a movement is over)
            report each environment's own duration.
        """
        raise NotImplementedError()

    @override
    @abstractmethod
    def getEnvTimeFromStartup(self) -> th.Tensor:
        """Simulation time of each environment since startup.

        Returns
        -------
        th.Tensor
            float32 tensor of shape (vec_size,) on the output device. Adapters with a single clock for all the
            environments expand it; adapters that can run the environments for different durations (e.g.
            MjxAdapter.run) report the time each environment actually simulated.
        """
        raise NotImplementedError()

    @override
    def initialize_for_episode(self, vec_mask : th.Tensor | None = None):
        if vec_mask is not None:
            masked_assign(self.__episode_start_env_time, vec_mask, self.getEnvTimeFromStartup())
        else:
            self.__episode_start_env_time.copy_(self.getEnvTimeFromStartup())

    @override
    def getEnvTimeFromEpStart(self) -> th.Tensor:
        return self.getEnvTimeFromStartup()-self.__episode_start_env_time