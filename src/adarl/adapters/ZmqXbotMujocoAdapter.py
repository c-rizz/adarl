#!/usr/bin/env python3
from __future__ import annotations
import math
from typing import Any, Sequence

import torch as th
import zmq

from adarl.adapters.ZmqXbotAdapter import ZmqXbotAdapter


class ZmqXbotMujocoAdapter(ZmqXbotAdapter):
    """ZmqXbotAdapter for a robot simulated by xbot2_mujoco, which can also set the state of the simulated bodies
    through the simulator's remote control (its --remote-control-endpoint), e.g. to set up the scene of each episode.

    The robot is still controlled only through xbot: setting the state of its base moves it without touching its
    joints."""

    def __init__(self, *args,
                 mjctl_url : str,
                 mjctl_body_names : dict[str, str] | None = None,
                 sim_world_origin_xyz : Sequence[float] = (0.0, 0.0, 0.0),
                 mjctl_timeout_sec : float = 5.0,
                 **kwargs):
        """
        Parameters
        ----------
        mjctl_url : str
            The endpoint of the simulator's remote control (e.g. "tcp://127.0.0.1:5555").
        mjctl_body_names : dict[str, str] | None
            Maps the link names the environment uses (the link part of its (model, link) names) to the names of the
            simulator's bodies. Links not in it use their own name.
        sim_world_origin_xyz : Sequence[float]
            The position, in the simulator's world, of the origin of the world the link states are given in.
        mjctl_timeout_sec : float
            Wall-clock time to wait for each reply of the simulator.
        Other parameters are as in ZmqXbotAdapter.
        """
        super().__init__(*args, **kwargs)
        if len(sim_world_origin_xyz) != 3:
            raise ValueError(f"sim_world_origin_xyz must have 3 elements, got {sim_world_origin_xyz}")
        self._mjctl_url = mjctl_url
        self._mjctl_body_names = mjctl_body_names if mjctl_body_names is not None else {}
        self._sim_world_origin_xyz = [float(v) for v in sim_world_origin_xyz]
        self._mjctl_timeout_ms = max(1, math.ceil(mjctl_timeout_sec*1000))
        self._mjctl_socket : zmq.Socket | None = None
        self._connect_mjctl()

    def _connect_mjctl(self):
        if self._mjctl_socket is not None:
            self._mjctl_socket.close()
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, self._mjctl_timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, self._mjctl_timeout_ms)
        socket.connect(self._mjctl_url)
        self._mjctl_socket = socket

    def _mjctl_request(self, request : dict[str, Any]) -> Any:
        if self._mjctl_socket is None:
            raise RuntimeError(f"The connection to the simulator's remote control has been closed")
        try:
            self._mjctl_socket.send_json(request)
            response = self._mjctl_socket.recv_json()
        except zmq.Again as e:
            # A REQ socket that missed its reply cannot send again
            self._connect_mjctl()
            raise RuntimeError(f"Timed out communicating with the simulator's remote control at {self._mjctl_url} "
                               f"for {request['command']}; it may have taken effect") from e
        if not isinstance(response, dict) or response.get("ok") is not True:
            raise RuntimeError(f"The simulator's remote control at {self._mjctl_url} did not perform {request}: "
                               f"{response}")
        return response.get("result")

    def setLinksStateDirect(self, link_names : Sequence[tuple[str,str]], link_states_pose_vel : th.Tensor):
        """Set the state of links, each of which must be a simulator body moved by a single free joint (an object,
        or the floating base).

        Parameters
        ----------
        link_names : Sequence[tuple[str,str]]
            The (model, link) names of the links
        link_states_pose_vel : th.Tensor
            Tensor of shape (len(link_names), 13), with for each link position_xyz, orientation_xyzw,
            linear_velocity_xyz and angular_velocity_xyz, all in the world whose origin is at sim_world_origin_xyz
        """
        if link_states_pose_vel.shape != (len(link_names), 13):
            raise ValueError(f"link_states_pose_vel must have shape ({len(link_names)}, 13), "
                             f"got {tuple(link_states_pose_vel.shape)}")
        states = link_states_pose_vel.detach().to(device="cpu", dtype=th.float64).tolist()
        ox, oy, oz = self._sim_world_origin_xyz
        for (_, link), state in zip(link_names, states):
            x, y, z, qx, qy, qz, qw = state[:7]
            self._mjctl_request({"command" : "set_body_pose",
                                 "body" : self._mjctl_body_names.get(link, link),
                                 "position" : [x+ox, y+oy, z+oz],
                                 "quaternion" : [qw, qx, qy, qz],
                                 "linear_velocity" : state[7:10],
                                 "angular_velocity" : state[10:13]})

    def destroy_scenario(self, **kwargs):
        if self._mjctl_socket is not None:
            self._mjctl_socket.close()
            self._mjctl_socket = None
        return super().destroy_scenario(**kwargs)
