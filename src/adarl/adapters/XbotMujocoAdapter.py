from __future__ import annotations
import os
# Camera images are rendered offscreen; mujoco reads this when it is imported. The viewers do not use it.
os.environ.setdefault("MUJOCO_GL", "egl")

import copy
import heapq
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, Sequence

import mujoco
import numpy as np
import torch as th
from typing_extensions import override

from adarl.adapters.BaseSimulationAdapter import ModelSpawnDef
from adarl.adapters.BaseVecAdapter import Renderings
from adarl.adapters.BaseVecJointImpedanceAdapter import BaseVecJointImpedanceAdapter
from adarl.adapters.BaseVecSimulationAdapter import BaseVecSimulationAdapter
from adarl.adapters.MujocoJointImpedanceAdapter import SecondOrderFilter
from adarl.utils.depth_sim import INVALID_DEPTH
import adarl.utils.dbg.ggLog as ggLog


class _InProcessBridgeServer:
    """What MjXbot2Bridge uses of xbot2_py_bridge's BridgeServer, with the commands set by the adapter instead of
    received from xbot2-core, and the state kept for the adapter to read."""

    def __init__(self, joints_num : int):
        self.command = SimpleNamespace(joints=SimpleNamespace(q=np.zeros(joints_num), dq=np.zeros(joints_num),
                                                              tau=np.zeros(joints_num), k=np.zeros(joints_num),
                                                              d=np.zeros(joints_num)),
                                       stamp_rx_feedback=0)
        self.fresh = False
        self.state = None

    def receive(self) -> bool:
        fresh = self.fresh
        self.fresh = False
        return fresh

    def send_state(self, state):
        self.state = state

    def close(self):
        pass


def _read_or_run(kind : Literal["path", "cmd"], value : str) -> str:
    """The text of a file, or the output of a shell command, as xbot2_mujoco's simulate.py takes them."""
    if kind == "path":
        return Path(value).read_text()
    if kind == "cmd":
        result = subprocess.run(value, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Command failed with code {result.returncode}: {value}\n{result.stderr}")
        return result.stdout
    raise ValueError(f"kind must be 'path' or 'cmd', got {kind!r}")


class XbotMujocoAdapter(BaseVecSimulationAdapter, BaseVecJointImpedanceAdapter):
    """The simulation of xbot2_mujoco, run in this process: the same model, built from the same URDF and MJCF
    sources as its simulate.py, and the same actuator model, xbot2_mujoco's MjXbot2Bridge (impedance actuators,
    command delay, velocity feedback noise), with the impedance commands given by the adapter instead of xbot2-core.

    Each environment is a SimulatorWrapper with its own MjModel and MjData, without ROS and real-time pacing,
    stepped one after the other. Environment 0 can show a viewer (the native one or the web one).

    The scene is the one of the MJCF sources: build_scenario does not spawn the models it is given. Links and joints
    are named (model, name), with name the MJCF body or joint: the model of the bodies of the robot (those with a
    joint the bridge commands, and the bodies of their trees) is robot_name, the model of any other body is the name
    of the root body of its tree (e.g. ("cube", "cube")). link_names and camera_names can map other names.

    xbot2-core is not in the loop: its joint safety filters and reference filter are not applied. The adapter has its
    own reference filter (set_reference_filter), applied to each command at every physics step.

    The simulation features adarl's simulation adapters have beyond setting the joint and link states (model and
    visual alterations, collision monitoring, impulses, camera timings, ...) raise NotImplementedError."""

    def __init__(self,
                 urdf_cmd : str,
                 xml_merges : Sequence[tuple[Literal["path", "cmd"], str]] = (),
                 robot_name : str = "robot",
                 vec_size : int = 1,
                 step_length_sec : float = 0.05,
                 output_th_device : th.device = th.device("cpu"),
                 log_folder : str = "./",
                 sim_world_origin_xyz : Sequence[float] = (0.0, 0.0, 0.0),
                 link_names : dict[tuple[str, str], str] | None = None,
                 camera_names : dict[str, str] | None = None,
                 actuator_delay_s : float = 0.0,
                 reference_filter_cutoff_frequency : float = 0.0,
                 viewer : Literal["none", "native", "web"] = "none",
                 web_port : int = 8080,
                 remote_control_endpoint : str | None = None,
                 timestep : float | None = None):
        """
        Parameters
        ----------
        urdf_cmd : str
            Shell command printing the robot's URDF, as simulate.py's --urdf-cmd.
        xml_merges : Sequence[tuple[Literal["path", "cmd"], str]]
            The MJCF files ("path") and shell commands printing MJCF ("cmd") merged into the model, in order, as
            simulate.py's --xml and --xml-cmd.
        robot_name : str
            Name of the robot, both in the MJCF generation (as simulate.py's --name) and as the model part of the
            names of its links and joints.
        step_length_sec : float
            Duration of step(). Each step runs a whole number of physics steps, the closest to the time the steps add
            up to: if it is not a multiple of the model's timestep, a step is up to one timestep shorter or longer,
            and the steps do not drift.
        log_folder : str
            The generated MJCF and its assets are written in log_folder/XbotMujocoAdapter/mjcf.
        sim_world_origin_xyz : Sequence[float]
            Position, in the simulation's world, of the origin of the world the link states are given in.
        link_names : dict[tuple[str, str], str] | None
            Maps more link names to the MJCF bodies they are.
        camera_names : dict[str, str] | None
            Maps camera names to MJCF cameras. Cameras not in it use their own name.
        actuator_delay_s : float
            The bridge's actuator delay, as simulate.py's --actuator-delay, in simulation time.
        reference_filter_cutoff_frequency : float
            Initial cutoff of the reference filter, in Hz, 0 for no filter (see set_reference_filter).
        viewer : Literal["none", "native", "web"]
            Viewer of environment 0: none, the MuJoCo window, or the MuJoCo Studio web viewer on web_port.
        remote_control_endpoint : str | None
            Endpoint of the remote control (mjctl) of environment 0, as simulate.py's --remote-control-endpoint.
        timestep : float | None
            Physics timestep, in place of the one of the MJCF sources (None keeps it). xbot2_mujoco runs with the
            timestep of xbot2-core's loop, which is not in the loop here: a step_length_sec multiple of it makes every
            step the same number of physics steps.
        """
        if vec_size < 1:
            raise ValueError(f"vec_size must be at least 1, got {vec_size}")
        if timestep is not None and timestep <= 0:
            raise ValueError(f"timestep must be positive, got {timestep}")
        if len(sim_world_origin_xyz) != 3:
            raise ValueError(f"sim_world_origin_xyz must have 3 elements, got {sim_world_origin_xyz}")
        if viewer not in ("none", "native", "web"):
            raise ValueError(f"viewer must be 'none', 'native' or 'web', got {viewer!r}")
        super().__init__(vec_size=vec_size, output_th_device=output_th_device)
        self._urdf_cmd = urdf_cmd
        self._xml_merges = list(xml_merges)
        self._robot_name = robot_name
        self._step_length_sec = float(step_length_sec)
        self._mjcf_dir = os.path.join(log_folder, "XbotMujocoAdapter", "mjcf")
        self._world_origin = np.array(sim_world_origin_xyz, dtype=np.float64)
        self._link_names_override = dict(link_names) if link_names is not None else {}
        self._camera_names = dict(camera_names) if camera_names is not None else {}
        self._actuator_delay_s = float(actuator_delay_s)
        self._initial_ref_filter_cutoff = float(reference_filter_cutoff_frequency)
        self._viewer = viewer
        self._web_port = web_port
        self._remote_control_endpoint = remote_control_endpoint
        self._timestep = timestep

        self._sims : list[Any] = [] # SimulatorWrapper, one per environment
        self._servers : list[_InProcessBridgeServer] = []
        self._dt = 0.0
        # per environment, the physics steps step() owes, between -0.5 and 0.5
        self._step_residuals = np.zeros((vec_size,))
        # min, max, mean and std over the physics steps of the last step(), of the monitored joints and links
        self._joint_step_stats : np.ndarray | None = None # (vec_size, 4, joints, 6)
        self._link_step_stats : np.ndarray | None = None # (vec_size, 4, links, 6)
        self._vel6 = np.zeros(6, dtype=np.float64)
        self._lname2bid : dict[tuple[str, str], int] = {}
        self._bid2lname : dict[int, tuple[str, str]] = {}
        self._jname2idx : dict[tuple[str, str], int] = {} # joint -> index among the bridge's joints
        self._rgbd_geom_groups : dict[str, tuple[int, ...]] = {}
        self._renderers : dict[tuple[int, int], mujoco.Renderer] = {}
        self._initial_gainprm : np.ndarray | None = None
        self._initial_biasprm : np.ndarray | None = None

        self._imp_ctrl_joints : list[tuple[str, str]] = []
        self._imp_ctrl_idx = np.empty((0,), dtype=int)
        self._current_cmd = np.zeros((vec_size, 0, 5), dtype=np.float32)
        self._has_cmd = np.zeros((vec_size,), dtype=bool)
        # per environment, a heap of (env time, insertion counter, command of shape (joints, 5))
        self._cmd_queues : list[list[tuple[float, int, np.ndarray]]] = [[] for _ in range(vec_size)]
        self._cmd_queue_counter = 0
        # per environment, the physics step the bridge's command was last set for
        self._fed_steps = np.full((vec_size,), -1, dtype=np.int64)
        self._ref_filter : SecondOrderFilter | None = None
        self._ref_filter_enabled = np.zeros((vec_size,), dtype=bool)

    # ------------------------------------------------------------------------------------------------------------
    # Scenario
    # ------------------------------------------------------------------------------------------------------------

    def _build_model(self):
        from xbot2_py_mujoco.mjcf_tools import MjcfGenerator
        gen = MjcfGenerator(name=self._robot_name, urdf_str=_read_or_run("cmd", self._urdf_cmd),
                            output_dir=self._mjcf_dir)
        for kind, value in self._xml_merges:
            if kind == "path":
                gen.merge_xml(Path(value))
            else:
                gen.merge_xml(_read_or_run(kind, value))
        model = mujoco.MjModel.from_xml_string(gen.generate_mjcf_string())
        return model, gen

    @override
    def build_scenario(self, models : Sequence[ModelSpawnDef] = (), **kwargs):
        """Build the simulations from the MJCF sources given at construction. The models and the other arguments are
        not used: the scene is the one of the MJCF sources."""
        from xbot2_py_mujoco.mj_xbot2_bridge import MjXbot2Bridge
        from xbot2_py_mujoco.simulator_wrapper import SimulatorWrapper
        if len(self._sims) > 0:
            raise RuntimeError("build_scenario was already called")
        if len(models) > 0 or len(kwargs) > 0:
            ggLog.info(f"XbotMujocoAdapter: the scene comes from the MJCF sources, not spawning models "
                       f"{[m.name for m in models]}, ignoring build_scenario arguments {list(kwargs.keys())}")
        model, gen = self._build_model()
        if self._timestep is not None:
            model.opt.timestep = self._timestep
        self._dt = float(model.opt.timestep)
        if self._step_length_sec < self._dt:
            raise ValueError(f"step_length_sec={self._step_length_sec} is shorter than the model's timestep {self._dt}")
        self._rgbd_geom_groups = {cfg.camera : cfg.geom_groups for cfg in gen.rgbd_cameras}
        # the bridge changes the gains of the actuators in its model, and the simulation controls other parameters:
        # each environment has its own copy
        self._initial_gainprm = model.actuator_gainprm.copy()
        self._initial_biasprm = model.actuator_biasprm.copy()
        for env in range(self._vec_size):
            server = _InProcessBridgeServer(len(MjXbot2Bridge._discover_joints(model)))
            env_viewer = env == 0 and self._viewer != "none"
            sim = SimulatorWrapper(model=copy.deepcopy(model),
                                   q_init=gen.q_init,
                                   viewer=env_viewer,
                                   viewer_backend="web" if self._viewer == "web" else "native",
                                   web_port=self._web_port,
                                   ros=False,
                                   enable_pacing=False,
                                   remote_control_endpoint=self._remote_control_endpoint if env == 0 else None,
                                   bridge_factory=lambda m, d, server=server, env=env:
                                        MjXbot2Bridge(f"adarl_env{env}", m, d, actuator_delay_s=self._actuator_delay_s,
                                                      server=server))
            sim.xbot2_bridge.send_state() # so that the state can be read before the first step
            self._sims.append(sim)
            self._servers.append(server)
        self._build_name_maps(model, self._sims[0].xbot2_bridge.joint_names)
        self._ref_filter = SecondOrderFilter(self._dt, max(self._initial_ref_filter_cutoff, 1.0), self._vec_size)
        self._ref_filter_enabled[:] = self._initial_ref_filter_cutoff > 0
        self._ref_filter.reset(self._current_cmd[:, :, :3])

    def _build_name_maps(self, model : mujoco.MjModel, bridge_joint_names : Sequence[str]):
        bridge_jids = [model.joint(jn).id for jn in bridge_joint_names]
        robot_roots = {int(model.body_rootid[model.jnt_bodyid[jid]]) for jid in bridge_jids}
        def model_of(body_id : int) -> str:
            root = int(model.body_rootid[body_id])
            return self._robot_name if root in robot_roots else model.body(root).name
        self._lname2bid = {(model_of(bid), model.body(bid).name) : bid for bid in range(1, model.nbody)}
        for link, body in self._link_names_override.items():
            self._lname2bid[tuple(link)] = model.body(body).id
        self._bid2lname = {bid : lname for lname, bid in self._lname2bid.items()}
        self._jname2idx = {(model_of(int(model.jnt_bodyid[jid])), model.joint(jid).name) : i
                           for i, jid in enumerate(bridge_jids)}

    @override
    def destroy_scenario(self, **kwargs):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        for sim in self._sims:
            sim.close()
        self._sims.clear()
        self._servers.clear()

    @override
    def spawn_models(self, models : Sequence[ModelSpawnDef]) -> list[str]:
        raise NotImplementedError("XbotMujocoAdapter cannot spawn models: the scene is the one of the MJCF sources")

    @override
    def delete_model(self, model_name : str):
        raise NotImplementedError("XbotMujocoAdapter cannot delete models: the scene is the one of the MJCF sources")

    @override
    def setupLight(self):
        raise NotImplementedError("XbotMujocoAdapter does not set up lights")

    def sim_controls(self, env : int = 0):
        """The SimulationControl of environment env (xbot2_mujoco's friction, mass, wrench, ... controls)."""
        return self._sims[env].control

    # ------------------------------------------------------------------------------------------------------------
    # Names
    # ------------------------------------------------------------------------------------------------------------

    def _ensure_built(self):
        if len(self._sims) == 0:
            raise RuntimeError("XbotMujocoAdapter: call build_scenario first")

    def _bids(self, link_names : Sequence[tuple[str, str]]) -> list[int]:
        try:
            return [self._lname2bid[tuple(ln)] for ln in link_names]
        except KeyError as e:
            raise KeyError(f"Unknown link {e}, the links are {sorted(self._lname2bid.keys())}") from None

    def _joint_idxs(self, joint_names : Sequence[tuple[str, str]]) -> np.ndarray:
        try:
            return np.array([self._jname2idx[tuple(jn)] for jn in joint_names], dtype=int)
        except KeyError as e:
            raise KeyError(f"Unknown joint {e}, the joints are {sorted(self._jname2idx.keys())}") from None

    def _envs(self, vec_mask : th.Tensor | None) -> np.ndarray:
        if vec_mask is None:
            return np.arange(self._vec_size)
        return np.flatnonzero(vec_mask.detach().cpu().numpy().reshape(-1))

    @override
    def get_detected_joints(self) -> list[tuple[str, str]]:
        return list(self._jname2idx.keys())

    @override
    def get_detected_links(self) -> list[tuple[str, str]]:
        return list(self._lname2bid.keys())

    @override
    def get_detected_cameras(self) -> list[tuple[str, str]]:
        model = self._sims[0].model
        return [(self._bid2lname[int(model.cam_bodyid[c])][0] if int(model.cam_bodyid[c]) in self._bid2lname else "world",
                 model.camera(c).name) for c in range(model.ncam)]

    # ------------------------------------------------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------------------------------------------------

    @override
    def initialize_for_step(self):
        pass

    @override
    def step(self) -> th.Tensor:
        """Simulate each environment for step_length_sec, as whole physics steps (see the constructor), and return
        how long each one was simulated for. The step statistics are computed over these physics steps."""
        self.initialize_for_step()
        self._ensure_built()
        model = self._sims[0].model
        jids = np.array([model.joint(jname).id for _, jname in self._monitored_joints], dtype=int)
        qpos_adrs, dof_adrs = model.jnt_qposadr[jids], model.jnt_dofadr[jids]
        bids = self._bids(self._monitored_links)
        self._joint_step_stats = np.zeros((self._vec_size, 4, len(jids), 6), dtype=np.float32)
        self._link_step_stats = np.zeros((self._vec_size, 4, len(bids), 6), dtype=np.float32)
        durations = th.zeros((self._vec_size,), dtype=th.float32)
        for env in range(self._vec_size):
            owed = self._step_length_sec/self._dt + self._step_residuals[env]
            steps = round(owed)
            self._step_residuals[env] = owed - steps
            joint_samples = np.zeros((steps, len(jids), 6))
            link_samples = np.zeros((steps, len(bids), 6))
            self._run_env(env, steps, lambda i: self._sample_step_stats(env, i, qpos_adrs, dof_adrs, bids,
                                                                        joint_samples, link_samples))
            for stats, samples in ((self._joint_step_stats, joint_samples), (self._link_step_stats, link_samples)):
                stats[env] = np.stack([samples.min(axis=0), samples.max(axis=0), samples.mean(axis=0), samples.std(axis=0)])
            durations[env] = steps*self._dt
        return durations

    def _sample_step_stats(self, env : int, i : int, qpos_adrs : np.ndarray, dof_adrs : np.ndarray, bids : list[int],
                           joint_samples : np.ndarray, link_samples : np.ndarray):
        """Record, as sample i, the state after a physics step: per joint (position, velocity, acceleration,
        commanded effort, sensed effort, power), as MujocoAdapter records them, and per link the linear and angular
        velocity, in the world's orientation."""
        model, data = self._sims[env].model, self._sims[env].data
        vel = data.qvel[dof_adrs]
        commanded = data.qfrc_actuator[dof_adrs] + data.qfrc_applied[dof_adrs]
        joint_samples[i] = np.stack([data.qpos[qpos_adrs], vel, data.qacc[dof_adrs], commanded,
                                     commanded + data.qfrc_passive[dof_adrs] + data.qfrc_constraint[dof_adrs],
                                     np.clip(vel*commanded, 0.0, 1e6)], axis=-1)
        for l, bid in enumerate(bids):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, bid, self._vel6, 0)
            link_samples[i, l, 0:3] = self._vel6[3:6]
            link_samples[i, l, 3:6] = self._vel6[0:3]

    @override
    def run(self, duration_sec : float):
        """Simulate each environment for duration_sec, a multiple of the model's timestep, one after the other.
        A paused viewer pauses the simulation. Raises KeyboardInterrupt if a simulation stops (its viewer was
        closed, or it was interrupted)."""
        self._ensure_built()
        steps = round(duration_sec/self._dt)
        if abs(steps*self._dt - duration_sec) > 1e-9:
            raise ValueError(f"duration_sec={duration_sec} is not a multiple of the model's timestep {self._dt}")
        for env in range(self._vec_size):
            self._run_env(env, steps)

    def _run_env(self, env : int, steps : int, on_physics_step : Callable[[int], None] | None = None):
        """Run steps physics steps of an environment, calling on_physics_step with the index of each one after it."""
        sim = self._sims[env]
        start = sim.physics_steps
        while sim.physics_steps < start + steps:
            if self._fed_steps[env] != sim.physics_steps:
                self._feed_command(env)
                self._fed_steps[env] = sim.physics_steps
            before = sim.physics_steps
            sim.run()
            if not sim.running:
                raise KeyboardInterrupt(f"XbotMujocoAdapter: the simulation of environment {env} stopped")
            if on_physics_step is not None and sim.physics_steps > before:
                on_physics_step(sim.physics_steps - start - 1)

    def _env_time(self, env : int) -> float:
        return self._sims[env].elapsed_time

    @override
    def getEnvTimeFromStartup(self) -> th.Tensor:
        return th.as_tensor([self._env_time(env) for env in range(len(self._sims))] if len(self._sims) > 0
                            else np.zeros((self._vec_size,)), dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def sim_step_duration(self) -> th.Tensor:
        return th.as_tensor(self._dt, dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def resetWorld(self):
        """Bring every environment back to the model's initial state, with the joints at the initial positions of the
        MJCF generation, as xbot2_mujoco's reset does, and without commands (see reset_joint_impedances_commands).
        The time from startup goes on."""
        self._ensure_built()
        self.reset_joint_impedances_commands()
        for sim in self._sims:
            elapsed = sim.data.time
            mujoco.mj_resetData(sim.model, sim.data)
            sim.data.time = elapsed
            model_joints = {sim.model.joint(j).name for j in range(sim.model.njnt)}
            self._set_joints(sim, [(jname, q, 0.0) for jname, q in sim.q_init.items() if jname in model_joints])
        self.initialize_for_episode()

    # ------------------------------------------------------------------------------------------------------------
    # Impedance commands
    # ------------------------------------------------------------------------------------------------------------

    @override
    def set_impedance_controlled_joints(self, joint_names : Sequence[tuple[str, str]]):
        self._ensure_built()
        self._imp_ctrl_idx = self._joint_idxs(joint_names)
        self._imp_ctrl_joints = [tuple(jn) for jn in joint_names]
        self._current_cmd = np.zeros((self._vec_size, len(joint_names), 5), dtype=np.float32)
        self._clear_commands()

    @override
    def get_impedance_controlled_joints(self) -> list[tuple[str, str]]:
        return list(self._imp_ctrl_joints)

    def _check_cmd(self, joint_impedances_pvesd : th.Tensor, joint_names : Sequence[tuple[str, str]] | None):
        if joint_names is not None and [tuple(jn) for jn in joint_names] != self._imp_ctrl_joints:
            raise NotImplementedError("XbotMujocoAdapter takes commands for all the impedance controlled joints, "
                                      "in their order")
        expected = (self._vec_size, len(self._imp_ctrl_joints), 5)
        if tuple(joint_impedances_pvesd.shape) != expected:
            raise ValueError(f"joint_impedances_pvesd has shape {tuple(joint_impedances_pvesd.shape)}, expected {expected}")

    def _enqueue_command(self, env : int, cmd_time : float, cmd : np.ndarray):
        heapq.heappush(self._cmd_queues[env], (cmd_time, self._cmd_queue_counter, cmd))
        self._cmd_queue_counter += 1

    @override
    def setJointsImpedanceCommand(self, joint_impedances_pvesd : th.Tensor,
                                  delay_sec : th.Tensor | float = 0.0,
                                  vec_mask : th.Tensor | None = None,
                                  joint_names : Sequence[tuple[str, str]] | None = None) -> None:
        """Each environment of vec_mask applies its command after its delay, on its own clock. The command reaches the
        bridge, which applies it after its own actuator delay."""
        self._check_cmd(joint_impedances_pvesd, joint_names)
        if isinstance(delay_sec, th.Tensor):
            delays = np.broadcast_to(delay_sec.detach().cpu().numpy().astype(np.float64).reshape(-1), (self._vec_size,))
        else:
            delays = np.full((self._vec_size,), float(delay_sec))
        cmds = joint_impedances_pvesd.detach().cpu().numpy().astype(np.float32)
        for env in self._envs(vec_mask):
            self._enqueue_command(int(env), self._env_time(env) + max(0.0, float(delays[env])), cmds[env])

    @override
    def set_current_joint_impedance_command(self, joint_impedances_pvesd : th.Tensor,
                                            joint_names : Sequence[tuple[str, str]] | None = None,
                                            vec_mask : th.Tensor | None = None) -> None:
        """The command is given to the bridge for the next physics step, unless a queued command is due by then."""
        self._check_cmd(joint_impedances_pvesd, joint_names)
        cmds = joint_impedances_pvesd.detach().cpu().numpy().astype(np.float32)
        for env in self._envs(vec_mask):
            self._enqueue_command(int(env), self._env_time(env), cmds[env])
            self._fed_steps[env] = -1

    @override
    def reset_joint_impedances_commands(self):
        """Drop the queued commands, including those the bridge holds for its delay, and give the actuators back the
        gains of the model, as if no command had been sent."""
        self._current_cmd[:] = 0
        self._clear_commands()
        for sim in self._sims:
            sim.model.actuator_gainprm[:] = self._initial_gainprm
            sim.model.actuator_biasprm[:] = self._initial_biasprm

    def _clear_commands(self):
        for queue in self._cmd_queues:
            queue.clear()
        self._cmd_queue_counter = 0
        self._has_cmd[:] = False
        self._fed_steps[:] = -1
        for sim, server in zip(self._sims, self._servers):
            server.fresh = False
            # the commands the bridge holds for its actuator delay
            sim.xbot2_bridge._pending_commands.clear()
        if self._ref_filter is not None:
            self._ref_filter.reset(self._current_cmd[:, :, :3])

    @override
    def get_current_joint_impedance_command(self) -> th.Tensor:
        return th.as_tensor(self._current_cmd, dtype=self._out_th_float_dtype, device=self._out_th_device).clone()

    @override
    def control_period(self) -> th.Tensor:
        return th.as_tensor(self._step_length_sec, dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def set_reference_filter(self, reference_filter_cutoff_frequency : th.Tensor, vec_mask : th.Tensor | None = None):
        """A second order low-pass filter of the position, velocity and effort references, at every physics step.
        reference_filter_cutoff_frequency: one cutoff, or one per environment (vec_size,), in Hz; <= 0 turns the
        filter off. The filter restarts from the current command."""
        self._ensure_built()
        assert self._ref_filter is not None
        cutoffs = np.broadcast_to(np.asarray(th.as_tensor(reference_filter_cutoff_frequency).detach().cpu().numpy(),
                                             dtype=np.float64).reshape(-1), (self._vec_size,))
        envs = self._envs(vec_mask)
        for env in envs:
            self._ref_filter_enabled[env] = cutoffs[env] > 0
            if cutoffs[env] > 0:
                self._ref_filter.set_cutoff(np.array([env]), float(cutoffs[env]))
        if len(envs) > 0:
            self._ref_filter.reset(self._current_cmd[:, :, :3], envs)

    def _feed_command(self, env : int):
        """Before a physics step of env: take the commands that are due, filter the references and give the result to
        the bridge, as xbot2-core would."""
        now = self._env_time(env)
        queue = self._cmd_queues[env]
        while queue and queue[0][0] <= now + 1e-9:
            _, _, cmd = heapq.heappop(queue)
            self._current_cmd[env] = cmd
            if not self._has_cmd[env]:
                self._init_bridge_command(env)
            self._has_cmd[env] = True
        if not self._has_cmd[env]:
            return # until the first command the actuators keep the targets and gains of the model
        cmd = self._current_cmd[env]
        refs = cmd[:, :3]
        if self._ref_filter_enabled[env]:
            assert self._ref_filter is not None
            refs = self._ref_filter.apply(refs[None], np.array([env]))[0]
        server = self._servers[env]
        joints = server.command.joints
        joints.q[self._imp_ctrl_idx] = refs[:, 0]
        joints.dq[self._imp_ctrl_idx] = refs[:, 1]
        joints.tau[self._imp_ctrl_idx] = refs[:, 2]
        joints.k[self._imp_ctrl_idx] = cmd[:, 3]
        joints.d[self._imp_ctrl_idx] = cmd[:, 4]
        server.fresh = True

    def _init_bridge_command(self, env : int):
        """The joints the adapter does not command keep the reference and gains they have."""
        server = self._servers[env]
        state = server.state.joints
        joints = server.command.joints
        joints.q[:] = np.asarray(state.qref, dtype=np.float64)
        joints.dq[:] = 0.0
        joints.tau[:] = 0.0
        joints.k[:] = np.asarray(state.k, dtype=np.float64)
        joints.d[:] = np.asarray(state.d, dtype=np.float64)

    @override
    def setJointsEffortCommand(self, joint_names : Sequence[tuple[str, str]], efforts : th.Tensor,
                               vec_mask : th.Tensor | None = None) -> None:
        raise NotImplementedError("XbotMujocoAdapter takes joint impedance commands only")

    # ------------------------------------------------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------------------------------------------------

    @override
    def getJointsState(self, requestedJoints : Sequence[tuple[str, str]] | None = None, use_delayed : bool = False) -> th.Tensor:
        """Position, velocity and effort of the joints as the bridge sends them to xbot2: the velocity with the
        bridge's feedback noise, the effort being the actuator force (MuJoCo's qfrc_actuator)."""
        self._require_no_use_delayed(use_delayed)
        self._ensure_built()
        if requestedJoints is None:
            requestedJoints = self._monitored_joints
        idx = self._joint_idxs(requestedJoints)
        pve = np.empty((self._vec_size, len(idx), 3), dtype=np.float32)
        for env, server in enumerate(self._servers):
            joints = server.state.joints
            pve[env, :, 0] = np.asarray(joints.q)[idx]
            pve[env, :, 1] = np.asarray(joints.dq)[idx]
            pve[env, :, 2] = np.asarray(joints.tau)[idx]
        return th.as_tensor(pve, device=self._out_th_device)

    @override
    def getExtendedJointsState(self, requestedJoints : Sequence[tuple[str, str]] | None = None, use_delayed : bool = False) -> th.Tensor:
        raise NotImplementedError("XbotMujocoAdapter does not implement getExtendedJointsState")

    @override
    def get_joints_state_step_stats(self) -> th.Tensor:
        return self.get_joints_state_step_stats_extended()[:, :, :, :4]

    @override
    def get_joints_state_step_stats_extended(self) -> th.Tensor:
        """Over the physics steps of the last step(), shape (vec_size, 4, monitored joints, 6): min, max, mean and std
        of position, velocity, acceleration, commanded effort, sensed effort and power. Zeros before the first step,
        or after the monitored joints change."""
        return self._step_stats_tensor(self._joint_step_stats, len(self._monitored_joints))

    @override
    def get_links_state_step_stats(self) -> th.Tensor:
        """Over the physics steps of the last step(), shape (vec_size, 4, monitored links, 6): min, max, mean and std
        of the linear and angular velocity, in the world's orientation. Zeros before the first step, or after the
        monitored links change."""
        return self._step_stats_tensor(self._link_step_stats, len(self._monitored_links))

    def _step_stats_tensor(self, stats : np.ndarray | None, count : int) -> th.Tensor:
        if stats is None or stats.shape[2] != count:
            stats = np.zeros((self._vec_size, 4, count, 6), dtype=np.float32)
        return th.as_tensor(stats, dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def getLinksState(self, requestedLinks : Sequence[tuple[str, str]] | None = None, use_com_pose : bool = False,
                      reference_frame : str = "world", use_delayed : bool = False) -> th.Tensor:
        """Pose and velocity of the link frames (or, with use_com_pose, of their centers of mass), in the world of
        sim_world_origin_xyz: position_xyz, orientation_xyzw, linear_velocity_xyz, angular_velocity_xyz."""
        self._require_world_frame(reference_frame)
        self._require_no_use_delayed(use_delayed)
        self._ensure_built()
        if requestedLinks is None:
            requestedLinks = self._monitored_links
        bids = self._bids(requestedLinks)
        obj_type = mujoco.mjtObj.mjOBJ_BODY if use_com_pose else mujoco.mjtObj.mjOBJ_XBODY
        states = np.empty((self._vec_size, len(bids), 13), dtype=np.float64)
        vel = np.empty(6, dtype=np.float64)
        quat_wxyz = np.empty(4, dtype=np.float64)
        for env, sim in enumerate(self._sims):
            model, data = sim.model, sim.data
            for i, bid in enumerate(bids):
                if use_com_pose:
                    states[env, i, 0:3] = data.xipos[bid]
                    mujoco.mju_mat2Quat(quat_wxyz, data.ximat[bid])
                else:
                    states[env, i, 0:3] = data.xpos[bid]
                    quat_wxyz[:] = data.xquat[bid]
                states[env, i, 3:7] = quat_wxyz[[1, 2, 3, 0]]
                # velocity of the point the pose is of, in the world's orientation: (angular, linear)
                mujoco.mj_objectVelocity(model, data, obj_type, bid, vel, 0)
                states[env, i, 7:10] = vel[3:6]
                states[env, i, 10:13] = vel[0:3]
        states[:, :, 0:3] -= self._world_origin
        return th.as_tensor(states, dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def get_local_link_linear_acceleration(self, requestedLinks : Sequence[tuple[str, str]] | None = None) -> th.Tensor:
        """The proper (accelerometer-like) linear acceleration of the links, in their frames, shape
        (vec_size, links, 3)."""
        self._ensure_built()
        bids = self._bids(requestedLinks if requestedLinks is not None else self._monitored_links)
        accs = np.zeros((self._vec_size, len(bids), 3), dtype=np.float64)
        acc = np.zeros(6, dtype=np.float64) # (angular, linear)
        for env, sim in enumerate(self._sims):
            # mj_objectAcceleration reads cacc, which mj_rnePostConstraint fills, starting from -gravity
            mujoco.mj_rnePostConstraint(sim.model, sim.data)
            for i, bid in enumerate(bids):
                mujoco.mj_objectAcceleration(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY, bid, acc, 1)
                accs[env, i] = acc[3:6]
        return th.as_tensor(accs, dtype=self._out_th_float_dtype, device=self._out_th_device)

    @override
    def setJointsStateDirect(self, joint_names : Sequence[tuple[str, str]], joint_states_pve : th.Tensor,
                             vec_mask : th.Tensor | None = None):
        """Set positions and velocities (the effort is not used). Position actuators get the new positions as targets,
        and integrated velocity actuators restart from them, as when xbot2_mujoco places the robot at its initial
        position."""
        self._ensure_built()
        if tuple(joint_states_pve.shape) != (self._vec_size, len(joint_names), 3):
            raise ValueError(f"joint_states_pve has shape {tuple(joint_states_pve.shape)}, "
                             f"expected {(self._vec_size, len(joint_names), 3)}")
        self._joint_idxs(joint_names) # only the joints of the bridge
        states = joint_states_pve.detach().cpu().numpy().astype(np.float64)
        for env in self._envs(vec_mask):
            self._set_joints(self._sims[env], [(jname, states[env, i, 0], states[env, i, 1])
                                               for i, (_, jname) in enumerate(joint_names)])

    def _set_joints(self, sim, joints_q_dq : Sequence[tuple[str, float, float]]):
        """Set positions and velocities of joints of a simulation as setJointsStateDirect does, and update the
        bridge's state."""
        model, data = sim.model, sim.data
        for jname, q, dq in joints_q_dq:
            joint = model.joint(jname)
            data.qpos[joint.qposadr[0]] = q
            data.qvel[joint.dofadr[0]] = dq
            try:
                actuator = model.actuator(jname)
            except KeyError:
                continue
            if actuator.dyntype[0] != mujoco.mjtDyn.mjDYN_INTEGRATOR:
                data.actuator(jname).ctrl = q
        sim.xbot2_bridge.reset_velocity_integrators()
        mujoco.mj_forward(model, data)
        sim.xbot2_bridge.send_state()

    @override
    def setLinksStateDirect(self, link_names : Sequence[tuple[str, str]], link_states_pose_vel : th.Tensor,
                            vec_mask : th.Tensor | None = None):
        """Set pose and velocity of bodies with a free joint attached to the world, given as getLinksState() gives
        them (link frame)."""
        self._ensure_built()
        if tuple(link_states_pose_vel.shape) != (self._vec_size, len(link_names), 13):
            raise ValueError(f"link_states_pose_vel has shape {tuple(link_states_pose_vel.shape)}, "
                             f"expected {(self._vec_size, len(link_names), 13)}")
        bids = self._bids(link_names)
        model0 = self._sims[0].model
        for ln, bid in zip(link_names, bids):
            jadr = int(model0.body_jntadr[bid])
            if (model0.body_jntnum[bid] != 1 or model0.jnt_type[jadr] != mujoco.mjtJoint.mjJNT_FREE
                    or model0.body_parentid[bid] != 0):
                raise NotImplementedError(f"XbotMujocoAdapter sets the state of bodies with a free joint attached to "
                                          f"the world only, not of {ln}")
        states = link_states_pose_vel.detach().cpu().numpy().astype(np.float64)
        rot = np.empty(9, dtype=np.float64)
        for env in self._envs(vec_mask):
            sim = self._sims[env]
            model, data = sim.model, sim.data
            for i, bid in enumerate(bids):
                jadr = int(model.body_jntadr[bid])
                qadr, vadr = int(model.jnt_qposadr[jadr]), int(model.jnt_dofadr[jadr])
                quat_wxyz = states[env, i, 3:7][[3, 0, 1, 2]]
                quat_wxyz = quat_wxyz/np.linalg.norm(quat_wxyz)
                data.qpos[qadr:qadr+3] = states[env, i, 0:3] + self._world_origin
                data.qpos[qadr+3:qadr+7] = quat_wxyz
                # a free joint's linear velocity is in the world frame, its angular velocity in the body's
                mujoco.mju_quat2Mat(rot, quat_wxyz)
                data.qvel[vadr:vadr+3] = states[env, i, 7:10]
                data.qvel[vadr+3:vadr+6] = rot.reshape(3, 3).T @ states[env, i, 10:13]
            mujoco.mj_forward(model, data)
            sim.xbot2_bridge.send_state()

    # ------------------------------------------------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------------------------------------------------

    def _renderer(self, camera_id : int) -> mujoco.Renderer:
        from xbot2_py_mujoco.rgbd import render_resolution
        model = self._sims[0].model
        width, height = render_resolution(model, camera_id)
        key = (width, height)
        if key not in self._renderers:
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
            self._renderers[key] = mujoco.Renderer(model, width=width, height=height)
        return self._renderers[key]

    def get_camera_info(self, camera : str):
        """How a camera's images are rendered (resolution, rgb channels, depth, intrinsics, fovy_deg/fovx_deg), as a
        simple_robot_streams CameraInfo: what xbot2_mujoco publishes for it at its render resolution. As with the
        adapters of a real camera, e.g. to check it against the camera an env simulates."""
        from simple_robot_streams.cameras import CameraInfo, Intrinsics
        from xbot2_py_mujoco.rgbd import camera_intrinsics, render_resolution
        self._ensure_built()
        model = self._sims[0].model
        mj_camera = self._camera_names.get(camera, camera)
        width, height = render_resolution(model, model.camera(mj_camera).id)
        k = camera_intrinsics(model, mj_camera)
        return CameraInfo(name=camera, endpoint="", height=height, width=width, rgb_channels=3, has_depth=True,
                          depth_invalid="zero" if INVALID_DEPTH == 0 else "preserve",
                          intrinsics=Intrinsics(fx=float(k[0, 0]), fy=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2])),
                          source_height=height, source_width=width)

    @override
    def get_camera_images(self, requestedCameras : list[str],
                                rgb : bool = True,
                                depth : bool = False,
                                vec_mask : th.Tensor | None = None,
                                out_th_device : th.device | None = None,
                                out_rgb : list[th.Tensor] | None = None,
                                out_depth : list[th.Tensor] | None = None,
                                use_fixed_shapes : bool = False,
                                use_delayed : bool = False) -> Renderings:
        """The current images of the cameras, rendered as xbot2_mujoco renders its RGB-D cameras (at their resolution,
        with the geom groups of their <rgbd> element), with the depth as camzmq delivers it: planar depth in meters,
        INVALID_DEPTH where xbot2_mujoco finds that nothing is hit. As there, where nothing is hit the depth is
        usually close to the far plane instead: the depth buffer is quantized there, and the check misses it."""
        if not rgb and not depth:
            raise AttributeError("get_camera_images: at least one of rgb and depth must be requested")
        self._require_no_use_delayed(use_delayed)
        self._ensure_built()
        device = out_th_device if out_th_device is not None else self._out_th_device
        rendered = np.zeros((self._vec_size,), dtype=bool)
        rendered[self._envs(vec_mask)] = True
        out_envs = np.arange(self._vec_size) if use_fixed_shapes else np.flatnonzero(rendered)
        model0 = self._sims[0].model
        far = float(model0.stat.extent*model0.vis.map.zfar)
        rgb_imgs : list[th.Tensor] | None = [] if rgb else None
        depth_imgs : list[th.Tensor] | None = [] if depth else None
        for i, camera in enumerate(requestedCameras):
            mj_camera = self._camera_names.get(camera, camera)
            camera_id = model0.camera(mj_camera).id
            renderer = self._renderer(camera_id)
            option = mujoco.MjvOption()
            if mj_camera in self._rgbd_geom_groups:
                option.geomgroup[:] = 0
                option.geomgroup[list(self._rgbd_geom_groups[mj_camera])] = 1
            rgb_img = th.zeros((len(out_envs), renderer.height, renderer.width, 3), dtype=th.uint8)
            depth_img = th.zeros((len(out_envs), renderer.height, renderer.width, 1), dtype=th.float32)
            for row, env in enumerate(out_envs):
                if not rendered[env]:
                    continue
                renderer.update_scene(self._sims[env].data, camera=camera_id, scene_option=option)
                if rgb:
                    rgb_img[row] = th.as_tensor(renderer.render().copy())
                if depth:
                    renderer.enable_depth_rendering()
                    try:
                        depth_np = renderer.render().copy()
                    finally:
                        renderer.disable_depth_rendering()
                    invalid = ~np.isfinite(depth_np) | (depth_np >= far*(1 - 1e-6)) | (depth_np <= 0)
                    depth_np[invalid] = INVALID_DEPTH
                    depth_img[row] = th.as_tensor(depth_np, dtype=th.float32).view(renderer.height, renderer.width, 1)
            if rgb_imgs is not None:
                rgb_imgs.append(out_rgb[i].copy_(rgb_img) if out_rgb is not None else rgb_img.to(device))
            if depth_imgs is not None:
                depth_imgs.append(out_depth[i].copy_(depth_img) if out_depth is not None else depth_img.to(device))
        times = th.as_tensor([self._env_time(int(env)) for env in out_envs], dtype=self._out_th_float_dtype
                             ).unsqueeze(1).expand(len(out_envs), len(requestedCameras)).contiguous().to(device)
        return Renderings(rgb=rgb_imgs, depth=depth_imgs, times=times)

    @override
    def getRenderings(self, requestedCameras : list[str],
                            vec_mask : th.Tensor | None = None,
                            out_th_device : th.device | None = None,
                            out : list[th.Tensor] | None = None,
                            depth : bool = False,
                            use_fixed_shapes : bool = False) -> tuple[list[th.Tensor], th.Tensor]:
        """Deprecated: use get_camera_images()."""
        renderings = self.get_camera_images(requestedCameras, rgb=not depth, depth=depth, vec_mask=vec_mask,
                                            out_th_device=out_th_device,
                                            out_rgb=None if depth else out, out_depth=out if depth else None,
                                            use_fixed_shapes=use_fixed_shapes)
        images = renderings.depth if depth else renderings.rgb
        assert images is not None
        return images, renderings.times
