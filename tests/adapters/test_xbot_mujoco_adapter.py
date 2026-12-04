"""XbotMujocoAdapter: xbot2_mujoco's simulation and actuator model (MjXbot2Bridge), commanded in-process."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

pytest.importorskip("xbot2_py_mujoco")
pytest.importorskip("xbot2_py_bridge")

import mujoco
from adarl.adapters.XbotMujocoAdapter import XbotMujocoAdapter
from adarl.utils.depth_sim import INVALID_DEPTH

pytestmark = [pytest.mark.mujoco]

URDF = """<robot name="arm">
  <link name="base"><inertial><mass value="5"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size=".2 .2 .2"/></geometry></collision></link>
  <link name="arm"><inertial><origin xyz="0 0 .25"/><mass value="1"/>
      <inertia ixx=".02" iyy=".02" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 .25"/><geometry><cylinder radius=".03" length=".5"/></geometry></visual></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="0 0 .1"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="100" velocity="10"/></joint>
</robot>"""
CONFIG = """<mujoco><option timestep="0.002"/>
  <actuator><position name="hinge" joint="hinge" kp="50" kv="5"/></actuator></mujoco>"""
WORLD = """<mujoco><worldbody><geom type="plane" size="5 5 .1"/>
  <body name="cube" pos="1 0 .5"><freejoint/><geom type="box" size=".05 .05 .05" mass=".1"/></body>
  <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 .4 1" resolution="64 48"/></worldbody></mujoco>"""
HINGE = ("arm", "hinge")
CUBE = ("cube", "cube")


@pytest.fixture
def sources(tmp_path):
    (tmp_path / "robot.urdf").write_text(URDF)
    (tmp_path / "world.xml").write_text(WORLD)
    return dict(urdf_cmd=f"cat {tmp_path / 'robot.urdf'}",
                xml_merges=[("cmd", f"echo '{CONFIG}'"), ("path", str(tmp_path / "world.xml"))],
                robot_name="arm", log_folder=str(tmp_path))


def make_adapter(sources, **kwargs):
    adapter = XbotMujocoAdapter(step_length_sec=0.02, **sources, **kwargs)
    adapter.build_scenario()
    adapter.set_impedance_controlled_joints([HINGE])
    adapter.set_monitored_joints([HINGE])
    adapter.startup()
    return adapter


def cmd(vec_size, q, dq=0.0, tau=0.0, k=30.0, d=3.0):
    return th.tensor([[[q, dq, tau, k, d]]], dtype=th.float32).expand(vec_size, 1, 5).clone()


def test_names_and_timing(sources):
    adapter = make_adapter(sources)
    try:
        assert set(adapter.get_detected_links()) == {("arm", "base"), ("arm", "arm"), CUBE}
        assert adapter.get_detected_joints() == [HINGE]
        assert float(adapter.sim_step_duration()) == pytest.approx(0.002)
        adapter.step()
        assert adapter.getEnvTimeFromStartup().tolist() == pytest.approx([0.02])
        with pytest.raises(ValueError, match="multiple"):
            adapter.run(0.003)
        with pytest.raises(KeyError, match="Unknown link"):
            adapter.getLinksState([("arm", "nothing")])
    finally:
        adapter.destroy_scenario()


def test_steps_of_whole_physics_steps(sources):
    """A step length that is not a multiple of the timestep (0.002) is simulated as whole physics steps, without
    drifting."""
    adapter = XbotMujocoAdapter(step_length_sec=0.005, **sources)
    adapter.build_scenario()
    adapter.set_monitored_joints([HINGE])
    adapter.startup()
    try:
        durations = [round(adapter.step().item(), 6) for _ in range(4)]
        assert sorted(durations) == [0.004, 0.004, 0.006, 0.006]
        assert adapter.getEnvTimeFromStartup().item() == pytest.approx(0.02)
    finally:
        adapter.destroy_scenario()


def test_timestep_override(sources):
    """With the timestep set to a divisor of the step length, every step is the same number of physics steps."""
    adapter = XbotMujocoAdapter(step_length_sec=40/1024, timestep=1/1024, **sources)
    adapter.build_scenario()
    adapter.set_monitored_joints([HINGE])
    adapter.startup()
    try:
        assert float(adapter.sim_step_duration()) == 1/1024
        assert all(adapter.step().item() == 40/1024 for _ in range(3))
        assert adapter._sims[0].physics_steps == 120
    finally:
        adapter.destroy_scenario()


def test_step_stats(sources):
    """The statistics of the physics steps of a step, of the monitored joints and links."""
    adapter = make_adapter(sources)
    adapter.set_monitored_links([("arm", "arm"), CUBE])
    try:
        assert adapter.get_joints_state_step_stats_extended().abs().sum() == 0 # before the first step
        adapter.setJointsImpedanceCommand(cmd(1, 1.0))
        adapter.step()
        jstats = adapter.get_joints_state_step_stats_extended()
        assert tuple(jstats.shape) == (1, 4, 1, 6)
        q_min, q_max, q_mean = jstats[0, 0, 0, 0], jstats[0, 1, 0, 0], jstats[0, 2, 0, 0]
        assert 0.0 < q_min < q_mean < q_max <= adapter._sims[0].data.qpos[0] + 1e-6 # rising towards 1
        assert jstats[0, 2, 0, 3] > 0 # pushed towards 1
        assert adapter.get_joints_state_step_stats()[..., :4].tolist() == jstats[..., :4].tolist()
        lstats = adapter.get_links_state_step_stats()
        assert tuple(lstats.shape) == (1, 4, 2, 6)
        assert lstats[0, 2, 0, 3:6].abs().sum() > 0 # the arm turns
        assert lstats[0, 2, 1, 2] < 0 # the cube falls
    finally:
        adapter.destroy_scenario()


def test_commands_drive_the_bridge_as_xbot2_would(sources):
    """The same commands given to MjXbot2Bridge directly, one per physics step as xbot2-core sends them, give the
    same trajectory."""
    from xbot2_py_mujoco.mj_xbot2_bridge import MjXbot2Bridge
    from xbot2_py_mujoco.simulator_wrapper import SimulatorWrapper
    adapter = make_adapter(sources)
    model = copy.deepcopy(adapter._sims[0].model)
    joints = SimpleNamespace(q=np.zeros(1), dq=np.zeros(1), tau=np.zeros(1), k=np.zeros(1), d=np.zeros(1))
    server = SimpleNamespace(command=SimpleNamespace(joints=joints, stamp_rx_feedback=0), receive=lambda: True,
                             send_state=lambda state: None, close=lambda: None)
    reference = SimulatorWrapper(model, viewer=False, ros=False, enable_pacing=False,
                                 bridge_factory=lambda m, d: MjXbot2Bridge("reference", m, d, server=server))
    try:
        commands = [(0.5, 0.1, 0.2, 40.0, 4.0), (-0.3, 0.0, -0.1, 20.0, 2.0)]
        for command in commands:
            adapter.setJointsImpedanceCommand(cmd(1, *command))
            adapter.step()
            # the adapter keeps its commands in float32
            joints.q[0], joints.dq[0], joints.tau[0], joints.k[0], joints.d[0] = np.float32(command)
            for _ in range(10):
                reference.run()
        assert adapter.get_current_joint_impedance_command()[0, 0].tolist() == pytest.approx(commands[-1])
        assert adapter._sims[0].data.qpos.tolist() == reference.data.qpos.tolist()
        assert adapter._sims[0].data.qvel.tolist() == reference.data.qvel.tolist()
        state = adapter.getJointsState()
        assert state[0, 0, 0].item() == pytest.approx(reference.data.joint("hinge").qpos[0], abs=1e-6)
        assert state[0, 0, 2].item() == pytest.approx(reference.data.qfrc_actuator[0], abs=1e-4)
    finally:
        reference.close()
        adapter.destroy_scenario()


def test_command_delay_and_reset(sources):
    adapter = make_adapter(sources)
    try:
        hinge_kp = adapter._sims[0].model.actuator("hinge").gainprm[0]
        adapter.setJointsImpedanceCommand(cmd(1, 0.5), delay_sec=0.03)
        adapter.step()
        assert adapter.get_current_joint_impedance_command().abs().sum() == 0 # due at 0.03
        assert adapter._sims[0].data.actuator("hinge").ctrl[0] == 0.0
        adapter.step()
        assert adapter.get_current_joint_impedance_command()[0, 0, 0].item() == pytest.approx(0.5)
        assert adapter._sims[0].data.actuator("hinge").ctrl[0] == pytest.approx(0.5)
        assert adapter._sims[0].model.actuator("hinge").gainprm[0] == pytest.approx(30.0)
        adapter.reset_joint_impedances_commands()
        assert adapter._sims[0].model.actuator("hinge").gainprm[0] == hinge_kp
    finally:
        adapter.destroy_scenario()


def test_reference_filter_smooths_the_command(sources):
    adapter = make_adapter(sources)
    try:
        adapter.set_reference_filter(th.tensor(5.0))
        adapter.setJointsImpedanceCommand(cmd(1, 1.0))
        adapter.run(0.002)
        target = adapter._sims[0].data.actuator("hinge").ctrl[0]
        assert 0.0 < target < 0.1 # a step to 1, after one physics step of a 5 Hz filter
        adapter.run(1.0)
        assert adapter._sims[0].data.actuator("hinge").ctrl[0] == pytest.approx(1.0, abs=1e-3)
    finally:
        adapter.destroy_scenario()


def test_set_states_round_trip(sources):
    adapter = make_adapter(sources, sim_world_origin_xyz=(0.0, 0.0, -1.0))
    try:
        adapter.setJointsStateDirect([HINGE], th.tensor([[[0.7, 0.2, 0.0]]]))
        assert adapter.getJointsState()[0, 0, :2].tolist() == pytest.approx([0.7, 0.2])
        assert adapter._sims[0].data.actuator("hinge").ctrl[0] == pytest.approx(0.7) # held there
        quat_xyzw = np.array([0.0, 0.0, np.sin(0.4), np.cos(0.4)])
        state = th.tensor([[[0.3, 0.2, 0.6, *quat_xyzw, 0.1, -0.2, 0.3, 0.4, 0.5, -0.6]]], dtype=th.float32)
        adapter.setLinksStateDirect([CUBE], state)
        assert adapter._sims[0].data.body("cube").xpos.tolist() == pytest.approx([0.3, 0.2, -0.4]) # sim world
        assert adapter.getLinksState([CUBE])[0, 0].tolist() == pytest.approx(state[0, 0].tolist(), abs=1e-6)
        with pytest.raises(NotImplementedError, match="free joint"):
            adapter.setLinksStateDirect([("arm", "base")], state)
        # proper accelerations: the base, fixed to the world, measures the support against gravity, the cube, falling
        # in the air, nothing
        in_the_air = th.cat([state[:, :, :7], th.zeros(1, 1, 6)], dim=-1)
        in_the_air[0, 0, 2] = 1.6 # 0.6 above the floor
        adapter.setLinksStateDirect([CUBE], in_the_air)
        accs = adapter.get_local_link_linear_acceleration([("arm", "base"), CUBE])[0]
        assert accs.flatten().tolist() == pytest.approx([0, 0, 9.81, 0, 0, 0], abs=1e-6)
    finally:
        adapter.destroy_scenario()


def test_reset_world(sources):
    adapter = make_adapter(sources)
    try:
        adapter.setJointsImpedanceCommand(cmd(1, 1.0))
        for _ in range(5):
            adapter.step()
        adapter.resetWorld()
        assert adapter.getEnvTimeFromStartup().item() == pytest.approx(0.1) # goes on
        assert adapter.getJointsState()[0, 0, :2].tolist() == [0.0, 0.0]
        assert adapter.getLinksState([CUBE])[0, 0, :3].tolist() == pytest.approx([1.0, 0.0, 0.5]) # as in the MJCF
        assert adapter.get_current_joint_impedance_command().abs().sum() == 0
    finally:
        adapter.destroy_scenario()


def test_envs_step_as_single_env_adapters(sources):
    single = make_adapter(sources)
    vec = make_adapter(sources, vec_size=2)
    try:
        vec.setJointsImpedanceCommand(th.cat([cmd(1, 0.4), cmd(1, -0.6)]))
        single.setJointsImpedanceCommand(cmd(1, -0.6))
        for adapter in (single, vec):
            adapter.step()
            adapter.step()
        assert vec.getJointsState()[1].tolist() == single.getJointsState()[0].tolist()
        assert vec.getJointsState()[0, 0, 0] > 0 > vec.getJointsState()[1, 0, 0]
        vec.setJointsImpedanceCommand(cmd(2, 0.0), vec_mask=th.tensor([False, True]))
        vec.step()
        assert vec.get_current_joint_impedance_command()[:, 0, 0].tolist() == pytest.approx([0.4, 0.0])
    finally:
        single.destroy_scenario()
        vec.destroy_scenario()


def test_camera_images(sources):
    adapter = make_adapter(sources, vec_size=2, camera_names={"head_camera": "cam"})
    try:
        images = adapter.get_camera_images(["head_camera"], rgb=True, depth=True, vec_mask=th.tensor([False, True]))
        assert images.rgb[0].shape == (1, 48, 64, 3) and images.rgb[0].dtype == th.uint8
        assert images.depth[0].shape == (1, 48, 64, 1)
        depth = images.depth[0]
        # The sky: as xbot2_mujoco publishes it, close to the far plane (the depth buffer is quantized there, its
        # far plane check does not catch it), not INVALID_DEPTH
        far = adapter._sims[0].model.stat.extent*adapter._sims[0].model.vis.map.zfar
        assert ((depth[0, :5] > 0.99*far) & (depth[0, :5] != INVALID_DEPTH)).all()
        assert ((depth[0, -5:] > 0) & (depth[0, -5:] < 10)).all() # the floor
        assert images.times.shape == (1, 1)
        fixed = adapter.get_camera_images(["head_camera"], vec_mask=th.tensor([False, True]), use_fixed_shapes=True)
        assert fixed.rgb[0].shape[0] == 2 and fixed.rgb[0][0].sum() == 0
    finally:
        adapter.destroy_scenario()
