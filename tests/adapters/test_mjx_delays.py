"""Delayed joints and links in MjxAdapter (define_delay, the delays of set_monitored_joints and set_monitored_links):
with use_delayed the getters return the state the elements had at the capture of the newest sample of their delay
stream that has arrived.

Without gravity a wheel spins about a hinge, at a different rate in each env, and a puck drifts at constant velocity.
The "spin" stream samples the hinge and a site at the wheel's rim, the "drift" stream the puck, at another rate and
latency. The wheel body has no delay. The scene is advanced one substep at a time and the current state of every
substep is kept, so each delayed value can be found among them: the hinge position grows with time, and gives the
substep a sample was captured at.
"""
import pytest
import torch as th
import numpy as np

from adarl.adapters.BaseSimulationAdapter import ModelSpawnDef
from _backends import requires_mjx_warp, _log_folder

pytestmark = [pytest.mark.mjx, pytest.mark.gpu, pytest.mark.slow, requires_mjx_warp]

VEC_SIZE = 3
DT = 1/256
SUBSTEPS = 80
SPIN_RATES = (3.0, 4.0, 5.0) # rad/s, one per env
SPIN_PERIOD, SPIN_LATENCY = 2, 5 # substeps
DRIFT_PERIOD, DRIFT_LATENCY = 3, 7 # substeps

SCENE_MJCF = """
<mujoco>
  <worldbody>
    <body name="wheel" pos="0 0 1">
      <joint name="spin" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
      <geom type="box" size="0.3 0.05 0.05" contype="0" conaffinity="0"/>
      <site name="rim" pos="0.3 0 0"/>
    </body>
    <body name="puck" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"""


def _named(names, name : str) -> tuple[str, str]:
    return next(n for n in names if n[1] == name)


def _read(adapter, use_delayed : bool) -> tuple[th.Tensor, th.Tensor]:
    """Extended joint states (envs, 1, 5) and link states (envs, 3, 13) of the monitored joints and links."""
    return (adapter.getExtendedJointsState(use_delayed=use_delayed).cpu().clone(),
            adapter.getLinksState(use_delayed=use_delayed).cpu().clone())


@pytest.fixture(scope="module")
def delayed_scene():
    import jax
    from adarl.adapters.MjxAdapter import MjxAdapter
    adapter = MjxAdapter(vec_size=VEC_SIZE,
                         enable_rendering=False,
                         jax_device=jax.devices("gpu")[0],
                         output_th_device=th.device("cuda", 0),
                         sim_step_dt=DT,
                         step_length_sec=DT,
                         realtime_factor=-1,
                         show_gui=False,
                         add_ground=False,
                         add_sky=False,
                         opt_preset="fast",
                         opt_override={"gravity" : np.zeros(3)},
                         mjx_impl="warp",
                         log_folder=_log_folder())
    try:
        adapter.build_scenario([ModelSpawnDef(name="scene", definition_string=SCENE_MJCF,
                                              format="mjcf", pose=None, kwargs={})])
        spin = _named(adapter.get_detected_joints(), "spin")
        links = {n : _named(adapter.get_detected_links(), n) for n in ("wheel", "rim", "puck")}
        adapter.set_monitored_joints([spin], delays={spin : "spin"})
        adapter.set_monitored_links([links["wheel"], links["rim"], links["puck"]],
                                    delays={links["rim"] : "spin", links["puck"] : "drift"})
        adapter.define_delay("spin", fps=1/(SPIN_PERIOD*DT), latency=SPIN_LATENCY*DT)
        adapter.define_delay("drift", fps=1/(DRIFT_PERIOD*DT), latency=DRIFT_LATENCY*DT)
        adapter.startup()
        adapter.setJointsStateDirect([spin], th.tensor([[[0.0, rate, 0.0]] for rate in SPIN_RATES], device="cuda"))
        puck_state = th.zeros((VEC_SIZE, 1, 13), device="cuda")
        puck_state[:, 0, 2] = 0.5
        puck_state[:, 0, 6] = 1.0
        puck_state[:, 0, 7] = th.tensor([0.5, 1.0, 1.5])
        adapter.setLinksStateDirect([links["puck"]], puck_state)
        adapter.reset_delays()
        yield adapter, spin, links
    finally:
        adapter.destroy_scenario()


@pytest.fixture(scope="module")
def recording(delayed_scene):
    """The current and the delayed states at each substep from 0 to SUBSTEPS: recording[n] is at substep n."""
    adapter, _, _ = delayed_scene
    frames = [(_read(adapter, False), _read(adapter, True))]
    for _ in range(SUBSTEPS):
        adapter.run(DT)
        frames.append((_read(adapter, False), _read(adapter, True)))
    return frames


def _capture_substeps(recording, delayed_of, current_of, key_cols : list[int]) -> th.Tensor:
    """For each substep and env, the past substep whose current value the delayed one is, shape (substeps+1, envs).
    The substep is told by the columns key_cols, which change at every substep, then the whole value has to match:
    the sample and the current state are computed by the same functions, in different compiled programs."""
    current = th.stack([current_of(frame[0]) for frame in recording]) # (substeps+1, envs, values)
    captures = th.full((len(recording), VEC_SIZE), -1, dtype=th.long)
    for n, frame in enumerate(recording):
        delayed = delayed_of(frame[1]) # (envs, values)
        for env in range(VEC_SIZE):
            dist = (current[:, env, key_cols] - delayed[env, key_cols]).abs().max(dim=-1).values
            capture = int(dist.argmin())
            assert dist[capture] < 1e-6, f"substep {n}, env {env}: the delayed value is no past current value"
            assert th.allclose(current[capture, env], delayed[env], atol=1e-5, rtol=1e-5), \
                f"substep {n}, env {env}: the delayed value is not the whole state of substep {capture}"
            captures[n, env] = capture
    return captures


def _check_ages(captures : th.Tensor, period : int, latency : int):
    ages = th.arange(captures.shape[0])[:, None] - captures
    settled = slice(latency + 2*period, None) # past the sample of the reset and the first capture
    assert (ages >= 0).all()
    assert ((ages[settled] >= latency) & (ages[settled] < latency + period)).all(), f"ages {ages[settled].T.tolist()}"


def test_scene_moves(recording):
    (joints, links), _ = recording[-1]
    assert (joints[:, 0, 0] > 0.2).all(), "the wheel did not spin"
    assert (links[:, 2, 0] > 0.1).all(), "the puck did not drift"


def test_delayed_joints_are_past_states(recording):
    """The delayed joint state is the whole current state (position, velocity, efforts, acceleration) of a past
    substep, as old as the latency of its stream."""
    captures = _capture_substeps(recording, lambda s: s[0][:, 0], lambda s: s[0][:, 0], [0])
    _check_ages(captures, SPIN_PERIOD, SPIN_LATENCY)


def test_same_stream_shares_samples(recording):
    """The rim, on the stream of the hinge, is delayed to the same substep as the hinge."""
    joint_captures = _capture_substeps(recording, lambda s: s[0][:, 0], lambda s: s[0][:, 0], [0])
    rim_captures = _capture_substeps(recording, lambda s: s[1][:, 1], lambda s: s[1][:, 1], [0, 1, 2])
    assert th.equal(joint_captures, rim_captures)


def test_other_stream_has_its_own_timing(recording):
    captures = _capture_substeps(recording, lambda s: s[1][:, 2], lambda s: s[1][:, 2], [0, 1, 2])
    _check_ages(captures, DRIFT_PERIOD, DRIFT_LATENCY)


def test_undelayed_elements_are_current(recording):
    for n, ((_, current_links), (_, delayed_links)) in enumerate(recording):
        assert th.equal(delayed_links[:, 0], current_links[:, 0]), f"substep {n}: the wheel body has no delay"


def test_requested_subsets_and_poses(delayed_scene, recording):
    """Requesting a subset, in another order, or the poses only, gives the same delayed values."""
    adapter, spin, links = delayed_scene
    _, all_links = _read(adapter, True)
    subset = adapter.getLinksState([links["puck"], links["rim"]], use_delayed=True).cpu()
    assert th.equal(subset, all_links[:, [2, 1]])
    poses = adapter.getLinksPose([links["puck"], links["rim"]], use_delayed=True).cpu()
    assert th.equal(poses, all_links[:, [2, 1], :7])
    joints = adapter.getJointsState([spin], use_delayed=True).cpu()
    assert th.equal(joints, adapter.getExtendedJointsState([spin], use_delayed=True).cpu()[:, :, :3])


def test_reset_delays(delayed_scene, recording):
    """reset_delays makes the state of the reset envs a sample that has already arrived, the others keep theirs."""
    adapter, _, _ = delayed_scene
    for _ in range(SPIN_LATENCY + DRIFT_LATENCY):
        adapter.run(DT)
    before_current, before_delayed = _read(adapter, False), _read(adapter, True)
    assert not th.equal(before_current[0], before_delayed[0]), "the delayed hinge is current before the reset"
    mask = th.tensor([False, True, False], device="cuda")
    adapter.reset_delays(mask)
    current, delayed = _read(adapter, False), _read(adapter, True)
    assert th.equal(delayed[0][1], current[0][1]) and th.equal(delayed[1][1], current[1][1])
    for env in (0, 2):
        assert th.equal(delayed[0][env], before_delayed[0][env]), "reset_delays changed an env it was not given"
        assert th.equal(delayed[1][env], before_delayed[1][env]), "reset_delays changed an env it was not given"


def test_delays_after_startup_raise(delayed_scene):
    adapter, spin, _ = delayed_scene
    with pytest.raises(RuntimeError, match="before startup"):
        adapter.define_delay("late", fps=30.0)
    with pytest.raises(RuntimeError, match="before startup"):
        adapter.set_monitored_joints([spin], delays={spin : "drift"})
