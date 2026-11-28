"""The vials-to-rack task for the env server, on Isaac Lab 3.0.

Subclasses the SO-101 vial-placement task of NVIDIA's Isaac Lab Tutorial (robot asset, vial / rack /
desk USDs, contact material, the physics presets tuned for this grasp) and changes only what an
agent-driven teleoperation server needs instead of an RL trainer:

* three vials on the gray mat instead of one on the desk (the task the agent is told);
* absolute joint-position actions: the server sends joint targets, not policy deltas;
* two 640x480 RGB cameras -- the gripper camera on the real SO-101's wrist mount and a fixed
  overview camera -- rendered by the standalone RTX renderer (``ovrtx``) without Isaac Sim;
* a jaw/vial contact sensor the grasp verdict reads;
* no rewards, terminations, curriculum resets or vial randomisation: the server owns the episode.

Physics is selected with the tutorial's presets: ``newton_mjwarp`` (the tutorial's default and ours:
measured 2026-11-27 on a g6e.4xlarge, 78 env steps/s with both cameras against 28 for standalone
PhysX, 594 against 42 without cameras) or ``physx`` (standalone PhysX via ``ovphysx``, closest to the
Isaac Sim PhysX the primitives were first tuned on). Pass ``--physics`` to the env server.

Everything scene-related the agent can observe is named here; ``scene_state.SceneReader`` reads
these names and nothing else touches Isaac Lab objects.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.envs import mdp
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab_tutorial.assets import VIAL_USD
from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import (
    JOINTS,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    SO101SceneCfg,
    SO101VialEnvCfg,
    VialSpawnCfg,
    WORKSHOP_CONTACT_MATERIAL,
)
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_tasks.utils import preset

TASK_ID = "SimTeleop-So101-Vials-To-Rack"
VIALS = ("vial_1", "vial_2", "vial_3")
#: Authored vial positions on the mat, metres in the world frame: around the tutorial's own
#: ``TABLETOP_VIAL_POSITION`` (0.231, -0.017), on the robot's right (-y) where the rack (x=0.18,
#: y=0.08) is not. The arm's reach for a tilted top-down grasp ends near x=0.31 (measured on the
#: workshop asset 2026-09-29 and again here 2026-11-27: a vial at x=0.37 was 16 cm out of reach).
#: Lying vials, caps towards +x, spawned 8 mm above their rest height of 0.052 like the tutorial does
#: (authored inside the mat at 0.045 they were ejected at reset and kept bouncing; 2026-11-28). The
#: ``reset`` op adds +-2 cm and +-25 deg.
VIAL_POSITIONS = ((0.18, -0.08, 0.06), (0.17, 0.0, 0.06), (0.17, -0.16, 0.06))
#: Horizontal vial: +90 degrees about world Y, in Isaac Lab 3.0's (x, y, z, w) order.
VIAL_HORIZONTAL_XYZW = (0.0, 0.7071068, 0.0, 0.7071068)
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
#: The real workshop vial (the tutorial's nominal value; its sim2real preset varies 0.012-0.030).
VIAL_MASS_KG = 0.020
#: The real SO-101 workshop wrist camera, as mounted on the tutorial's gripper link.
WRIST_CAMERA_PRIM = "{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole"


def _rgb_renderer() -> OVRTXRendererCfg:
    cfg = OVRTXRendererCfg()
    cfg.enable_shadows = True
    return cfg


@configclass
class VialsToRackSceneCfg(SO101SceneCfg):
    """The tutorial scene with its single vial replaced by three on the gray mat, plus two cameras."""

    # The tutorial's one vial is removed; three named vials take its place.
    vial = None
    vial_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Vial1",
        spawn=VialSpawnCfg(
            usd_path=str(VIAL_USD),
            rigid_props=preset(default=None, physx=PhysxRigidBodyCfg(solver_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=VIAL_POSITIONS[0], rot=VIAL_HORIZONTAL_XYZW),
    )
    vial_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Vial2",
        spawn=VialSpawnCfg(
            usd_path=str(VIAL_USD),
            rigid_props=preset(default=None, physx=PhysxRigidBodyCfg(solver_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=VIAL_POSITIONS[1], rot=VIAL_HORIZONTAL_XYZW),
    )
    vial_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Vial3",
        spawn=VialSpawnCfg(
            usd_path=str(VIAL_USD),
            rigid_props=preset(default=None, physx=PhysxRigidBodyCfg(solver_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=VIAL_POSITIONS[2], rot=VIAL_HORIZONTAL_XYZW),
    )

    # The gray mat the workshop scene has (the tutorial adds it only in its sim2real preset). A plain
    # cuboid with the workshop contact material: the tutorial's ``SupportSpawnCfg`` carries Newton-only
    # rolling-friction attributes.
    support = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Support",
        spawn=sim_utils.CuboidCfg(
            size=(0.39, 0.39, 0.005),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            physics_material=WORKSHOP_CONTACT_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.07, 0.07, 0.07)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.22, 0.02, 0.0325)),
    )

    # The tutorial's sensors reference its single vial; replace them with ours.
    moving_jaw_contact = None
    vial_rack_contact = None
    contact_grasp = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/moving_jaw_so101_v1",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Vial1", "{ENV_REGEX_NS}/Vial2", "{ENV_REGEX_NS}/Vial3"],
        history_length=4,
    )

    camera_gripper = CameraCfg(
        prim_path=WRIST_CAMERA_PRIM,
        spawn=PinholeCameraCfg(focal_length=13.6, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        update_period=1.0 / 30.0,
        renderer_cfg=_rgb_renderer(),
    )
    # Overview camera where the workshop's Intel D455 stands: in front of the robot, looking back
    # (-x) and down at the mat and rack. World convention (+x forward, +z up); quaternion in
    # (x, y, z, w) = yaw 180 deg composed with pitch 35 deg down.
    camera_external_D455 = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ExternalCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(pos=(0.75, 0.02, 0.45), rot=(-0.3007058, 0.0, 0.9537170, 0.0), convention="world"),
        data_types=["rgb"],
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        update_period=1.0 / 30.0,
        renderer_cfg=_rgb_renderer(),
    )


@configclass
class ActionsCfg:
    """Absolute joint position targets, radians, in ``JOINTS`` order; the server clamps them."""

    joints = JointPositionActionCfg(asset_name="robot", joint_names=JOINTS, preserve_order=True, scale=1.0, use_default_offset=False)


@configclass
class VisualCfg(ObsGroup):
    """The two camera images, as the env server's ``frame`` op serves them."""

    rgb_gripper = ObsTerm(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("camera_gripper"), "data_type": "rgb", "normalize": False})
    rgb_external_D455 = ObsTerm(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("camera_external_D455"), "data_type": "rgb", "normalize": False})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class ObservationsCfg:
    visual: VisualCfg = VisualCfg()


@configclass
class EventsCfg:
    """Vial mass at startup, the standard reset to the authored scene; the server's ``reset`` op places the vials.

    The mass events are the tutorial's own: "Newton cannot reliably infer mass from the detailed
    mesh" -- without them the vial weighs 0.083 kg (measured 2026-11-28) instead of the real 0.020 kg,
    four times what the SO-101's 3.35 Nm servos were tuned for, and it slipped in the lift.
    """

    vial_1_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={"asset_cfg": SceneEntityCfg("vial_1"), "mass_distribution_params": (VIAL_MASS_KG, VIAL_MASS_KG), "operation": "abs"})
    vial_2_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={"asset_cfg": SceneEntityCfg("vial_2"), "mass_distribution_params": (VIAL_MASS_KG, VIAL_MASS_KG), "operation": "abs"})
    vial_3_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={"asset_cfg": SceneEntityCfg("vial_3"), "mass_distribution_params": (VIAL_MASS_KG, VIAL_MASS_KG), "operation": "abs"})
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class VialsToRackEnvCfg(SO101VialEnvCfg):
    """Three vials, two cameras, absolute joint targets, no RL machinery."""

    scene: VialsToRackSceneCfg = VialsToRackSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards = None
    terminations = None
    curriculum = None
    commands = None

    def __post_init__(self):
        super().__post_init__()
        # 120 Hz physics, 60 Hz control (the motions were tuned at this rate); cameras render every step.
        self.decimation = 2
        self.sim.render_interval = self.decimation
        # The server owns the episode: no time-out from the env.
        self.episode_length_s = 3600.0
        self.is_finite_horizon = False


def make_env_cfg(physics: str, seed: int, device: str = "cuda:0") -> VialsToRackEnvCfg:
    """Resolve the presets for *physics* (``physx`` or ``newton_mjwarp``) into a concrete config."""
    from isaaclab_tasks.utils.hydra import resolve_presets

    cfg = resolve_presets(VialsToRackEnvCfg(), [physics])
    cfg.seed = seed
    cfg.sim.device = device
    if physics != "newton_mjwarp":
        _drop_newton_contact_model()
    else:
        register_finger_friction()
    return cfg


def _drop_newton_contact_model() -> None:
    """Remove the tutorial's Newton contact initializer when PhysX runs the scene.

    Importing the tutorial's env config registers a MODEL_INIT callback that writes MuJoCo contact
    attributes into a Newton builder. Under PhysX the same contact model is the USD physics material
    the spawners bind, and the callback fails on the missing ``mujoco:condim`` attribute.
    """
    from isaaclab.physics import PhysicsManager

    for cid, entry in list(PhysicsManager._callbacks.items()):  # noqa: SLF001 -- no public lookup by name
        if entry[3] == "so101_workshop_contact_model":
            PhysicsManager.deregister_callback(cid)
            print("[task_cfg] Newton contact model callback removed (PhysX backend)", flush=True)


#: Coulomb friction for the finger and vial shapes on Newton (the tutorial's contact model sets 0.7
#: everywhere). 3.0 on the jaw and vial shapes: 6-seed batch picked 4/6 against 3/6 at 0.7 and 1.5
#: (2026-11-28). SIMTELEOP_FINGER_MU overrides; 0 leaves the tutorial value.
FINGER_MU = float(__import__("os").environ.get("SIMTELEOP_FINGER_MU", "3.0"))


def _raise_finger_friction(_event) -> None:
    """MODEL_INIT callback (after the tutorial's) that sets a higher friction on the jaw and vial shapes."""
    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

    sim = sim_utils.SimulationContext.instance()
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
    n = 0
    for index, label in enumerate(builder.shape_label):
        if any(k in label for k in ("/Robot/gripper", "/Robot/moving_jaw", "/Vial")):
            builder.shape_material_mu[index] = FINGER_MU
            n += 1
    print(f"[task_cfg] finger/vial friction set to {FINGER_MU} on {n} shapes", flush=True)


def register_finger_friction() -> None:
    if FINGER_MU <= 0:
        return
    from isaaclab.physics import PhysicsEvent, PhysicsManager

    PhysicsManager.register_callback(_raise_finger_friction, PhysicsEvent.MODEL_INIT, order=100, name="simteleop_finger_friction")
