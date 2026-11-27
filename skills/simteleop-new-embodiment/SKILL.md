---
name: simteleop-new-embodiment
description: Port the sim-teleop platform to another robot, gripper, scene or task (a different Isaac Lab gym task, another arm, other objects) while keeping the env server, protocol, agent, recorder and infrastructure. Use when asked to "use robot X", "add task Y", "change the objects", "support another upstream repo", or when a scene loads but describe_scene shows no objects, the tool axis is wrong, or pick_vial cannot reach anything after a port.
---

# Port to a new embodiment or scene

What is robot/scene-specific (≈ 900 lines) and what is not: `task_cfg.py` (what the scene contains
and what the env does with it), `scene_state.py` (how to read the scene), `primitives.py` (how to
manipulate), the joint tables in `protocol.py`, the geometry constants in `geometry.py`, and the
bootstrap's upstream checkout and venv. Everything else — the TCP protocol, `motion.py` (joint
interpolation, differential IK, jaw, pan), `env_server.py`, the recorder, the Strands agent, the CDK
stack — is agnostic and should not need edits.

## 1. Upstream and the simulator venv

- Pin the upstream repository and commit in `infrastructure/cdk.json` (`tutorialRepo`,
  `tutorialCommit`; the box reads them from `/etc/simteleop.env` as `SIMTELEOP_TUTORIAL_REPO` and
  `SIMTELEOP_TUTORIAL_COMMIT`) and in `VERSIONS.md`. `bootstrap/50_tutorial_checkout.sh` clones it
  to `/home/ubuntu/simteleop/tutorial` (git-lfs, because the USD assets are LFS objects) and
  `bootstrap/60_sim_venv.sh` builds `tutorial/.venv` from the upstream's `uv.lock`, then installs
  our `common/` and `sim/` packages and lerobot on top. There is no container and no prebuilt
  simulator image: Isaac Lab 3.0 runs kit-less, in a plain venv on the host. Do not vendor upstream
  files (AGENTS.md invariant 3).
- Keep the OV libraries matched. `60_sim_venv.sh` installs the `ovphysx`/`ovrtx`/`ovstage` trio that
  Isaac Lab 3.0.0 pins in its `ov` extra, after `uv sync --locked`, because an upstream lock may
  pair versions that refuse to start ("Refusing OmniClient outside the matched OVStage runtime"). A
  new upstream pin needs this checked again; `FORCE=1 sudo simteleop-build-sim` rebuilds.
- The task id goes to `simteleop-up --task …` / the server's `--task` and is reported to the agent,
  but the configuration is ours: `TASK_ID` and `VialsToRackEnvCfg` in `sim/simteleop_sim/task_cfg.py`
  (see section 1a). Check what the upstream registers with
  `scripts/remote /home/ubuntu/simteleop/tutorial/.venv/bin/python -c "import gymnasium as gym, isaaclab_tutorial; print([k for k in gym.registry if 'So101' in k])"`.
- The recorder: `recording.py` writes the dataset with lerobot's own `LeRobotDataset`
  (create/resume, streaming encoding) behind the `EpisodeRecorder` interface
  (`start/stop/cancel/push/status/note`). Keep features = what a human teleop session of that robot
  would produce (`action`, `observation.state`, one `observation.images.<camera>` per camera, and
  the right `robot_type`).

## 1a. The scene and the env — `sim/simteleop_sim/task_cfg.py`

This is where the scene is defined now. `VialsToRackEnvCfg` subclasses the upstream's
`SO101VialEnvCfg` (robot asset, object/fixture USDs, contact material, physics presets) and replaces
only what an agent-driven server needs instead of an RL trainer:

- `VialsToRackSceneCfg(SO101SceneCfg)`: sets the upstream's single object to `None` and declares the
  objects by name (`vial_1..3`), the support mat, the contact sensor (`contact_grasp`, filtered on
  the object prims, on the jaw body) and the two `CameraCfg`s (`camera_gripper` on the robot's wrist
  mount, `camera_external_D455` as a fixed overview), both rendered by `OVRTXRendererCfg`.
- `ActionsCfg`: `JointPositionActionCfg` with `preserve_order=True` over the upstream's `JOINTS` —
  absolute joint-position targets, radians, which is what the protocol sends.
- `rewards`, `terminations`, `curriculum`, `commands` are `None` and `episode_length_s` is an hour:
  the server owns the episode, not the env.
- `make_env_cfg(physics, seed)` resolves the upstream's presets for `newton_mjwarp` or `physx`.
  `_drop_newton_contact_model()` deregisters the upstream's Newton contact callback when PhysX runs
  the scene; a new upstream will need the equivalent escape hatch or none at all.

Names declared here are the contract with `scene_state.py`: `TASK_ID`, the object names, the
fixture name, the camera names. The server is launched as
`python -m simteleop_sim.env_server --physics … --viz …`, which calls Isaac Lab's
`launch_simulation(env_cfg, args)` and then constructs a `ManagerBasedRLEnv` inside that context —
no `AppLauncher`, no Isaac Sim window. `--viz newton_gl` is the OpenGL viewer on the DCV desktop;
`--viz none` is headless.

## 2. Joint tables — `common/simteleop_common/protocol.py`

`JOINT_NAMES` (order = the env's action vector; for the SO-101 on Isaac Lab 3.0 these are the names
LeRobot uses for the real arm: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`,
`wrist_roll`, `gripper`), `ARM_JOINT_NAMES`/`JAW_JOINT`, `USD_JOINT_RANGE_DEG` (the calibration the
LeRobot −100..100 units map onto: the IK clips to these and the debug skill reads limits from them;
the asset's own limits are read at start-up and printed next to them so a mismatch is visible in the
env server log), and the LeRobot unit mapping used by `geometry.rad_to_lerobot`/`lerobot_to_rad`
(from the upstream's own mapping so datasets match).

Two conventions live here too: quaternions on the wire are `(w, x, y, z)` while Isaac Lab 3.0 itself
uses `(x, y, z, w)` — `scene_state` converts, nothing else should — and `PROTOCOL_VERSION` (now 2)
must be bumped whenever the joint vector, the ops or the snapshot fields change, because the agent's
preflight compares it.
`tests/test_protocol.py` and `test_geometry.py::test_lerobot_roundtrip_and_scale` must be updated
and pass.

## 3. Reading the scene — `sim/simteleop_sim/scene_state.py`

`SceneReader` is the only place that touches Isaac Lab objects, and on Isaac Lab 3.0 that means it is
also the only place that unwraps Warp arrays (asset data are read through `.torch`) and the only
place that converts quaternion order. Replace:

- the body names at the top of the module: `EE_BODY` (`gripper`) and `JAW_BODY`
  (`moving_jaw_so101_v1` on the Isaac Lab 3.0 `so101` asset) — these are USD link names, so a new
  robot changes both.
- object handles (`self.vials`, `self.rack`): the env's scene entities by name; `object_state()` must
  produce centre, axis, tilt, speed and the task's membership facts (`in_rack`/`seated`/`placed` or
  their analogues) from poses, not from the plan.
- contact: `contact_vials()` filters the contact sensor's per-filter forces; the sensor must be
  configured in the task (`activate_contact_sensors=True`, filter prim paths = the objects).
- fixture geometry: slot entries are read from the asset's `top_*` prims at start, with the
  upstream's hole-centre constants as the fallback, and a log line saying which was used. Do the
  same for your fixture — and check the marker prims against the collision geometry: on the
  tutorial's rack the `top_*` markers float at 0.10 while the real rim is 0.073
  (`geometry.RACK_SLOT_ENTRY_Z_M`), which is a 2.7 cm release error if taken at face value.
- gripper geometry: `TOOL_AXIS` (which local axis of the end-effector body points out of the
  fingers), `TCP_OFFSET_LOCAL` (body frame → fingertips). Measure them with the `bodies` op / the USD
  joint frames and link extents; the env-server start-up line prints the tool axis in the world at
  home — fingers should point roughly forward-down. Env overrides `SIMTELEOP_TOOL_AXIS`,
  `SIMTELEOP_TCP_OFFSET` exist so you can try before editing.
- IK: `motion.IKSolver` uses the Jacobian `SceneReader` returns from `data.body_link_jacobian_w`
  (world frame, any physics backend; verified against finite differences to 1e-3 on 2026-11-27) with
  position weighting (`rot_weight` 0.15) for a 5-DOF arm. A 6/7-DOF arm can raise `rot_weight` and
  drop the pitch-only orientation construction. Re-run that finite-difference check on a new robot
  before blaming the solver for anything.
- servo sag: the commanded target is integrated, not re-derived from the measured state, with the
  lead over the measured joints capped at `motion.MAX_TARGET_LEAD_RAD` (20°), because this asset's
  joints sit 3–6° behind their target under gravity. A stiffer or lighter arm may not need it; a
  softer one may need a larger cap. The symptom of removing it was every lift stalling 8 cm short.

## 4. Geometry constants and primitives

`geometry.py`: object dimensions, fixture dimensions, placement criteria (`VERTICAL_COS_MIN`,
`SEATED_BELOW_ENTRY_M`, footprint test), grasp/hold pose constructors. `primitives.py`: rewrite
`pick_*`/`place_*` for the task following `simteleop-add-primitive` — verdict first, measured
constants, stage logs. Keep `home`. Reuse the hard-won patterns: straight-line TCP paths, pan then
in-plane carry, re-derive orientations after a pan, settle before measuring, gate the release on
the object's measured pose, constraints (mat) to change the in-hand angle since gravity will not.

## 5. Agent side

`tools.py`: rename/replace the primitive tools and `describe_scene`'s text (`scene_text`) so the
model gets the task's facts in words (`STANDING IN RACK`, `lying`, occupancy…); `prompts.py`: the
task description, what to pick first, what each failure reason means; `__main__.py`:
`ground_truth_verdict` for the new task. `tests/test_tools_text.py` covers the text.

## 6. Verify

1. `python -m pytest -q` (protocol, geometry, tool text).
2. `scripts/push-code`; `scripts/remote simteleop-up --task <id>`; `simteleop-status` shows the
   objects and fixture; the start-up tool-axis line makes sense.
3. Low-level sanity from the venv: `home`, `move_ee` to a point 10 cm above an object with
   `approach="down"` → `position_error_m` < 1 cm; `gripper("close")` on nothing → no contact.
4. Probe each primitive over 8 seeds (`simteleop-debug-manipulation`); frames of outcomes.
5. One agent episode; a dataset episode whose manifest verdict matches the frame.
6. Update `README.md` (robot row, task row) and `docs/operating.md` (tools, knobs), `docs/protocol.md` (snapshot fields),
   `VERSIONS.md`; put the measurements in the constants' comments and the commit message.
