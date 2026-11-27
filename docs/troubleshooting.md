# Troubleshooting

- **`simteleop-up` exits, or never prints "ready".** When the process dies the command tails the last
  40 lines of `/home/ubuntu/simteleop/logs/env_server.log`; read the whole log for the trace. A normal
  start takes 1.5–2 minutes (scene build and first render), longer the very first time while the
  renderer compiles shaders. If the simulator virtualenv is missing the command says so instead:
  `sudo simteleop-build-sim`.
- **`ovphysx` aborts with "Refusing OmniClient outside the matched OVStage runtime".** The OV
  libraries are not the matched trio. Isaac Lab 3.0.0 pins `ovphysx` 0.6.4.72118723, `ovrtx`
  0.5.1.385782 and `ovstage` 0.2.1.385922 in its `ov` extra; the tutorial's own lock pairs older ones
  that refuse to start together. `60_sim_venv.sh` installs the trio after `uv sync --locked` — re-run
  `sudo simteleop-build-sim` if the venv was built some other way.
- **`KeyError: 'mujoco:condim'` with `--physics physx`.** Importing the tutorial's env config registers
  a Newton contact-model callback that writes MuJoCo contact attributes; under PhysX the same contact
  model is the USD physics material the spawners bind, and the callback fails on the missing
  attribute. `task_cfg._drop_newton_contact_model()` deregisters it for the PhysX backend, so this
  only resurfaces if the tutorial pin moves and renames the callback (`so101_workshop_contact_model`).
- **First boot: the instance never shows as `Online` in SSM.** Usually VPC Block Public Access in
  `block-ingress` mode: the instance gets no egress through the internet gateway, the console log
  shows `SSM Agent unable to acquire credentials ... dial tcp ...:443: i/o timeout`, the bootstrap
  hangs on its first `aws s3 sync` and Reachability Analyzer reports
  `VPC_BLOCK_PUBLIC_ACCESS_ENABLED`. Fix: a VPC BPA exclusion on the stack's VPC with
  `allow-bidirectional` ([`infrastructure/README.md`](../infrastructure/README.md)).
- **`cannot import name 'add_launcher_args' from 'isaaclab.app'`.** A file in the directory you ran
  from is shadowing a stdlib module that Isaac Lab's lazy exports import — a helper script named
  `profile.py` shadows `profile` and produces exactly this. Rename the script.
- **Env server ready but `pick_vial` always "could not reach the hover pose".** The tool-axis guess
  is wrong for this asset. Read the start-up line `tool axis -z points [...]` with the arm at home:
  the fingers should point roughly forward-down. Try `SIMTELEOP_TOOL_AXIS=+z`, `-y`, `+x` and restart.
- **Jaw closes, contact sensor sees nothing, vial visibly between the fingers.** The `contact_grasp`
  sensor is on `Robot/moving_jaw_so101_v1` and filters on the `Vial1..3` prim paths; the vials need
  `activate_contact_sensors=True` (`task_cfg.py` sets it on all three). A task config without those
  filters reports no contact however hard the jaw closes.
- **`describe_scene` shows the rack slots at the authored 2×2 layout.** The USD slot prims
  (`top_*` under the rack) could not be read; the log says why and falls back to the tutorial's hole
  centres. Placement still works, less precisely.
- **The vial is seated and upright at release, then leans and the episode counts as not placed.** The
  tutorial's rack is a cage, not a set of holes: a 12×12 cm base plate, four corner posts and top
  rails at 0.061–0.073. A vial that drops even a centimetre after release slides on the plate and
  ends up leaning 26–35° against a rail — `tilt_at_release_deg` 6–8 with `tilt_after_release_deg`
  22–36 in the manifest is this, not a bad grasp. Release only from a vial already standing on the
  plate (the place primitive inserts to `INSERT_DEPTH_M` and straightens first). The success
  threshold is 26° from vertical, the tutorial's own `UPRIGHT_ALIGNMENT` for this rack
  (`geometry.VERTICAL_COS_MIN = 0.90`); do not loosen it to make a lean pass.
- **Astra: `ValidationException ... image field`.** The image-hoisting wrapper was not selected;
  check `SIMTELEOP_AGENT_MODEL` contains no "anthropic" typo and that `model_compat.py` is installed.
- **`simteleop-agent --check` fails on Bedrock with an SCP deny.** The account blocks Bedrock for EC2;
  everything else works. Needs `bedrock:InvokeModel*` allowed for the inference profile.
- **No viewer window in DCV.** `simteleop-fix-display`, then `simteleop-up --gui` (the viewer is the
  OpenGL one, `--viz newton_gl`; there is no Isaac Sim). The session is named `simteleop`
  (`DCV_SESSION` in `/etc/simteleop.env`); `dcv list-sessions` must show it. Without a readable
  display and xauth cookie `simteleop-up` says so and starts headless.
- **Recording: `meta/info.json` or the episode metadata missing after episodes.** Each `recording('stop')`
  encodes and saves its episode (~0.6–1.7 s), but the episode metadata parquet is written only when
  the environment server finalizes the dataset at shutdown — run `simteleop-down` before pulling or
  loading it. `grep 'Episode .* saved' /home/ubuntu/simteleop/logs/env_server.log` counts finished
  episodes.
- **Disk.** An episode of ~1250 frames with two 640×480 30 fps streams is about 30 MB encoded; the
  simulator virtualenv and the tutorial checkout together are under 10 GB. A 200 GB root leaves room
  for a few thousand episodes.
