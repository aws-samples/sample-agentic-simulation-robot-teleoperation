# Isaac Lab 3.0 port — engineering record (2026-11-27)

This is the record of the port of the simulator side of the platform from NVIDIA's Sim-to-Real
SO-101 Workshop (Isaac Lab 2.3.2, inside a Docker image built from `nvcr.io/nvidia/isaac-lab:2.3.2`)
to NVIDIA's [Isaac Lab Tutorial](https://github.com/isaac-sim/IsaacLabTutorial) on Isaac Lab 3.0.0.
Branch `isaac-lab-bump`. Everything below was measured on a live box unless it says otherwise; the
measurements are from a `g6e.4xlarge` (L40S) in `ap-northeast-2` on 2026-11-27.

Read this before continuing the work: the port is functional end to end (env server, protocol,
recorder, agent, dataset) but the scripted manipulation is not back to the old platform's success
rate, and the remaining failures are understood but not fixed. The open items at the end are in the
order they should be picked up.

## Why

CVE-2026-65141 is an eval-injection flaw in `isaaclab.utils.string.string_to_callable`. It affects
Isaac Lab up to and including 2.3.2 and is fixed only in 3.0.0. There is no backport patch and no
VEX statement, and the workshop repository's pin never moved off 2.3.2, so no amount of patching the
old stack reached a fixed version. Commit `bc8ff60` carried a local backport of the 3.0.0 fix and
documented it; this port removes the issue by version instead, and with it the backport patch, the
`bootstrap/patches/` directory and the VEX bookkeeping.

The upstream swap was therefore not optional. The tutorial repository is the only upstream that
publishes the SO-101 vial/rack/desk scene on Isaac Lab 3.0, so the scene source changed with the
version. As before, this repository vendors none of the upstream's files: the tutorial is cloned at
a pinned commit at first boot.

## What changed

| | Before (workshop, Isaac Lab 2.3.2) | After (tutorial, Isaac Lab 3.0.0) |
|---|---|---|
| Scene source | NVIDIA Sim-to-Real SO-101 Workshop, built into a Docker image | `github.com/isaac-sim/IsaacLabTutorial` at commit `917689a8876cfc154ab0216d5f378622ab9d1322`, cloned to `/home/ubuntu/simteleop/tutorial` by `bootstrap/50_tutorial_checkout.sh` (needs `git-lfs`; the USD assets are LFS objects) |
| Isaac Lab | 2.3.2 | 3.0.0 |
| Runtime | Docker container `simteleop_sim` from an NGC base image, built by `60_sim_image.sh` | no Docker, no container, no NGC image: a `uv` virtual environment at `/home/ubuntu/simteleop/tutorial/.venv`, built by `bootstrap/60_sim_venv.sh` from the tutorial's `uv.lock` (~4 minutes, ~8 GB). `FORCE=1 sudo simteleop-build-sim` rebuilds it |
| Kit / Isaac Sim | Isaac Sim app, kit extensions | kit-less: no Isaac Sim at all |
| Physics | Isaac Sim PhysX | Newton MJWarp by default; standalone PhysX via `ovphysx` with `simteleop-up --physics physx` |
| Renderer | Isaac Sim RTX (kit) | standalone RTX (`ovrtx`) for the two 640×480 cameras |
| OV libraries | n/a | the matched trio Isaac Lab 3.0.0 pins in its `ov` extra: `ovphysx` 0.6.4.72118723, `ovrtx` 0.5.1.385782, `ovstage` 0.2.1.385922, installed by `60_sim_venv.sh` after `uv sync --locked` |
| Python / torch | from the image | Python 3.12, torch 2.11.0+cu130, warp 1.17, plus `isaaclab_tutorial`, `simteleop-common`, `simteleop-sim` and lerobot v0.7.0 |
| Robot asset | workshop SO-101 | Isaac Lab 3.0's `so101` asset |
| Joint names | `Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw` | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` (the names LeRobot uses for the real arm) |
| Body names | `gripper` (EE), `jaw` | `gripper` (EE), `moving_jaw_so101_v1` (jaw) |
| Task id | `Lerobot-So101-Teleop-Vials-To-Rack` | `SimTeleop-So101-Vials-To-Rack`, configured by `sim/simteleop_sim/task_cfg.py` class `VialsToRackEnvCfg` (a subclass of the tutorial's `SO101VialEnvCfg`) |
| Protocol | version 1 | version 2. Wire quaternions stay `(w, x, y, z)`; Isaac Lab 3.0 itself uses `(x, y, z, w)` and `scene_state` converts at the boundary. Asset data are Warp arrays, read through `.torch` in `scene_state` only |
| Recorder | the upstream workshop's `LeRobotRecorder` | `sim/simteleop_sim/recording.py`, writing a LeRobot v3.0 dataset through lerobot's own `LeRobotDataset` (create/resume, streaming encoding) |
| AMI | DL Base GPU AMI with a pinned driver (the 595 driver crashed Isaac Sim 5.1) | latest `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *`, no driver pin: 595 is fine kit-less |
| Root volume | 400 GB | 200 GB (`cdk.json` `rootVolumeGb`) |
| Bootstrap steps | `10_system`, `20_dcv`, `25_dcv_permissions`, `30_docker_gpu`, `40_operator_commands`, `50_workshop_checkout`, `60_sim_image`, `70_agent_venv`, plus `bootstrap/patches/` | `10_system`, `20_dcv`, `25_dcv_permissions` (installed as `simteleop-fix-display`), `40_operator_commands`, `50_tutorial_checkout`, `60_sim_venv` (installed as `simteleop-build-sim`), `70_agent_venv`. The Docker, workshop-checkout, image-build and patch steps are gone |
| CDK context keys | `workshopRepo`, `workshopCommit` | `tutorialRepo`, `tutorialCommit`; on the box, `SIMTELEOP_TUTORIAL_REPO` and `SIMTELEOP_TUTORIAL_COMMIT` in `/etc/simteleop.env` |
| Starting the server | `docker run` of the image; `simteleop-up --image-code` for the baked copy | `simteleop-up` runs `python -m simteleop_sim.env_server --physics newton_mjwarp --viz none [--dataset-root …]` as a detached process (pid file `/home/ubuntu/simteleop/run/env_server.pid`, log `/home/ubuntu/simteleop/logs/env_server.log`). `--gui` uses `--viz newton_gl` on the DCV display; `--installed-code` runs the venv's baked copy and replaces `--image-code`; the default runs `/opt/simteleop/code` through `PYTHONPATH` |

`simteleop-status` reads the pid file and then the TCP protocol; `simteleop-down` sends `shutdown`
over TCP and then kills the process. Start-up to the `[env_server] ready` line takes 1.5–2 minutes.

Two traps worth knowing. The OV trio must match: the tutorial's own lock pairs `ovphysx` 0.5.11 with
`ovrtx` 0.5.0, and `ovphysx` then refuses to start with *"Refusing OmniClient outside the matched
OVStage runtime"*. Installing the matched trio also moves `packaging` back to 23.x, because `ovphysx`
caps it below 24. And a helper script named `profile.py` shadows the stdlib `profile` module, which
breaks `from isaaclab.app import …` through its lazy exports: name helper scripts something else.

## Measurements

### Step rate (g6e.4xlarge / L40S, 2026-11-27)

| Physics backend | Both cameras on | No cameras |
|---|---|---|
| Newton MJWarp (default) | 78 env steps/s | 594 env steps/s |
| Standalone PhysX (`--physics physx`) | 28 env steps/s | 42 env steps/s |

On Newton the env server loop holds its 60 Hz control target (54 steps/s when idle); the cameras
render at 30 Hz (`update_period` 1/30). Newton is therefore the default, and PhysX is kept only
because the primitives were first tuned on Isaac Sim PhysX.

### Inverse kinematics

The Jacobian read from `data.body_link_jacobian_w` was verified against finite differences, linear
and angular rows, in both the grasp and the hold posture, agreeing to 1e-3. The IK math is correct.
The manipulation failures that remain are not IK error: they are elbow-branch selection, roll about
the tool axis, and grasp/release physics on Newton's soft contacts.

### Servo sag and the capped lead

On this asset the servos sag 3–6° below the commanded position under gravity. With the commanded
target re-derived from the measured joint state every step, every lift stalled about 8 cm short. The
fix is in `motion.py`: the IK result integrates into the *commanded* target, with the lead over the
measured state capped at `MAX_TARGET_LEAD_RAD` = 20°.

### Rack geometry

The tutorial's rack is a cage, not a block with holes: a 12 × 12 cm base plate whose top is at
z = 0.014 in the rack frame, four corner posts, and top rails spanning 0.061–0.073.

| Quantity | Value |
|---|---|
| Hole centres (rack-local, 60 mm pitch) | (0, 0), (0.06, 0), (0.06, 0.06), (0, 0.06) |
| Rack-local footprint | −0.03 … 0.09 on both axes — the origin is not a corner |
| Slot entry (rim) | 0.073; the asset's `top_*` marker prims float at 0.10 |
| Rack world position | (0.18, 0.08, 0.04) |

A vial released even 1 cm above the plate slides on the plate and ends up leaning 26–35° against a
rail. The tutorial's own success criterion for this rack is ≤ 26° from vertical
(`UPRIGHT_ALIGNMENT` 0.90); we adopted it, so `geometry.VERTICAL_COS_MIN` is 0.90 where it used to
encode 15°.

### Recording

`recording.py` writes LeRobot v3.0 through `LeRobotDataset` (create/resume, streaming encoding;
`save_episode` is synchronous and takes 0.6–1.7 s). Features: `action`, `observation.state` (6
joints, LeRobot names), `observation.images.gripper` and `observation.images.external_D455` (video,
640×480, 30 fps), `robot_type` `so101_follower`. The episode-metadata parquet is written at finalize,
which happens on server shutdown. Verified live: a 1249-frame episode at 31 MB with two mp4 streams,
and a 2-episode agent batch that appended correctly.

The agent side needed no changes. `simteleop-agent --check` passes on the box (strands, boto3, env
server, and Bedrock `global.openai.gpt-6-astra` answering from `ap-northeast-2`), and `scripts/remote
--detach` works as before.

## Manipulation status

Two tuning days on Newton. Each row is one 18-episode scripted batch (six seeds × three vials,
`pick_vial` then `place_in_rack`, success = vial seated and ≤ 26° from vertical after the retreat).

| Date | State | Picked | Placed |
|---|---|---|---|
| 11-27 | first live run | 6/12 | 2/12 |
| 11-28 | vial jitter fixed, vials in reach | 12/18 | 2/18 |
| 11-28 | + global IK, planned moves, finger friction 3.0 | 11/18 | 5/18 |
| 11-28 | + squeeze 2° (was 12°) | 10–11/18 | 8–10/18 |
| 11-28 | + one retry on a lift loss | 13/18 | 11/18 |
| 11-29 | vial mass corrected 0.083 → 0.020 kg, same constants | 6/18 | 6/18 |
| 11-30 | retune for 20 g (section below) | 17/18 | **13/18** |

Agent (GPT-6 Astra over Bedrock, recording on): 2 of 2 completed episodes succeeded by ground truth
(161 s / 18 tool calls and 223 s / 23 calls, three and four `pick_vial` attempts respectively).
The dataset is `datasets/agent_day2/` in the stack bucket (2 episodes, 7514 frames). A third
episode was cut off by an operator shutdown, not by the agent.

### What was actually failing (traced, not guessed)

1. **Vials moving by themselves on the mat and in the rack.** `launch_simulation` reads a
   `physics` key from the launcher args as a *backend override* and replaced the tutorial's tuned
   MJWarp solver (implicitfast, 50 iterations, matched soft contacts) with a stock one. Every vial
   bounced ±0.35 mm at 0.05 m/s. Fix: the env server hides that key (`env_server.main`). Also the
   vials were authored inside the mat (z 0.045, rest height 0.052) and were ejected at reset; they
   now spawn 8 mm above rest.
2. **Jaw closed beside the vial.** The local servo picked the elbow-down branch for the right-hand
   vial and let the roll about the tool axis drift. Fix: `kinematics.py`, a forward/global inverse
   kinematics built from the USD joint frames read at start-up (validated 0.0 mm / 0.0° against the
   simulator at three postures), and `move_ee_planned`, which solves the whole pose under joint
   limits from elbow-up seeds, moves there in joint space, then servos the last millimetres. An
   unreachable pose is now refused before the arm moves, with its residual.
3. **Vial lost during the lift.** Traced at 25 Hz: the jaw stalled at −0.5° on the vial, then kept
   closing *through* it for 1.5 s towards the squeeze target (−12°) until the vial popped out of the
   fingers. On Newton's soft contacts a firm squeeze is the failure. 2° past the stall holds; 4°
   lost 4 of 6, 8–12° lost most. Finger/vial friction raised to 3.0 (tutorial contact model: 0.7)
   and the pinch moved 4 cm towards the cap (the tutorial policy's own grasp point) so the cap
   shoulder stops the slide. What remains (3 of 18) is a genuine slip as the arm accelerates;
   `pick_vial` now retries once, which recovers most.
4. **Vial dropped during the carry.** With the cap-side grasp the vial hangs 35–45° in the jaw and
   swung against the fingers during the carry (4 of 4 lost). Fix: stand the vial up *first*, right
   after the lift, in place; then carry it upright.
5. **Vial leaning after release.** The tutorial rack is a cage (plate, posts, rails); a vial that
   drops even 1 cm slides and leans on a rail. Fix: insert until the bottom sits on the plate
   (`INSERT_DEPTH_M` 0.0585) and open the jaw over 2 s. Final tilts are now 7–24°.

### The vial asset (checked 2026-11-28 evening)

Ozan suspected the vial asset. Findings:

| Check | Result |
|---|---|
| Collision shapes Newton builds | 3 (`bottom_collider` sphere r 14.5 mm, `body_collider` cylinder r 14.5 × 88 mm, `cap_collider` cylinder r 17.7 × 13 mm), identical to the tutorial's own scene |
| The 4 extra mesh shapes seen in our build | render-only shapes for the two cameras (`shape_flags` 0/1, no `COLLIDE_SHAPES` bit); not touched by the gripper |
| USD composition | identical to the tutorial's (same `vial.usda` over `vial_opaque.usda`, mesh `collider` disabled) |
| **Mass** | **0.083 kg in our scene, 0.020 kg in the tutorial's.** Newton derives it from the detailed mesh; the tutorial overrides it with a startup `randomize_rigid_body_mass` event that we had dropped with the rest of the RL events |

So the collision geometry is right; the mass was 4× the real vial. Fixed: `EventsCfg` in
`task_cfg.py` sets 0.020 kg on all three vials at startup (`VIAL_MASS_KG`), verified at runtime.

Consequence: every grasp constant (friction 3.0, squeeze 2°, offset 0.04, regrip off) was tuned on
the 83 g vial and does not carry over. First 18-episode batch at 20 g: 6/18 picked, 6/18 placed
(every pick that held was placed; the vial behaves far better once held). Six-seed sweeps at 20 g,
regrip off:

| squeeze | friction | offset | picked | placed |
|---|---|---|---|---|
| 2° | 3.0 | 0.04 | 2/6 | 2/6 |
| 4° | 3.0 | 0.04 | 1/6 | 1/6 |
| 1° | 3.0 | 0.03 | 3/6 | 2/6 |
| 2° | 3.0 | 0.02 | 2/6 | 1/6 |
| 2° | 1.0 | 0.04 | 4/6 | 0/6 (lost standing up) |
| 6° | 1.0 | 0.04 | 4/6 | 1/6 |

The 11/18 and 7/10 figures above were measured with the wrong mass and should be read as such.

### Retune for the 20 g vial (2026-11-29/30)

Each row is an 18-episode scripted batch (six seeds × three vials). The pick and the place were
retuned separately; every change below was traced at 20 Hz before it was made.

| Step | Picked | Placed | What the trace showed |
|---|---|---|---|
| mass fixed, old constants | 6/18 | 6/18 | fixed squeeze crushed through the soft contact |
| force-gated close (stop at 8 N + 2°), pinch hold while moving | 16/18 | 4/18 | 7 of 16 lifts lost while standing the vial up |
| + hinge-free stand-up (roll, pitch, roll) | 15/18 | 9–10/18 | 3 picks closed on the neighbouring vial |
| + jaw opened 22° not 60° before the descent | 17/18 | 10/18 | releases at the roomy slots rolled to 26–38° |
| + cap-side pinch 0.03 m | 17/18 | 10/18 | 3 stand-ups unreachable for the right-hand vial |
| + pitch step planned over all branches | 17/18 | 8/18 | 3 vials still in the jaw after the retreat |
| + pinch hold off after the release, shoulder retreat | 17/18 | **13/18** | 2 lost in the carry (fast pan), 2 off the slot (reach) |

What each step fixed:

1. **Close on force, not angle.** `motion.gripper` advances the jaw target in small steps and
   freezes it when the jaw/vial contact force (`contact_force` op, Newton contact sensor) passes
   `GRASP_FORCE_N` (8 N) plus `SQUEEZE_DEG`. The fingers meet the 29 mm vial at a jaw angle near 0°
   with 17 N; the old fixed target (−8°) squeezed through the soft contact until the pinch fell to
   6 N and the vial popped out. `_hold_pinch` nudges the jaw closed (0.15°/step) whenever the force
   drops below 4 N while a vial is held.
2. **Never rotate about the hinge.** A two-finger pinch across a cylinder is a free hinge about the
   line through the two contacts (the gripper's x axis). Slerping towards the upright orientation,
   even in 15° stages, rotates about that hinge: the vial swung about the fingertips and slid out
   (pinch 7 → 0 N in 0.4 s). `_upright_waypoints` composes the stand-up from a wrist roll (about the
   tool axis), the arm's pitch (about the pivot, which the roll first makes tangential) and a final
   roll; none of the three turns about x. The roll steps move the roll joint alone (`_roll_only`),
   because the global solver flipped the elbow for a pure roll and the joint-space path to the other
   branch swung through pitches the hinge did not survive. The pitch step is a planned joint move
   over all branch seeds: the pitch joints' axes are parallel to the pivot, so any joint-space path
   between two pitch postures turns the gripper about the pivot only.
3. **Open only as far as the vial needs.** Fully open (60°) the fingertips are 10 cm apart and the
   moving jaw came down 7.7 cm beside the target, on top of vial_1 when picking vial_2 (vials 6–7 cm
   apart in seeds 3, 8, 12, 13). `PREGRASP_OPEN_DEG` 22° gives a 5.5 cm gap. The release uses the
   same opening: the tool is horizontal there with the fingers at the height of the vial's upper
   body, and a 60° opening sweeps the jaw through the neighbouring slot.
4. **Pinch 3 cm towards the cap.** At 0.0 the equator pinch slid along the vial's axis as it became
   vertical (7 of 16); at 0.04 the fingers landed on the cap (6 picked). The collider profile
   (`vial_opaque.usda`): body r 15.5 mm to z 0.085, cap r 17.0 mm to 0.099, a dome bottom r 3 →
   15.5 mm over the last 17 mm. The shoulder at +0.044 from the centre stops the slide.
5. **Let go cleanly.** `move_ee`, `hold` and `move_joints` kept the pinch hold running after the
   release: a vial leaning on a finger with > 0.3 N made the jaw close on it again (3 of 18 "placed"
   vials still in the jaw, 3 knocked to 26–32°). They take `keep_pinch=False` after the release.
   The gripper then moves 1.2 cm away from the vial along −x (the vial rests on the fixed finger,
   whose rise would catch the 1.5 mm cap lip) and rises; over the near slot the arm is folded at
   the wrist and elbow limits and cannot servo up, so it pitches the shoulder back 20° instead.

Agent run at 20 g (GPT-6 Astra over Bedrock, recording on, seeds 1000–1009, 2026-11-30): **9 of 10
episodes succeeded by ground truth** (vial seated and ≤ 26° from vertical after the episode). 92–168 s
and 9–19 tool calls per episode; every `place_in_rack` call succeeded (10/10); `pick_vial` needed 1–3
attempts (16 calls for 10 picks; the misses were *jaw closed without touching the vial* on vial_2 in
seeds 1003–1005, 1008–1009, and the agent went on to another vial). The one failure (seed 1003) was
placed in the rack but leaned past 26° at the end-of-episode check. Dataset: `datasets/agent_20g/`
in the stack bucket (10 episodes, 24 202 frames at 30 fps, two cameras, LeRobot v3).

Why the vial still leans 7–24° when "placed": its bottom is a dome, so it cannot stand on the plate
by itself; it rolls until it leans on a top rail. Released at the near slot it leans on the near
rail at 8–21°. At the x = 0.24 slots (tried with `_best_slot`, which ranks slots by the hold
posture's margin from the joint limits) the wrist housing sits on the near rail 7 mm before the
bottom reaches the plate, and after the drop the dome rolled inwards and the vial settled across
the far rail at 26–38°. Leaning the vial 5–7° towards the far rail before lowering (`LEAN_DEG`)
did not help (6–7/18) and is off; hanging the vial by its cap lip was tried and never engaged
(the lip is 1.5 mm). Moving the TCP to the measured fingertip midpoint (0, 0, −0.09) lost 5 picks
(the far-right vial's descent went to the other branch) and was reverted.

### Constants that matter (all overridable by environment variable through `simteleop-up`)

| Constant | Value | Env var |
|---|---|---|
| grasp tilt | 15° | `SIMTELEOP_GRASP_TILT_DEG` |
| grasp offset towards the cap | 0.03 m | `SIMTELEOP_GRASP_ALONG_M` |
| grasp depth (TCP above the vial centre) | 0.005 m | `SIMTELEOP_GRASP_DEPTH_M` |
| jaw opening before the descent and at the release | 22° | `SIMTELEOP_PREGRASP_OPEN_DEG` |
| close stops at this jaw/vial force | 8 N | `SIMTELEOP_GRASP_FORCE_N` |
| squeeze past the stall | 2° | `SIMTELEOP_SQUEEZE_DEG` |
| finger/vial friction (Newton) | 3.0 | `SIMTELEOP_FINGER_MU` |
| regrip | off (= grasp tilt) | `SIMTELEOP_REGRIP_TILT_DEG` |
| stand-up path speed | 0.04 m/s | `SIMTELEOP_UPRIGHT_SPEED_MPS` |
| fastest pan with a vial held upright | 20°/s | `SIMTELEOP_PAN_DEG_PER_S` |
| insert depth below the rim | 0.0585 m | `SIMTELEOP_INSERT_DEPTH_M` |
| release gate (tilt) | 20° | `SIMTELEOP_RELEASE_MAX_TILT_DEG` |
| slot choice: minimum joint margin (0 = nearest slot) | 0 | `SIMTELEOP_SLOT_MIN_MARGIN_DEG` |
| lean towards the rail before lowering | 0° (off) | `SIMTELEOP_LEAN_DEG` |

### Tried and rejected (each made it worse)

| Change | Result |
|---|---|
| Joint-space staging posture before the pick's hover | the jaw missed on all vials: the roll about the tool axis came out wrong |
| Approaching vials along the base-to-vial line | lifts slipped |
| Requiring 8 consecutive in-tolerance steps before `move_ee` converges | more *"jaw closed without touching"* |
| Servoing during the 0.3 s settle at the end of `move_ee` | more *"jaw closed without touching"* |
| A final "straighten" servo before release | re-derived orientation moved the arm 5–13 cm with the vial half inserted; dropped it |
| Fixed joint-space staging posture over the rack (`PRESENT_POSTURE_RAD`) | lost the vial 5 of 5 with the cap-side grasp |
| Grasp offset 0.015–0.035 m | 0–2 of 18 placed (pinch on the body slides; at 0.03 the planner's branch flipped) |
| Squeeze 4°, 8°, 12° | lifts lost (see 3 above) |
| Friction 1.5 | 3/6 picked vs 4/6 at 3.0 |
| Cap-down hold (180° wrist roll) | 2–3 of 18; the roll itself loses the vial |

## Deployment notes

The stack is deployed in **ap-northeast-2 (Seoul)**: `us-east-1` had no `g6e`/`g7e` capacity in
`1a`, `1b` or `1c` on 2026-11-27. One GPU instance, `i-05da031e012b7626a` (`g6e.4xlarge`; the
`cdk.json` default is `g7e.4xlarge`, so the deploy passed `-c instanceType=g6e.4xlarge`). Exchange
bucket `simteleopplatform-exchangebucket913fa88d-j5iyid3i28kb`. No DCV ingress rule; the operator
role is trusted to `arn:aws:iam::114830567528:role/AWS_Access`.

**VPC Block Public Access.** The account has VPC BPA in block-ingress mode (set 2026-11-19).
Instances with public IPs get no egress through the internet gateway at all, so the first boot hung
on `aws s3 sync` and the SSM agent never registered. The symptoms, for whoever hits this next:

- SSM never shows the instance as Online.
- The console log has `SSM Agent unable to acquire credentials … dial tcp …:443: i/o timeout`.
- Reachability Analyzer reports `VPC_BLOCK_PUBLIC_ACCESS_ENABLED`.

The fix was a VPC BPA exclusion on the stack's VPC, `vpcbpa-exclude-02e44fa6da4835327`, in
`allow-bidirectional` mode. `allow-egress` did not unblock it. The security group still has no
inbound rule, so this does not open the box. The stack does not and cannot create this exclusion: VPC
BPA is an account-level setting, so treat it as a first-boot troubleshooting item.

`scripts/push-code` and `scripts/remote` work unchanged; `push-code`'s restart uses `systemd-run` of
`simteleop-up`.

## Open items

1. Lift slip (3 of 18 even with friction 3.0): a slower lift (`path_speed_mps` 0.06 for the first
   2 cm) or a brief hold after the close may remove the retry.
2. "Jaw closed without touching the vial" (2 of 18): both on `vial_3` at 30° pan; the planned
   hover converges to 1.6 cm, which is at the edge of the 4 mm descend tolerance. A second planned
   descend, or a hover 4 cm higher, is the next thing to try.
3. Release lean (final tilts up to 24°): the cage has no walls; a slower retreat straight up may
   help. The success threshold is the tutorial's 26°.
4. Record a 10-episode agent baseline with recording on, publish, and compare with the 98/100 of
   the old stack. Expect lower: each agent episode now takes 160–220 s and 3–4 pick attempts.
5. The jaw camera (`camera_gripper`) renders at 30 Hz; the tutorial's own wrist camera is 80×60.
   640×480 is fine on Newton (78 steps/s) but costs on PhysX.
6. `tests/`: there is no unit test for `kinematics.py`; its validation lives in
   `runs/bench/jac_check2.py` on the box. A fixture with three recorded postures would make it
   permanent.

## How to continue

From the repository root on a workstation with credentials for the account and `AWS_REGION` set to
`ap-northeast-2`:

```bash
scripts/remote --outputs                     # instance id, DCV URL, exchange bucket
scripts/remote --start                        # if the instance is stopped
scripts/push-code                             # upload this checkout and restart the env server
scripts/remote simteleop-status               # task, step, busy, vials, slots free, recording
```

To work on the primitives, bring the server up without the recorder so runs stay cheap, then drive
the TCP protocol directly:

```bash
scripts/remote simteleop-up --no-record       # Newton; add --physics physx to compare, --gui for the viewer
```

A scripted episode is just the protocol ops `reset` → `home` → `pick_vial` → `place_in_rack` on
`127.0.0.1:7010`, one JSON object per line. The loop used for the measurements above is this shape
(the version in the port's scratch directory, kept here because it is the pattern, not a committed
script):

```python
import json, socket, time

def call(req, timeout=400):
    s = socket.create_connection(("127.0.0.1", 7010), timeout=timeout)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    while b"\n" not in buf:
        buf += s.recv(1 << 20)
    s.close()
    return json.loads(buf.split(b"\n")[0])

ok = n = 0
for seed, vial in ((3, "vial_2"), (8, "vial_1"), (11, "vial_3"), (12, "vial_1")):
    call({"op": "reset", "seed": seed}); call({"op": "home"}); n += 1
    r = call({"op": "pick_vial", "vial": vial})["result"]
    print(seed, vial, "pick", r.get("success"), r.get("reason"), flush=True)
    if r.get("success"):
        p = call({"op": "place_in_rack"})["result"]
        ok += bool(p.get("success"))
        print("  place", p.get("success"), p.get("reason"), p.get("tilt_at_release_deg"), p.get("tilt_deg"), flush=True)
print("RESULT %d/%d placed" % (ok, n))
```

Run it on the box from the agent venv (`/home/ubuntu/simteleop/agent-venv/bin/python`), detached if
it will take more than the 10-minute SSM limit: `scripts/remote --detach eps …`, then
`scripts/remote --log eps`. `skills/simteleop-debug-manipulation/probe.py` is the seeded,
JSON-per-seed version of the same thing, and the debug skill explains how to read its output.

Logs:

| What | Where |
|---|---|
| Env server | `/home/ubuntu/simteleop/logs/env_server.log` |
| `simteleop-up` from `push-code`'s restart | `/var/log/simteleop-up.log` |
| Any detached job `<name>` | `/var/log/simteleop-<name>.log` |
| First boot | `/var/log/simteleop-bootstrap.log` (step markers in `/var/lib/simteleop-bootstrap`) |
| Datasets and manifests | `/home/ubuntu/simteleop/datasets/<name>/` |
| Agent runs | `/home/ubuntu/simteleop/runs/<name>/` |
