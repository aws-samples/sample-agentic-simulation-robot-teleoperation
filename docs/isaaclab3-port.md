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

Measured with the scripted primitives on Newton, 2026-11-27.

**`pick_vial`** works most of the time for the two near vials, `vial_1` (x ≈ 0.20) and `vial_2`
(x ≈ 0.26). `vial_3` (x 0.21, y −0.15, about 30° of pan) fails in two ways: *"jaw closed without
touching the vial"* when the IK lands in the elbow-down branch (`shoulder_lift` +54…81°,
`elbow_flex` −75…−91°), and *"lost the vial while turning the jaw around it"* in the regrip. Over
12 scripted episodes, 6 picks succeeded.

**`place_in_rack`**: all 6 of those picks reached the release with the vial 6–8° from vertical,
seated on the plate and 0.5 cm from the slot centre. After the release the vial leans 21–36° on a
rail, and 2 of the 6 counted as placed under the ≤ 26° criterion. The lean develops between the
release and the end of the retreat: in the run that was instrumented, `tilt_at_release` was 7.6° and
`tilt_after_release_deg` was 22°.

So the end-to-end scripted rate is 2 placements out of 12 episodes. **This is below the old
platform's rate** — the reference run recorded on the workshop stack was 100 agent episodes with 2
failures (see `README.md`). The port is not a regression in capability that anyone should work
around; it is unfinished tuning on a different contact model, and the open items below say what is
left.

### Changes that helped (keep these)

- The capped-lead target integration described under Measurements. Without it no lift completed.
- `place_in_rack` rises and carries with the grasp orientation, pans, stages the arm in joint space
  (`PRESENT_POSTURE_RAD`: `shoulder_lift` −1.26, `elbow_flex` 1.50, `wrist_flex` −0.40) and only
  then servos the vial upright.
- The insert goes down until the vial's bottom sits on the plate (`INSERT_DEPTH_M` 0.0585), then
  straightens to 2.5°, then opens the jaw over 2 s.

### Tried and rejected (each made it worse)

| Change | Result |
|---|---|
| Joint-space staging before the pick's hover | the jaw then missed on all vials: the roll about the tool axis came out wrong |
| Approaching vials along the base-to-vial line | lifts slipped |
| Requiring 8 consecutive in-tolerance steps before `move_ee` converges | more *"jaw closed without touching"* |
| Servoing during the 0.3 s settle at the end of `move_ee` | more *"jaw closed without touching"* |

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

1. **`vial_3`.** Elbow-branch selection and roll about the tool axis in `pick_vial`. The IK is
   verified, so the fix is in choosing the branch (prefer elbow-up for the panned reach) and in
   constructing the grasp orientation, not in the solver.
2. **The regrip on Newton.** *"Lost the vial while turning the jaw around it"* is a contact-model
   problem on soft Newton contacts; decide whether the regrip stage is still needed at all now that
   the success criterion is 26° rather than 15°.
3. **Release lean on the rack cage.** The vial is seated and within 8° of vertical at release and
   ends up at 21–36°. Look at the retreat: either hold the jaw's opening and the lift apart in time,
   or keep a finger in contact until the vial's own base is stable.
4. **Baselines to record.** A 10-episode scripted baseline and a 10-episode agent baseline, both on
   Newton, so the next change has a number to beat.
5. **Re-run cdk-nag** on the current stack and refresh the evidenced suppressions.
6. **Remove the leftover `us-east-1` stack**, if the failed capacity attempt left one.
7. Optional: re-tune the PhysX preset, now that it exists only as a comparison backend.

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
