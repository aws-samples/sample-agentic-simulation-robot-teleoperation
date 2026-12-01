"""Task primitives for the vials-to-rack scene, with verdicts measured from ground truth.

These are the "verified skills" the agent is allowed to call. Each returns a dict with a boolean
``success`` decided from the simulator's object poses and contact sensor after the motion, plus the
measurements it was decided on. The agent can retry, choose another vial or slot, or give up — it
cannot loosen the criteria.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from simteleop_common import geometry as geo

from . import motion as mo
from .scene_state import TOOL_AXIS, SceneReader

# The asset's initial joint state (arm folded back, jaw slightly closed) is read from the scene at
# run time -- see ``home_rad`` -- so the home pose follows the robot config, not a copied constant.
HOME_RAD = [-0.1221, -0.9067, 0.3018, 1.4798, -0.8044, 0.2555]  # tutorial WORKSHOP_INITIAL_JOINT_POSITION, for reference


def home_rad(reader: SceneReader) -> list[float]:
    try:
        return reader.default_joints()
    except Exception:  # noqa: BLE001
        return list(HOME_RAD)
# A raised, forward-looking pose from which the wrist camera sees the mat; used before a pick.
READY_RAD = [0.0, -0.3, 0.6, 1.1, 0.0, mo.JAW_OPEN_RAD]

HOVER_M = 0.08
#: Approach tilted from vertical towards the robot base: a pure top-down pose at the far vials needs
#: the wrist at its limit (measured 2026-09-29: 5.7 cm short at x=0.31 with Wrist_Pitch at 94 deg).
GRASP_TILT_DEG = float(__import__("os").environ.get("SIMTELEOP_GRASP_TILT_DEG", "15"))  # 35 on the workshop asset (15/30 fell short there); 15 reaches on the Isaac Lab 3.0 asset with the vials at x 0.17-0.21 and needs less reorientation at the rack
#: TCP height above the vial centre at the grasp. The fingers must reach BELOW the cylinder's equator:
#: pinched at the equator (the old +0.015, fingertips at the centre height) the pads squeeze a
#: converging surface and the vial squirts out past the tips under any disturbance -- traced
#: 2026-11-29 on Isaac Lab 3.0 / Newton: a pure 70 deg wrist roll with the vial lifted slid it out
#: in 1 s (pinch 7 -> 0 N) 7 of 16 times; at +0.005 (tips 1 cm below the centre, where the descent
#: stalls on the mat at TCP z=0.058 whatever is asked) the same roll, pitch and roll-up kept it 3 of 3.
GRASP_DEPTH_M = float(__import__("os").environ.get("SIMTELEOP_GRASP_DEPTH_M", "0.005"))
#: The vial is set down leaning this much (deg) TOWARDS the rack rail it will rest on. Its bottom is a
#: dome (collider r 3 -> 15.5 mm over the last 17 mm), so it cannot stand on the plate by itself: it
#: rolls until it leans on a top rail (11-21 deg, the successes) or, falling towards the open middle
#: of the cage, lies down (76-88 deg, 2026-11-30). The arm can only pitch in the radial plane, so a
#: slot in the far row is leaned outwards onto the far rail and one in the near row inwards onto the
#: near rail. Pitching the tool down for the far row also lifts the wrist housing clear of the near
#: rail, which stopped the horizontal hold 7 mm above the plate (TCP z 0.15, lead saturated at 20 deg).
#: Letting the vial hang by its cap instead was tried: the cap lip is 1.5 mm; it never engaged.
#: Measured 2026-11-30 at the x=0.24 slots, 18 episodes each: lean 7 deg -> 6 placed, 5 deg -> 7; the
#: dome bottom rolled inwards and the vial settled across the rail at 26-38 deg. Off by default.
LEAN_DEG = float(__import__("os").environ.get("SIMTELEOP_LEAN_DEG", "0"))
#: A rack slot is preferred only if the hold posture over it keeps every arm joint this far from its
#: limit; otherwise the nearest free slot. At 0 (default) the nearest free slot is always taken: over
#: it the wrist sits at its -95 deg limit and 2-3 of 18 vials end 1.0-1.4 cm off the slot, but the
#: vial released there leans on the near rail at 8-21 deg (10 of 15 reaching it, 2026-11-30), whereas
#: the roomier x=0.24 slots let it roll across the far rail to 26-38 deg.
SLOT_MIN_MARGIN_DEG = float(__import__("os").environ.get("SIMTELEOP_SLOT_MIN_MARGIN_DEG", "0"))
#: Fastest pan (deg/s) with a vial held upright.
PAN_DEG_PER_S = float(__import__("os").environ.get("SIMTELEOP_PAN_DEG_PER_S", "20"))
#: Jaw angle (deg) the gripper opens to before the descent (fingertip gap 26 mm at 0 deg + ~1.3 mm/deg).
PREGRASP_OPEN_DEG = float(__import__("os").environ.get("SIMTELEOP_PREGRASP_OPEN_DEG", "22"))
#: 12 cm put the far vials (x~0.28) at the edge of reach, where the IK let the tool rotate and the vial
#: slid out (rose 5-9 cm of 12). 8 cm clears the mat; the place primitive rises further on its own.
LIFT_M = 0.08
MIN_LIFT_FOR_SUCCESS_M = 0.05
#: Pinch the vial this far from its centre towards the cap (0: at the centre). Measured 2026-10-07:
#: an off-centre pinch does NOT make the vial swing to vertical -- the jaw's friction holds it at
#: whatever angle it was grasped (tilt in hand 88-90 deg after the lift, 8/8).
#: On Newton the jaw's friction does not hold a centre pinch: the vial rotated in the jaw during the
#: lift and slid out (2026-11-28, 3 of 6 with a 15 deg grasp). Pinching 4 cm towards the cap, as the
#: tutorial's own policy does, with a 12 deg squeeze lifted 5 of 6; the wider cap stops the slide.
#: At 20 g (2026-11-30, force-gated close, 18 episodes each): 0.0 picked 16-17 but the equator pinch
#: slid out when the vial was stood up (7 of 16); 0.04 put the fingers on the cap (6 picked); 0.03
#: picked 17 and the cap shoulder (collider: body r 15.5 mm to z 0.085, cap r 17.0) stops the slide.
GRASP_ALONG_M = float(__import__("os").environ.get("SIMTELEOP_GRASP_ALONG_M", "0.03"))
#: After closing, with the vial still on the mat, the gripper is rotated about the pinch point from
#: the forward grasp tilt (35 deg, needed for reach) down to this forward tilt. The mat keeps the vial
#: horizontal while the jaw turns around it (measured 2026-10-07: in-hand offset 31 -> 3 deg), so the
#: vial ends up nearly along the jaw pivot and standing it cap-up needs the tool only slightly UP --
#: a posture the arm holds anywhere over the rack (P+E+W ~ 0; from the 35 deg grasp cap-up needed the
#: tool up 31 deg and Wrist_Pitch pinned at -95 deg in 5/8 places). Turning further, to a backward
#: tilt, ran the arm into Wrist_Pitch +95 and the lift stalled; 0-5 deg is the arm's limit at r=0.25.
REGRIP_TILT_DEG = float(__import__("os").environ.get("SIMTELEOP_REGRIP_TILT_DEG", "15"))  # == GRASP_TILT_DEG: the regrip is off on Newton (it lost the vial in 4 of 6 attempts); set lower to turn it on
#: shoulder_lift, elbow_flex, wrist_flex (rad) of the posture that holds a vial upright over the rack:
#: the arm bent back, elbow high, tool forward and ~20 deg up. Read off the converged servo solutions
#: of 2026-11-27 ([-72, 86, -23] deg); the pan and the wrist roll are kept from the carry.
PRESENT_POSTURE_RAD = (-1.26, 1.50, -0.40)
#: Path speed (m/s) of the three hinge-free turns that stand a held vial up after the lift.
UPRIGHT_SPEED_MPS = float(__import__("os").environ.get("SIMTELEOP_UPRIGHT_SPEED_MPS", "0.04"))
#: How far below the slot entry the vial's bottom is when it is released (cap-up hold).
#: Rim 0.073, base plate top 0.014 (rack frame): 0.0585 sets the bottom on the plate (half a millimetre
#: above) so the vial is standing when the jaw opens. The cage has no hole walls, only corner posts and
#: top rails, so a vial that drops even 1 cm slides on the plate and leans 26-35 deg on a rail (2026-11-27).
INSERT_DEPTH_M = float(__import__("os").environ.get("SIMTELEOP_INSERT_DEPTH_M", "0.0585"))


def home(reader: SceneReader) -> mo.Motion:
    r = yield from mo.move_joints(reader, home_rad(reader), duration_s=2.5)
    return {"success": r["reached"], **r}


def ready(reader: SceneReader) -> mo.Motion:
    r = yield from mo.move_joints(reader, READY_RAD, duration_s=2.0)
    return {"success": r["reached"], **r}


def pick_vial(reader: SceneReader, ik: mo.IKSolver, vial: str, hover_m: float = HOVER_M, lift_m: float = LIFT_M, depth_m: float | None = None, tilt_deg: float | None = None, along_m: float | None = None, retries: int = 1) -> mo.Motion:
    """Pick with one automatic retry when the vial slips out during the lift.

    On Newton the lift loses the vial in about a third of otherwise identical attempts (traced
    2026-11-28: the pinch at the cap shoulder slides off as the arm accelerates); the vial lands back
    on the mat unharmed, so a second attempt costs 10 s and recovers most of them.
    """
    attempts = []
    res: dict[str, Any] = {}
    for attempt in range(retries + 1):
        res = yield from _pick_vial_once(reader, ik, vial, hover_m, lift_m, depth_m, tilt_deg, along_m)
        attempts.append({k: res.get(k) for k in ("success", "reason", "rose_m")})
        reason = res.get("reason") or ""
        lost_in_lift = (not res.get("success")) and ("during the lift" in reason or "slipped" in reason)
        if res.get("success") or not lost_in_lift or attempt == retries:
            break
        # Let go cleanly before the next try.
        yield from mo.gripper(reader, mo.JAW_OPEN_RAD)
        yield from mo.hold(reader, int(0.5 * mo.STEP_HZ))
    res["attempts"] = attempts
    return res


def _pick_vial_once(reader: SceneReader, ik: mo.IKSolver, vial: str, hover_m: float, lift_m: float, depth_m: float | None, tilt_deg: float | None, along_m: float | None) -> mo.Motion:
    """Top-down grasp of a lying vial ``along_m`` towards the cap from its centre, then lift and let
    it settle in the jaw.

    Success: the jaw stalled on the vial (contact sensor sees it) AND the vial's centre rose at least
    ``MIN_LIFT_FOR_SUCCESS_M`` AND it is still in contact after the lift.
    """
    if vial not in reader.vials:
        return {"success": False, "reason": f"unknown vial {vial!r}; known: {sorted(reader.vials)}"}
    v0 = reader.object_state(vial)
    if v0.placed:
        return {"success": False, "reason": f"{vial} is already standing in the rack"}
    # A vial lying ON the rack (a failed place) is picked like any other; only a standing one is refused.
    z0 = v0.centre[2]
    depth = GRASP_DEPTH_M if depth_m is None else depth_m
    tilt = GRASP_TILT_DEG if tilt_deg is None else tilt_deg
    along = GRASP_ALONG_M if along_m is None else along_m
    log: dict[str, Any] = {"vial": vial, "start_centre": v0.centre, "depth_m": depth, "tilt_deg": tilt, "along_m": along}

    # 1. open, 2. hover above the centre, 3. descend, 4. close, 5. lift.
    # Open only as far as the vial needs. Fully open (60 deg) the fingertips are 10 cm apart and the
    # moving jaw comes down 7.7 cm beside the target -- on top of the neighbouring vial when the
    # vials lie 6-7 cm apart (seeds 3, 8, 12, 13: the jaw closed on vial_1 while picking vial_2,
    # traced 2026-11-30). At PREGRASP_OPEN_DEG the gap is ~5.5 cm: 1.3 cm clear of a 29 mm vial each
    # side, and the jaw tip lands 3.5 cm from the centre, clear of a neighbour 4.6 cm away.
    log["open"] = yield from mo.gripper(reader, math.radians(PREGRASP_OPEN_DEG))
    hover_p, hover_q = geo.top_down_grasp_pose(v0.position, v0.quaternion, hover_m, TOOL_AXIS, tilt_deg=tilt, along_m=along)
    # Planned, not servoed: the global solve fixes the elbow branch and the roll about the tool axis
    # before the arm moves, and refuses an unreachable hover with its residual (see move_ee_planned).
    log["hover"] = yield from mo.move_ee_planned(reader, ik, hover_p, hover_q, duration_s=2.0, pos_tol_m=0.01, axis_tol_deg=8.0)
    if not log["hover"].get("reachable", True):
        return {"success": False, "reason": "hover pose out of reach (planned residual %.1f cm, %.0f deg)" % (log["hover"]["plan_position_error_m"] * 100, log["hover"]["plan_orientation_error_deg"]), **log}
    if log["hover"]["position_error_m"] > 0.04:
        return {"success": False, "reason": "could not reach the hover pose", **log}
    v1 = reader.object_state(vial)  # re-read: the approach may have nudged it
    grasp_p, grasp_q = geo.top_down_grasp_pose(v1.position, v1.quaternion, depth, TOOL_AXIS, tilt_deg=tilt, along_m=along)
    # Planned as well: the 6.5 cm servo descent ended 2.3 cm short with the TCP 2 cm above the vial
    # and the jaw closed above it (2026-11-28, 4 of 6). Joint-space to the solved grasp posture (the
    # servo lead cannot fully beat the servo sag), then a short servo for the last millimetres.
    log["descend"] = yield from mo.move_ee_planned(reader, ik, grasp_p, grasp_q, duration_s=1.5, settle_timeout_s=2.5, pos_tol_m=0.004, axis_tol_deg=6.0, path_speed_mps=0.06)
    log["fingertips_before_close"] = reader.fingertips_rel_vial(vial)
    log["close"] = yield from mo.gripper(reader, mo.JAW_CLOSED_RAD, duration_s=1.0, settle_s=0.6)
    log["fingertips_after_close"] = reader.fingertips_rel_vial(vial)
    if vial not in log["close"]["contact_vials"]:
        # Nothing between the fingers: open again so a retry starts clean.
        yield from mo.gripper(reader, mo.JAW_OPEN_RAD)
        return {"success": False, "reason": "jaw closed without touching the vial", **log}
    if REGRIP_TILT_DEG < tilt:
        # Turn the jaw around the vial on the mat (see REGRIP_TILT_DEG). Same TCP, new orientation.
        v1b = reader.object_state(vial)
        _, regrip_q = geo.top_down_grasp_pose(v1b.position, v1b.quaternion, depth, TOOL_AXIS, tilt_deg=REGRIP_TILT_DEG, along_m=along)
        log["regrip"] = yield from mo.move_ee(reader, ik, grasp_p, regrip_q, timeout_s=4.0, pos_tol_m=0.006, axis_tol_deg=8.0, path_speed_mps=0.05)
        yield from mo.hold(reader, int(0.3 * mo.STEP_HZ))
        v1c = reader.object_state(vial)
        _, ee_q = reader.ee_pose_w()
        log["axis_in_gripper_after_regrip"] = [round(float(x), 3) for x in geo.quat_to_matrix([float(x) for x in ee_q.detach().cpu().tolist()]).T @ np.asarray(v1c.axis_world)]
        if vial not in reader.contact_vials():
            yield from mo.gripper(reader, mo.JAW_OPEN_RAD)
            return {"success": False, "reason": "lost the vial while turning the jaw around it", **log}
        # The arm is near its reach limit in this posture (the lift stalled at 1-5 of 8 cm, 7/8); so
        # lift just clear of the mat like this, then finish the lift turning back to the comfortable
        # grasp tilt -- off the mat the vial keeps its new angle in the jaw.
        log["lift_clear"] = yield from mo.move_ee(reader, ik, np.asarray(grasp_p) + np.array([0.0, 0.0, 0.015]), regrip_q, timeout_s=2.5, pos_tol_m=0.006, axis_tol_deg=10.0, path_speed_mps=0.05)
    lift_p = np.asarray(grasp_p) + np.array([0.0, 0.0, lift_m])
    log["lift"] = yield from mo.move_ee(reader, ik, lift_p, grasp_q, timeout_s=4.0, pos_tol_m=0.01)
    yield from mo.hold(reader, int(0.5 * mo.STEP_HZ))
    v2 = reader.object_state(vial)
    _, ee_q = reader.ee_pose_w()
    log["axis_in_gripper"] = [round(float(x), 3) for x in geo.quat_to_matrix([float(x) for x in ee_q.detach().cpu().tolist()]).T @ np.asarray(v2.axis_world)]
    log["tilt_in_hand_deg"] = v2.tilt_deg
    rose = v2.centre[2] - z0
    still_held = vial in reader.contact_vials()
    # A vial that rose much less than the hand did is slipping in the fingers (measured: 6-7 cm on a
    # 12 cm lift, then lost during the carry); require it to have followed most of the lift.
    followed = rose > 0.7 * lift_m
    return {
        "success": bool(still_held and rose > MIN_LIFT_FOR_SUCCESS_M and followed),
        "reason": None if (still_held and followed) else ("vial slipped: rose %.0f of %.0f cm" % (rose * 100, lift_m * 100) if still_held else "vial lost during the lift"),
        "rose_m": float(rose),
        "still_in_contact": still_held,
        "vial_axis_world": v2.axis_world,
        **log,
    }


#: Release only when the held vial is this close to vertical and this close to the slot axis. The
#: hole is 4.5 cm for a 3.4 cm vial (5.5 mm clearance per side); a vertical vial released within 1 cm
#: slides in, a tilted one lands on the rim and stays there (measured 2026-10-07: 33-37 deg). With
#: 6 cm of the vial inside the hole at the release, the wall limits the tilt to ~10 deg anyway; the
#: gate equals the verdict's 15 deg (a 10 deg gate refused two of eight at 11 deg).
RELEASE_MAX_TILT_DEG = float(__import__("os").environ.get("SIMTELEOP_RELEASE_MAX_TILT_DEG", "20"))
RELEASE_MAX_OFFSET_M = 0.010


def _radial_pitched(tcp_xy, pitch_deg: float) -> np.ndarray:
    """Tool direction forward (away from the base) and pitched ``pitch_deg`` below the horizontal
    (negative: above)."""
    r = np.array([float(tcp_xy[0]), float(tcp_xy[1]), 0.0])
    r = r / (np.linalg.norm(r) or 1.0)
    t = math.radians(pitch_deg)
    return math.cos(t) * r + np.array([0.0, 0.0, -math.sin(t)])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / (np.linalg.norm(v) or 1.0)


def _perp(v, n) -> np.ndarray:
    """Component of ``v`` perpendicular to the unit vector ``n``, normalised."""
    n = _unit(n)
    return _unit(np.asarray(v, dtype=float) - np.dot(v, n) * n)


def _upright_waypoints(reader: SceneReader, held: str, tcp_xy, tangent_sign: float) -> list[np.ndarray]:
    """The three gripper orientations of a hinge-free stand-up, from the current pose.

    A two-finger pinch across a cylinder is a free hinge about the line through the two contacts
    (gripper x): rotating the gripper about x leaves the vial behind, it swings about the fingertips
    and slides out along them (traced 2026-11-29: the vial centre moved 2.5 cm along the fingers in
    0.4 s while the pinch force fell 7 -> 0 N, 7 of 16 lifts). Rotations about the tool axis z
    (wrist roll) and about the pivot y (the arm's pitch) move the contacts WITH the vial, so the
    stand-up is composed of those only:
      1. roll until the pivot is horizontal and tangential (perpendicular to the base's vertical
         plane, the one plane the 5-DOF arm pitches in);
      2. pitch until the tool axis is horizontal, fingers pointing away from the base -- the arm's
         pitch is exactly a rotation about the (tangential) pivot;
      3. roll +-90 deg so the pivot points up with the vial's cap (local +z, which lies along +-y in
         the jaw) on top.
    ``tangent_sign`` picks which way the pivot points in step 1 (both are valid; they differ in the
    wrist roll step 3 needs, and one may hit the +-160 deg roll limit).
    """
    up = np.array([0.0, 0.0, 1.0])
    _, q = reader.tcp_pose_w()
    R = geo.quat_to_matrix([float(x) for x in q])  # columns: gripper x, y, z in the world
    radial = _unit([float(tcp_xy[0]), float(tcp_xy[1]), 0.0])
    tangent = tangent_sign * np.cross(up, radial)
    cap_sign = 1.0 if float(np.dot(R[:, 1], reader.object_state(held).axis_world)) >= 0 else -1.0  # cap along +y or -y
    # 1. roll about z: y -> tangent (projected perpendicular to z, which lies in the radial plane)
    z1 = R[:, 2]
    y1 = _perp(tangent, z1)
    q1 = geo.matrix_to_quat(np.column_stack([np.cross(y1, z1), y1, z1]))
    # 2. pitch about y: tool axis (-z) -> horizontal, pointing away from the base
    sign = -1.0 if TOOL_AXIS.startswith("-") else 1.0
    z2 = _perp(sign * radial, y1)
    q2 = geo.matrix_to_quat(np.column_stack([np.cross(y1, z2), y1, z2]))
    # 3. roll about z: y -> up with the cap on top
    y3 = _perp(cap_sign * up, z2)
    q3 = geo.matrix_to_quat(np.column_stack([np.cross(y3, z2), y3, z2]))
    return [q1, q2, q3]


def _solve_same_branch(reader: SceneReader, tcp_p, quat, q_seed=None) -> dict[str, Any]:
    """Global IK for a TCP pose with a strong continuity cost towards the current joints (or
    ``q_seed``). Used for the pitch step of the stand-up: every pitch joint's axis is parallel to the
    pivot there, so whichever elbow branch the solve lands on, the joint-space path rotates the
    gripper about the pivot only. (Seeding from the current posture alone was tried and failed with
    a 96 deg residual when the roll step had left the arm elbow-down, 2026-11-30.)"""
    from .scene_state import TCP_OFFSET_LOCAL

    quat = geo.quat_normalize(quat)
    link_p = np.asarray(tcp_p, dtype=float) - geo.quat_rotate(quat, TCP_OFFSET_LOCAL)
    q_now = reader.joints().detach().cpu().numpy().astype(float) if q_seed is None else np.asarray(q_seed, dtype=float)
    from .kinematics import branch_seeds

    return reader.kin.solve(link_p, quat, q_now, seeds=branch_seeds(link_p, q_now), continuity_weight=0.3)


def _move_same_branch(reader: SceneReader, ik: mo.IKSolver, tcp_p, quat, duration_s: float = 2.0, max_pos_err_m: float = 0.03, max_rot_err_deg: float = 20.0) -> mo.Motion:
    """Joint-space move to the same-branch solution for a TCP pose, then servo out the residual."""
    sol = _solve_same_branch(reader, tcp_p, quat)
    plan = {"planned": True, "plan_position_error_m": sol["position_error_m"], "plan_orientation_error_deg": sol["orientation_error_deg"], "plan_joints_deg": [round(math.degrees(float(x))) for x in sol["q"]]}
    if sol["position_error_m"] > max_pos_err_m or sol["orientation_error_deg"] > max_rot_err_deg:
        return {**plan, "converged": False, "reachable": False, "steps": 0}
    q_goal = reader.last_targets.detach().cpu().numpy().copy()
    q_goal[:5] = sol["q"]
    log_joint = yield from mo.move_joints(reader, q_goal, duration_s=duration_s, settle_s=0.2)
    res = yield from mo.move_ee(reader, ik, tcp_p, quat, timeout_s=2.0, pos_tol_m=0.012, axis_tol_deg=6.0, path_speed_mps=UPRIGHT_SPEED_MPS)
    return {**plan, "reachable": True, "joint_move": {k: log_joint.get(k) for k in ("reached", "max_arm_error_rad")}, **res}


def _roll_only(reader: SceneReader, quat, q_from=None) -> tuple[float | None, float]:
    """Wrist_Roll angle (rad) that turns the gripper to ``quat`` from the current (or ``q_from``)
    posture with the other joints held, and the orientation error (deg) that leaves. None when the
    roll would leave its joint limits. The roll joint is the gripper's z axis, so a target that
    differs only by a rotation about the tool axis is reached by this one joint -- the global solver
    was not trusted with it (seeded from the current posture it still jumped to the other elbow
    branch for a 77 deg roll, 2026-11-29)."""
    q = reader.joints().detach().cpu().numpy().astype(float)[:5] if q_from is None else np.asarray(q_from, dtype=float)[:5].copy()
    lo, hi = geo.joint_limits_rad()
    _, R_now = reader.kin.fk(q)
    R_goal = geo.quat_to_matrix(geo.quat_normalize(quat))
    # rotation from now to goal expressed in the gripper frame; its z component is the roll
    R_delta = R_now.T @ R_goal
    alpha = math.atan2(R_delta[1, 0], R_delta[0, 0])
    best = None
    for d in (alpha, -alpha):
        qt = q.copy()
        qt[4] += d
        if not (lo[4] <= qt[4] <= hi[4]):
            continue
        _, R = reader.kin.fk(qt)
        err = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R.T @ R_goal) - 1.0) / 2.0))))
        if best is None or err < best[1]:
            best = (float(qt[4]), err)
    return best if best is not None else (None, 180.0)


def _move_roll_only(reader: SceneReader, ik: mo.IKSolver, tcp_p, quat, duration_s: float = 2.0) -> mo.Motion:
    """Turn the wrist roll alone to ``quat`` (joint space), then servo the TCP back onto ``tcp_p``
    (the fingertips sit 1.4 cm off the roll axis, so the roll moves them by up to 2 cm)."""
    roll, err = _roll_only(reader, quat)
    if roll is None or err > 20.0:
        return {"planned": True, "reachable": False, "plan_orientation_error_deg": err, "converged": False, "steps": 0}
    q_goal = reader.last_targets.detach().cpu().numpy().copy()
    q_goal[4] = roll
    log_joint = yield from mo.move_joints(reader, q_goal, duration_s=duration_s, settle_s=0.2)
    res = yield from mo.move_ee(reader, ik, tcp_p, quat, timeout_s=2.0, pos_tol_m=0.012, axis_tol_deg=6.0, path_speed_mps=UPRIGHT_SPEED_MPS)
    return {"planned": True, "reachable": True, "plan_orientation_error_deg": err, "joint_move": {k: log_joint.get(k) for k in ("reached", "max_arm_error_rad")}, **res}


def _pitched_about_hinge(q, pitch_deg: float) -> np.ndarray:
    """``q`` rotated about the gripper's own x axis (the hinge through the fingertips) so that the
    tool axis points ``pitch_deg`` further DOWN (negative: up). A vial held along the pivot leans by
    the same angle, its top moving away from the base for a positive pitch."""
    R = geo.quat_to_matrix(geo.quat_normalize(q))
    cands = []
    for sgn in (1.0, -1.0):
        qq = geo.quat_normalize(geo.quat_mul(geo.quat_from_axis_angle(R[:, 0], sgn * math.radians(abs(pitch_deg))), q))
        cands.append((float(geo.quat_rotate(qq, mo._tool_local_axis())[2]), sgn))
    down_sgn = min(cands)[1]
    sgn = down_sgn if pitch_deg >= 0 else -down_sgn
    return geo.quat_normalize(geo.quat_mul(geo.quat_from_axis_angle(R[:, 0], sgn * math.radians(abs(pitch_deg))), q))


def _lean_for_slot(snap, slot_w) -> float:
    """Signed lean (deg) for a slot: outwards (tool pitched down) in the far row, inwards in the near."""
    centre = np.mean(np.asarray(snap.rack_slots_world)[:, :2], axis=0)
    outward = np.linalg.norm(np.asarray(slot_w)[:2]) >= np.linalg.norm(centre)
    return LEAN_DEG if outward else -LEAN_DEG


def _best_slot(reader: SceneReader, snap, free: list[int]) -> tuple[int, dict[str, Any]]:
    """The free slot whose insert posture has the largest margin from the joint limits (the pose
    must also be reachable: residual under 1 cm / 10 deg, else the slot scores last)."""
    from .kinematics import branch_seeds
    from .scene_state import TCP_OFFSET_LOCAL

    lo, hi = geo.joint_limits_rad()
    q_now = reader.joints().detach().cpu().numpy().astype(float)
    scores: dict[int, Any] = {}
    for i in free:
        slot_w = np.asarray(snap.rack_slots_world[i])
        tcp_p, q = geo.slot_place_pose(slot_w, -INSERT_DEPTH_M, TOOL_AXIS)  # TCP with the vial bottom on the plate
        tcp_p = tcp_p + np.array([0.0, 0.0, 0.03])  # the cap-side pinch puts the TCP ~3 cm above the vial centre
        if LEAN_DEG:
            q = _pitched_about_hinge(q, _lean_for_slot(snap, slot_w))
        link_p = tcp_p - geo.quat_rotate(q, TCP_OFFSET_LOCAL)
        sol = reader.kin.solve(link_p, q, q_now, seeds=branch_seeds(link_p, q_now))
        qs = np.asarray(sol["q"])[:4]
        margin = float(np.min(np.minimum(qs - lo[:4], hi[:4] - qs)))  # pan, lift, elbow, wrist
        reachable = sol["position_error_m"] < 0.01 and sol["orientation_error_deg"] < 10.0
        scores[i] = {"margin_deg": round(math.degrees(margin), 1), "residual": [round(sol["position_error_m"], 3), round(sol["orientation_error_deg"], 1)], "reachable": reachable, "joints_deg": [round(math.degrees(float(x))) for x in sol["q"]]}
    # Nearest slot among those with room to move (margin >= SLOT_MIN_MARGIN_DEG); the farthest slot
    # had the best margin but at radius 0.28 m the arm sagged 2.5 cm below its target and released
    # the vial 2.3 cm above the plate (2026-11-30).
    def key(i):
        ok = SLOT_MIN_MARGIN_DEG <= 0 or (scores[i]["reachable"] and scores[i]["margin_deg"] >= SLOT_MIN_MARGIN_DEG)
        return (ok, -float(np.linalg.norm(np.asarray(snap.rack_slots_world[i])[:2])) if ok else scores[i]["margin_deg"])
    best = max(free, key=key)
    return best, scores


def _hold_orientation(reader: SceneReader, held: str, cap_up: bool) -> tuple[np.ndarray, list[float]]:
    """Orientation that holds the vial vertical with its cap (local +z) up or down.

    Cap-up is a single rotation (the cap axis to +z); which way the tool ends up pointing follows
    from how the vial sits in the jaw -- cap leaning towards the gripper body gives tool-down (the
    posture the arm can hold over the rack), towards the fingertips gives tool-up. The off-centre
    grasp makes the vial hang cap-up, which gives the former. Cap-down (after the wrist roll) picks
    the branch whose tool points forward-down.
    """
    v = reader.object_state(held)
    tcp, ee_q = reader.tcp_pose_w()
    ee_q = [float(x) for x in ee_q]
    if cap_up:
        q = geo.upright_hold_orientation(ee_q, v.axis_world, down=False, keep_end=True)
    else:
        q = geo.upright_hold_orientation(ee_q, v.axis_world, down=True, prefer_tool_dir=_radial_pitched(tcp[:2], 35.0), tool_axis=TOOL_AXIS)
    return q, [round(float(x), 3) for x in geo.quat_to_matrix(ee_q).T @ np.asarray(v.axis_world)]


def place_in_rack(reader: SceneReader, ik: mo.IKSolver, slot: int | None = None, clearance_m: float = 0.02, cap_up: bool = True) -> mo.Motion:
    """Stand the held vial up (cap up by default), carry it over a rack slot, lower it in, release
    and retreat.

    Success: after release the vial stands in the rack -- within 15 deg of vertical AND seated (its
    lower end 4 cm or more down the hole) -- and the jaw is no longer touching it.

    Posture: how the vial sits in the jaw decides which way the tool must point to hold it vertical
    cap-up -- cap leaning towards the fingertips needs the tool UP by that angle (wrist below the
    fingers; from the 35 deg grasp that was 31 deg and Wrist_Pitch pinned at -95 over the near slots),
    cap along the pivot needs the tool horizontal. pick_vial's regrip on the mat leaves the vial 5-15
    deg off the pivot, so the hold is tool-up 5-15 deg, which the arm holds anywhere over the rack
    (6/7 standing, 2026-10-07). ``cap_up=False`` is the older cap-down hold: a 180 deg wrist roll and
    the tool forward-down; it stands the vial reliably but inverted, and the cap wedges in the hole.
    """
    held = None
    for n in reader.vials:
        st = reader.object_state(n)
        if n in reader.contact_vials() and st.centre[2] > 0.055:
            held = n
            break
    if held is None:
        return {"success": False, "reason": "no vial is held (contact + lifted)"}
    snap = reader.snapshot(0)
    if not snap.rack_slots_world:
        return {"success": False, "reason": "no rack slots known"}
    if slot is None:
        free = [i for i, f in enumerate(snap.rack_slots_free) if f]
        if not free:
            return {"success": False, "reason": "no free slot"}
        # The slot whose hold posture (tool horizontal, pivot up, vial bottom on the plate) keeps the
        # arm furthest from its joint limits. "Nearest to the base" was used before: over the near slot
        # (radius 0.20 m) the arm is folded with Wrist_Pitch at its -95 deg limit and Elbow at 81 of
        # 90, and it cannot move the fingers 1 cm sideways to let go cleanly (2026-11-30).
        slot, log_slots = _best_slot(reader, snap, free)
    else:
        log_slots = None
    if not (0 <= slot < len(snap.rack_slots_world)):
        return {"success": False, "reason": f"slot {slot} out of range 0..{len(snap.rack_slots_world) - 1}"}
    slot_w = np.asarray(snap.rack_slots_world[slot])
    log: dict[str, Any] = {"vial": held, "slot": slot, "slot_world": slot_w.tolist(), "slot_choice": log_slots}
    hang = geo.VIAL_LENGTH_M / 2  # the vial's lower end is half a length below the TCP when it hangs vertical

    def vial_now():
        v = reader.object_state(held)
        return v, float(np.linalg.norm(np.asarray(v.centre[:2]) - slot_w[:2]))

    def in_hand(tag: str) -> None:
        # Where the vial sits relative to the fingertips (gripper frame, metres) and its axis there:
        # the diagnostics that showed the vial sliding 4 cm along its axis during the roll (2026-10-07).
        v = reader.object_state(held)
        tcp, ee_q = reader.tcp_pose_w()
        rot = geo.quat_to_matrix([float(x) for x in ee_q]).T
        log[f"hand_{tag}"] = {"centre_rel_tcp": [round(float(x), 3) for x in rot @ (np.asarray(v.centre) - tcp)],
                             "axis": [round(float(x), 2) for x in rot @ np.asarray(v.axis_world)], "tilt_deg": v.tilt_deg}

    in_hand("start")

    if not cap_up:
        # Cap-down hold: roll the wrist 180 deg about the tool axis (joint space, within Wrist_Roll's
        # +-160 deg) with the vial lifted; it swings its ends around the fingertips, nothing else moves.
        # The cap then hangs 24 deg from vertical and a small pitch finishes it, tool forward-down.
        lo, hi = geo.joint_limits_rad()
        q_t = reader.last_targets.detach().cpu().numpy().copy()
        roll_goal = next((q_t[4] + d for d in (math.pi, -math.pi) if lo[4] <= q_t[4] + d <= hi[4]), None)
        if roll_goal is None:
            return {"success": False, "reason": f"wrist roll {math.degrees(q_t[4]):.0f} deg: no 180 deg turn within limits; still held", **log}
        q_t[4] = roll_goal
        log["roll"] = yield from mo.move_joints(reader, q_t, duration_s=4.0)
        v, _ = vial_now()
        log["axis_after_roll"] = [round(float(x), 3) for x in v.axis_world]
        in_hand("roll")
        if held not in reader.contact_vials() or v.centre[2] < 0.055:
            return {"success": False, "reason": "vial slipped out during the wrist roll", **log}

    # 1. rise in place with the vial turning the rest of the way to vertical, 2. pan to the slot's
    #    azimuth, 3. carry in-plane, 4. lower until the vial's bottom is 2 cm into the slot, 5. release
    #    only if the vial is vertical and over the slot, 6. retreat.
    log["cap_up"] = cap_up
    _, log["axis_in_gripper"] = _hold_orientation(reader, held, cap_up)
    carry_p = slot_w + np.array([0.0, 0.0, hang + clearance_m + 0.02])  # vial bottom 4 cm above the slot entry
    # Carry first, reorient last. The grasp happens at the edge of reach (vials at x 0.2-0.3), and
    # asking the IK there for the 60-80 deg reorientation that stands the vial up folds the arm
    # (measured 2026-11-27 on Isaac Lab 3.0 / Newton: rise ended 18 cm short, 78 deg off, joints
    # [10, 81, -90, 75]). So: rise and carry with the grasp orientation kept, pan, and only over the
    # slot -- 0.24-0.32 m from the base, where the arm has slack -- turn the vial vertical.
    # With the cap-side grasp the vial already hangs 35-45 deg from vertical in the jaw, so stand it
    # up FIRST, in place, right after the lift: the hold orientation is derived from how the vial sits
    # in the jaw, and the planner solves the whole posture before moving. Carrying a hanging vial
    # (tilt 37 -> 17 deg during the rise) swung it against the jaw and it fell during the carry
    # (2026-11-28, 4 of 4). Then carry it upright: a vertical vial is the stablest thing to carry.
    tcp_now, grasp_q = reader.tcp_pose_w()
    _, log["axis_in_gripper_at_lift"] = _hold_orientation(reader, held, cap_up)
    up_p = np.array([tcp_now[0], tcp_now[1], carry_p[2]])
    # Stand the vial up with rotations about the tool axis and the pivot only (see _upright_waypoints):
    # a slerp towards the hold orientation -- even in 15 deg stages -- rotates about the hinge through
    # the fingertips and the vial slides out (7 of 16 lifts, 2026-11-29). Of the two mirror-image
    # sequences take the one whose final roll the wrist can reach.
    if cap_up:
        cands = []
        q_now5 = reader.joints().detach().cpu().numpy().astype(float)[:5]
        for ts in (1.0, -1.0):
            wps = _upright_waypoints(reader, held, tcp_now[:2], ts)
            roll1, err1 = _roll_only(reader, wps[0], q_now5)
            if roll1 is None:
                continue
            q1 = q_now5.copy()
            q1[4] = roll1
            sol2 = _solve_same_branch(reader, up_p, wps[1], q1)
            roll3, err3 = _roll_only(reader, wps[2], sol2["q"])
            if roll3 is None:
                continue
            errs = [(0.0, err1), (sol2["position_error_m"], sol2["orientation_error_deg"]), (0.0, err3)]
            cands.append((max(e[1] for e in errs) + 100.0 * max(e[0] for e in errs), ts, wps, errs, [round(math.degrees(x)) for x in (roll1, roll3)]))
        if not cands:
            return {"success": False, "reason": "no hinge-free stand-up within the wrist roll limits; still held", **log}
        cands.sort(key=lambda c: c[0])
        _, tangent_sign, waypoints, errs, rolls = cands[0]
        log["upright_plan"] = {"tangent_sign": tangent_sign, "residuals": [[round(e[0], 3), round(e[1], 1)] for e in errs], "rolls_deg": rolls}
        for k, (name, wq) in enumerate(zip(("roll", "pitch", "roll_up"), waypoints)):
            if name == "pitch":
                # The arm's pitch IS the rotation about the (now tangential) pivot: after the roll the
                # three pitch joints' parallel axes lie along y, so a joint-space move to the same-branch
                # solution turns the gripper about y and nothing else. The local servo was tried here
                # and folded the arm into the floor for the right-hand vial (2026-11-30, residual 16 cm
                # / 75 deg, 3 of 3): a 90 deg pitch is not a short path for it.
                log[f"upright_{name}"] = yield from _move_same_branch(reader, ik, up_p, wq)
            else:
                tcp_here, _ = reader.tcp_pose_w()
                log[f"upright_{name}"] = yield from _move_roll_only(reader, ik, np.asarray(tcp_here, dtype=float), wq)
            yield from mo.hold(reader, int(0.3 * mo.STEP_HZ))
            v_now = reader.object_state(held)
            log[f"upright_{name}_tilt_after"] = v_now.tilt_deg
            if held not in reader.contact_vials() or v_now.centre[2] < 0.055:
                in_hand(f"upright_{name}")
                return {"success": False, "reason": f"vial lost while standing it up after the lift (step {k} {name})", **log}
            if not log[f"upright_{name}"].get("reachable", True):
                return {"success": False, "reason": f"stand-up step {k} {name} unreachable (orientation residual {log[f'upright_{name}'].get('plan_orientation_error_deg', 0):.0f} deg); still held", **log}
    in_hand("upright_at_lift")
    # Pan no faster than PAN_DEG_PER_S: the right-hand vial swings 60+ deg to the rack, and at the
    # default 1.5 s the upright vial was lost during the carry that followed (2 of 18, 2026-11-30).
    tcp_xy, _ = reader.tcp_pose_w()
    d_az = abs(math.degrees(math.atan2(slot_w[1], slot_w[0]) - math.atan2(float(tcp_xy[1]), float(tcp_xy[0]))))
    log["pan"] = yield from mo.pan_to_azimuth(reader, slot_w[:2], duration_s=max(1.5, d_az / PAN_DEG_PER_S))
    _, keep_q = reader.tcp_pose_w()
    log["carry"] = yield from mo.move_ee_planned(reader, ik, carry_p, np.asarray(keep_q, dtype=float), duration_s=2.5, max_pos_err_m=0.03, max_rot_err_deg=25.0, settle_timeout_s=3.0, pos_tol_m=0.01, axis_tol_deg=15.0, path_speed_mps=0.06)
    in_hand("carry")
    if held not in reader.contact_vials():
        return {"success": False, "reason": "vial lost during the carry", **log}
    # Now stand the vial up over the slot. The hold orientation is derived from how the vial actually
    # sits in the jaw (ground truth), so a vial that slipped during the carry is still turned correctly.
    place_q, log["axis_in_gripper_over_slot"] = _hold_orientation(reader, held, cap_up)
    log["place_tool_axis"] = [round(float(x), 2) for x in geo.quat_rotate(place_q, mo._tool_local_axis())]
    log["upright"] = yield from mo.move_ee_planned(reader, ik, carry_p, place_q, duration_s=2.5, max_pos_err_m=0.03, max_rot_err_deg=20.0, settle_timeout_s=3.0, pos_tol_m=0.01, axis_tol_deg=8.0, path_speed_mps=0.06)
    in_hand("upright")
    if not log["upright"].get("reachable", True):
        return {"success": False, "reason": "no posture holds the vial upright over this slot (planned residual %.1f cm, %.0f deg); still held -- try another slot" % (log["upright"]["plan_position_error_m"] * 100, log["upright"]["plan_orientation_error_deg"]), **log}
    v, _ = vial_now()
    log["tilt_before_lower_deg"] = v.tilt_deg
    if v.tilt_deg > 2 * RELEASE_MAX_TILT_DEG:
        return {"success": False, "reason": f"vial {v.tilt_deg:.0f} deg from vertical over the slot (axis {np.round(v.axis_world, 2).tolist()}); still held", **log}
    # The vial's centre is not exactly at the TCP (the grasp is a centimetre or so off), so aim with
    # the VIAL: measure its centre from ground truth and shift the TCP by the residual, twice at most.
    aim_p = carry_p.copy()
    for k in range(2):
        v, off = vial_now()
        log[f"aim_{k}_offset_m"] = off
        if off < 0.005:
            break
        aim_p = aim_p + np.array([slot_w[0] - v.centre[0], slot_w[1] - v.centre[1], 0.0])
        log[f"aim_{k}"] = yield from mo.move_ee(reader, ik, aim_p, place_q, timeout_s=4.0, pos_tol_m=0.004, axis_tol_deg=8.0)
    # Descend in two stages. A single 7 cm descent drifted 2-3 cm sideways at this reach and the
    # vial's bottom caught the rim, which rotated the vial 20-30 deg in the jaw before the release gate
    # could see it (measured 2026-10-07, in-hand axis [0, .86, -.5] -> [0, 1, 0]). So: stop with the
    # bottom 1.5 cm above the entry, re-aim on the vial's measured centre, then insert 2.5 cm slowly
    # while aiming again. Targets are derived from the VIAL's measured centre, not the TCP geometry.
    def descend_vial_to(bottom_z: float, label: str, speed: float, tol: float) -> mo.Motion:
        nonlocal aim_p
        v, _ = vial_now()
        dz = (bottom_z + hang) - v.centre[2]
        aim_p = aim_p + np.array([0.0, 0.0, dz])
        log[label] = yield from mo.move_ee(reader, ik, aim_p, place_q, timeout_s=5.0, pos_tol_m=tol, axis_tol_deg=6.0, path_speed_mps=speed)
        for k in range(3):
            v, off = vial_now()
            log[f"{label}_aim_{k}_offset_m"] = off
            if off < 0.004:
                break
            aim_p = aim_p + np.array([slot_w[0] - v.centre[0], slot_w[1] - v.centre[1], 0.0])
            log[f"{label}_aim_{k}"] = yield from mo.move_ee(reader, ik, aim_p, place_q, timeout_s=3.0, pos_tol_m=0.003, axis_tol_deg=6.0, path_speed_mps=0.04)

    if cap_up and LEAN_DEG:
        # Lean the held vial towards the rail it will rest on (see LEAN_DEG) before lowering it.
        log["lean_deg"] = _lean_for_slot(snap, slot_w)
        place_q = _pitched_about_hinge(place_q, log["lean_deg"])
        log["lean"] = yield from mo.move_ee(reader, ik, aim_p, place_q, timeout_s=3.0, pos_tol_m=0.008, axis_tol_deg=6.0, path_speed_mps=0.04)
        v, _ = vial_now()
        in_hand("lean")
        log["tilt_leaning_deg"] = v.tilt_deg
        if held not in reader.contact_vials() or v.centre[2] < 0.055:
            return {"success": False, "reason": "vial lost while leaning it over the slot", **log}
    yield from descend_vial_to(slot_w[2] + 0.015, "lower", 0.08, 0.005)
    v, off = vial_now()
    log["tilt_above_entry_deg"] = v.tilt_deg
    if v.tilt_deg > RELEASE_MAX_TILT_DEG or off > RELEASE_MAX_OFFSET_M:
        yield from mo.move_ee(reader, ik, carry_p, place_q, timeout_s=4.0, pos_tol_m=0.015, axis_tol_deg=20.0)
        why = f"{off * 100:.1f} cm off the slot" if off > RELEASE_MAX_OFFSET_M else f"{v.tilt_deg:.0f} deg from vertical"
        return {"success": False, "reason": f"vial {why} above the slot (arm reach); still held -- try a nearer slot", **log}
    # Insert depth. Cap-up (tool forward-up, gripper body 4.6 cm BELOW the fingertips): 2.5 cm, so the
    # body stays above the rack top; a vertical vial released there drops to the slot floor (measured
    # 2026-10-07: centre 0.098, tilt 2.4 deg). Cap-down (body above the fingertips): 6 cm, because the
    # cap wedges in the hole and the vial stops where it is let go (2.5 cm left it at 9-20 deg).
    yield from descend_vial_to(slot_w[2] - (INSERT_DEPTH_M if cap_up else 0.06), "insert", 0.03, 0.004)
    # (A final "straighten" servo here, re-deriving the hold orientation from the vial's measured axis,
    # was tried on 2026-11-27/28 and removed: with the vial half inserted the fresh orientation
    # differed from the one carried, the arm moved 5-13 cm and the vial was dropped or tipped.)
    lower_p = aim_p
    in_hand("lower")
    v, off = vial_now()
    log["vial_xy_offset_from_slot_m"] = off
    log["tilt_at_release_deg"] = v.tilt_deg
    if off > RELEASE_MAX_OFFSET_M or v.tilt_deg > RELEASE_MAX_TILT_DEG:
        # Releasing here lands the vial on the rim or the mat. Lift clear, keep it, report.
        yield from mo.move_ee(reader, ik, carry_p, place_q, timeout_s=4.0, pos_tol_m=0.015, axis_tol_deg=20.0)
        why = f"{off * 100:.1f} cm off the slot" if off > RELEASE_MAX_OFFSET_M else f"{v.tilt_deg:.0f} deg from vertical"
        return {"success": False, "reason": f"vial {why} after lowering (arm reach); still held -- try a nearer slot", **log}
    # Open slowly: a quick jaw swing flicks the standing vial over (the cage has no hole walls to catch it).
    # Open only as far as the pre-grasp opening: the tool is horizontal here with the fingers at the
    # height of the vial's upper body, so a 60 deg (10 cm) opening swings the jaw tip 7.7 cm sideways,
    # through the neighbouring slot and its vial.
    log["release"] = yield from mo.gripper(reader, math.radians(PREGRASP_OPEN_DEG), duration_s=2.0, settle_s=0.3)
    yield from mo.hold(reader, int(1.0 * mo.STEP_HZ), keep_pinch=False)
    v, _ = vial_now()
    log["tilt_after_release_deg"] = v.tilt_deg  # before the retreat: tells a flick on release from a knock on the way out
    # Leave without touching the vial. In the hold the vial rests against the FIXED finger (gripper
    # -x) and sits halfway up the fingers; rising straight away dragged it over (traced 2026-11-30:
    # 2 N on the finger during the rise, tilt 8 -> 20 deg, and the 30 deg orientation slack let the
    # fingers sweep). So: 1.2 cm away from the vial along -x, 6 cm back along the tool axis so the
    # fingertips pass the vial, then up -- orientation held throughout.
    _, q_rel = reader.tcp_pose_w()
    R_rel = geo.quat_to_matrix([float(x) for x in q_rel])
    clear_p = lower_p - 0.012 * R_rel[:, 0]
    log["clear"] = yield from mo.move_ee(reader, ik, clear_p, place_q, timeout_s=3.0, pos_tol_m=0.004, axis_tol_deg=6.0, path_speed_mps=0.03, keep_pinch=False)
    v, _ = vial_now()
    log["tilt_after_clear_deg"] = v.tilt_deg
    # Then straight up, orientation held: the fixed finger is now clear of the cap lip (1.5 mm) it
    # would otherwise catch on the way up. Backing out along the tool axis first was tried and knocked
    # the vial (2026-11-30: the 6 cm servo move wandered 2-3 cm at this reach).
    retreat_p = clear_p + np.array([0.0, 0.0, 0.08])
    log["retreat"] = yield from mo.move_ee(reader, ik, retreat_p, place_q, timeout_s=3.0, pos_tol_m=0.015, axis_tol_deg=8.0, path_speed_mps=0.06, keep_pinch=False)
    tcp_after, _ = reader.tcp_pose_w()
    if float(tcp_after[2] - lower_p[2]) < 0.03:
        # Over the near slot the arm is folded against its wrist and elbow limits and the servo
        # cannot rise. Pitch the shoulder back instead: all the pitch axes are parallel to the hinge,
        # so the fingers swing up and back without turning about the vial.
        q_t = reader.last_targets.detach().cpu().numpy().copy()
        q_t[1] -= math.radians(20.0)
        log["retreat_shoulder"] = yield from mo.move_joints(reader, q_t, duration_s=1.5, keep_pinch=False)
    yield from mo.hold(reader, int(0.7 * mo.STEP_HZ), keep_pinch=False)
    v, _ = vial_now()
    return {
        "success": bool(v.placed and held not in reader.contact_vials()),
        "placed": v.placed,
        "in_rack": v.in_rack,
        "seated": v.seated,
        "vertical": v.vertical,
        "tilt_deg": v.tilt_deg,
        "vial_centre": v.centre,
        "vial_speed_mps": v.speed_mps,
        **log,
    }


def describe_home_pitch(reader: SceneReader) -> str:
    a = reader.tool_axis_world()
    return f"{math.degrees(math.atan2(-a[2], math.hypot(a[0], a[1]))):+.0f}° below horizontal"
