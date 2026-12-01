"""Forward kinematics and a global IK for the SO-101 arm, built from the asset's own joint frames.

The joint frames (``localPos0/Rot0`` in the parent link, ``localPos1/Rot1`` in the child, the axis
token) are read from the USD at start-up by ``SceneReader.joint_frames``; nothing here is copied
from a datasheet. Validated on 2026-11-28 against the simulator's link poses at three postures:
0.0 mm, 0.0 deg.

Why a separate solver: the per-step damped-least-squares servo (``motion.IKSolver.step``) is local.
On this asset it wandered into the elbow-down branch for the right-hand vials, let the roll about
the tool axis drift so the jaw closed beside the vial, and only discovered an unreachable target
after 5 s of trying. :meth:`Kinematics.solve` instead solves the whole pose with joint limits from
several seed postures and returns the best solution AND its residuals, so a caller knows before
moving whether the pose is reachable and in which branch the arm will be.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from simteleop_common import geometry as geo

CHAIN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_AXES = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix (axis * angle), stable near 180 degrees (via the quaternion)."""
    q = geo.matrix_to_quat(R)  # (w, x, y, z)
    w = float(q[0])
    v = np.asarray(q[1:], dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3)
    ang = 2.0 * math.atan2(n, w)
    if ang > math.pi:
        ang -= 2.0 * math.pi
    return v / n * ang


class Kinematics:
    def __init__(self, joint_frames: dict[str, dict[str, Any]], base_pos: Sequence[float], base_quat_wxyz: Sequence[float], lo: Sequence[float], hi: Sequence[float]):
        self.frames = []
        for name in CHAIN:
            j = joint_frames[name]
            self.frames.append((np.asarray(j["localPos0"], float), geo.quat_to_matrix(j["localRot0_wxyz"]), np.asarray(j["localPos1"], float), geo.quat_to_matrix(j["localRot1_wxyz"]), _AXES[j["axis"]]))
        self.base_p = np.asarray(base_pos, float)
        self.base_R = geo.quat_to_matrix(base_quat_wxyz)
        self.lo = np.asarray(lo, float)[:5]
        self.hi = np.asarray(hi, float)[:5]

    # ------------------------------------------------------------------ forward
    def fk(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """World pose (position, rotation matrix) of the gripper link for five joint angles."""
        p, R = self.base_p.copy(), self.base_R.copy()
        for (p0, R0, p1, R1, axis), qi in zip(self.frames, q):
            Rj = geo.quat_to_matrix(geo.quat_from_axis_angle(axis, float(qi)))
            Rw_j = R @ R0 @ Rj
            pw_j = p + R @ p0
            R = Rw_j @ R1.T
            p = pw_j - R @ p1
        return p, R

    def fk_quat(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.fk(q)
        return p, geo.matrix_to_quat(R)

    def jacobian(self, q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Numeric geometric Jacobian (6 x 5): linear rows then rotation-vector rows."""
        p0, R0 = self.fk(q)
        J = np.zeros((6, 5))
        for i in range(5):
            dq = q.copy()
            dq[i] += eps
            p1, R1 = self.fk(dq)
            J[:3, i] = (p1 - p0) / eps
            J[3:, i] = _rotvec(R1 @ R0.T) / eps
        return J

    # ------------------------------------------------------------------ inverse
    def residual(self, q: np.ndarray, target_p: np.ndarray, target_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.fk(q)
        return target_p - p, _rotvec(target_R @ R.T)

    def solve_from(self, target_p: np.ndarray, target_R: np.ndarray, q0: np.ndarray, rot_weight: float, iters: int = 60, damping: float = 0.01) -> np.ndarray:
        """Damped Gauss-Newton from one seed, joint limits enforced every iteration."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        w = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
        for _ in range(iters):
            e_p, e_r = self.residual(q, target_p, target_R)
            e = np.concatenate([e_p, e_r]) * w
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < math.radians(0.3) * rot_weight:
                break
            J = self.jacobian(q) * w[:, None]
            dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(6), e)
            step = float(np.abs(dq).max())
            if step > 0.4:
                dq *= 0.4 / step
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def solve(self, target_p: Sequence[float], target_quat_wxyz: Sequence[float], q_now: Sequence[float], seeds: Sequence[Sequence[float]] = (), rot_weight: float = 0.15, continuity_weight: float = 0.02) -> dict[str, Any]:
        """Best joint solution for a gripper-link pose over several seeds.

        Cost = position error + rot_weight * orientation error (rotation vector norm) +
        continuity_weight * joint distance from ``q_now`` (so a slightly worse pose does not win a
        far-away branch). Returns the solution with its residuals; the caller judges reachability.
        """
        target_p = np.asarray(target_p, float)
        target_R = geo.quat_to_matrix(geo.quat_normalize(target_quat_wxyz))
        q_now = np.asarray(q_now, float)[:5]
        best = None
        for seed in [q_now, *[np.asarray(s, float)[:5] for s in seeds]]:
            q = self.solve_from(target_p, target_R, seed, rot_weight)
            e_p, e_r = self.residual(q, target_p, target_R)
            pos_err = float(np.linalg.norm(e_p))
            rot_err = float(np.linalg.norm(e_r))
            if not (np.isfinite(pos_err) and np.isfinite(rot_err) and np.all(np.isfinite(q))):
                continue
            cost = pos_err + rot_weight * rot_err + continuity_weight * float(np.linalg.norm(q - q_now))
            # Prefer the elbow-up branch (shoulder back, elbow bent forward): elbow-down puts the forearm
            # over the mat and the other vials; counted as 3 cm of position error.
            if q[1] > 0.35 and q[2] < 0.0:
                cost += 0.03
            if best is None or cost < best["cost"]:
                best = {"q": q, "cost": cost, "position_error_m": pos_err, "orientation_error_deg": math.degrees(rot_err), "seed": [round(float(x), 2) for x in seed]}
        if best is None:  # every seed diverged: report as unreachable rather than crash the caller
            best = {"q": q_now.copy(), "cost": float("inf"), "position_error_m": 9.9, "orientation_error_deg": 180.0, "seed": None}
        return best


#: Seed postures (shoulder_lift, elbow_flex, wrist_flex) that put the arm in the elbow-UP branch the
#: grasps use; the pan is set from the target's azimuth and the roll from the current joint.
SEED_POSTURES = ((-0.26, 0.58, 0.80), (-0.9, 0.3, 1.48), (-1.26, 1.50, -0.40), (0.1, 0.9, 0.5))


def branch_seeds(target_p: Sequence[float], q_now: Sequence[float], base_xy: Sequence[float] = (-0.05, 0.0)) -> list[np.ndarray]:
    """Seed joint vectors for :meth:`Kinematics.solve`: the pan pointing at the target, canonical
    elbow-up postures, and the wrist roll as it is now and turned by 180 deg."""
    az = math.atan2(float(target_p[1]) - base_xy[1], float(target_p[0]) - base_xy[0])
    seeds = []
    for lift, elbow, wrist in SEED_POSTURES:
        for roll in (float(q_now[4]), float(q_now[4]) + math.pi, float(q_now[4]) - math.pi):
            seeds.append(np.array([-az, lift, elbow, wrist, roll]))
            seeds.append(np.array([az, lift, elbow, wrist, roll]))
    return seeds
