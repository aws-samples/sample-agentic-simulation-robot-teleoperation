"""Ground truth from the running Isaac Lab environment, as plain Python for the wire.

The agent never sees a tensor. Everything it reasons about — joint angles, the gripper pose, where
each vial and the rack are, whether the jaw is touching a vial — comes through :func:`snapshot`,
which reads the simulator's own state, not a camera. Cameras are for the agent's eyes; verdicts
come from here.

This is the only module that touches Isaac Lab objects. Two Isaac Lab 3.0 facts are absorbed here
and nowhere else: asset data are Warp arrays read through ``.torch``, and quaternions are
``(x, y, z, w)`` -- the wire protocol and ``simteleop_common.geometry`` stay ``(w, x, y, z)``.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from simteleop_common import geometry as geo
from simteleop_common.protocol import JOINT_NAMES

VIALS = ("vial_1", "vial_2", "vial_3")
RACK = "rack"
EE_BODY = "gripper"
JAW_BODY = "moving_jaw_so101_v1"
CONTACT_SENSOR = "contact_grasp"
#: Which gripper-local axis the fingers point along. "-z" was measured on the workshop asset; the
#: Isaac Lab 3.0 ``so101`` asset is checked at start-up: the server prints the measured world
#: direction and the fingertip extents so a wrong guess is visible in the log and can be overridden
#: with SIMTELEOP_TOOL_AXIS.
TOOL_AXIS = os.environ.get("SIMTELEOP_TOOL_AXIS", "-z")
#: Tool centre point (between the fingertips) in the gripper body frame, metres. From the link mesh
#: extents reported by the `bodies` op on the workshop asset (2026-09-29): the fixed finger reaches
#: z = -0.104 along the tool axis; the jaw pivots at (0.020, 0.019, -0.023) and is 0.082 long, so its
#: closed tip is near (0.02, 0.02, -0.10). On the Isaac Lab 3.0 ``so101`` asset the fingertips were
#: measured (2026-11-29, FIXED_TIP_LOCAL / JAW_TIP_LOCAL below) at x = -0.013 and +0.013, y = 0, z =
#: -0.0995, so the pinch point is on the gripper's z axis and this value puts the fixed finger
#: 2.3 cm from a vial's axis (0.85 cm clear of its side) with the jaw rolling the vial into it.
#: Moving it to (0, 0, -0.09) was tried 2026-11-30 and lost 5 of 18 picks (the far-right vial's
#: descent ended 11 cm off in the other branch; every depth and reach was tuned against this value),
#: so it stays. Override with SIMTELEOP_TCP_OFFSET="x,y,z".
TCP_OFFSET_LOCAL = np.array([float(v) for v in os.environ.get("SIMTELEOP_TCP_OFFSET", "0.01,0.01,-0.09").split(",")])


@dataclass
class ObjectState:
    name: str
    position: list[float]
    quaternion: list[float]
    axis_world: list[float]
    centre: list[float]
    vertical: bool
    in_rack: bool
    speed_mps: float
    tilt_deg: float = 90.0
    #: Standing on the slot floor (centre well below the entry), not leaning on the rim.
    seated: bool = False
    #: The placement verdict: vertical AND seated.
    placed: bool = False


@dataclass
class Snapshot:
    step: int
    sim_time_s: float
    joints_rad: list[float]
    joints_lerobot: list[float]
    joint_targets_rad: list[float]
    ee_position: list[float]
    ee_quaternion: list[float]
    tcp_position: list[float]
    tool_axis_world: list[float]
    jaw_opening_rad: float
    contact_vials: list[str]
    grasped_vial: str | None
    vials: list[ObjectState]
    rack_position: list[float]
    rack_quaternion: list[float]
    rack_slots_world: list[list[float]]
    rack_slots_free: list[bool]
    recording: dict[str, Any] = field(default_factory=dict)
    task: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _t(x) -> torch.Tensor:
    """A torch view of an Isaac Lab 3.0 data field (a Warp array with ``.torch``) or a plain tensor."""
    return x.torch if hasattr(x, "torch") else x


def _f(t) -> list[float]:
    return [float(x) for x in _t(t).detach().cpu().flatten().tolist()]


def _wxyz(q) -> torch.Tensor:
    """Isaac Lab 3.0 ``(x, y, z, w)`` -> the wire's ``(w, x, y, z)``."""
    q = _t(q)
    return q[..., [3, 0, 1, 2]]


def _stage():
    """The USD stage of the running simulation (kit-less: no omni.usd)."""
    import isaaclab.sim as sim_utils

    return sim_utils.SimulationContext.instance().stage


def _env0(prim_path: str) -> str:
    """A cfg prim path (``{ENV_REGEX_NS}``, ``env_.*`` or Isaac Lab 3.0's ``env_[^/]+``) for env_0."""
    import re

    return re.sub(r"env_(\[\^/\]\+|\.\*|[^/]+)", "env_0", prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0"))


class SceneReader:
    """Resolves entity handles once and produces snapshots on demand."""

    def __init__(self, env, task_id: str):
        self.env = env.unwrapped
        self.scene = self.env.scene
        self.task_id = task_id
        self.robot = self.scene["robot"]
        self.joint_ids = [self.robot.joint_names.index(n) for n in JOINT_NAMES]
        self.ee_idx = self.robot.body_names.index(EE_BODY)
        self.vials = {n: self.scene[n] for n in VIALS if n in self.scene.keys()}
        self.rack = self.scene[RACK] if RACK in self.scene.keys() else None
        self.contact = self.scene[CONTACT_SENSOR] if CONTACT_SENSOR in self.scene.keys() else None
        self.slots_local = self._read_slots_local()
        self.last_targets = torch.zeros(len(JOINT_NAMES), device=self.env.device)
        self.recording_status: dict[str, Any] = {"active": False, "frames": 0, "episodes_saved": 0}
        self._kin = None

    @property
    def kin(self):
        """Forward/global inverse kinematics from the asset's joint frames (built on first use)."""
        if self._kin is None:
            from .kinematics import Kinematics

            frames = self.joint_frames()
            if "error" in frames:
                raise RuntimeError(f"cannot read joint frames for kinematics: {frames['error']}")
            bp, bq = self.root_pose_w()
            lo, hi = self.joint_limits()
            margin = math.radians(2.0)
            self._kin = Kinematics(frames, _f(bp), _f(bq), [x + margin for x in lo], [x - margin for x in hi])
            p_fk, _ = self._kin.fk(_f(self.joints())[:5])
            p_sim, _ = self.ee_pose_w()
            print(f"[scene_state] kinematics from USD joint frames: fk vs sim {np.linalg.norm(p_fk - np.asarray(_f(p_sim))) * 1000:.2f} mm", flush=True)
        return self._kin

    # ------------------------------------------------------------------ rack slots
    def _read_slots_local(self) -> list[list[float]]:
        """Slot entry positions in the rack frame.

        The tutorial's ``RACK_HOLE_CENTERS`` are the four hole centres relative to the rack origin
        (60 mm pitch); the entry height is the authored rack top. Read from the asset when it can be
        (the ``top_*`` prims of the workshop rack), else from those constants, and say which.
        """
        if self.rack is None:
            return []
        try:
            from pxr import UsdGeom

            stage = _stage()
            root = _env0(self.rack.cfg.prim_path)
            prim = stage.GetPrimAtPath(root)
            tops = [p for p in UsdGeom.Xform(prim).GetPrim().GetAllChildren() if p.GetName().startswith("top_")] if prim.IsValid() else []
            if not tops:
                tops = [p for p in stage.Traverse() if str(p.GetPath()).startswith(root + "/") and p.GetName().startswith("top_")]
            if tops:
                cache = UsdGeom.XformCache()
                slots = []
                for t in tops:
                    m = cache.ComputeRelativeTransform(t, prim)[0]
                    tr = m.ExtractTranslation()
                    # x, y from the marker; z is the rim (the markers float 2.7 cm above it).
                    slots.append([float(tr[0]), float(tr[1]), geo.RACK_SLOT_ENTRY_Z_M])
                print(f"[scene_state] rack slots from the asset's top_* prims (entry z = rim {geo.RACK_SLOT_ENTRY_Z_M}): {np.round(slots, 3).tolist()}")
                return slots
        except Exception as exc:  # noqa: BLE001 -- fall back to the tutorial's constants, but say so
            print(f"[scene_state] could not read rack slots from the asset ({exc})")
        try:
            from isaaclab_tutorial.tasks.place_vial.mdp.geometry import RACK_HOLE_CENTERS

            slots = [[float(x), float(y), geo.RACK_SLOT_ENTRY_Z_M] for x, y, _ in RACK_HOLE_CENTERS]
        except Exception:  # noqa: BLE001
            slots = [[0.0, 0.0, geo.RACK_SLOT_ENTRY_Z_M], [0.06, 0.0, geo.RACK_SLOT_ENTRY_Z_M], [0.06, 0.06, geo.RACK_SLOT_ENTRY_Z_M], [0.0, 0.06, geo.RACK_SLOT_ENTRY_Z_M]]
        print(f"[scene_state] rack slots from the tutorial's hole centres: {slots}")
        return slots

    # ------------------------------------------------------------------ pieces
    def joints(self) -> torch.Tensor:
        return _t(self.robot.data.joint_pos)[0, self.joint_ids]

    def default_joints(self) -> list[float]:
        """The asset's initial joint state (the home pose), in wire order."""
        return _f(_t(self.robot.data.default_joint_pos)[0, self.joint_ids])

    def joint_limits(self) -> tuple[list[float], list[float]]:
        """The asset's own joint limits (rad), in wire order."""
        lim = _t(self.robot.data.joint_pos_limits)[0, self.joint_ids]
        return _f(lim[:, 0]), _f(lim[:, 1])

    def ee_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Gripper link pose: position and (w, x, y, z) quaternion."""
        return _t(self.robot.data.body_pos_w)[0, self.ee_idx], _wxyz(_t(self.robot.data.body_quat_w)[0, self.ee_idx])

    def root_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        return _t(self.robot.data.root_pos_w)[0], _wxyz(_t(self.robot.data.root_quat_w)[0])

    def jacobian_ee(self) -> torch.Tensor:
        """Geometric Jacobian of the gripper link origin, (6, n_joints), world frame, any backend.

        Isaac Lab 3.0's ``body_link_jacobian_w`` has shape (envs, bodies-1, 6, dofs) for a fixed-base
        articulation: body row ``ee_idx - 1`` (the fixed root is omitted), columns in ``joint_names``
        order (no base DoFs). Rows 0:3 linear, 3:6 angular -- what the IK expects.
        """
        jac = _t(self.robot.data.body_link_jacobian_w)
        return jac[0, self.ee_idx - 1, :, :]

    def tool_axis_world(self) -> np.ndarray:
        _, q = self.ee_pose_w()
        sign = -1.0 if TOOL_AXIS.startswith("-") else 1.0
        local = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[TOOL_AXIS.strip("+-")]
        return sign * geo.quat_rotate(_f(q), local)

    def contact_vials(self, force_threshold_n: float = 2.0) -> list[str]:
        """Vials the jaw is pressing on, from the workshop's filtered contact sensor."""
        if self.contact is None:
            return []
        fm = self.contact.data.force_matrix_w  # (envs, bodies, filters, 3)
        if fm is None:
            return []
        forces = torch.linalg.norm(_t(fm)[0], dim=-1)  # (bodies, filters)
        per_filter = forces.max(dim=0).values
        names = list(self.vials.keys())
        return [names[i] for i in range(min(len(names), per_filter.shape[0])) if float(per_filter[i]) > force_threshold_n]

    def contact_force_max(self) -> float:
        """Largest jaw/vial contact force (N); 0 without a sensor."""
        if self.contact is None:
            return 0.0
        fm = self.contact.data.force_matrix_w
        if fm is None:
            return 0.0
        return float(torch.linalg.norm(_t(fm)[0], dim=-1).max())

    def contact_forces(self) -> dict[str, Any]:
        """Jaw/vial contact force per vial (N) and the jaw's net contact force, for grasp diagnostics."""
        if self.contact is None:
            return {}
        out: dict[str, Any] = {}
        fm = self.contact.data.force_matrix_w
        if fm is not None:
            forces = torch.linalg.norm(_t(fm)[0], dim=-1).max(dim=0).values
            out["per_vial_n"] = {n: round(float(forces[i]), 3) for i, n in enumerate(self.vials) if i < forces.shape[0]}
        nf = getattr(self.contact.data, "net_forces_w", None)
        if nf is not None:
            out["jaw_net_n"] = round(float(torch.linalg.norm(_t(nf)[0]).max()), 3)
        return out

    def object_state(self, name: str) -> ObjectState:
        obj = self.vials[name] if name in self.vials else self.rack
        p = _f(_t(obj.data.root_pos_w)[0])
        q = _f(_wxyz(_t(obj.data.root_quat_w)[0]))
        v = float(torch.linalg.norm(_t(obj.data.root_lin_vel_w)[0]))
        in_rack = seated = False
        centre = geo.vial_centre_world(p, q)
        if self.rack is not None and name in self.vials:
            rp, rq = _f(_t(self.rack.data.root_pos_w)[0]), _f(_wxyz(_t(self.rack.data.root_quat_w)[0]))
            # Judged on the vial's LOWER END: a vial standing in a hole has its centre 1 cm above the
            # slot entry (the workshop's centre-based test said "not in the rack" for a placed vial).
            in_rack = geo.point_in_rack(geo.vial_bottom_world(centre, q), rp, rq)
            seated = geo.vial_is_seated(centre, q, rp, rq)
        vertical = geo.vial_is_vertical(q)
        return ObjectState(
            name=name,
            position=p,
            quaternion=q,
            axis_world=[float(x) for x in geo.vial_axis_world(q)],
            centre=[float(x) for x in centre],
            vertical=vertical,
            in_rack=in_rack,
            speed_mps=v,
            tilt_deg=round(geo.vial_tilt_deg(q), 1),
            seated=seated,
            placed=bool(vertical and seated),
        )

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, step: int) -> Snapshot:
        q = self.joints()
        ee_p, ee_q = self.ee_pose_w()
        vials = [self.object_state(n) for n in self.vials]
        contact = self.contact_vials()
        grasped = None
        # Grasped = in contact and lifted clear of the mat (the workshop uses 55 mm for the same test).
        for v in vials:
            if v.name in contact and v.centre[2] > 0.055:
                grasped = v.name
                break
        if self.rack is not None:
            rp, rq = _f(_t(self.rack.data.root_pos_w)[0]), _f(_wxyz(_t(self.rack.data.root_quat_w)[0]))
            slots = geo.rack_slots_world(rp, rq, self.slots_local)
            free = [geo.nearest_free_slot([s], [v.centre for v in vials]) is not None for s in slots]
        else:
            rp, rq, slots, free = [0, 0, 0], [1, 0, 0, 0], [], []
        jl = _f(q)
        return Snapshot(
            step=step,
            sim_time_s=float(step * self.env.step_dt),
            joints_rad=jl,
            joints_lerobot=geo.rad_to_lerobot(jl),
            joint_targets_rad=_f(self.last_targets),
            ee_position=_f(ee_p),
            ee_quaternion=_f(ee_q),
            tcp_position=[float(x) for x in self.tcp_pose_w()[0]],
            tool_axis_world=[float(x) for x in self.tool_axis_world()],
            jaw_opening_rad=float(q[-1]),
            contact_vials=contact,
            grasped_vial=grasped,
            vials=vials,
            rack_position=rp,
            rack_quaternion=rq,
            rack_slots_world=[[float(x) for x in s] for s in slots],
            rack_slots_free=free,
            recording=dict(self.recording_status),
            task=self.task_id,
        )

    def bodies(self) -> dict[str, dict[str, list[float]]]:
        """World pose of every robot link (for measuring frames such as the fingertip offset)."""
        out = {}
        bp, bq = _t(self.robot.data.body_pos_w), _t(self.robot.data.body_quat_w)
        for i, name in enumerate(self.robot.body_names):
            out[name] = {"position": _f(bp[0, i]), "quaternion": _f(_wxyz(bq[0, i]))}
        p, q = self.ee_pose_w()
        out["_tcp"] = {"position": [float(x) for x in (np.asarray(_f(p)) + geo.quat_rotate(_f(q), TCP_OFFSET_LOCAL))], "quaternion": _f(q)}
        out["_mesh_extents_local"] = self.link_mesh_extents((EE_BODY, JAW_BODY))
        lo, hi = self.joint_limits()
        out["_joint_limits_deg"] = {n: [round(math.degrees(a)), round(math.degrees(b))] for n, a, b in zip(JOINT_NAMES, lo, hi)}
        out["_joints"] = self.joint_frames()
        return out

    def joint_frames(self) -> dict[str, dict]:
        """Every USD joint under the robot: bodies, axis token and the joint frame in body0."""
        try:
            from pxr import UsdPhysics

            stage = _stage()
            root = _env0(self.robot.cfg.prim_path)
            out = {}
            for prim in stage.Traverse():
                if not str(prim.GetPath()).startswith(root) or not prim.IsA(UsdPhysics.Joint):
                    continue
                j = UsdPhysics.Joint(prim)
                b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
                b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
                axis = prim.GetAttribute("physics:axis").Get()
                q0 = j.GetLocalRot0Attr().Get()
                p0 = j.GetLocalPos0Attr().Get()
                q1 = j.GetLocalRot1Attr().Get()
                p1 = j.GetLocalPos1Attr().Get()
                out[prim.GetName()] = {
                    "type": prim.GetTypeName(), "body0": b0[-1].split("/")[-1] if b0 else None, "body1": b1[-1].split("/")[-1] if b1 else None,
                    "axis": str(axis), "localPos0": [float(x) for x in p0] if p0 is not None else None,
                    "localRot0_wxyz": [float(q0.GetReal()), *[float(x) for x in q0.GetImaginary()]] if q0 is not None else None,
                    "localRot1_wxyz": [float(q1.GetReal()), *[float(x) for x in q1.GetImaginary()]] if q1 is not None else None,
                    "localPos1": [float(x) for x in p1] if p1 is not None else None,
                }
            return out
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def link_mesh_extents(self, names) -> dict[str, dict[str, list[float]]]:
        """Axis-aligned bounds of each link's render meshes in the link's own frame, from the USD.

        Independent of the simulation state, so it is the right thing to derive the fingertip (TCP)
        offset from: the tips are at the far end of the gripper/jaw extents along the tool axis.
        """
        try:
            from pxr import Usd, UsdGeom

            stage = _stage()
            # cfg.prim_path is already the regex form (/World/envs/env_.*/Robot); we want env_0.
            root = _env0(self.robot.cfg.prim_path)
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            out = {}
            for n in names:
                prim = stage.GetPrimAtPath(f"{root}/{n}")
                if not prim.IsValid():
                    out[n] = {"error": f"no prim {root}/{n}"}
                    continue
                # Untransformed = in the link's own frame (what a TCP offset needs); local = in the parent's.
                r = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                rl = cache.ComputeLocalBound(prim).ComputeAlignedRange()
                out[n] = {"min": [float(x) for x in r.GetMin()], "max": [float(x) for x in r.GetMax()],
                          "parent_frame_min": [float(x) for x in rl.GetMin()], "parent_frame_max": [float(x) for x in rl.GetMax()]}
            return out
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    #: Fingertip points in their link frames, from the tutorial's measured SO-101 asset
    #: (``FIXED_FINGERTIP_OFFSET`` in the gripper link, ``MOVING_FINGERTIP_OFFSET`` in the moving jaw).
    FIXED_TIP_LOCAL = np.array([-0.01289, -0.00022, -0.0986])
    JAW_TIP_LOCAL = np.array([-0.0068, -0.0766, 0.0189])

    def fingertips_rel_vial(self, vial: str) -> dict[str, Any]:
        """Where the two fingertips are relative to a vial: along its axis and perpendicular (metres).

        The diagnostic for a jaw that closed beside the vial: a large perpendicular distance of the
        midpoint says the pinch point missed; a large along-axis distance says it slid off the end.
        """
        bp, bq = _t(self.robot.data.body_pos_w), _t(self.robot.data.body_quat_w)
        g_p, g_q = _f(bp[0, self.ee_idx]), _f(_wxyz(bq[0, self.ee_idx]))
        j_idx = self.robot.body_names.index(JAW_BODY)
        j_p, j_q = _f(bp[0, j_idx]), _f(_wxyz(bq[0, j_idx]))
        fixed = np.asarray(g_p) + geo.quat_rotate(g_q, self.FIXED_TIP_LOCAL)
        jaw = np.asarray(j_p) + geo.quat_rotate(j_q, self.JAW_TIP_LOCAL)
        v = self.object_state(vial)
        c, a = np.asarray(v.centre), np.asarray(v.axis_world)

        def rel(pt):
            d = pt - c
            along = float(d @ a)
            perp = d - along * a
            return {"along_m": round(along, 3), "perp_m": round(float(np.linalg.norm(perp)), 3), "perp": [round(float(x), 3) for x in perp]}

        mid = (fixed + jaw) / 2
        return {"fixed_tip": rel(fixed), "jaw_tip": rel(jaw), "midpoint": rel(mid), "tip_gap_m": round(float(np.linalg.norm(fixed - jaw)), 3), "vial_centre": [round(float(x), 3) for x in c]}

    def tcp_pose_w(self) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.ee_pose_w()
        q = np.asarray(_f(q))
        return np.asarray(_f(p)) + geo.quat_rotate(q, TCP_OFFSET_LOCAL), q

    def describe_tool_axis(self) -> str:
        a = self.tool_axis_world()
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -float(a[2])))))
        return f"tool axis {TOOL_AXIS} points {np.round(a, 3).tolist()} in the world ({pitch_deg:+.0f}° below horizontal)"
