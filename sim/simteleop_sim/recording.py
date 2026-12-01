"""Episode recording to a LeRobot v3 dataset through ``lerobot``'s own ``LeRobotDataset`` writer.

The dataset has the same features, scaling (LeRobot -100..100 units) and camera names as one
recorded from a leader arm with the real SO-101, so the usual LeRobot training and evaluation recipes
apply without conversion: ``action`` and ``observation.state`` (6 joints, LeRobot names), and one
``observation.images.<camera>`` video stream per camera.

What is added on top is a JSON manifest per episode (``<root>/manifests/episode_<n>.json``) with the
task string, the agent's tool calls and the measured verdict -- the dataset itself has no notion of
success.

``lerobot`` is imported lazily: the env server runs without it when recording is off.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

import numpy as np
import torch

from simteleop_common import geometry as geo
from simteleop_common.protocol import LEROBOT_NAMES


def _episodes_on_disk(root: str) -> int:
    info = os.path.join(root, "meta", "info.json")
    if not os.path.exists(info):
        return 0
    try:
        with open(info) as f:
            return int(json.load(f).get("total_episodes", 0))
    except (OSError, ValueError):
        return 0


def _features(cameras: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    feats: dict[str, dict[str, Any]] = {
        "action": {"dtype": "float32", "shape": (len(LEROBOT_NAMES),), "names": list(LEROBOT_NAMES)},
        "observation.state": {"dtype": "float32", "shape": (len(LEROBOT_NAMES),), "names": list(LEROBOT_NAMES)},
    }
    for cam, size in cameras.items():
        feats[f"observation.images.{cam}"] = {"dtype": "video", "shape": (3, int(size["height"]), int(size["width"])), "names": ["channels", "height", "width"]}
    return feats


class EpisodeRecorder:
    def __init__(self, env, cameras: dict[str, dict[str, int]], repo_id: str, root: str, task_name: str, fps: int = 30, max_minutes: float = 6.0):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.fps = fps
        self.cameras = cameras
        self.root = root
        self.repo_id = repo_id
        self.task_name = task_name
        self.max_frames = int(max_minutes * 60 * fps)
        self.device = env.unwrapped.device
        # A dataset directory with zero saved episodes cannot be resumed (no episode metadata yet);
        # clear such a shell and create afresh.
        if os.path.isdir(root) and _episodes_on_disk(root) == 0:
            print(f"[recording] {root} exists with no saved episodes; starting fresh", flush=True)
            shutil.rmtree(root)
        self.first_index = _episodes_on_disk(root)
        if self.first_index:
            self.ds = LeRobotDataset.resume(repo_id, root=root, streaming_encoding=True)
            print(f"[recording] resuming {root} at episode {self.first_index}", flush=True)
        else:
            self.ds = LeRobotDataset.create(repo_id, fps, _features(cameras), root=root, robot_type="so101_follower", use_videos=True, streaming_encoding=True)
            print(f"[recording] created {root} ({', '.join(cameras)})", flush=True)
        self.active = False
        self.frames = 0
        self.episodes_saved = 0
        self.started_at = 0.0
        self.saving_s = 0.0
        self.events: list[dict[str, Any]] = []
        os.makedirs(os.path.join(root, "manifests"), exist_ok=True)

    # ------------------------------------------------------------------ control
    def start(self) -> dict[str, Any]:
        if self.active:
            return self.status()
        self.active = True
        self.frames = 0
        self.events = []
        self.started_at = time.time()
        return self.status()

    def stop(self, verdict: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.active:
            return self.status()
        self.active = False
        n = self.frames
        if n == 0:
            return self.status()
        # Synchronous: with streaming encoding the frames were encoded as they arrived, so this is the
        # parquet write and metadata update (a second or two). Nothing moves in the sim meanwhile.
        t0 = time.time()
        self.ds.save_episode()
        self.saving_s = round(time.time() - t0, 2)
        self.episodes_saved += 1
        idx = self.first_index + self.episodes_saved - 1
        manifest = {
            "episode_index": idx,
            "repo_id": self.repo_id,
            "task": self.task_name,
            "fps": self.fps,
            "frames": n,
            "wall_seconds": round(time.time() - self.started_at, 1),
            "save_seconds": self.saving_s,
            "verdict": verdict,
            "events": self.events,
        }
        with open(os.path.join(self.root, "manifests", f"episode_{idx:06d}.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        return {**self.status(), "saved_frames": n, "manifest": manifest}

    def cancel(self) -> dict[str, Any]:
        if self.active or self.frames:
            try:
                self.ds.clear_episode_buffer()
            except Exception as exc:  # noqa: BLE001
                print(f"[recording] clear_episode_buffer: {exc}", flush=True)
        self.active = False
        self.frames = 0
        return self.status()

    def note(self, event: dict[str, Any]) -> None:
        if self.active:
            self.events.append({"t": round(time.time() - self.started_at, 2), **event})

    def status(self) -> dict[str, Any]:
        return {"active": self.active, "frames": self.frames, "episodes_saved": self.episodes_saved, "pending_writes": 0, "last_save_seconds": self.saving_s}

    # ------------------------------------------------------------------ frames
    def push(self, obs: dict, joint_targets_rad: torch.Tensor, joint_pos_rad: torch.Tensor) -> None:
        """Push one frame: action = commanded targets, state = measured joints, both in LeRobot units."""
        if not self.active:
            return
        visual = obs.get("visual")
        if visual is None:
            return
        if self.frames >= self.max_frames:
            print(f"[recording] episode reached {self.max_frames} frames; further frames dropped", flush=True)
            return
        frame: dict[str, Any] = {
            "action": np.asarray(geo.rad_to_lerobot(joint_targets_rad.detach().cpu().tolist()), dtype=np.float32),
            "observation.state": np.asarray(geo.rad_to_lerobot(joint_pos_rad.detach().cpu().tolist()), dtype=np.float32),
            "task": self.task_name,
        }
        for cam in self.cameras:
            img = visual[f"rgb_{cam}"]
            img = img.torch if hasattr(img, "torch") else img
            arr = img[0].detach().cpu().numpy()
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            frame[f"observation.images.{cam}"] = np.ascontiguousarray(arr[..., :3])
        self.ds.add_frame(frame)
        self.frames += 1

    def wait_for_writes(self, timeout_s: float = 600.0) -> bool:
        try:
            self.ds.finalize()
        except Exception as exc:  # noqa: BLE001
            print(f"[recording] finalize: {exc}", flush=True)
            return False
        return True
