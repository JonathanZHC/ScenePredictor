"""Visualization topics from a second process (output.visualization_process).

Building the RViz messages in the pipeline process costs it interpreter time: with every topic subscribed the publisher
thread worked 30 ms per update (10 Hz), and the per-frame loop, which shares the interpreter lock with it, went from
20 / 24 ms (p50 / p95, frame in hand -> command) to 24 / 40 ms (replay of 2026-12-05). Here the pipeline process only
copies the tensors a subscribed topic needs into shared memory (device -> host straight into the mapping, without the
interpreter lock); a child process with its own interpreter and ROS node builds the messages with the same RosVisualizer
code and publishes them on the same topic names.

    pipeline process                               child (python -m scene_pred_pipeline.viz_process)
    RemoteVisualizer.publish(output)               RosVisualizer.publish(snapshot, only=keys)
      rate gates, demand (which topics have    <-    subscription counts of its publishers -> demand bits
      subscribers; a bit mask in the mapping)
      tensors of the demanded topics           ->    newest snapshot: copied out, checked, published

Mapping (a file in /dev/shm): a header and `_SLOTS` snapshot slots written in turn. A snapshot is valid while the
sequence number in its slot equals the one the header announced; the child copies the arrays out and checks the number
again before it publishes, so a slot that was overwritten meanwhile is dropped, never shown half-written. Latest only:
the child skips snapshots it was too slow for.
"""
from __future__ import annotations

import json
import mmap
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .ros_output import VISUALIZATION_KEYS, RosVisualizer, rate_gate

_MAGIC = 0x315A56505353                      # "SSPVZ1"
_HEADER_BYTES = 4096
_SLOT_HEADER_BYTES = 64
_SLOTS = 3
_ALIGN = 64
# header fields (u64 each)
_F_MAGIC, _F_SLOT_BYTES, _F_SLOTS, _F_SEQ, _F_SLOT, _F_DEMAND, _F_CHILD_NS = range(7)

# Tensors of SceneVelocityOutput a topic needs: attribute -> dtype in the snapshot.
_FLOAT, _INT = "float32", "int32"
_KEY_FIELDS: dict[str, dict[str, str]] = {
    "scene_cloud": {"scene_points": _FLOAT, "scene_velocity": _FLOAT, "scene_track_ids": _INT},
    "rest": {"scene_points": _FLOAT},
    "tracked": {"tracked_points": _FLOAT, "tracked_track_ids": _INT},
    "velocity": {"flow_points": _FLOAT, "flow_velocity": _FLOAT, "flow_track_ids": _INT},
    "markers": {"flow_points": _FLOAT, "flow_velocity": _FLOAT},
    "uncertainty": {"flow_points": _FLOAT, "flow_velocity": _FLOAT, "flow_track_ids": _INT, "warped_anchors": _FLOAT,
                    "anchor_track_ids": _INT, "anchor_flow_cov": _FLOAT, "anchor_flow_cov_scale": _FLOAT},
    "source_anchors": {"source_anchors": _FLOAT},
    "warped_anchors": {"warped_anchors": _FLOAT},
    "outliers": {"removed_outlier_points": _FLOAT},
    "rgb": {},
    "masks": {},
}
_INSTANCE_ATTRIBUTES = ("label", "tracker_slot", "global_track_id", "multiview_group_id", "track_id",
                        "semantic_confidence", "tracking_confidence")


def _plain(value: Any) -> Any:
    """A json value for an instance attribute (numpy / torch scalars included)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return value
    try:
        return value.item()
    except Exception:
        return str(value)


class _Block:
    """The shared mapping: header fields and raw slot memory."""

    def __init__(self, path: str, *, create: bool, slot_bytes: int = 0) -> None:
        self.path = path
        if create:
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            os.ftruncate(fd, _HEADER_BYTES + _SLOTS * int(slot_bytes))
        else:
            fd = os.open(path, os.O_RDWR)
        try:
            self.mm = mmap.mmap(fd, 0)
        finally:
            os.close(fd)
        if create:
            self.set(_F_SLOT_BYTES, int(slot_bytes))
            self.set(_F_SLOTS, _SLOTS)
            self.set(_F_MAGIC, _MAGIC)
        elif self.get(_F_MAGIC) != _MAGIC:
            raise RuntimeError(f"{path}: not a visualization mapping")
        self.slot_bytes = self.get(_F_SLOT_BYTES)
        self.slots = self.get(_F_SLOTS)

    def get(self, field: int) -> int:
        return struct.unpack_from("<Q", self.mm, 8 * field)[0]

    def set(self, field: int, value: int) -> None:
        struct.pack_into("<Q", self.mm, 8 * field, int(value))

    def slot_base(self, slot: int) -> int:
        return _HEADER_BYTES + int(slot) * self.slot_bytes

    def array(self, offset: int, shape: tuple[int, ...], dtype: str) -> np.ndarray:
        return np.ndarray(shape, dtype=np.dtype(dtype), buffer=self.mm, offset=offset)

    def close(self, *, unlink: bool) -> None:
        try:
            self.mm.close()
        except (BufferError, ValueError):
            pass                              # a numpy view is still alive: the mapping goes with the process
        if unlink:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class _SnapshotWriter:
    """One snapshot = arrays + a json description, written into the next slot."""

    def __init__(self, block: _Block) -> None:
        self.block = block
        self.seq = 0
        self.skipped: list[str] = []

    def begin(self) -> None:
        block = self.block
        self.slot = (block.get(_F_SLOT) + 1) % block.slots
        self.base = block.slot_base(self.slot)
        struct.pack_into("<Q", block.mm, self.base, 0)             # invalid while it is written
        self.cursor = _SLOT_HEADER_BYTES
        self.entries: list[list[Any]] = []
        self.skipped = []

    def put(self, name: str, value: Any, dtype: str) -> bool:
        """Copy `value` (tensor on any device, or array) into the slot; False when the slot is full."""
        tensor = value.detach() if torch.is_tensor(value) else torch.from_numpy(np.ascontiguousarray(value))
        shape = tuple(int(n) for n in tensor.shape)
        item = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64)) * item.itemsize
        offset = -(-self.cursor // _ALIGN) * _ALIGN
        if offset + size + 65536 > self.block.slot_bytes:           # room for the description stays
            self.skipped.append(name)
            return False
        if size:
            target = torch.from_numpy(self.block.array(self.base + offset, shape, dtype))
            target.copy_(tensor)                                    # device -> host into the mapping, dtype converted
        self.entries.append([name, dtype, list(shape), offset])
        self.cursor = offset + size
        return True

    def commit(self, meta: dict[str, Any]) -> bool:
        block = self.block
        meta = dict(meta, arrays=self.entries)
        text = json.dumps(meta, separators=(",", ":")).encode()
        offset = -(-self.cursor // _ALIGN) * _ALIGN
        if offset + len(text) > block.slot_bytes:
            return False
        block.mm[self.base + offset:self.base + offset + len(text)] = text
        self.seq += 1
        struct.pack_into("<QQQ", block.mm, self.base, self.seq, offset, len(text))
        block.set(_F_SLOT, self.slot)
        block.set(_F_SEQ, self.seq)
        return True


def read_snapshot(block: _Block, after_seq: int) -> tuple[int, dict[str, Any], dict[str, np.ndarray]] | None:
    """The newest snapshot if it is newer than `after_seq`: (seq, description, arrays copied out of the mapping)."""
    seq = block.get(_F_SEQ)
    if seq == 0 or seq <= after_seq:
        return None
    base = block.slot_base(block.get(_F_SLOT))
    slot_seq, meta_offset, meta_len = struct.unpack_from("<QQQ", block.mm, base)
    if slot_seq != seq:
        return None                                                 # being rewritten: the next poll sees the new one
    meta = json.loads(bytes(block.mm[base + meta_offset:base + meta_offset + meta_len]))
    arrays = {name: np.array(block.array(base + offset, tuple(shape), dtype))
              for name, dtype, shape, offset in meta["arrays"]}
    if struct.unpack_from("<Q", block.mm, base)[0] != seq:
        return None                                                 # overwritten while it was copied
    return seq, meta, arrays


def snapshot_output(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> SimpleNamespace:
    """What RosVisualizer.publish reads of a SceneVelocityOutput, from a snapshot (host tensors)."""
    def tensor(name: str):
        value = arrays.get(name)
        return None if value is None else torch.from_numpy(value)

    views = {}
    for camera, view in meta.get("views", {}).items():
        shape = tuple(view["shape"])
        instances = []
        for index, attributes in enumerate(view["instances"]):
            box = attributes.pop("bbox_2d_xyxy", None)
            instances.append(SimpleNamespace(mask=arrays.get(f"mask/{camera}/{index}"), mask_gpu=None,
                                             bbox_2d_xyxy=None if box is None else tuple(box), **attributes))
        views[camera] = SimpleNamespace(
            frame=SimpleNamespace(rgb=arrays.get(f"rgb/{camera}"), depth_m=SimpleNamespace(shape=shape)),
            instances=instances, exclusion_mask_gpu=arrays.get(f"excl/{camera}"))
    fields = {name for names in _KEY_FIELDS.values() for name in names}
    return SimpleNamespace(stamp_ns=int(meta["stamp_ns"]), flow_dt_s=float(meta["flow_dt_s"]),
                           flow_valid=bool(meta["flow_valid"]), scene_num_dynamic=int(meta["scene_num_dynamic"]),
                           view_results=views, **{name: tensor(name) for name in fields})


class RemoteVisualizer:
    """RosVisualizer's interface in the pipeline process; the topics are published by the child process."""

    def __init__(self, node: Any, config: Any, *, tracker_config: Any | None = None) -> None:
        del tracker_config
        self.node = node
        self.config = config
        output = config.output
        hz = float(output.visualization_publish_hz)
        self._visualization_period_ns = max(1, int(round(1e9 / hz))) if hz > 0.0 else 0
        self._next_visualization_ns = 0
        self._uncertainty_period_ns = max(1, int(round(1e9 / float(output.uncertainty_marker_publish_hz))))
        self._uncertainty_with_every_publish = 0 < self._visualization_period_ns and self._uncertainty_period_ns <= self._visualization_period_ns
        self._next_uncertainty_ns = 0
        scene_hz = float(config.scene_cloud.publish_hz)
        self._scene_cloud_period_ns = int(round(1e9 / scene_hz)) if config.scene_cloud.enabled and scene_hz > 0.0 else 0
        self._next_scene_cloud_ns = 0
        self._publish_counts: dict[str, int] = {}
        self._rate_since = time.monotonic()
        self._warned: set[str] = set()

        folder = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        self._path = os.path.join(folder, f"scene_predictor_viz_{os.getpid()}")
        self._block = _Block(self._path, create=True, slot_bytes=int(float(output.visualization_process_slot_mb) * 2**20))
        self._writer = _SnapshotWriter(self._block)
        self._config_path = self._path + ".config"
        with open(self._config_path, "wb") as handle:
            pickle.dump(config, handle)
        self._child: subprocess.Popen | None = None
        self._next_spawn = 0.0
        self._closed = False
        self._spawn()

    # ----- the child
    def _spawn(self) -> None:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        self._child = subprocess.Popen(
            [sys.executable, "-m", "scene_pred_pipeline.viz_process", self._path, self._config_path, str(os.getpid())], env=env)
        self._next_spawn = time.monotonic() + 5.0
        self.node.get_logger().info(f"[viz] visualization topics are published by process {self._child.pid} (output.visualization_process)")

    def _child_alive(self) -> bool:
        child = self._child
        if child is not None and child.poll() is None:
            return True
        if not self._closed and time.monotonic() >= self._next_spawn:
            self.node.get_logger().error(f"[viz] the visualization process ended (exit code {None if child is None else child.returncode}): starting it again")
            self._block.set(_F_DEMAND, 0)
            self._spawn()
        return False

    def close(self) -> None:
        self._closed = True
        child, self._child = self._child, None
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                child.kill()
        self._block.close(unlink=True)
        try:
            os.unlink(self._config_path)
        except OSError:
            pass

    # ----- RosVisualizer's interface
    @staticmethod
    def _subscribed(publisher) -> bool:
        return RosVisualizer._subscribed(publisher)

    def _count_publish(self, topic: str) -> None:
        self._publish_counts[topic] = self._publish_counts.get(topic, 0) + 1

    def rate_summary(self) -> str:
        """Snapshots handed to the visualization process per marker topic since the previous call."""
        now = time.monotonic()
        elapsed = max(now - self._rate_since, 1.0e-9)
        rates = ", ".join(f"{topic} {count / elapsed:.1f} Hz" for topic, count in sorted(self._publish_counts.items()))
        self._publish_counts = {}
        self._rate_since = now
        return f"visualization publish rate (separate process): {rates or 'none'}"

    def demand(self) -> set[str]:
        bits = self._block.get(_F_DEMAND)
        return {key for index, key in enumerate(VISUALIZATION_KEYS) if bits >> index & 1}

    def _gate(self, attribute: str, period_ns: int) -> bool:
        due, value = rate_gate(getattr(self, attribute), period_ns, time.monotonic_ns())
        setattr(self, attribute, value)
        return due

    def publish(self, output: Any) -> None:
        if self._closed or not self._child_alive():
            return
        demand = self.demand()
        if not demand:
            return
        keys: set[str] = set()
        if ("scene_cloud" in demand and output.scene_points is not None and self._scene_cloud_period_ns > 0
                and self._gate("_next_scene_cloud_ns", self._scene_cloud_period_ns)):
            keys.add("scene_cloud")
        if self._visualization_period_ns <= 0 or self._gate("_next_visualization_ns", self._visualization_period_ns):
            keys |= demand - {"scene_cloud", "uncertainty"}
            if "uncertainty" in demand and (self._uncertainty_with_every_publish
                                            or self._gate("_next_uncertainty_ns", self._uncertainty_period_ns)):
                keys.add("uncertainty")
        if not keys:
            return
        self._write(output, keys)

    def _write(self, output: Any, keys: set[str]) -> None:
        writer = self._writer
        writer.begin()
        done: set[str] = set()
        for key in sorted(keys):
            for name, dtype in _KEY_FIELDS[key].items():
                value = getattr(output, name, None)
                if name not in done and value is not None:
                    writer.put(name, value, dtype)
                    done.add(name)
        views: dict[str, Any] = {}
        if keys & {"rgb", "masks"}:
            for camera, result in output.view_results.items():
                shape = tuple(int(n) for n in result.frame.depth_m.shape)
                instances = []
                for index, instance in enumerate(result.instances):
                    mask = getattr(instance, "mask_gpu", None)
                    host = getattr(instance, "mask", None)
                    if host is not None and tuple(np.shape(host)) == shape:
                        mask = np.asarray(host, dtype=bool)
                    if mask is not None and tuple(mask.shape) == shape:
                        writer.put(f"mask/{camera}/{index}", mask, "bool")
                    attributes = {name: _plain(getattr(instance, name, None)) for name in _INSTANCE_ATTRIBUTES}
                    box = getattr(instance, "bbox_2d_xyxy", None)
                    attributes["bbox_2d_xyxy"] = None if box is None else [int(v) for v in box]
                    instances.append(attributes)
                if "rgb" in keys:
                    writer.put(f"rgb/{camera}", result.frame.rgb, "uint8")
                    exclusion = getattr(result, "exclusion_mask_gpu", None)
                    if exclusion is not None and tuple(exclusion.shape) == shape:
                        writer.put(f"excl/{camera}", exclusion, "bool")
                views[camera] = {"shape": list(shape), "instances": instances}
        meta = {"keys": sorted(keys), "stamp_ns": int(output.stamp_ns), "flow_dt_s": float(output.flow_dt_s),
                "flow_valid": bool(output.flow_valid), "scene_num_dynamic": int(output.scene_num_dynamic or 0), "views": views}
        if not writer.commit(meta):
            writer.skipped.append("description")
        for name in writer.skipped:
            if name not in self._warned:
                self._warned.add(name)
                self.node.get_logger().warning(f"[viz] '{name}' does not fit into a snapshot of {self._block.slot_bytes >> 20} MB: "
                                               "not shown (output.visualization_process_slot_mb)")
        for key, topic in (("markers", "velocity_markers"), ("uncertainty", "flow_uncertainty_markers")):
            if key in keys:
                self._count_publish(topic)


def make_visualizer(node: Any, config: Any, *, tracker_config: Any | None = None):
    """The visualizer of a pipeline node: in this process, or the proxy of the visualization process."""
    if bool(getattr(config.output, "visualization_process", False)):
        try:
            return RemoteVisualizer(node, config, tracker_config=tracker_config)
        except Exception as exc:                                    # no /dev/shm, no second interpreter, ...
            node.get_logger().error(f"[viz] the visualization process could not be started ({exc}): publishing in this process")
    return RosVisualizer(node, config, tracker_config=tracker_config)


# ------------------------------------------------------------------------------------------------ child process
def _leave_parent_cores() -> None:
    """The pipeline is usually pinned to the performance cores (run_pipeline.sh): take the others."""
    try:
        mine = os.sched_getaffinity(0)
        others = set(range(os.cpu_count() or 1)) - mine
        if others:
            os.sched_setaffinity(0, others)
    except (AttributeError, OSError):
        pass


def main(argv: list[str]) -> int:
    path, config_path, parent = argv[0], argv[1], int(argv[2])
    _leave_parent_cores()
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    with open(config_path, "rb") as handle:
        config = pickle.load(handle)
    import rclpy
    from rclpy.node import Node

    block = _Block(path, create=False)
    rclpy.init()
    node = Node("scene_predictor_viz")
    visualizer = RosVisualizer(node, config)
    logger = node.get_logger()
    last_seq, next_demand, failures = block.get(_F_SEQ), 0.0, 0
    try:
        while rclpy.ok() and os.getppid() == parent:
            now = time.monotonic()
            if now >= next_demand:
                next_demand = now + 0.05
                bits = 0
                for key in visualizer.demand():
                    bits |= 1 << VISUALIZATION_KEYS.index(key)
                block.set(_F_DEMAND, bits)
                block.set(_F_CHILD_NS, time.monotonic_ns())
            snapshot = read_snapshot(block, last_seq)
            if snapshot is None:
                time.sleep(0.002)
                continue
            last_seq, meta, arrays = snapshot
            try:
                visualizer.publish(snapshot_output(meta, arrays), only=set(meta["keys"]))
            except Exception as exc:
                failures += 1
                if failures <= 5:
                    import traceback
                    logger.error("[viz] " + (traceback.format_exc() if failures == 1 else str(exc)))
    except KeyboardInterrupt:
        pass
    finally:
        orphan = os.getppid() != parent
        block.close(unlink=orphan)                                  # the pipeline process removes it otherwise
        if orphan:
            try:
                os.unlink(config_path)
            except OSError:
                pass
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
