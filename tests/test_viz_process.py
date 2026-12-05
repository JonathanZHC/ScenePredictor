"""Visualization process (viz_process.py): a snapshot through the shared mapping gives the same messages as publishing in
the pipeline process. The node and publishers are fakes (no ROS graph); the child process itself is not started."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("rclpy")
pytest.importorskip("visualization_msgs.msg")

from rclpy.serialization import serialize_message  # noqa: E402

from scene_pred_pipeline import viz_process  # noqa: E402
from scene_pred_pipeline.config import OutputConfig, PipelineConfig, RosConfig, SceneCloudConfig  # noqa: E402
from scene_pred_pipeline.ros_output import VISUALIZATION_KEYS, RosVisualizer  # noqa: E402
from test_flow_uncertainty_markers import _Node, _output, _visualizer  # noqa: E402

_ALL = dict(publish_tracked_objects=True, publish_rest_scene=True, publish_velocity_cloud=True, publish_flow_anchors=True,
            publish_removed_outlier_points=True, publish_annotated_rgb=True, publish_tracked_masks=True,
            uncertainty_marker_max=40)


def _full_output(device):
    output = _output(device)
    n = 500
    generator = torch.Generator().manual_seed(3)
    scene = torch.rand((n, 3), generator=generator).to(device)
    velocity = torch.zeros_like(scene)
    velocity[:60] = 0.2
    ids = torch.zeros(n, dtype=torch.int32, device=device)
    ids[:60] = 1
    mask = torch.zeros((48, 64), dtype=torch.bool, device=device)
    mask[10:30, 20:40] = True
    exclusion = torch.zeros((48, 64), dtype=torch.bool, device=device)
    exclusion[40:, :10] = True
    rgb = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    instance = SimpleNamespace(mask=None, mask_gpu=mask, bbox_2d_xyxy=(20, 10, 39, 29), label="person", tracker_slot=0,
                               global_track_id=1, multiview_group_id=None, track_id=1, semantic_confidence=0.91,
                               tracking_confidence=np.float32(0.8))
    hidden = SimpleNamespace(mask=np.zeros((48, 64), dtype=bool), mask_gpu=None, bbox_2d_xyxy=None, label="person",
                             tracker_slot=1, global_track_id=None, multiview_group_id=None, track_id=2,
                             semantic_confidence=0.5, tracking_confidence=0.5)
    view = SimpleNamespace(frame=SimpleNamespace(rgb=rgb, depth_m=torch.zeros((48, 64), device=device)),
                           instances=[instance, hidden], exclusion_mask_gpu=exclusion)
    return dataclasses.replace(output, scene_points=scene, scene_velocity=velocity, scene_track_ids=ids,
                               scene_num_dynamic=60, view_results={"camera_0": view},
                               removed_outlier_points=scene[:7].clone())


def _visualizer_all():
    visualizer, node = _visualizer(**_ALL)
    config = dataclasses.replace(visualizer.config, scene_cloud=SceneCloudConfig(enabled=True, publish_hz=5.0))
    node = _Node()
    return RosVisualizer(node, config), node, config


def _serialized(node):
    return {topic: [bytes(serialize_message(m)) for m in publisher.messages] for topic, publisher in node.publishers.items()}


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_snapshot_gives_the_same_messages(device, tmp_path):
    output = _full_output(device)
    direct, direct_node, config = _visualizer_all()
    direct.publish(output)
    reference = _serialized(direct_node)
    assert all(len(messages) == 1 for messages in reference.values()) and len(reference) == 11

    block = viz_process._Block(str(tmp_path / "map"), create=True, slot_bytes=4 << 20)
    proxy = viz_process.RemoteVisualizer.__new__(viz_process.RemoteVisualizer)       # the writer without a child process
    proxy.node, proxy._block, proxy._writer = SimpleNamespace(get_logger=lambda: None), block, viz_process._SnapshotWriter(block)
    proxy._warned, proxy._publish_counts = set(), {}
    proxy._write(output, set(VISUALIZATION_KEYS))
    assert not proxy._writer.skipped and proxy._publish_counts == {"velocity_markers": 1, "flow_uncertainty_markers": 1}

    seq, meta, arrays = viz_process.read_snapshot(block, 0)
    assert seq == 1 and viz_process.read_snapshot(block, 1) is None
    remote, remote_node, _ = _visualizer_all()
    remote.publish(viz_process.snapshot_output(meta, arrays), only=set(meta["keys"]))
    assert _serialized(remote_node) == reference


def test_only_selects_topics_and_slots_rotate(tmp_path):
    output = _full_output("cpu")
    block = viz_process._Block(str(tmp_path / "map"), create=True, slot_bytes=4 << 20)
    writer = viz_process._SnapshotWriter(block)
    proxy = viz_process.RemoteVisualizer.__new__(viz_process.RemoteVisualizer)
    proxy.node, proxy._block, proxy._writer, proxy._warned, proxy._publish_counts = None, block, writer, set(), {}
    slots = []
    for keys in ({"tracked"}, {"rest"}, {"markers"}, {"scene_cloud", "rest"}):
        proxy._write(output, keys)
        slots.append(block.get(viz_process._F_SLOT))
        _, meta, arrays = viz_process.read_snapshot(block, writer.seq - 1)
        visualizer, node, _ = _visualizer_all()
        visualizer.publish(viz_process.snapshot_output(meta, arrays), only=set(meta["keys"]))
        published = {topic.rsplit("/", 1)[1] for topic, publisher in node.publishers.items() if publisher.messages}
        assert published == {"tracked": {"tracked_points"}, "rest": {"rest_points"}, "markers": {"velocity_markers"},
                             "scene_cloud": {"scene_cloud", "rest_points"}}[sorted(keys)[-1] if "scene_cloud" not in keys else "scene_cloud"]
    assert slots == [1, 2, 0, 1]

    # a reader that holds an old sequence number never gets a slot that was rewritten
    stale = viz_process.read_snapshot(block, 0)
    assert stale is not None and stale[0] == writer.seq


def test_array_that_does_not_fit_is_left_out(tmp_path):
    block = viz_process._Block(str(tmp_path / "map"), create=True, slot_bytes=1 << 20)
    writer = viz_process._SnapshotWriter(block)
    writer.begin()
    assert writer.put("small", np.ones((10, 3), dtype=np.float32), "float32")
    assert not writer.put("large", np.ones((400_000, 3), dtype=np.float32), "float32")
    assert writer.commit({"keys": []}) and writer.skipped == ["large"]
    _, meta, arrays = viz_process.read_snapshot(block, 0)
    assert list(arrays) == ["small"] and arrays["small"].sum() == 30


def test_demand_lists_subscribed_groups():
    visualizer, node, _ = _visualizer_all()
    assert visualizer.demand() == set(VISUALIZATION_KEYS)
    for publisher in node.publishers.values():
        publisher.get_subscription_count = lambda: 0
    assert visualizer.demand() == set()
