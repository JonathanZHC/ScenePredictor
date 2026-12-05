from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Collection, Mapping

import yaml


@dataclass(frozen=True)
class RosConfig:
    world_frame: str = "world"
    camera_names: tuple[str, ...] = ("camera_0", "camera_1")
    color_topic: str = "/{camera}/color/image_raw"
    depth_topic: str = "/{camera}/depth/image_raw"
    camera_info_topic: str = "/{camera}/camera_info"
    camera_frame: str = "{camera}_color_optical_frame"
    queue_depth: int = 4
    sync_slop_seconds: float = 0.001
    multiview_sync_slop_seconds: float = 0.02
    tf_timeout_ms: float = 10.0


@dataclass(frozen=True)
class TrackerConfig:
    """ScenePredictor-side integration settings for MultiViewRGBDTracker."""

    config_path: str = "/workspace/configs/tracking.yaml"
    checkpoint_root: str = "/workspace/checkpoints"
    tracked_prompts: tuple[tuple[str, int], ...] = (("human", 1),)
    excluded_prompts: tuple[tuple[str, int], ...] = ()

    @property
    def static_only(self) -> bool:
        """No tracked classes: the pipeline skips SAM3/EfficientTAM/DifFlow and the merged
        scene cloud is the dense static background with zero velocity (pure obstacle avoidance)."""
        return len(self.tracked_prompts) == 0

    @property
    def max_tracked_instances(self) -> int:
        """Upper bound on simultaneously tracked instances (sum of per-class capacities)."""
        return int(sum(capacity for _, capacity in self.tracked_prompts))


@dataclass(frozen=True)
class FlowConfig:
    """ScenePredictor integration settings for the always-on DifFlow stage."""

    # Use the ABI-matched, prebuilt copy from the container image. The source
    # submodule under /workspace is still used at image build time.
    repo_path: str = "/opt/DifFlow3D"
    config_path: str = "/workspace/configs/difflow.yaml"

    # ScenePredictor streaming policy rather than a DifFlow model hyperparameter.
    max_frame_gap_s: float = 0.20


@dataclass(frozen=True)
class RecoveryConfig:
    """ScenePredictor-only recovery semantics."""

    # Keep recovery instance-conditioned so nearby independently moving objects
    # cannot blend velocities. Numerical recovery settings live in difflow.yaml.
    restrict_same_track: bool = True


@dataclass(frozen=True)
class DifFlowRuntimeConfig:
    device: str = "cuda"
    enable_tf32: bool = True
    cuda_graph_warmup: int = 10
    validate_finite: bool = False
    # Inductor fusion of the inference hot spots (difflow3d/runtime/compile.py): none | default | max-autotune.
    # Faster predict() (real2: 7.7 -> 6.5 ms with max-autotune) at the cost of start-up compilation.
    compile_mode: str = "none"


@dataclass(frozen=True)
class DifFlowIterationConfig:
    coarse: int = 4
    middle: int = 2
    fine: int = 2


@dataclass(frozen=True)
class DifFlowModelConfig:
    checkpoint: str = "checkpoints/model_difflow_355_0.0114.pth"
    iterations: DifFlowIterationConfig = field(default_factory=DifFlowIterationConfig)
    uncertainty: float = 0.20
    strict_checkpoint: bool = True
    disable_bn_running_stats: bool = True
    # Dense-input shortcuts (frames with at least this many anchors; 0 = off):
    # level-1 selection by strided indices instead of FPS, and hierarchical
    # feature-space KNN at the fine level. Weights are untouched.
    fast_top_level_min_points: int = 0
    hier_cosine_min_points: int = 0
    # Pyramid level-1 size for inputs above 1024 anchors (a 1024-anchor input is
    # level 1 itself). Upstream DifFlow3D samples 2048; every point bucket other
    # than 1024 must be at least this large.
    level1_points: int = 1024


@dataclass(frozen=True)
class DifFlowSpatialScaleConfig:
    enable: bool = True
    target_model_volume: float = 2.0
    fixed_spatial_scale: float = 1.0


@dataclass(frozen=True)
class DifFlowCanonicalNormalizationConfig:
    """Piecewise-constant canonical normalisation (difflow3d.runtime.normalization).

    x_model = k (x_world - c) + model_center with k = model_radius / anchor RMS
    radius; one transform per pair, re-anchored only when the RMS radius drifts by
    more than scale_ratio or the centroid by more than center_shift anchor radii.
    Replaces auto_spatial_scale (enable at most one of them). Defaults are the
    FT3D_s train medians the canonical checkpoints were fine-tuned with.
    """

    enable: bool = False
    model_center: tuple[float, float, float] = (-0.52, -1.57, 21.36)
    model_radius: float = 8.97
    scale_ratio: float = 1.5
    center_shift: float = 0.3
    # mode 'density': k from the median nearest-neighbour spacing (target_spacing model units), cloud diameter clamped to
    # [extent_min, extent_max]; 'canonical' = RMS radius -> model_radius. k_max caps k in both modes (null = no cap).
    # min_points > 0: a tracked cloud with fewer points raises instead of producing a meaningless flow.
    mode: str = "canonical"
    target_spacing: float = 0.1
    extent_min: float = 0.6
    extent_max: float = 10.0
    k_max: float | None = None
    min_points: int = 0


@dataclass(frozen=True)
class DifFlowOutlierFilterConfig:
    enabled: bool = False
    # Expensive, intentionally opt-in debugging: rebuild voxel-2 components and
    # print every decision. RViz removed-point output has its own output flag.
    detailed_output: bool = False
    min_component_size_ratio: float = 0.05


@dataclass(frozen=True)
class DifFlowPreprocessingConfig:
    # Maximum anchor count (CUDA graphs are captured per bucket, see below).
    fps_points: int = 2048
    second_candidate_ratio: float = 1.1
    final_selection: str = "uniform"
    # Exact anchor counts to run at. A frame uses the largest bucket <= its
    # candidate count, so points are never duplicated unless the frame has
    # fewer than the smallest bucket (>= 256; below 1024 the DifFlow3D pyramid is
    # scaled down instead of repeating points). None = only fps_points (legacy
    # repeat-padding behaviour).
    point_buckets: tuple[int, ...] | None = None
    # Morton-sort the anchors; required for model.fast_top_level_min_points.
    sort_anchors_morton: bool = False
    auto_spatial_scale: DifFlowSpatialScaleConfig = field(
        default_factory=DifFlowSpatialScaleConfig
    )
    canonical_normalization: DifFlowCanonicalNormalizationConfig = field(
        default_factory=DifFlowCanonicalNormalizationConfig
    )
    outlier_filter: DifFlowOutlierFilterConfig = field(
        default_factory=DifFlowOutlierFilterConfig
    )


@dataclass(frozen=True)
class DifFlowRecoveryConfig:
    softmax_sigma_m: float = 0.025
    backend: str = "local"
    local_radius_sigma: float = 4.0
    local_hash_size_factor: float = 4.0
    chunk_size: int = 4096


CALIBRATION_REGIONS = ("ellipsoid", "ball")
CALIBRATION_MODES = ("global", "mondrian")


def chi2_3_quantile(level: float) -> float:
    """Quantile of the chi-square distribution with 3 degrees of freedom (bisection on the closed-form CDF)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"chi-square quantile needs a level in (0, 1), got {level!r}")

    def cdf(x: float) -> float:
        return math.erf(math.sqrt(x / 2.0)) - math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)

    lo, hi = 0.0, 1.0
    while cdf(hi) < level:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cdf(mid) < level else (lo, mid)
    return 0.5 * (lo + hi)


def normal_quantile(level: float) -> float:
    """Quantile of the standard normal distribution (bisection on the closed-form CDF)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"normal quantile needs a level in (0, 1), got {level!r}")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < level else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class DifFlowCalibrationTable:
    """Conformal scales of one region kind.

    ``global_scales`` maps level -> scale; ``mondrian_scales`` maps level -> one
    scale per bin of the predicted displacement |flow| in mm, bin i holding
    mondrian_edges_mm[i-1] <= |flow| < mondrian_edges_mm[i] (np.digitize).
    """

    global_scales: tuple[tuple[float, float], ...] = ()
    mondrian_edges_mm: tuple[float, ...] = ()
    mondrian_scales: tuple[tuple[float, tuple[float, ...]], ...] = ()


@dataclass(frozen=True)
class DifFlowUncertaintyCalibrationConfig:
    """Conformal calibration of the flow covariance head.

    Sigma is the covariance of an anchor's one-pair displacement. With the scale s
    at coverage ``level`` and d = true minus predicted displacement, d lies in the
    calibrated region with probability ``level``:

    * ``region: ellipsoid``: d^T Sigma^-1 d <= s^2 (the ellipsoid s * chol(Sigma));
    * ``region: ball``: |d| <= s * det(Sigma)^(1/6).

    ``mode: global`` uses one scale per level, ``mondrian`` one per bin of the
    predicted displacement. Each region kind has its own tables; they hold only
    for the backbone, head and preprocessing they were fitted with (``source``).

    ``enable: false`` ignores the tables (mode and source too): the region is the
    head's own Gaussian, s = sqrt(chi2_3 quantile at the level) for every point
    (exact for the ellipsoid; for the ball exact only for isotropic Sigma). The
    tables are kept in the file for when calibration is re-enabled.

    The calibration only says HOW the scale of a level is obtained. Which level is
    used is the head's (DifFlowUncertaintyHeadConfig.level / display_level); every
    scale method takes it as an argument.
    """

    # Conformal tables on (true) or the uncalibrated Gaussian scale (false).
    enable: bool = False
    region: str = "ellipsoid"
    mode: str = "mondrian"
    # Free-text provenance of the tables (dataset, split, checkpoints, preprocessing).
    source: str = ""
    ellipsoid: DifFlowCalibrationTable = field(default_factory=DifFlowCalibrationTable)
    ball: DifFlowCalibrationTable = field(default_factory=DifFlowCalibrationTable)

    def table(self) -> DifFlowCalibrationTable:
        """Tables of the configured region."""
        if self.region not in CALIBRATION_REGIONS:
            raise ValueError(
                "difflow.uncertainty_head.calibration.region must be ellipsoid or ball, "
                f"got {self.region!r}"
            )
        return getattr(self, self.region)

    @staticmethod
    def gaussian_scale(level: float) -> float:
        """Uncalibrated scale of the 3-D region at ``level``: sqrt of the chi-square (3 dof) quantile."""
        return math.sqrt(chi2_3_quantile(level))

    @staticmethod
    def row_factor(level: float) -> float:
        """Factor from the scale of the 3-D region at ``level`` to the scale of ONE direction at ``level``.

        The region holds the whole error vector d with probability ``level``. A consumer that looks along one fixed
        direction n - a CBF row: how much faster than predicted does the point approach along the contact normal -
        needs n.d >= -z sqrt(n^T Sigma n) with that probability, the one-sided normal quantile z, not the support
        s sqrt(n^T Sigma n) of the 3-D region: at 0.8 that is 0.842 against 2.154, and the 3-D scale along one
        direction holds with 98.4 %. The factor z / sqrt(chi2_3 quantile) is exact for the uncalibrated Gaussian
        scale; applied to a conformal scale it keeps the table's correction of the head's magnitude and assumes the
        Gaussian relation between the two quantiles. 0 at ``level`` <= 0.5 (no margin along the direction)."""
        return max(normal_quantile(level), 0.0) / math.sqrt(chi2_3_quantile(level))

    def global_scale(self, level: float) -> float:
        """Global scale of the configured region at ``level``."""
        return float(_level_entry(self.table().global_scales, level, name=f"{self.region} global"))

    def mondrian_bin_scales(self, level: float) -> tuple[float, ...]:
        """Per-bin scales of the configured region at ``level`` (len(edges_mm) + 1 entries)."""
        return tuple(_level_entry(self.table().mondrian_scales, level, name=f"{self.region} mondrian"))


@dataclass(frozen=True)
class DifFlowUncertaintyHeadConfig:
    """Optional per-anchor flow covariance head run inside the DifFlow CUDA graphs."""

    enable: bool = False
    # Resolved like model.checkpoint: relative to flow.repo_path when not absolute.
    checkpoint: str = ""
    # Confidence level of the velocity regions handed to the safety filter: the probability that the error of a point's
    # velocity along ONE direction (a CBF row's contact normal) stays within the region (one-sided; 0.8 -> 0.842 sigma
    # uncalibrated, <= 0.5 -> no margin).
    level: float = 0.95
    # Coverage level of the 3-D regions drawn in RViz (output.publish_uncertainty_markers): the probability that the
    # whole error vector lies inside the ellipsoid (0.8 -> 2.154 sigma uncalibrated). None = level.
    display_level: float | None = None
    calibration: DifFlowUncertaintyCalibrationConfig = field(
        default_factory=DifFlowUncertaintyCalibrationConfig
    )

    @property
    def shown_level(self) -> float:
        """Level of the regions drawn in RViz (display_level, else level)."""
        return float(self.level if self.display_level is None else self.display_level)


@dataclass(frozen=True)
class DifFlowFlowGuardConfig:
    """Segmentation-bleed guard (scene_pred_pipeline/flow_guard.py): an anchor whose displacement exceeds
    min_displacement_m and whose warped position has no current-frame point within support_radius_m gets the
    softmax displacement and covariance of its unflagged neighbours (deployed recovery kernel)."""

    enabled: bool = False
    min_displacement_m: float = 0.05
    support_radius_m: float = 0.015
    # support radius = max(support_radius_m, support_spacing_factor x median NN spacing of the current cloud); a track with
    # more than majority_fraction of its anchors flagged keeps its flow (fast object, not bleed); report_period_s rate-limits
    # the terminal report of what the guard changed (0 = never print)
    support_spacing_factor: float = 2.5
    majority_fraction: float = 0.5
    report_period_s: float = 1.0


FLOW_MODES = ("joint", "per_object", "scheduled")


@dataclass(frozen=True)
class DifFlowScheduleConfig:
    """Settings of object_flow.mode scheduled (scene_pred_pipeline/scheduled_flow.py)."""

    # Forwards with context kept for the objects in contact that moved fastest recently; every other object is a row.
    own_forwards: int = 2
    # The budget controller keeps the median time of the pipeline's cycle below this.
    target_cycle_ms: float = 31.0
    budget_control: bool = True
    # Rows of slow objects are re-estimated every 2-3 cycles over the frames since their last estimate.
    multi_rate: bool = True


@dataclass(frozen=True)
class DifFlowObjectFlowConfig:
    """How the tracked objects are distributed over DifFlow3D forwards (scene_pred_pipeline/object_flow.py).

    joint       one forward for the joint cloud of all objects (the cheapest; a thin or small object next to a large one
                keeps few coarse pyramid points, its extremity gets a biased flow and a large uncertainty)
    per_object  every object a forward of its own, with the other objects' points in the grid cells it occupies or
                touches as context, side by side on separate CUDA streams (max_objects forwards; further objects and
                objects below min_points ride in the largest object's cloud)
    scheduled   forwards of their own only for the objects in contact that move; every other object is a row of a batched
                forward, re-estimated at a rate that follows its motion; a budget controller holds the cycle time
    """

    mode: str = "joint"
    # Edge of the context grid (m): context = other objects' points within about 1-2 cells (per_object, scheduled).
    context_cell_m: float = 0.15
    max_objects: int = 4
    min_points: int = 256
    scheduled: DifFlowScheduleConfig = field(default_factory=DifFlowScheduleConfig)


@dataclass(frozen=True)
class DifFlowConfig:
    """Deployment settings loaded once from the standalone difflow.yaml."""

    runtime: DifFlowRuntimeConfig = field(default_factory=DifFlowRuntimeConfig)
    model: DifFlowModelConfig = field(default_factory=DifFlowModelConfig)
    preprocessing: DifFlowPreprocessingConfig = field(
        default_factory=DifFlowPreprocessingConfig
    )
    recovery: DifFlowRecoveryConfig = field(default_factory=DifFlowRecoveryConfig)
    uncertainty_head: DifFlowUncertaintyHeadConfig = field(
        default_factory=DifFlowUncertaintyHeadConfig
    )
    flow_guard: DifFlowFlowGuardConfig = field(default_factory=DifFlowFlowGuardConfig)
    object_flow: DifFlowObjectFlowConfig = field(default_factory=DifFlowObjectFlowConfig)


@dataclass(frozen=True)
class SceneCloudConfig:
    """Merged full-scene cloud built on the GPU at the end of every cycle.

    rows [0, num_dynamic)  tracked-instance points with DifFlow/recovered velocity
    rows [num_dynamic, N)  rest-scene points (dense depth minus tracked/excluded
                           masks, voxel-deduplicated) with zero velocity, track id 0
    This is the product consumed in-process by the safety filter.
    """

    enabled: bool = True
    include_rest_points: bool = True
    # Voxel size of the rest-scene lattice. None = reuse the tracker's
    # shared_voxel_grid.voxel_size_m (5 mm by default); a larger value downsamples
    # the cloud handed to the safety filter. Required in static-only mode.
    voxel_size_m: float | None = None
    # Depth validity range for the rest scene when no tracker config is available
    # (static-only mode); with a tracker its postprocess limits are used.
    depth_min_m: float = 0.15
    depth_max_m: float = 5.0
    # Optional axis-aligned crop in the world frame (meters). None = no crop.
    workspace_min: tuple[float, float, float] | None = None
    workspace_max: tuple[float, float, float] | None = None
    # Throttled ROS copy (/scene_predictor/scene_cloud) for RViz / recording. 0 disables.
    publish_hz: float = 5.0


@dataclass(frozen=True)
class OutputConfig:
    publish_tracked_objects: bool = True
    publish_rest_scene: bool = True
    publish_velocity_cloud: bool = True
    publish_velocity_markers: bool = True
    publish_tracked_masks: bool = True
    publish_annotated_rgb: bool = True
    publish_flow_anchors: bool = True
    # Independent from DifFlow's expensive detailed per-block text output.
    publish_removed_outlier_points: bool = False
    # Maximum update rate for visualization-only ROS topics. 0 = unthrottled.
    visualization_publish_hz: float = 10.0
    # Optional axis-aligned box (world frame, meters) for the visualization-only point
    # clouds (rest scene and merged scene-cloud copy). None = everything. It only limits
    # what RViz receives: the clouds handed to consumers in-process stay complete.
    visualization_min: tuple[float, float, float] | None = None
    visualization_max: tuple[float, float, float] | None = None
    velocity_marker_stride: int = 32
    # Marker endpoint = point + velocity * flow_dt_s * factor.
    velocity_marker_scale_factor: float = 2.0
    # Flow-uncertainty regions at the velocity-line tips, on by default and drawn
    # whenever the DifFlow uncertainty_head runs (no topic without it): at most
    # uncertainty_marker_max, spread over the lines, at most uncertainty_marker_publish_hz
    # (on top of visualization_publish_hz; a rate >= visualization_publish_hz publishes
    # them with every visualization update, on the velocity-line frames).
    publish_uncertainty_markers: bool = True
    uncertainty_marker_max: int = 150
    uncertainty_marker_alpha: float = 0.35
    uncertainty_marker_publish_hz: float = 10.0
    # true: the visualization topics above are built and published by a second process (viz_process.py; same topic
    # names, node scene_predictor_viz). The pipeline process only copies the tensors of subscribed topics into shared
    # memory, so RViz no longer costs it interpreter time (replay 2026-12-05, every topic subscribed: frame in hand ->
    # command p95 40 ms in one process). false: published by the pipeline process's publisher thread.
    visualization_process: bool = False
    visualization_process_slot_mb: float = 128.0      # largest snapshot (three are mapped; pages are used on demand)
    profile_interval_frames: int = 30


@dataclass(frozen=True)
class RuntimeConfig:
    # ScenePredictor tensors may use cuda:0; tracker_adapter normalizes GPU 0
    # to the literal "cuda" required by the current SAM3 image builder.
    device: str = "cuda:0"
    enable_cuda_timing: bool = True
    allow_tf32: bool = True


@dataclass(frozen=True)
class StaticMemoryConfig:
    """Visibility-aware memory of the rest scene (scene_pred_pipeline/static_memory.py).

    Rest points seen once are kept, in the world frame, while the robot or another object hides them from
    the cameras; they are removed only when a camera ray passes through their position for
    `empty_frames_to_delete` consecutive cycles. Static points only (zero velocity).
    """

    enabled: bool = False
    # Depth-noise model of the camera: sigma(z) = depth_sigma_a_m + depth_sigma_b_per_m * z^2; a point counts as
    # seen within margin_sigmas * sigma of the observed depth and as behind a surface / in empty space outside it.
    depth_sigma_a_m: float = 0.002
    depth_sigma_b_per_m: float = 0.004
    margin_sigmas: float = 3.0
    # Lower bound of the margin; 0 = the rest-scene voxel size.
    min_margin_m: float = 0.0
    # Odd pixel neighbourhood used for the "empty" test (all valid neighbours beyond the point).
    neighbourhood: int = 3
    empty_frames_to_delete: int = 2
    # Beside the robot (closer than young_near_robot_sdf_m to a collision body, reported by the consumer that knows
    # the robot) a point is held only after its voxel was observed in this many cycles; a younger one is dropped the
    # first cycle its voxel yields no rest point. What appears there for a frame or two - robot pixels the self-filter
    # missed, a frame that passed unfiltered - is hidden by the robot itself the next cycle and would stay as an
    # obstacle next to it for as long as it stands there. 0 or 1 = every point is held from its first observation.
    min_observations_to_hold: int = 5
    young_near_robot_sdf_m: float = 0.08
    # A point first observed within silhouette_px pixels of a robot pixel (in a camera that measured it), or where the
    # consumer reports the voxel within young_near_robot_sdf_m of the robot, is "robot-born". With
    # robot_born_needs_anchor it is held only when it is connected, through neighbouring voxels, to a point that is
    # not robot-born; otherwise it is dropped the first cycle it is not observed (leftovers of the self-filter at the
    # arm's silhouette pile up otherwise). silhouette_px 0 = only the consumer's report counts.
    robot_born_needs_anchor: bool = True
    silhouette_px: int = 16
    # A point whose ray hits a surface at its depth (seen) but whose voxel yields no rest point for this many
    # consecutive cycles is a depth-noise voxel beside the surface: dropped (0 = keep forever).
    seen_unrefreshed_frames_to_delete: int = 10
    # A point no camera has evidence about (no depth at its pixel and not a robot pixel, out of range, outside every
    # image) is kept this many consecutive cycles, then dropped: transient objects in front of a background without
    # depth return must not be remembered for ever. Robot pixels (occluder mask) keep points without limit. 0 = never.
    unknown_frames_to_delete: int = 30
    # Size cap; the points unseen for the longest time are dropped first (0 = unbounded). Those are the HIDDEN points,
    # the ones the memory exists for: a memory that reaches the cap forgets what the robot occludes within a few
    # cycles. A whole room at 5 mm holds millions of voxels (far-field depth noise fills new ones every cycle), so
    # keep the memory well below the cap with the pipeline's `zone`.
    max_points: int = 1_000_000
    # Evidence mode (static_memory.py, "Evidence mode"): a point is held while hidden only once it is CONFIRMED, i.e. its
    # voxel was observed in `confirm_observations` cycles (about 0.3 s at rest; what moves faster than a voxel per that
    # time never gets there). An unconfirmed point that is not observed is handed out for `candidate_hold_frames` more
    # cycles, then dropped. Confidence never falls while a point is hidden: only a ray through its place deletes it
    # (empty_frames_to_delete). The young / robot-born / anchor rules above are not applied in this mode.
    evidence: bool = False
    confirm_observations: int = 10
    candidate_hold_frames: int = 9
    # Remembered points closer than this to the robot's collision bodies (or inside them) are forgotten by the
    # consumer that knows the robot (PerceptiveSafetyFilter node, after the filter's SDF pass): robot pixels missed by
    # the self-filter must not become permanent obstacles. 0 disables.
    robot_carve_sdf_m: float = 0.005
    # Plain-torch visibility test instead of the fused Triton kernel (tests / machines without Triton).
    reference_path: bool = False


@dataclass(frozen=True)
class ZoneConfig:
    """Box outside which the pipeline computes nothing (scene_pred_pipeline/zone.py): the depth of every camera is
    blanked where its point lies outside, before the tracker, the flow, the rest scene and the static memory.

    min / max are xyz in the zone frame; pose = [t_xyz, axis-angle] of that frame in the world (identity = a world
    box). An application that knows the robot puts the robot base there. No zone (the default) = all points."""

    min: tuple[float, float, float]
    max: tuple[float, float, float]
    pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PipelineConfig:
    ros: RosConfig = field(default_factory=RosConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    scene_cloud: SceneCloudConfig = field(default_factory=SceneCloudConfig)
    static_memory: StaticMemoryConfig = field(default_factory=StaticMemoryConfig)
    zone: ZoneConfig | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    # Loaded from flow.config_path; it is intentionally not duplicated inside
    # the ScenePredictor default.yaml.
    difflow: DifFlowConfig = field(default_factory=DifFlowConfig)


def _construct(dataclass_type, values: dict[str, Any] | None):
    values = dict(values or {})
    if "camera_names" in values and isinstance(values["camera_names"], list):
        values["camera_names"] = tuple(values["camera_names"])
    return dataclass_type(**values)


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping")
    return dict(value)


def _resolve_from(base_dir: Path, value: str) -> str:
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (base_dir / path).resolve())


def _prompt_specs(value: Any, *, name: str) -> tuple[tuple[str, int], ...]:
    """Parse ScenePredictor prompt entries as immutable ``(label, capacity)`` pairs."""
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a YAML list of [label, capacity] entries")

    output: list[tuple[str, int]] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            label = str(item[0]).strip()
            capacity = int(item[1])
        elif isinstance(item, dict):
            raw_label = item.get("name", item.get("text", item.get("prompt")))
            raw_capacity = item.get(
                "capacity", item.get("max_instances", item.get("count", 1))
            )
            if raw_label is None:
                raise ValueError(
                    f"{name} mapping entries need name/text/prompt and capacity"
                )
            label = str(raw_label).strip()
            capacity = int(raw_capacity)
        else:
            raise ValueError(
                f"Each {name} entry must be [label, capacity] or a mapping; got {item!r}"
            )

        if not label:
            raise ValueError(f"{name} contains an empty semantic label")
        if capacity <= 0:
            raise ValueError(
                f"{name} capacity for {label!r} must be > 0, got {capacity}"
            )
        if label in seen:
            raise ValueError(f"{name} contains duplicate semantic class {label!r}")
        seen.add(label)
        output.append((label, capacity))
    return tuple(output)


def _tracker_config(value: Any, *, base_dir: Path) -> TrackerConfig:
    values = _mapping(value, name="tracker")
    has_prompt_keys = "tracked_prompts" in values or "excluded_prompts" in values
    tracked = _prompt_specs(
        values.pop("tracked_prompts", None), name="tracker.tracked_prompts"
    )
    excluded = _prompt_specs(
        values.pop("excluded_prompts", None), name="tracker.excluded_prompts"
    )

    # Preserve the dataclass default only for genuinely old configs that specify
    # neither key. Once either key is present, the supplied lists are authoritative.
    if not has_prompt_keys:
        tracked = TrackerConfig().tracked_prompts

    overlap = {label for label, _ in tracked} & {label for label, _ in excluded}
    if overlap:
        raise ValueError(
            "The same semantic class cannot be both tracked and excluded: "
            + ", ".join(sorted(overlap))
        )
    # An explicitly empty tracked_prompts list selects the static-only mode (no
    # tracker, no DifFlow; see TrackerConfig.static_only). excluded_prompts are
    # meaningless without a tracker.
    if not tracked and excluded:
        raise ValueError(
            "tracker.excluded_prompts requires at least one tracked class "
            "(static-only mode has no tracker to apply exclusions)"
        )

    if "config_path" in values:
        values["config_path"] = _resolve_from(base_dir, str(values["config_path"]))
    if "checkpoint_root" in values:
        values["checkpoint_root"] = _resolve_from(
            base_dir, str(values["checkpoint_root"])
        )
    return TrackerConfig(
        tracked_prompts=tracked,
        excluded_prompts=excluded,
        **values,
    )


def _iteration_config(value: Any) -> DifFlowIterationConfig:
    if isinstance(value, bool):
        raise ValueError("difflow model.iterations must be an integer or mapping")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("difflow model.iterations must be >= 1")
        return DifFlowIterationConfig(value, value, value)

    values = _mapping(value, name="difflow model.iterations")
    required = ("coarse", "middle", "fine")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(
            "difflow model.iterations must define coarse/middle/fine; "
            f"missing {missing}"
        )
    iterations = DifFlowIterationConfig(
        coarse=int(values["coarse"]),
        middle=int(values["middle"]),
        fine=int(values["fine"]),
    )
    if min(iterations.coarse, iterations.middle, iterations.fine) < 1:
        raise ValueError("all DifFlow recurrent iteration counts must be >= 1")
    return iterations


def _number(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: Any, *, name: str) -> float:
    number = _number(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _level(value: Any, *, name: str) -> float:
    level = _number(value, name=name)
    if not 0.0 < level < 1.0:
        raise ValueError(f"{name} must be a coverage level in (0, 1), got {value!r}")
    return level


def _level_entry(table: tuple[tuple[float, Any], ...], level: float, *, name: str) -> Any:
    for key, value in table:
        if math.isclose(key, level, rel_tol=0.0, abs_tol=1.0e-9):
            return value
    raise ValueError(
        f"difflow.uncertainty_head level {level} is not a level of the calibrated "
        f"{name} table (levels: {[key for key, _ in table]})"
    )


def _level_table(value: Any, *, name: str, row_length: int | None) -> tuple[tuple[float, Any], ...]:
    """Parse ``{level: scale}`` (row_length None) or ``{level: [scale per bin]}``."""
    rows: list[tuple[float, Any]] = []
    for raw_level, raw_scale in _mapping(value, name=name).items():
        level = _level(raw_level, name=f"{name} level")
        if any(math.isclose(level, key, rel_tol=0.0, abs_tol=1.0e-9) for key, _ in rows):
            raise ValueError(f"{name} defines level {level} twice")
        if row_length is None:
            scale: Any = _positive(raw_scale, name=f"{name}[{level}]")
        else:
            if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != row_length:
                raise ValueError(
                    f"{name}[{level}] must list {row_length} scales "
                    "(one per displacement bin = len(edges_mm) + 1)"
                )
            scale = tuple(_positive(item, name=f"{name}[{level}]") for item in raw_scale)
        rows.append((level, scale))
    return tuple(sorted(rows, key=lambda row: row[0]))


def _no_extra_keys(keys: Collection[str], *, name: str) -> None:
    if keys:
        raise ValueError(f"Unknown keys in {name}: {sorted(keys)}")


def _known_keys(
    dataclass_type,
    values: dict[str, Any],
    *,
    name: str,
    exclude: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Reject keys of ``values`` that are no field of ``dataclass_type`` (minus ``exclude``)."""
    allowed = {item.name for item in fields(dataclass_type)} - set(exclude)
    _no_extra_keys([key for key in values if key not in allowed], name=name)
    return values


def _calibration_table(value: Any, *, name: str) -> DifFlowCalibrationTable:
    values = _mapping(value, name=name)

    global_values = _mapping(values.pop("global", None), name=f"{name}.global")
    global_scales = _level_table(
        global_values.pop("scales", None), name=f"{name}.global.scales", row_length=None
    )
    _no_extra_keys(global_values, name=f"{name}.global")

    mondrian_values = _mapping(values.pop("mondrian", None), name=f"{name}.mondrian")
    raw_edges = mondrian_values.pop("edges_mm", None) or ()
    if not isinstance(raw_edges, (list, tuple)):
        raise ValueError(f"{name}.mondrian.edges_mm must be a list of displacements in mm")
    edges = tuple(_number(edge, name=f"{name}.mondrian.edges_mm") for edge in raw_edges)
    if any(edge < 0.0 for edge in edges) or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"{name}.mondrian.edges_mm must be non-negative and strictly increasing")
    mondrian_scales = _level_table(
        mondrian_values.pop("scales", None),
        name=f"{name}.mondrian.scales",
        row_length=len(edges) + 1,
    )
    _no_extra_keys(mondrian_values, name=f"{name}.mondrian")
    _no_extra_keys(values, name=name)
    return DifFlowCalibrationTable(
        global_scales=global_scales,
        mondrian_edges_mm=edges,
        mondrian_scales=mondrian_scales,
    )


def _uncertainty_calibration_config(value: Any) -> DifFlowUncertaintyCalibrationConfig:
    base = "difflow.uncertainty_head.calibration"
    values = _mapping(value, name=base)

    tables = _mapping(values.pop("tables", None), name=f"{base}.tables")
    region_tables = {
        region: _calibration_table(tables.pop(region, None), name=f"{base}.tables.{region}")
        for region in CALIBRATION_REGIONS
    }
    _no_extra_keys(tables, name=f"{base}.tables")

    if "level" in values:
        raise ValueError(
            f"{base}.level has moved: difflow.uncertainty_head.level is the safety filter's confidence along a contact "
            "normal (one-sided), difflow.uncertainty_head.display_level the coverage of the 3-D ellipsoids in RViz "
            "(default: level). The calibration only says how the scale of a level is obtained."
        )
    _known_keys(
        DifFlowUncertaintyCalibrationConfig, values, name=base, exclude=CALIBRATION_REGIONS
    )
    if "source" in values:
        values["source"] = str(values["source"] or "").strip()
    if not isinstance(values.get("enable", False), bool):
        raise ValueError(f"{base}.enable must be boolean")
    calibration = DifFlowUncertaintyCalibrationConfig(**region_tables, **values)
    if calibration.region not in CALIBRATION_REGIONS:
        raise ValueError(f"{base}.region must be ellipsoid or ball, got {calibration.region!r}")
    if calibration.mode not in CALIBRATION_MODES:
        raise ValueError(f"{base}.mode must be global or mondrian, got {calibration.mode!r}")
    return calibration


def _uncertainty_head_config(value: Any) -> DifFlowUncertaintyHeadConfig:
    name = "difflow.uncertainty_head"
    values = _mapping(value, name=name)
    calibration = _uncertainty_calibration_config(values.pop("calibration", None))
    _known_keys(DifFlowUncertaintyHeadConfig, values, name=name, exclude=("calibration",))
    if "level" in values:
        values["level"] = _level(values["level"], name=f"{name}.level")
    if values.get("display_level") is not None:
        values["display_level"] = _level(values["display_level"], name=f"{name}.display_level")
    head = DifFlowUncertaintyHeadConfig(calibration=calibration, **values)
    if not isinstance(head.enable, bool):
        raise ValueError(f"{name}.enable must be boolean")
    if head.enable:
        if not str(head.checkpoint).strip():
            raise ValueError(f"{name}.checkpoint is required when enabled")
        # Calibrated: both levels must exist in the table of the configured region and mode.
        if calibration.enable:
            for level in {head.level, head.shown_level}:
                if calibration.mode == "global":
                    calibration.global_scale(level)
                else:
                    calibration.mondrian_bin_scales(level)
    return head


def check_uncertainty_head_meta(meta: Mapping[str, Any], difflow: DifFlowConfig) -> None:
    """Reject a covariance head that does not fit the configured DifFlow backbone.

    * The head reads the finest-level GRU state of the last iteration, which
      depends on the coarse/middle/fine schedule: ``meta['iters']`` ("coarse,
      middle,fine") must equal difflow.model.iterations.
    * A head trained on canonically normalised inputs (``meta['canonical']``)
      needs difflow.preprocessing.canonical_normalization.
    """
    _check_head_iterations(meta, difflow.model.iterations)
    if meta.get("canonical", False) and not difflow.preprocessing.canonical_normalization.enable:
        raise ValueError(
            "DifFlow uncertainty head was trained on canonically normalised inputs "
            "(checkpoint meta canonical: True); enable "
            "difflow.preprocessing.canonical_normalization (and turn "
            "auto_spatial_scale off)"
        )


def _check_head_iterations(meta: Mapping[str, Any], iterations: DifFlowIterationConfig) -> None:
    raw = meta.get("iters")
    if raw is None:
        raise ValueError("DifFlow uncertainty head checkpoint does not record 'iters'")
    if isinstance(raw, bool):
        raise ValueError(f"Invalid uncertainty head 'iters' entry: {raw!r}")
    try:
        if isinstance(raw, int):
            head_iterations = (raw, raw, raw)
        else:
            parts = raw.split(",") if isinstance(raw, str) else list(raw)
            head_iterations = tuple(int(str(part).strip()) for part in parts)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid uncertainty head 'iters' entry: {raw!r}") from error
    expected = (iterations.coarse, iterations.middle, iterations.fine)
    if head_iterations != expected:
        raise ValueError(
            "DifFlow uncertainty head was trained with iterations "
            f"(coarse, middle, fine) = {head_iterations}, but difflow.model.iterations "
            f"is {expected}"
        )


def _object_flow_config(value: Any) -> DifFlowObjectFlowConfig:
    name = "difflow.object_flow"
    values = _known_keys(DifFlowObjectFlowConfig, _mapping(value, name=name), name=name)
    schedule = _known_keys(
        DifFlowScheduleConfig, _mapping(values.pop("scheduled", None), name=f"{name}.scheduled"), name=f"{name}.scheduled"
    )
    if values.get("mode", "joint") not in FLOW_MODES:
        raise ValueError(f"{name}.mode must be one of {FLOW_MODES}, got {values['mode']!r}")
    for key, holder, prefix in (
        ("max_objects", values, name), ("min_points", values, name), ("own_forwards", schedule, f"{name}.scheduled")
    ):
        if key in holder and (isinstance(holder[key], bool) or not isinstance(holder[key], int) or holder[key] < 1):
            raise ValueError(f"{prefix}.{key} must be an integer >= 1")
    for key in ("budget_control", "multi_rate"):
        if key in schedule and not isinstance(schedule[key], bool):
            raise ValueError(f"{name}.scheduled.{key} must be boolean")
    if "context_cell_m" in values:
        values["context_cell_m"] = _positive(values["context_cell_m"], name=f"{name}.context_cell_m")
    if "target_cycle_ms" in schedule:
        schedule["target_cycle_ms"] = _positive(schedule["target_cycle_ms"], name=f"{name}.scheduled.target_cycle_ms")
    return DifFlowObjectFlowConfig(scheduled=DifFlowScheduleConfig(**schedule), **values)


def _load_difflow_config(path: Path) -> DifFlowConfig:
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    raw = _mapping(raw, name=f"DifFlow config {path}")

    runtime = _construct(
        DifFlowRuntimeConfig,
        _mapping(raw.get("runtime"), name="difflow.runtime"),
    )

    model_values = _mapping(raw.get("model"), name="difflow.model")
    model_iterations = _iteration_config(model_values.pop("iterations", 4))
    model = DifFlowModelConfig(
        iterations=model_iterations,
        **model_values,
    )

    preprocessing_values = _mapping(
        raw.get("preprocessing"), name="difflow.preprocessing"
    )
    spatial_scale = _construct(
        DifFlowSpatialScaleConfig,
        _mapping(
            preprocessing_values.pop("auto_spatial_scale", None),
            name="difflow.preprocessing.auto_spatial_scale",
        ),
    )

    canonical_values = _known_keys(
        DifFlowCanonicalNormalizationConfig,
        _mapping(
            preprocessing_values.pop("canonical_normalization", None),
            name="difflow.preprocessing.canonical_normalization",
        ),
        name="difflow.preprocessing.canonical_normalization",
    )
    if "model_center" in canonical_values:
        center = canonical_values["model_center"]
        if not isinstance(center, (list, tuple)) or len(center) != 3:
            raise ValueError(
                "difflow.preprocessing.canonical_normalization.model_center "
                "must have 3 entries"
            )
        canonical_values["model_center"] = tuple(
            _number(
                value,
                name="difflow.preprocessing.canonical_normalization.model_center",
            )
            for value in center
        )
    canonical_normalization = _construct(
        DifFlowCanonicalNormalizationConfig, canonical_values
    )

    outlier_filter = _construct(
        DifFlowOutlierFilterConfig,
        _mapping(
            preprocessing_values.pop("outlier_filter", None),
            name="difflow.preprocessing.outlier_filter",
        ),
    )
    preprocessing = DifFlowPreprocessingConfig(
        auto_spatial_scale=spatial_scale,
        canonical_normalization=canonical_normalization,
        outlier_filter=outlier_filter,
        **preprocessing_values,
    )
    recovery = _construct(
        DifFlowRecoveryConfig,
        _mapping(raw.get("recovery"), name="difflow.recovery"),
    )
    uncertainty_head = _uncertainty_head_config(raw.get("uncertainty_head"))
    flow_guard_values = _known_keys(
        DifFlowFlowGuardConfig,
        _mapping(raw.get("flow_guard"), name="difflow.flow_guard"),
        name="difflow.flow_guard",
    )
    if not isinstance(flow_guard_values.get("enabled", False), bool):
        raise ValueError("difflow.flow_guard.enabled must be boolean")
    for key in ("min_displacement_m", "support_radius_m"):
        if key in flow_guard_values:
            flow_guard_values[key] = _positive(flow_guard_values[key], name=f"difflow.flow_guard.{key}")
    flow_guard = DifFlowFlowGuardConfig(**flow_guard_values)
    object_flow = _object_flow_config(raw.get("object_flow"))

    if runtime.cuda_graph_warmup < 1:
        raise ValueError("difflow.runtime.cuda_graph_warmup must be >= 1")
    if runtime.compile_mode not in ("none", "default", "max-autotune"):
        raise ValueError(
            f"difflow.runtime.compile_mode must be none, default or max-autotune, got {runtime.compile_mode!r}"
        )
    if preprocessing.fps_points < 1024:
        raise ValueError("difflow.preprocessing.fps_points must be >= 1024")
    if preprocessing.second_candidate_ratio <= 1.0:
        raise ValueError("difflow.preprocessing.second_candidate_ratio must be > 1")
    if preprocessing.final_selection not in {"fps", "uniform"}:
        raise ValueError("difflow.preprocessing.final_selection must be fps or uniform")
    if preprocessing.point_buckets is not None:
        buckets = [int(value) for value in preprocessing.point_buckets]
        # DifFlow3D's smallest input (difflow3d.model.encoder.MIN_INPUT_POINTS): below 1024 the pyramid is scaled.
        if not buckets or min(buckets) < 256 or max(buckets) > preprocessing.fps_points or any(b % 16 for b in buckets):
            raise ValueError(
                "difflow.preprocessing.point_buckets must lie in "
                "[256, fps_points] and be multiples of 16"
            )
    level1_points = model.level1_points
    if (
        isinstance(level1_points, bool)
        or not isinstance(level1_points, int)
        or level1_points < 1024
    ):
        raise ValueError(
            f"difflow.model.level1_points must be an integer >= 1024, got {level1_points!r}"
        )
    # The runner's buckets default to (fps_points,). An input of at most 1024 anchors is its own level 1
    # (scaled pyramid below 1024); larger inputs sample level 1 and must hold at least level1_points.
    buckets = [int(value) for value in (preprocessing.point_buckets or (preprocessing.fps_points,))]
    too_small = [bucket for bucket in buckets if 1024 < bucket < level1_points]
    if too_small:
        raise ValueError(
            f"difflow.preprocessing point buckets {too_small} are smaller than "
            f"difflow.model.level1_points={level1_points}; every bucket above "
            "1024 must be at least level1_points"
        )
    if model.fast_top_level_min_points > 0 and not preprocessing.sort_anchors_morton:
        raise ValueError(
            "difflow.model.fast_top_level_min_points requires "
            "difflow.preprocessing.sort_anchors_morton: true"
        )
    if preprocessing.auto_spatial_scale.target_model_volume <= 0.0:
        raise ValueError(
            "difflow.preprocessing.auto_spatial_scale.target_model_volume "
            "must be positive"
        )
    if preprocessing.auto_spatial_scale.fixed_spatial_scale <= 0.0:
        raise ValueError(
            "difflow.preprocessing.auto_spatial_scale.fixed_spatial_scale "
            "must be positive"
        )
    canonical = preprocessing.canonical_normalization
    if not isinstance(canonical.enable, bool):
        raise ValueError(
            "difflow.preprocessing.canonical_normalization.enable must be boolean"
        )
    if canonical.enable and preprocessing.auto_spatial_scale.enable:
        raise ValueError(
            "difflow.preprocessing.canonical_normalization replaces auto_spatial_scale; "
            "set preprocessing.auto_spatial_scale.enable: false"
        )
    _positive(
        canonical.model_radius,
        name="difflow.preprocessing.canonical_normalization.model_radius",
    )
    if _number(
        canonical.scale_ratio,
        name="difflow.preprocessing.canonical_normalization.scale_ratio",
    ) <= 1.0:
        raise ValueError(
            "difflow.preprocessing.canonical_normalization.scale_ratio must be > 1"
        )
    _positive(
        canonical.center_shift,
        name="difflow.preprocessing.canonical_normalization.center_shift",
    )

    if not isinstance(preprocessing.outlier_filter.detailed_output, bool):
        raise ValueError(
            "difflow.preprocessing.outlier_filter.detailed_output must be boolean"
        )
    ratio = preprocessing.outlier_filter.min_component_size_ratio
    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            "difflow.preprocessing.outlier_filter."
            "min_component_size_ratio must be in [0, 1)"
        )
    if recovery.softmax_sigma_m <= 0.0:
        raise ValueError("difflow.recovery.softmax_sigma_m must be positive")

    if object_flow.mode == "scheduled" and not preprocessing.canonical_normalization.enable:
        # the rows of the batched forward are normalised per object, which is the canonical normalisation
        raise ValueError("difflow.object_flow.mode scheduled needs preprocessing.canonical_normalization.enable: true")

    return DifFlowConfig(
        runtime=runtime,
        model=model,
        preprocessing=preprocessing,
        recovery=recovery,
        uncertainty_head=uncertainty_head,
        flow_guard=flow_guard,
        object_flow=object_flow,
    )


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    raw = _mapping(raw, name=f"ScenePredictor config {config_path}")
    return load_config_from_mapping(raw, base_dir=config_path.parent)


def _scene_cloud_config(value: Any) -> SceneCloudConfig:
    values = dict(_mapping(value, name="scene_cloud"))
    for key in ("workspace_min", "workspace_max"):
        if values.get(key) is not None:
            bounds = tuple(float(v) for v in values[key])
            if len(bounds) != 3:
                raise ValueError(f"scene_cloud.{key} must have 3 entries")
            values[key] = bounds
    cfg = _construct(SceneCloudConfig, values)
    if (cfg.workspace_min is None) != (cfg.workspace_max is None):
        raise ValueError("scene_cloud.workspace_min and workspace_max must be set together")
    if cfg.voxel_size_m is not None and not (math.isfinite(cfg.voxel_size_m) and cfg.voxel_size_m > 0.0):
        raise ValueError("scene_cloud.voxel_size_m must be a positive number or null")
    if not (0.0 <= cfg.depth_min_m < cfg.depth_max_m):
        raise ValueError("scene_cloud.depth_min_m/depth_max_m must satisfy 0 <= min < max")
    if cfg.publish_hz < 0.0 or not math.isfinite(cfg.publish_hz):
        raise ValueError("scene_cloud.publish_hz must be finite and >= 0")
    return cfg


def _static_memory_config(value: Any) -> StaticMemoryConfig:
    cfg = _construct(StaticMemoryConfig, _mapping(value, name="static_memory"))
    for name in ("depth_sigma_a_m", "depth_sigma_b_per_m", "margin_sigmas", "min_margin_m"):
        v = float(getattr(cfg, name))
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"static_memory.{name} must be finite and >= 0")
    if int(cfg.neighbourhood) < 1 or int(cfg.neighbourhood) % 2 == 0:
        raise ValueError("static_memory.neighbourhood must be an odd positive integer")
    if int(cfg.empty_frames_to_delete) < 1:
        raise ValueError("static_memory.empty_frames_to_delete must be >= 1")
    if int(cfg.silhouette_px) < 0 or int(cfg.silhouette_px) > 64:
        raise ValueError("static_memory.silhouette_px must be in 0 .. 64")
    if int(cfg.min_observations_to_hold) < 0:
        raise ValueError("static_memory.min_observations_to_hold must be >= 0")
    if int(cfg.seen_unrefreshed_frames_to_delete) < 0:
        raise ValueError("static_memory.seen_unrefreshed_frames_to_delete must be >= 0")
    if int(cfg.unknown_frames_to_delete) < 0:
        raise ValueError("static_memory.unknown_frames_to_delete must be >= 0")
    if not (math.isfinite(float(cfg.young_near_robot_sdf_m)) and float(cfg.young_near_robot_sdf_m) >= 0.0):
        raise ValueError("static_memory.young_near_robot_sdf_m must be finite and >= 0")
    if not (math.isfinite(float(cfg.robot_carve_sdf_m)) and float(cfg.robot_carve_sdf_m) >= 0.0):
        raise ValueError("static_memory.robot_carve_sdf_m must be finite and >= 0")
    if int(cfg.max_points) < 0:
        raise ValueError("static_memory.max_points must be >= 0")
    if int(cfg.confirm_observations) < 1:
        raise ValueError("static_memory.confirm_observations must be >= 1")
    if int(cfg.candidate_hold_frames) < 0:
        raise ValueError("static_memory.candidate_hold_frames must be >= 0")
    return cfg


def _zone_config(value: Any) -> ZoneConfig | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "all", "off"}:
        return None
    values = _mapping(value, name="zone")
    unknown = set(values) - {"min", "max", "pose"}
    if unknown or "min" not in values or "max" not in values:
        raise ValueError("zone takes `min: [x, y, z]`, `max: [x, y, z]` and optionally `pose: [t_xyz, axis-angle]` "
                         "(or `zone: none` for all points)" + (f"; unknown: {sorted(unknown)}" if unknown else ""))
    try:
        lo, hi = (tuple(float(v) for v in values[key]) for key in ("min", "max"))
        pose = tuple(float(v) for v in values.get("pose", (0.0,) * 6))
    except (TypeError, ValueError) as exc:
        raise ValueError("zone.min / zone.max / zone.pose must be lists of numbers") from exc
    if len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(v) for v in lo + hi) or not all(a < b for a, b in zip(lo, hi)):
        raise ValueError("zone.min / zone.max must be finite xyz with min < max")
    if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
        raise ValueError("zone.pose needs 6 finite values [t_xyz, axis-angle]")
    return ZoneConfig(min=lo, max=hi, pose=pose)


def load_config_from_mapping(raw: dict[str, Any], *, base_dir: str | Path) -> PipelineConfig:
    """Build a PipelineConfig from an already-parsed mapping.

    Relative paths (tracker/flow config_path, repo_path) resolve against
    ``base_dir``. Used by load_config() and by embedding applications whose
    own yaml carries the ScenePredictor settings as one section.
    """
    raw = _mapping(raw, name="ScenePredictor config")
    base_dir = Path(base_dir)

    flow_values = _mapping(raw.get("flow"), name="flow")
    if "enabled" in flow_values:
        raise ValueError(
            "flow.enabled has been removed: DifFlow is always enabled in "
            "ScenePredictor. Remove the key from default.yaml."
        )
    if "input_voxel_size_m" in flow_values:
        raise ValueError(
            "flow.input_voxel_size_m has been removed. ScenePredictor now reads "
            "shared_voxel_grid.voxel_size_m directly from the upstream tracker "
            "configuration."
        )

    if "config_path" in flow_values:
        flow_values["config_path"] = _resolve_from(
            base_dir, str(flow_values["config_path"])
        )
    if "repo_path" in flow_values:
        flow_values["repo_path"] = _resolve_from(
            base_dir, str(flow_values["repo_path"])
        )
    flow = _construct(FlowConfig, flow_values)

    difflow_config_path = Path(flow.config_path).expanduser().resolve()
    difflow = _load_difflow_config(difflow_config_path)

    ros = _construct(RosConfig, raw.get("ros"))
    if not ros.camera_names:
        raise ValueError("ros.camera_names must contain at least one camera")
    if len(set(ros.camera_names)) != len(ros.camera_names):
        raise ValueError("ros.camera_names must not contain duplicates")
    if ros.queue_depth < 1:
        raise ValueError("ros.queue_depth must be >= 1")
    if ros.sync_slop_seconds < 0.0:
        raise ValueError("ros.sync_slop_seconds must be >= 0")
    if ros.multiview_sync_slop_seconds < 0.0:
        raise ValueError("ros.multiview_sync_slop_seconds must be >= 0")
    if ros.tf_timeout_ms < 0.0:
        raise ValueError("ros.tf_timeout_ms must be >= 0")

    output_values = _mapping(raw.get("output"), name="output")
    if "velocity_marker_scale" in output_values:
        raise ValueError(
            "output.velocity_marker_scale has been removed. Use "
            "output.velocity_marker_scale_factor instead; marker length is now "
            "velocity * actual_flow_dt * factor."
        )
    for key in ("visualization_min", "visualization_max"):
        if output_values.get(key) is not None:
            value = tuple(float(v) for v in output_values[key])
            if len(value) != 3 or not all(math.isfinite(v) for v in value):
                raise ValueError(f"output.{key} must be [x, y, z] in meters or null")
            output_values = {**output_values, key: value}
    if (output_values.get("visualization_min") is None) != (output_values.get("visualization_max") is None):
        raise ValueError("output.visualization_min and visualization_max must be set together")
    output = _construct(OutputConfig, output_values)
    visualization_publish_hz = float(output.visualization_publish_hz)
    if not math.isfinite(visualization_publish_hz) or visualization_publish_hz < 0.0:
        raise ValueError(
            "output.visualization_publish_hz must be finite and >= 0 "
            "(0 disables visualization throttling)"
        )
    velocity_marker_scale_factor = float(output.velocity_marker_scale_factor)
    if not math.isfinite(velocity_marker_scale_factor) or velocity_marker_scale_factor < 0.0:
        raise ValueError(
            "output.velocity_marker_scale_factor must be finite and >= 0"
        )
    if not isinstance(output.publish_uncertainty_markers, bool):
        raise ValueError("output.publish_uncertainty_markers must be boolean")
    uncertainty_marker_max = output.uncertainty_marker_max
    if (
        isinstance(uncertainty_marker_max, bool)
        or not isinstance(uncertainty_marker_max, int)
        or uncertainty_marker_max < 1
    ):
        raise ValueError("output.uncertainty_marker_max must be an integer >= 1")
    uncertainty_marker_alpha = _number(
        output.uncertainty_marker_alpha, name="output.uncertainty_marker_alpha"
    )
    if not 0.0 < uncertainty_marker_alpha <= 1.0:
        raise ValueError(
            f"output.uncertainty_marker_alpha must be in (0, 1], got {uncertainty_marker_alpha!r}"
        )
    _positive(
        output.uncertainty_marker_publish_hz, name="output.uncertainty_marker_publish_hz"
    )

    tracker = _tracker_config(raw.get("tracker"), base_dir=base_dir)
    scene_cloud = _scene_cloud_config(raw.get("scene_cloud"))
    if tracker.static_only and scene_cloud.enabled and scene_cloud.voxel_size_m is None:
        raise ValueError(
            "static-only mode (empty tracker.tracked_prompts) needs scene_cloud.voxel_size_m, "
            "since no tracker lattice is available to reuse"
        )

    return PipelineConfig(
        ros=ros,
        tracker=tracker,
        flow=flow,
        recovery=_construct(RecoveryConfig, raw.get("recovery")),
        output=output,
        scene_cloud=scene_cloud,
        static_memory=_static_memory_config(raw.get("static_memory")),
        zone=_zone_config(raw.get("zone")),
        runtime=_construct(RuntimeConfig, raw.get("runtime")),
        difflow=difflow,
    )
