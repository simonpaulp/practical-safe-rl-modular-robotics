#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import math
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import mujoco
import trimesh
from ament_index_python.packages import get_package_share_directory
from mujoco import mjx

TOP_LEVEL_URDF_TAGS_TO_KEEP = {"link", "joint", "material", "mujoco"}
DEFAULT_CONTACT_EXCLUDES = [("joint0", "joint0_distal")]

# Gravity is disabled by default for generated scenes because this converter is
# primarily used for position-controlled arm manipulation tasks where gravity
# compensation is handled by the onboard robot controller
MUJOCO_DISABLED_GRAVITY = (0.0, 0.0, 0.0)
MUJOCO_DEFAULT_GRAVITY = (0.0, 0.0, -9.81)

# This is the action joint order for the arm part of the generated model.
# The six robot joints must stay explicit and ordered even if we later add
# auxiliary joints such as gripper fingers.
CANONICAL_ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
)

ADD_GENERATED_GRIPPER = True

GRIPPER_PARENT_LINK_NAME = "tool"
GRIPPER_BODY_LINK_NAME = "gripper"
GRIPPER_FIXED_JOINT_NAME = "tool__gripper"
GRIPPER_LEFT_FINGER_LINK_NAME = "gripper_left_finger"
GRIPPER_RIGHT_FINGER_LINK_NAME = "gripper_right_finger"
GRIPPER_LEFT_FINGER_JOINT_NAME = "gripper_left_finger_joint"
GRIPPER_RIGHT_FINGER_JOINT_NAME = "gripper_right_finger_joint"

GENERATED_GRIPPER_MOVABLE_JOINT_NAMES: tuple[str, ...] = (
    GRIPPER_LEFT_FINGER_JOINT_NAME,
    GRIPPER_RIGHT_FINGER_JOINT_NAME,
)

# Generated meshes live in the same repo as this conversion script rather than
# in the source ROS package tree, so use a dedicated prefix to resolve only
# those mesh paths relative to this script without changing how xacro/package://
# meshes are resolved.
GENERATED_URDF_RELATIVE_MESH_PREFIX = "generated://"

GRIPPER_BODY_VISUAL_MESH_FILENAME = f"{GENERATED_URDF_RELATIVE_MESH_PREFIX}gripper-body-without-fingers-simplified.stl"
GRIPPER_FINGER_VISUAL_MESH_FILENAME = f"{GENERATED_URDF_RELATIVE_MESH_PREFIX}gripper-finger.stl"

# Transform from tool frame to gripper frame (needed because flange attachment point on top of "tool" does not have a frame)
GRIPPER_MOUNT_TO_TOOL_XYZ = (0.0, 0.0, 0.078)
GRIPPER_MOUNT_TO_TOOL_RPY = (0.0, 0.0, 0.0)

GRIPPER_BODY_VISUAL_ORIGIN_XYZ = (0.0, 0.0, 0.02)
GRIPPER_BODY_VISUAL_ORIGIN_RPY = (0.0, 1.57, 0.0)

# Approximate the gripper body inertia with a box and total mass 0.25 kg.
#   X = thickness = first value in GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ
#   Y = width     = second value in GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ
#   Z = length    = third value in GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ
# Box center is halfway forward from the mounting face.
GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ = (0.032, 0.056, 0.070)
GRIPPER_BODY_COLLISION_ORIGIN_XYZ = (0.0, 0.0, 0.035)
GRIPPER_BODY_COLLISION_ORIGIN_RPY = (0.0, 0.0, 0.0)
GRIPPER_BODY_APPROX_MASS = 0.25

# Two independent slide joints are easier to model, while a higher-level wrapper
# outside this conversion script can later map a binary open/close command onto
# the pair of finger actuators.
GRIPPER_FINGER_STROKE = 0.010
GRIPPER_FINGER_JOINT_LIMIT_EFFORT = 20.0
GRIPPER_FINGER_JOINT_LIMIT_VELOCITY = 0.20

GRIPPER_LEFT_FINGER_JOINT_ORIGIN_XYZ = (0.0, 0.0, 0.02)
GRIPPER_LEFT_FINGER_JOINT_ORIGIN_RPY = (0.0, 0.0, 3.14159)
GRIPPER_LEFT_FINGER_JOINT_AXIS_XYZ = (0.0, 1.0, 0.0)

GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_XYZ = (0.0, 0.0, 0.02)
GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_RPY = (0.0, 0.0, 0.0)
GRIPPER_RIGHT_FINGER_JOINT_AXIS_XYZ = (0.0, 1.0, 0.0)

GRIPPER_LEFT_FINGER_VISUAL_ORIGIN_XYZ = (0.0, 0.0, 0.0)
GRIPPER_LEFT_FINGER_VISUAL_ORIGIN_RPY = (0.0, 1.57, 0.0)
GRIPPER_RIGHT_FINGER_VISUAL_ORIGIN_XYZ = (0.0, 0.0, 0.0)
GRIPPER_RIGHT_FINGER_VISUAL_ORIGIN_RPY = (0.0, 1.57, 0.0)

# Represent each finger collision with a single simple body-frame box instead of
# the visual mesh. These are full URDF box sizes, not MuJoCo half-extents.
# The same body-frame box is used for both fingers; the left finger body is
# already mirrored by its 180-degree z rotation, so a shared local box
# definition remains mirrored correctly in world coordinates.
GRIPPER_FINGER_COLLISION_BOX_SIZE_XYZ = (0.02, 0.010, 0.10)
GRIPPER_FINGER_COLLISION_ORIGIN_XYZ = (-0.002, 0.022, 0.055)
GRIPPER_FINGER_COLLISION_ORIGIN_RPY = (0.0, 0.0, 0.0)

# Touch sensors are MuJoCo-specific, so they are added after URDF import as
# visible box sites attached to each finger body. These sizes are MuJoCo site
# half-extents. Tune the positions/orientations to cover the flat rectangular
# finger-pad contact area, not necessarily the whole finger mesh.
GRIPPER_LEFT_FINGER_TOUCH_SITE_NAME = "gripper_left_finger_touch_site"
GRIPPER_RIGHT_FINGER_TOUCH_SITE_NAME = "gripper_right_finger_touch_site"
GRIPPER_LEFT_FINGER_TOUCH_SENSOR_NAME = "gripper_left_finger_touch"
GRIPPER_RIGHT_FINGER_TOUCH_SENSOR_NAME = "gripper_right_finger_touch"

GRIPPER_LEFT_FINGER_TOUCH_SITE_POS_XYZ = (0.002, -0.019, 0.08)
GRIPPER_LEFT_FINGER_TOUCH_SITE_RPY = (0.0, 0.0, 1.57)
GRIPPER_RIGHT_FINGER_TOUCH_SITE_POS_XYZ = (0.002, -0.019, 0.08)
GRIPPER_RIGHT_FINGER_TOUCH_SITE_RPY = (0.0, 0.0, 1.57)

GRIPPER_FINGER_TOUCH_SITE_SIZE_XYZ = (0.0025, 0.010, 0.025)
GRIPPER_FINGER_TOUCH_SITE_RGBA = "0 1 0 0.35"

# Fixed MuJoCo-only TCP site attached to the common gripper body frame.
# It is centered between the two fingers at the nominal symmetric midpoint
# implied by the current finger-joint origins and touch-site locations, then
# shifted along the gripper-frame +z axis by this configurable offset.
GRIPPER_TCP_SITE_NAME = "gripper_tcp_site"
GRIPPER_TCP_SITE_Z_OFFSET = 0.0
GRIPPER_TCP_SITE_SIZE = (0.005,)
GRIPPER_TCP_SITE_RGBA = "0 0 1 0.5"

ADD_GENERATED_WRIST_CAMERA = True

WRIST_CAMERA_PARENT_LINK_NAME = GRIPPER_BODY_LINK_NAME
WRIST_CAMERA_LINK_NAME = "wrist_camera_mount"
WRIST_CAMERA_FIXED_JOINT_NAME = "gripper__wrist_camera_mount"
WRIST_CAMERA_VISUAL_MESH_FILENAME = f"{GENERATED_URDF_RELATIVE_MESH_PREFIX}wrist-camera-mount-assembly.stl"

WRIST_CAMERA_MOUNT_TO_GRIPPER_XYZ = (0.0, 0.0, 0.0)
WRIST_CAMERA_MOUNT_TO_GRIPPER_RPY = (0.0, 0.0, 0.0)

WRIST_CAMERA_VISUAL_ORIGIN_XYZ = (0.0, 0.0, 0.0)
WRIST_CAMERA_VISUAL_ORIGIN_RPY = (0.0, 0.0, 0.0)

# The high-resolution STL is visual-only. Collision is intentionally represented
# by two simple boxes: one for the camera housing and one for the bracket/mount.
# These are full URDF box sizes.
WRIST_CAMERA_BODY_COLLISION_BOX_SIZE_XYZ = (0.03, 0.08, 0.07)
WRIST_CAMERA_BODY_COLLISION_ORIGIN_XYZ = (-0.145, 0.0, 0.03)
WRIST_CAMERA_BODY_COLLISION_ORIGIN_RPY = (0.0, 0.0, 0.0)

WRIST_CAMERA_MOUNT_COLLISION_BOX_SIZE_XYZ = (0.15, 0.065, 0.02)
WRIST_CAMERA_MOUNT_COLLISION_ORIGIN_XYZ = (-0.07, 0, 0.01)
WRIST_CAMERA_MOUNT_COLLISION_ORIGIN_RPY = (0.0, 0.0, 0.0)

WRIST_CAMERA_ASSEMBLY_APPROX_MASS = 0.12
WRIST_CAMERA_INERTIAL_ORIGIN_XYZ = (0.0, 0.0, -0.015)
WRIST_CAMERA_INERTIAL_BOX_SIZE_XYZ = (0.080, 0.060, 0.090)

# MuJoCo cameras look along their local -Z axis. With this default rotation,
# the camera optical axis points along the wrist-camera body-frame +Z axis.
WRIST_CAMERA_NAME = "wrist_camera"
WRIST_CAMERA_POS_XYZ = (-0.155, 0.0, 0.055)
WRIST_CAMERA_RPY = (3.14159, 0.6, 0.0)
WRIST_CAMERA_FOVY = 87.0
WRIST_CAMERA_RESOLUTION = (640, 480)
WRIST_CAMERA_OPTICAL_SITE_NAME = "wrist_camera_optical_site"
WRIST_CAMERA_OPTICAL_SITE_SIZE = (0.008,)
WRIST_CAMERA_OPTICAL_SITE_RGBA = "1 0.6 0 0.8"

FIND_OBJECT_CAMPROJECTION_SENSOR_NAME = "object_camprojection"
FIND_OBJECT_CAMPROJECTION_SENSOR_NAME = "object_camprojection"
FIND_OBJECT_FRAMEPOS_SENSOR_NAME = "object_camera_framepos"

HOME_KEYFRAME_NAME = "home"

# Contact sensors used by the MJX RL environment for collision termination.
# The self-contact sensor can live in the robot MJCF, the floor-contact sensor references the task/scene floor geom, so it must be
# injected into scene XML files that include the robot and define geom="floor".
ROBOT_CONTACT_SUBTREE_BODY_NAME = "joint0"
FLOOR_GEOM_NAME = "floor"
ROBOT_SELF_CONTACT_SENSOR_NAME = "robot_self_contact"
ROBOT_FLOOR_CONTACT_SENSOR_NAME = "robot_floor_contact"

# The sliding finger links still need small non-zero inertials so MuJoCo can
# simulate them as dynamic slide-joint bodies, but these placeholder masses are
# kept negligible so they do not materially change the total payload mass.
# Keep the placeholder inertia aligned with the single-box collision
# approximation so the tiny finger mass is at least self-consistent.
GRIPPER_FINGER_PLACEHOLDER_MASS = 1.0e-2
GRIPPER_FINGER_PLACEHOLDER_BOX_SIZE_XYZ = GRIPPER_FINGER_COLLISION_BOX_SIZE_XYZ
GRIPPER_FINGER_PLACEHOLDER_INERTIAL_ORIGIN_XYZ = GRIPPER_FINGER_COLLISION_ORIGIN_XYZ

# Only synthesize collisions for links that are intentionally simplified later.
# Converting every visual-only link into collision would make decorative meshes
# or empty kinematic helper links collide accidentally. The RobCo end-effector
# link is named "tool", and this script later replaces "tool_collision" with a
# fitted primitive, so using the visual mesh here is only a temporary fitting
# source for tools that ship without a dedicated collision mesh.
FALLBACK_COLLISION_FROM_VISUAL_LINK_NAMES = {"tool"}

GEOM_TYPE_NAMES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


@dataclass(frozen=True)
class ContactPair:
    geom1_name: str
    body1_name: str
    geom2_name: str
    body2_name: str


@dataclass(frozen=True)
class ContactSamplingSummary:
    max_ncon: int
    max_nefc: int
    max_floor_or_world_ncon: int
    max_robot_only_ncon: int


@dataclass(frozen=True)
class ManualCollisionOverride:
    mesh_file_suffix: str
    geom_type: str
    pos: str
    size: str
    reason: str


@dataclass(frozen=True)
class RobcoActuatorMetadata:
    module_name: str
    module_type: str
    rated_torque: float
    peak_torque: float
    max_velocity: float
    q_upper_hard: float
    q_lower_hard: float
    q_safety_margin: float
    rated_current: float
    peak_current: float
    power: float
    gear_ratio: float
    motor_inertia: float
    friction_coulomb: float
    friction_viscous: float
    motor_encoder_resolution: int
    link_encoder_resolution: int


@dataclass(frozen=True)
class JointControlConfig:
    actuator_kp: float
    actuator_dampratio: float
    actuator_ctrlrange: tuple[float, float] | None
    actuator_forcerange: tuple[float, float] | None
    joint_damping: float
    joint_frictionloss: float
    joint_armature: float
    joint_actuatorfrcrange: tuple[float, float] | None
    joint_hard_range: tuple[float, float] | None = None
    joint_velocity_limit: float | None = None
    robco_actuator_metadata: RobcoActuatorMetadata | None = None


@dataclass(frozen=True)
class TouchSensorConfig:
    body_name: str
    site_name: str
    sensor_name: str
    site_pos_xyz: tuple[float, float, float]
    site_rpy: tuple[float, float, float]
    site_size_xyz: tuple[float, float, float]
    site_rgba: str


@dataclass(frozen=True)
class ContactSensorConfig:
    sensor_name: str
    subtree1: str | None = None
    subtree2: str | None = None
    geom1: str | None = None
    geom2: str | None = None
    body1: str | None = None
    body2: str | None = None
    data: str = "found"
    num: int = 1
    reduce: str = "maxforce"


MANUAL_TOOL_COLLISION_OVERRIDES = [
    ManualCollisionOverride(
        mesh_file_suffix="1002_E86-IO-ISO50/E86-IO-ISO50.stl",
        geom_type="cylinder",
        pos="0 0 0.04",
        size="0.055 0.038",
        reason=(
            "The automatic MuJoCo mesh-to-primitive fitting aligns this mostly cylindrical "
            "tool with the mesh principal axes, which produces a visibly tilted primitive. "
            "Use a manually body-frame-aligned cylinder instead."
        ),
    ),
]

# RobCo actuator metadata, intentionally updates only actuator/joint-side properties:
#   - output-side torque limits
#   - output-side passive Coulomb/viscous friction
#   - reflected motor inertia as MuJoCo joint armature
#   - hard joint range and safe controller range
# Link masses, centers of mass, and inertias are left untouched because the source meshes/primitive link data already cover them in the current pipeline.
# MuJoCo position actuators do not directly enforce a maximum joint velocity. The max_velocity values are therefore stored as custom metadata for the MJX
# environment/control wrapper to consume later, e.g. by rate-limiting target position changes: abs(q_target_t - q_target_{t-1}) <= max_velocity * dt.
ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE = "peak_torque"

# Position-servo stiffness for the six canonical arm joints, in
# CANONICAL_ARM_JOINT_NAMES order:
#   joint0_joint, joint1_joint, joint2_joint, joint3_joint, joint4_joint, joint5_joint
ROBCO_POSITION_SERVO_KP_BY_ARM_JOINT_NAME: dict[str, float] = {
    "joint0_joint": 300.0,
    "joint1_joint": 300.0,
    "joint2_joint": 100.0,
    "joint3_joint": 75.0,
    "joint4_joint": 50.0,
    "joint5_joint": 30.0,
}

ROBCO_POSITION_SERVO_DAMPRATIO = 1.0

ROBCO_ACTUATOR_CUSTOM_NUMERIC_FIELD_NAMES: tuple[str, ...] = (
    "rated_torque",
    "peak_torque",
    "selected_torque_limit",
    "max_velocity",
    "q_lower_hard",
    "q_upper_hard",
    "q_lower_safe",
    "q_upper_safe",
    "q_safety_margin",
    "gear_ratio",
    "motor_inertia",
    "reflected_motor_inertia",
    "friction_coulomb",
    "friction_viscous",
    "rated_current",
    "peak_current",
    "power",
    "motor_encoder_resolution",
    "link_encoder_resolution",
)

ROBCO_D86_B_ACTUATOR_METADATA = RobcoActuatorMetadata(
    module_name="D86-B",
    module_type="Drive",
    rated_torque=44.5,
    peak_torque=104.0,
    max_velocity=5.60,
    q_upper_hard=6.2832,
    q_lower_hard=-6.2832,
    q_safety_margin=1.5708,
    rated_current=7.632,
    peak_current=24.70,
    power=462.0,
    gear_ratio=101.0,
    motor_inertia=6.473e-5,
    friction_coulomb=2.0,
    friction_viscous=2.0,
    motor_encoder_resolution=524288,
    link_encoder_resolution=524288,
)

ROBCO_D116_C_ACTUATOR_METADATA = RobcoActuatorMetadata(
    module_name="D116-C",
    module_type="Drive",
    rated_torque=116.7,
    peak_torque=246.0,
    max_velocity=4.5,
    q_upper_hard=6.2832,
    q_lower_hard=-6.2832,
    q_safety_margin=1.5708,
    rated_current=15.529,
    peak_current=59.10,
    power=817.0,
    gear_ratio=101.0,
    motor_inertia=25.867e-5,
    friction_coulomb=4.0,
    friction_viscous=4.0,
    motor_encoder_resolution=1048576,
    link_encoder_resolution=1048576,
)

ROBCO_BD116_C_ACTUATOR_METADATA = RobcoActuatorMetadata(
    module_name="BD116-C",
    module_type="BaseDrive",
    rated_torque=116.7,
    peak_torque=246.0,
    max_velocity=4.5,
    q_upper_hard=6.2832,
    q_lower_hard=-6.2832,
    q_safety_margin=1.5708,
    rated_current=15.529,
    peak_current=59.10,
    power=817.0,
    gear_ratio=101.0,
    motor_inertia=25.867e-5,
    friction_coulomb=4.0,
    friction_viscous=4.0,
    motor_encoder_resolution=1048576,
    link_encoder_resolution=1048576,
)

ROBCO_ACTUATOR_METADATA_BY_ARM_JOINT_NAME: dict[str, RobcoActuatorMetadata] = {
    "joint0_joint": ROBCO_BD116_C_ACTUATOR_METADATA,
    "joint1_joint": ROBCO_D116_C_ACTUATOR_METADATA,
    "joint2_joint": ROBCO_D86_B_ACTUATOR_METADATA,
    "joint3_joint": ROBCO_D86_B_ACTUATOR_METADATA,
    "joint4_joint": ROBCO_D86_B_ACTUATOR_METADATA,
    "joint5_joint": ROBCO_D86_B_ACTUATOR_METADATA,
}


def get_robco_reflected_motor_inertia(metadata: RobcoActuatorMetadata) -> float:
    # The JSON gives motor inertia separately from the gear ratio. Since MuJoCo's
    # hinge coordinate is the output/link-side joint angle, motor rotor inertia
    # is reflected to the output by J_reflected = J_motor * ratio^2.
    return metadata.motor_inertia * metadata.gear_ratio * metadata.gear_ratio


def get_robco_safe_joint_range(metadata: RobcoActuatorMetadata) -> tuple[float, float]:
    lower_safe = metadata.q_lower_hard + metadata.q_safety_margin
    upper_safe = metadata.q_upper_hard - metadata.q_safety_margin

    if lower_safe >= upper_safe:
        raise ValueError(
            f"Invalid safe joint range for {metadata.module_name}: "
            f"hard=({metadata.q_lower_hard}, {metadata.q_upper_hard}), "
            f"margin={metadata.q_safety_margin}"
        )

    return lower_safe, upper_safe


def get_robco_hard_joint_range(metadata: RobcoActuatorMetadata) -> tuple[float, float]:
    if metadata.q_lower_hard >= metadata.q_upper_hard:
        raise ValueError(f"Invalid hard joint range for {metadata.module_name}: ({metadata.q_lower_hard}, {metadata.q_upper_hard})")

    return metadata.q_lower_hard, metadata.q_upper_hard


def get_robco_selected_torque_limit(metadata: RobcoActuatorMetadata) -> float:
    if ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE == "rated_torque":
        return metadata.rated_torque

    if ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE == "peak_torque":
        return metadata.peak_torque

    raise ValueError(
        f"ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE must be either 'rated_torque' or 'peak_torque', got {ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE!r}."
    )


def build_robco_drive_joint_control_config(
    metadata: RobcoActuatorMetadata,
    actuator_kp: float,
) -> JointControlConfig:
    torque_limit = get_robco_selected_torque_limit(metadata)

    return JointControlConfig(
        actuator_kp=actuator_kp,
        actuator_dampratio=ROBCO_POSITION_SERVO_DAMPRATIO,
        actuator_ctrlrange=get_robco_safe_joint_range(metadata),
        actuator_forcerange=(-torque_limit, torque_limit),
        joint_damping=metadata.friction_viscous,
        joint_frictionloss=metadata.friction_coulomb,
        joint_armature=get_robco_reflected_motor_inertia(metadata),
        joint_actuatorfrcrange=(-torque_limit, torque_limit),
        joint_hard_range=get_robco_hard_joint_range(metadata),
        joint_velocity_limit=metadata.max_velocity,
        robco_actuator_metadata=metadata,
    )


def build_robco_joint_control_configs() -> dict[str, JointControlConfig]:
    expected_joint_names = set(CANONICAL_ARM_JOINT_NAMES)
    metadata_joint_names = set(ROBCO_ACTUATOR_METADATA_BY_ARM_JOINT_NAME)
    kp_joint_names = set(ROBCO_POSITION_SERVO_KP_BY_ARM_JOINT_NAME)

    if metadata_joint_names != expected_joint_names:
        raise RuntimeError(
            "ROBCO_ACTUATOR_METADATA_BY_ARM_JOINT_NAME does not match CANONICAL_ARM_JOINT_NAMES.\n"
            f"Expected: {sorted(expected_joint_names)}\n"
            f"Actual:   {sorted(metadata_joint_names)}"
        )

    if kp_joint_names != expected_joint_names:
        raise RuntimeError(
            "ROBCO_POSITION_SERVO_KP_BY_ARM_JOINT_NAME does not match CANONICAL_ARM_JOINT_NAMES.\n"
            f"Expected: {sorted(expected_joint_names)}\n"
            f"Actual:   {sorted(kp_joint_names)}"
        )

    return {
        joint_name: build_robco_drive_joint_control_config(
            metadata=ROBCO_ACTUATOR_METADATA_BY_ARM_JOINT_NAME[joint_name],
            actuator_kp=ROBCO_POSITION_SERVO_KP_BY_ARM_JOINT_NAME[joint_name],
        )
        for joint_name in CANONICAL_ARM_JOINT_NAMES
    }


ROBCO_JOINT_CONTROL_CONFIG_BY_NAME: dict[str, JointControlConfig] = build_robco_joint_control_configs()

# These values intentionally live in code rather than runtime args so that a
# generated robot is reproducible from the script alone. Replace the defaults or
# add entries to JOINT_CONTROL_CONFIG_BY_NAME when identified per-joint values
# from measurements/manufacturer data are available.
DEFAULT_ACTUATOR_FORCE_LIMIT = 50.0

DEFAULT_JOINT_CONTROL_CONFIG = JointControlConfig(
    actuator_kp=100.0,
    actuator_dampratio=1.0,
    # None means: copy the URDF/MJCF joint limits into actuator ctrlrange when the joint has finite lower/upper limits.
    actuator_ctrlrange=None,
    # None means: use URDF effort when available, otherwise use DEFAULT_ACTUATOR_FORCE_LIMIT.
    actuator_forcerange=None,
    # Passive joint mechanics belong on <joint>, not on the generated controller.
    joint_damping=1.0,
    joint_frictionloss=0.01,
    joint_armature=0.01,
    # None means: mirror the resolved actuator forcerange as a total joint-side actuator-force limit.
    # Override this when the joint torque limit differs from the individual generated position-servo force limit.
    joint_actuatorfrcrange=None,
)

# Add exact joint-name overrides here. Any movable joint not listed uses
# DEFAULT_JOINT_CONTROL_CONFIG. Keep controller parameters in the actuator
# fields and passive/mechanical parameters in the joint fields.
JOINT_CONTROL_CONFIG_BY_NAME: dict[str, JointControlConfig] = {
    **ROBCO_JOINT_CONTROL_CONFIG_BY_NAME,
    GRIPPER_LEFT_FINGER_JOINT_NAME: JointControlConfig(
        actuator_kp=2000.0,
        actuator_dampratio=1.0,
        actuator_ctrlrange=(0.0, GRIPPER_FINGER_STROKE),
        actuator_forcerange=(-GRIPPER_FINGER_JOINT_LIMIT_EFFORT, GRIPPER_FINGER_JOINT_LIMIT_EFFORT),
        joint_damping=1.0,
        joint_frictionloss=0.0,
        joint_armature=0.001,
        joint_actuatorfrcrange=(-GRIPPER_FINGER_JOINT_LIMIT_EFFORT, GRIPPER_FINGER_JOINT_LIMIT_EFFORT),
    ),
    GRIPPER_RIGHT_FINGER_JOINT_NAME: JointControlConfig(
        actuator_kp=2000.0,
        actuator_dampratio=1.0,
        actuator_ctrlrange=(0.0, GRIPPER_FINGER_STROKE),
        actuator_forcerange=(-GRIPPER_FINGER_JOINT_LIMIT_EFFORT, GRIPPER_FINGER_JOINT_LIMIT_EFFORT),
        joint_damping=1.0,
        joint_frictionloss=0.0,
        joint_armature=0.001,
        joint_actuatorfrcrange=(-GRIPPER_FINGER_JOINT_LIMIT_EFFORT, GRIPPER_FINGER_JOINT_LIMIT_EFFORT),
    ),
}


def get_repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def get_generated_asset_root_dir() -> Path:
    return Path(__file__).resolve().parent


# All generated files live next to this script.
def get_default_output_root_dir() -> Path:
    return Path(__file__).resolve().parent / "converted_xacro_files"


# Avoid weird file names while still making the output name predictable.
def sanitize_name(name: str) -> str:
    sanitized_name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    sanitized_name = sanitized_name.strip("_")
    if not sanitized_name:
        raise ValueError(f"Could not derive a valid name from '{name}'.")
    return sanitized_name


def get_expected_movable_joint_names() -> tuple[str, ...]:
    if ADD_GENERATED_GRIPPER:
        return CANONICAL_ARM_JOINT_NAMES + GENERATED_GRIPPER_MOVABLE_JOINT_NAMES
    return CANONICAL_ARM_JOINT_NAMES


def get_canonical_arm_actuator_names() -> tuple[str, ...]:
    return tuple(f"{joint_name}_position" for joint_name in CANONICAL_ARM_JOINT_NAMES)


def get_expected_actuator_names() -> tuple[str, ...]:
    return tuple(f"{joint_name}_position" for joint_name in get_expected_movable_joint_names())


def get_gripper_touch_sensor_configs() -> tuple[TouchSensorConfig, ...]:
    if not ADD_GENERATED_GRIPPER:
        return ()

    return (
        TouchSensorConfig(
            body_name=GRIPPER_LEFT_FINGER_LINK_NAME,
            site_name=GRIPPER_LEFT_FINGER_TOUCH_SITE_NAME,
            sensor_name=GRIPPER_LEFT_FINGER_TOUCH_SENSOR_NAME,
            site_pos_xyz=GRIPPER_LEFT_FINGER_TOUCH_SITE_POS_XYZ,
            site_rpy=GRIPPER_LEFT_FINGER_TOUCH_SITE_RPY,
            site_size_xyz=GRIPPER_FINGER_TOUCH_SITE_SIZE_XYZ,
            site_rgba=GRIPPER_FINGER_TOUCH_SITE_RGBA,
        ),
        TouchSensorConfig(
            body_name=GRIPPER_RIGHT_FINGER_LINK_NAME,
            site_name=GRIPPER_RIGHT_FINGER_TOUCH_SITE_NAME,
            sensor_name=GRIPPER_RIGHT_FINGER_TOUCH_SENSOR_NAME,
            site_pos_xyz=GRIPPER_RIGHT_FINGER_TOUCH_SITE_POS_XYZ,
            site_rpy=GRIPPER_RIGHT_FINGER_TOUCH_SITE_RPY,
            site_size_xyz=GRIPPER_FINGER_TOUCH_SITE_SIZE_XYZ,
            site_rgba=GRIPPER_FINGER_TOUCH_SITE_RGBA,
        ),
    )


def get_robot_self_contact_sensor_config() -> ContactSensorConfig:
    return ContactSensorConfig(
        sensor_name=ROBOT_SELF_CONTACT_SENSOR_NAME,
        subtree1=ROBOT_CONTACT_SUBTREE_BODY_NAME,
        subtree2=ROBOT_CONTACT_SUBTREE_BODY_NAME,
        data="found",
        num=1,
        reduce="maxforce",
    )


def get_robot_floor_contact_sensor_config() -> ContactSensorConfig:
    return ContactSensorConfig(
        sensor_name=ROBOT_FLOOR_CONTACT_SENSOR_NAME,
        subtree1=ROBOT_CONTACT_SUBTREE_BODY_NAME,
        geom2=FLOOR_GEOM_NAME,
        data="found",
        num=1,
        reduce="maxforce",
    )


def get_robot_mjcf_contact_sensor_configs() -> tuple[ContactSensorConfig, ...]:
    return (get_robot_self_contact_sensor_config(),)


def get_scene_contact_sensor_configs() -> tuple[ContactSensorConfig, ...]:
    return (get_robot_floor_contact_sensor_config(),)


def get_required_compiled_scene_sensor_names() -> tuple[str, ...]:
    gripper_touch_sensor_names = tuple(touch_sensor_config.sensor_name for touch_sensor_config in get_gripper_touch_sensor_configs())
    return gripper_touch_sensor_names + (
        ROBOT_SELF_CONTACT_SENSOR_NAME,
        ROBOT_FLOOR_CONTACT_SENSOR_NAME,
    )


# Fail loudly when the xacro no longer matches the explicit movable-joint contract.
def get_ordered_movable_joint_names(joint_limits: dict[str, dict[str, float | None]]) -> list[str]:
    available_joint_names = set(joint_limits)
    expected_joint_names = set(get_expected_movable_joint_names())

    missing_joint_names = sorted(expected_joint_names - available_joint_names)
    unexpected_joint_names = sorted(available_joint_names - expected_joint_names)

    if missing_joint_names or unexpected_joint_names:
        message_parts = ["Movable joint set does not match the expected explicit joint set."]

        if missing_joint_names:
            message_parts.append(f"Missing movable joints: {missing_joint_names}")

        if unexpected_joint_names:
            message_parts.append(f"Unexpected movable joints: {unexpected_joint_names}")

        message_parts.append("Update the explicit joint-name tuples so the actuator/control order remains intentional.")
        raise RuntimeError("\n".join(message_parts))

    return list(get_expected_movable_joint_names())


# Use the xacro CLI because this matches the normal ROS workflow and package lookup behavior.
def run_xacro(xacro_file_path: Path) -> str:
    completed_process = subprocess.run(
        ["xacro", str(xacro_file_path)],
        check=False,
        text=True,
        capture_output=True,
    )

    if completed_process.returncode != 0:
        raise RuntimeError(
            f"xacro failed.\ncommand: xacro {xacro_file_path}\nstdout:\n{completed_process.stdout}\nstderr:\n{completed_process.stderr}"
        )

    return completed_process.stdout


def get_xml_local_tag(element: ElementTree.Element) -> str:
    return element.tag.split("}", maxsplit=1)[-1]


# ROS-only tags are irrelevant for MuJoCo and may confuse the importer.
def strip_ros_only_urdf_tags(robot_element: ElementTree.Element) -> None:
    for child_element in list(robot_element):
        tag_without_namespace = get_xml_local_tag(child_element)
        if tag_without_namespace not in TOP_LEVEL_URDF_TAGS_TO_KEEP:
            robot_element.remove(child_element)


def format_xml_float(value: float) -> str:
    return f"{value:g}"


def format_xml_range(value_range: tuple[float, float]) -> str:
    lower, upper = value_range
    return f"{format_xml_float(lower)} {format_xml_float(upper)}"


def format_xml_vector(values: tuple[float, ...]) -> str:
    return " ".join(format_xml_float(value) for value in values)


def add_xyz_vectors(
    first_xyz: tuple[float, float, float],
    second_xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        first_xyz[0] + second_xyz[0],
        first_xyz[1] + second_xyz[1],
        first_xyz[2] + second_xyz[2],
    )


def rotate_xyz_by_rpy(
    xyz: tuple[float, float, float],
    rpy: tuple[float, float, float],
) -> tuple[float, float, float]:
    x, y, z = xyz
    roll, pitch, yaw = rpy

    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    rotated_x = cy * cp * x + (cy * sp * sr - sy * cr) * y + (cy * sp * cr + sy * sr) * z
    rotated_y = sy * cp * x + (sy * sp * sr + cy * cr) * y + (sy * sp * cr - cy * sr) * z
    rotated_z = -sp * x + cp * sr * y + cp * cr * z

    return rotated_x, rotated_y, rotated_z


def get_gripper_tcp_site_pos_xyz() -> tuple[float, float, float]:
    left_touch_site_in_gripper_xyz = add_xyz_vectors(
        GRIPPER_LEFT_FINGER_JOINT_ORIGIN_XYZ,
        rotate_xyz_by_rpy(
            xyz=GRIPPER_LEFT_FINGER_TOUCH_SITE_POS_XYZ,
            rpy=GRIPPER_LEFT_FINGER_JOINT_ORIGIN_RPY,
        ),
    )
    right_touch_site_in_gripper_xyz = add_xyz_vectors(
        GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_XYZ,
        rotate_xyz_by_rpy(
            xyz=GRIPPER_RIGHT_FINGER_TOUCH_SITE_POS_XYZ,
            rpy=GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_RPY,
        ),
    )

    midpoint_xyz = (
        0.5 * (left_touch_site_in_gripper_xyz[0] + right_touch_site_in_gripper_xyz[0]),
        0.5 * (left_touch_site_in_gripper_xyz[1] + right_touch_site_in_gripper_xyz[1]),
        0.5 * (left_touch_site_in_gripper_xyz[2] + right_touch_site_in_gripper_xyz[2]),
    )

    return (
        midpoint_xyz[0],
        midpoint_xyz[1],
        midpoint_xyz[2] + GRIPPER_TCP_SITE_Z_OFFSET,
    )


def rpy_to_quat_wxyz(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    roll, pitch, yaw = rpy

    half_roll = roll * 0.5
    half_pitch = pitch * 0.5
    half_yaw = yaw * 0.5

    cr = math.cos(half_roll)
    sr = math.sin(half_roll)
    cp = math.cos(half_pitch)
    sp = math.sin(half_pitch)
    cy = math.cos(half_yaw)
    sy = math.sin(half_yaw)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        raise ValueError(f"Could not normalize quaternion from rpy={rpy}")

    return w / norm, x / norm, y / norm, z / norm


def format_xml_quat_from_rpy(rpy: tuple[float, float, float]) -> str:
    return format_xml_vector(rpy_to_quat_wxyz(rpy))


def get_box_inertia_diagonal(
    mass: float,
    box_size_xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"Box mass must be finite and positive, got: {mass}")

    x_size, y_size, z_size = box_size_xyz
    for axis_name, axis_size in zip(("x", "y", "z"), box_size_xyz):
        if not math.isfinite(axis_size) or axis_size <= 0.0:
            raise ValueError(f"Box size along {axis_name} must be finite and positive, got: {axis_size}")

    ixx = mass * (y_size * y_size + z_size * z_size) / 12.0
    iyy = mass * (x_size * x_size + z_size * z_size) / 12.0
    izz = mass * (x_size * x_size + y_size * y_size) / 12.0
    return ixx, iyy, izz


def get_required_urdf_link(robot_element: ElementTree.Element, link_name: str) -> ElementTree.Element:
    matching_link_elements = [link_element for link_element in robot_element.findall("link") if link_element.attrib.get("name") == link_name]

    if not matching_link_elements:
        raise RuntimeError(f"Required URDF link {link_name!r} was not found.")

    if len(matching_link_elements) > 1:
        raise RuntimeError(f"Duplicate URDF link name found: {link_name!r}")

    return matching_link_elements[0]


def assert_urdf_name_available(robot_element: ElementTree.Element, tag_name: str, object_name: str) -> None:
    for element in robot_element.findall(tag_name):
        if element.attrib.get("name") == object_name:
            raise RuntimeError(f"Cannot add generated {tag_name} {object_name!r}: name already exists.")


def build_generated_gripper_fragment_xml() -> str:
    body_ixx, body_iyy, body_izz = get_box_inertia_diagonal(
        mass=GRIPPER_BODY_APPROX_MASS,
        box_size_xyz=GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ,
    )
    finger_ixx, finger_iyy, finger_izz = get_box_inertia_diagonal(
        mass=GRIPPER_FINGER_PLACEHOLDER_MASS,
        box_size_xyz=GRIPPER_FINGER_PLACEHOLDER_BOX_SIZE_XYZ,
    )

    # Keep the physically reviewed gripper layout visible in one place by
    # injecting a small URDF fragment directly, rather than hiding these fixed
    # geometry constants behind another layer of Python object generation.
    return f"""
<link name="{GRIPPER_BODY_LINK_NAME}">
  <visual>
    <origin xyz="{format_xml_vector(GRIPPER_BODY_VISUAL_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_BODY_VISUAL_ORIGIN_RPY)}"/>
    <geometry>
      <mesh filename="{GRIPPER_BODY_VISUAL_MESH_FILENAME}"/>
    </geometry>
  </visual>
  <collision>
    <origin xyz="{format_xml_vector(GRIPPER_BODY_COLLISION_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_BODY_COLLISION_ORIGIN_RPY)}"/>
    <geometry>
      <box size="{format_xml_vector(GRIPPER_BODY_COLLISION_BOX_SIZE_XYZ)}"/>
    </geometry>
  </collision>
  <inertial>
    <origin xyz="{format_xml_vector(GRIPPER_BODY_COLLISION_ORIGIN_XYZ)}" rpy="0 0 0"/>
    <mass value="{format_xml_float(GRIPPER_BODY_APPROX_MASS)}"/>
    <inertia
      ixx="{format_xml_float(body_ixx)}"
      ixy="0"
      ixz="0"
      iyy="{format_xml_float(body_iyy)}"
      iyz="0"
      izz="{format_xml_float(body_izz)}"/>
  </inertial>
</link>

<joint name="{GRIPPER_FIXED_JOINT_NAME}" type="fixed">
  <origin xyz="{format_xml_vector(GRIPPER_MOUNT_TO_TOOL_XYZ)}" rpy="{format_xml_vector(GRIPPER_MOUNT_TO_TOOL_RPY)}"/>
  <parent link="{GRIPPER_PARENT_LINK_NAME}"/>
  <child link="{GRIPPER_BODY_LINK_NAME}"/>
</joint>

<link name="{GRIPPER_LEFT_FINGER_LINK_NAME}">
  <visual>
    <origin xyz="{format_xml_vector(GRIPPER_LEFT_FINGER_VISUAL_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_LEFT_FINGER_VISUAL_ORIGIN_RPY)}"/>
    <geometry>
      <mesh filename="{GRIPPER_FINGER_VISUAL_MESH_FILENAME}"/>
    </geometry>
  </visual>
  <collision>
    <origin xyz="{format_xml_vector(GRIPPER_FINGER_COLLISION_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_FINGER_COLLISION_ORIGIN_RPY)}"/>
    <geometry>
      <box size="{format_xml_vector(GRIPPER_FINGER_COLLISION_BOX_SIZE_XYZ)}"/>
    </geometry>
  </collision>
  <inertial>
    <origin xyz="{format_xml_vector(GRIPPER_FINGER_PLACEHOLDER_INERTIAL_ORIGIN_XYZ)}" rpy="0 0 0"/>
    <mass value="{format_xml_float(GRIPPER_FINGER_PLACEHOLDER_MASS)}"/>
    <inertia
      ixx="{format_xml_float(finger_ixx)}"
      ixy="0"
      ixz="0"
      iyy="{format_xml_float(finger_iyy)}"
      iyz="0"
      izz="{format_xml_float(finger_izz)}"/>
  </inertial>
</link>

<joint name="{GRIPPER_LEFT_FINGER_JOINT_NAME}" type="prismatic">
  <origin xyz="{format_xml_vector(GRIPPER_LEFT_FINGER_JOINT_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_LEFT_FINGER_JOINT_ORIGIN_RPY)}"/>
  <axis xyz="{format_xml_vector(GRIPPER_LEFT_FINGER_JOINT_AXIS_XYZ)}"/>
  <limit
    lower="0"
    upper="{format_xml_float(GRIPPER_FINGER_STROKE)}"
    effort="{format_xml_float(GRIPPER_FINGER_JOINT_LIMIT_EFFORT)}"
    velocity="{format_xml_float(GRIPPER_FINGER_JOINT_LIMIT_VELOCITY)}"/>
  <parent link="{GRIPPER_BODY_LINK_NAME}"/>
  <child link="{GRIPPER_LEFT_FINGER_LINK_NAME}"/>
</joint>

<link name="{GRIPPER_RIGHT_FINGER_LINK_NAME}">
  <visual>
    <origin xyz="{format_xml_vector(GRIPPER_RIGHT_FINGER_VISUAL_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_RIGHT_FINGER_VISUAL_ORIGIN_RPY)}"/>
    <geometry>
      <mesh filename="{GRIPPER_FINGER_VISUAL_MESH_FILENAME}"/>
    </geometry>
  </visual>
  <collision>
    <origin xyz="{format_xml_vector(GRIPPER_FINGER_COLLISION_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_FINGER_COLLISION_ORIGIN_RPY)}"/>
    <geometry>
      <box size="{format_xml_vector(GRIPPER_FINGER_COLLISION_BOX_SIZE_XYZ)}"/>
    </geometry>
  </collision>
  <inertial>
    <origin xyz="{format_xml_vector(GRIPPER_FINGER_PLACEHOLDER_INERTIAL_ORIGIN_XYZ)}" rpy="0 0 0"/>
    <mass value="{format_xml_float(GRIPPER_FINGER_PLACEHOLDER_MASS)}"/>
    <inertia
      ixx="{format_xml_float(finger_ixx)}"
      ixy="0"
      ixz="0"
      iyy="{format_xml_float(finger_iyy)}"
      iyz="0"
      izz="{format_xml_float(finger_izz)}"/>
  </inertial>
</link>

<joint name="{GRIPPER_RIGHT_FINGER_JOINT_NAME}" type="prismatic">
  <origin xyz="{format_xml_vector(GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_XYZ)}" rpy="{format_xml_vector(GRIPPER_RIGHT_FINGER_JOINT_ORIGIN_RPY)}"/>
  <axis xyz="{format_xml_vector(GRIPPER_RIGHT_FINGER_JOINT_AXIS_XYZ)}"/>
  <limit
    lower="0"
    upper="{format_xml_float(GRIPPER_FINGER_STROKE)}"
    effort="{format_xml_float(GRIPPER_FINGER_JOINT_LIMIT_EFFORT)}"
    velocity="{format_xml_float(GRIPPER_FINGER_JOINT_LIMIT_VELOCITY)}"/>
  <parent link="{GRIPPER_BODY_LINK_NAME}"/>
  <child link="{GRIPPER_RIGHT_FINGER_LINK_NAME}"/>
</joint>
""".strip()


def build_generated_wrist_camera_fragment_xml() -> str:
    camera_ixx, camera_iyy, camera_izz = get_box_inertia_diagonal(
        mass=WRIST_CAMERA_ASSEMBLY_APPROX_MASS,
        box_size_xyz=WRIST_CAMERA_INERTIAL_BOX_SIZE_XYZ,
    )

    return f"""
<link name="{WRIST_CAMERA_LINK_NAME}">
  <visual>
    <origin xyz="{format_xml_vector(WRIST_CAMERA_VISUAL_ORIGIN_XYZ)}" rpy="{format_xml_vector(WRIST_CAMERA_VISUAL_ORIGIN_RPY)}"/>
    <geometry>
      <mesh filename="{WRIST_CAMERA_VISUAL_MESH_FILENAME}"/>
    </geometry>
  </visual>
  <collision>
    <origin xyz="{format_xml_vector(WRIST_CAMERA_BODY_COLLISION_ORIGIN_XYZ)}" rpy="{format_xml_vector(WRIST_CAMERA_BODY_COLLISION_ORIGIN_RPY)}"/>
    <geometry>
      <box size="{format_xml_vector(WRIST_CAMERA_BODY_COLLISION_BOX_SIZE_XYZ)}"/>
    </geometry>
  </collision>
  <collision>
    <origin xyz="{format_xml_vector(WRIST_CAMERA_MOUNT_COLLISION_ORIGIN_XYZ)}" rpy="{format_xml_vector(WRIST_CAMERA_MOUNT_COLLISION_ORIGIN_RPY)}"/>
    <geometry>
      <box size="{format_xml_vector(WRIST_CAMERA_MOUNT_COLLISION_BOX_SIZE_XYZ)}"/>
    </geometry>
  </collision>
  <inertial>
    <origin xyz="{format_xml_vector(WRIST_CAMERA_INERTIAL_ORIGIN_XYZ)}" rpy="0 0 0"/>
    <mass value="{format_xml_float(WRIST_CAMERA_ASSEMBLY_APPROX_MASS)}"/>
    <inertia
      ixx="{format_xml_float(camera_ixx)}"
      ixy="0"
      ixz="0"
      iyy="{format_xml_float(camera_iyy)}"
      iyz="0"
      izz="{format_xml_float(camera_izz)}"/>
  </inertial>
</link>

<joint name="{WRIST_CAMERA_FIXED_JOINT_NAME}" type="fixed">
  <origin xyz="{format_xml_vector(WRIST_CAMERA_MOUNT_TO_GRIPPER_XYZ)}" rpy="{format_xml_vector(WRIST_CAMERA_MOUNT_TO_GRIPPER_RPY)}"/>
  <parent link="{WRIST_CAMERA_PARENT_LINK_NAME}"/>
  <child link="{WRIST_CAMERA_LINK_NAME}"/>
</joint>
""".strip()


def append_generated_gripper_attachment(robot_element: ElementTree.Element) -> None:
    if not ADD_GENERATED_GRIPPER:
        print("[INFO] No generated gripper attachment configured.")
        return

    get_required_urdf_link(robot_element, GRIPPER_PARENT_LINK_NAME)

    for link_name in (
        GRIPPER_BODY_LINK_NAME,
        GRIPPER_LEFT_FINGER_LINK_NAME,
        GRIPPER_RIGHT_FINGER_LINK_NAME,
    ):
        assert_urdf_name_available(robot_element, "link", link_name)

    for joint_name in (
        GRIPPER_FIXED_JOINT_NAME,
        GRIPPER_LEFT_FINGER_JOINT_NAME,
        GRIPPER_RIGHT_FINGER_JOINT_NAME,
    ):
        assert_urdf_name_available(robot_element, "joint", joint_name)

    fragment_xml = build_generated_gripper_fragment_xml()
    wrapper_element = ElementTree.fromstring(f"<fragment>{fragment_xml}</fragment>")

    for child_element in list(wrapper_element):
        tag_without_namespace = get_xml_local_tag(child_element)
        if tag_without_namespace not in {"link", "joint"}:
            raise RuntimeError(f"Generated gripper URDF fragment contains unsupported top-level tag <{child_element.tag}>.")
        robot_element.append(child_element)

    print(f"[INFO] Added generated gripper attachment under parent link {GRIPPER_PARENT_LINK_NAME!r}.")
    print(f"[INFO] Generated gripper body visual mesh:   {GRIPPER_BODY_VISUAL_MESH_FILENAME}")
    print(f"[INFO] Generated gripper finger visual mesh: {GRIPPER_FINGER_VISUAL_MESH_FILENAME}")


def append_generated_wrist_camera_attachment(robot_element: ElementTree.Element) -> None:
    if not ADD_GENERATED_WRIST_CAMERA:
        print("[INFO] No generated wrist camera attachment configured.")
        return

    get_required_urdf_link(robot_element, WRIST_CAMERA_PARENT_LINK_NAME)
    assert_urdf_name_available(robot_element, "link", WRIST_CAMERA_LINK_NAME)
    assert_urdf_name_available(robot_element, "joint", WRIST_CAMERA_FIXED_JOINT_NAME)

    fragment_xml = build_generated_wrist_camera_fragment_xml()
    wrapper_element = ElementTree.fromstring(f"<fragment>{fragment_xml}</fragment>")

    for child_element in list(wrapper_element):
        tag_without_namespace = get_xml_local_tag(child_element)
        if tag_without_namespace not in {"link", "joint"}:
            raise RuntimeError(f"Generated wrist camera URDF fragment contains unsupported top-level tag <{child_element.tag}>.")
        robot_element.append(child_element)

    print(f"[INFO] Added generated wrist camera attachment under parent link {WRIST_CAMERA_PARENT_LINK_NAME!r}.")
    print(f"[INFO] Generated wrist camera visual mesh: {WRIST_CAMERA_VISUAL_MESH_FILENAME}")
    print(
        f"[INFO] Wrist camera mount transform: xyz={format_xml_vector(WRIST_CAMERA_MOUNT_TO_GRIPPER_XYZ)}, "
        f"rpy={format_xml_vector(WRIST_CAMERA_MOUNT_TO_GRIPPER_RPY)}"
    )


def remove_empty_mesh_children(geometry_element: ElementTree.Element) -> int:
    removed_count = 0

    for mesh_element in list(geometry_element.findall("mesh")):
        mesh_filename = mesh_element.attrib.get("filename")
        if mesh_filename is None or not mesh_filename.strip():
            geometry_element.remove(mesh_element)
            removed_count += 1

    return removed_count


def geometry_element_has_usable_geometry(geometry_element: ElementTree.Element) -> bool:
    geometry_children = list(geometry_element)
    if not geometry_children:
        return False

    for geometry_child in geometry_children:
        geometry_type = get_xml_local_tag(geometry_child)

        if geometry_type == "mesh":
            mesh_filename = geometry_child.attrib.get("filename")
            if mesh_filename is not None and mesh_filename.strip():
                return True
            continue

        return True

    return False


def remove_unusable_collision_elements(link_element: ElementTree.Element) -> int:
    removed_count = 0

    for collision_element in list(link_element.findall("collision")):
        geometry_element = collision_element.find("geometry")

        if geometry_element is not None:
            remove_empty_mesh_children(geometry_element)

        if geometry_element is None or not geometry_element_has_usable_geometry(geometry_element):
            link_element.remove(collision_element)
            removed_count += 1

    return removed_count


def link_has_usable_collision_geometry(link_element: ElementTree.Element) -> bool:
    for collision_element in link_element.findall("collision"):
        geometry_element = collision_element.find("geometry")
        if geometry_element is not None and geometry_element_has_usable_geometry(geometry_element):
            return True

    return False


def find_first_visual_mesh_geometry(
    link_element: ElementTree.Element,
) -> tuple[ElementTree.Element, ElementTree.Element, str] | None:
    for visual_element in link_element.findall("visual"):
        geometry_element = visual_element.find("geometry")
        if geometry_element is None:
            continue

        mesh_element = geometry_element.find("mesh")
        if mesh_element is None:
            continue

        mesh_filename = mesh_element.attrib.get("filename")
        if mesh_filename is None or not mesh_filename.strip():
            continue

        return visual_element, geometry_element, mesh_filename.strip()

    return None


def insert_collision_element_into_link(
    link_element: ElementTree.Element,
    collision_element: ElementTree.Element,
) -> None:
    insert_index = len(link_element)

    for index, child_element in enumerate(list(link_element)):
        if get_xml_local_tag(child_element) == "inertial":
            insert_index = index
            break

    link_element.insert(insert_index, collision_element)


def add_configured_collision_fallbacks_from_visuals(
    robot_element: ElementTree.Element,
    fallback_link_names: set[str],
) -> None:
    removed_invalid_collision_count = 0
    missing_collision_before_fallback: list[str] = []
    missing_collision_after_fallback: list[str] = []
    added_fallback_count = 0

    for link_element in robot_element.findall("link"):
        link_name = link_element.attrib.get("name", "<unnamed>")
        removed_invalid_collision_count += remove_unusable_collision_elements(link_element)

        if link_has_usable_collision_geometry(link_element):
            continue

        missing_collision_before_fallback.append(link_name)

        if link_name not in fallback_link_names:
            missing_collision_after_fallback.append(link_name)
            continue

        visual_mesh_match = find_first_visual_mesh_geometry(link_element)
        if visual_mesh_match is None:
            print(f"[WARN] Link {link_name!r} has no usable collision geometry and no usable visual mesh fallback; it will remain non-colliding.")
            missing_collision_after_fallback.append(link_name)
            continue

        visual_element, visual_geometry_element, visual_mesh_filename = visual_mesh_match

        collision_element = ElementTree.Element("collision")

        visual_origin_element = visual_element.find("origin")
        if visual_origin_element is not None:
            collision_element.append(copy.deepcopy(visual_origin_element))

        collision_element.append(copy.deepcopy(visual_geometry_element))
        insert_collision_element_into_link(link_element, collision_element)

        added_fallback_count += 1
        print(
            f"[INFO] Added fallback collision to link {link_name!r} from its visual mesh "
            f"{visual_mesh_filename!r}. This is used as the source for later primitive fitting."
        )

        if not link_has_usable_collision_geometry(link_element):
            missing_collision_after_fallback.append(link_name)

    if removed_invalid_collision_count > 0:
        print(f"[WARN] Removed {removed_invalid_collision_count} unusable URDF collision element(s).")

    if missing_collision_before_fallback:
        print("[WARN] URDF links without usable collision geometry before fallback:")
        for link_name in missing_collision_before_fallback:
            print(f"  {link_name}")

    if missing_collision_after_fallback:
        print("[WARN] URDF links still without usable collision geometry after fallback:")
        for link_name in missing_collision_after_fallback:
            print(f"  {link_name}")

    print(f"[INFO] Added {added_fallback_count} fallback collision mesh(es) from visual mesh data.")


# Keep visuals during conversion to inspect model manually in viewer.
def ensure_mujoco_compiler_tag(
    robot_element: ElementTree.Element,
    keep_visuals: bool,
    preserve_static_bodies: bool,
) -> None:
    mujoco_element = robot_element.find("mujoco")
    if mujoco_element is None:
        mujoco_element = ElementTree.SubElement(robot_element, "mujoco")

    compiler_element = mujoco_element.find("compiler")
    if compiler_element is None:
        compiler_element = ElementTree.SubElement(mujoco_element, "compiler")

    compiler_element.set("discardvisual", "false" if keep_visuals else "true")
    compiler_element.set("fusestatic", "false" if preserve_static_bodies else "true")
    compiler_element.set("strippath", "false")


def resolve_mesh_path(mesh_filename: str, xacro_file_path: Path) -> tuple[Path, str | None]:
    if mesh_filename.startswith(GENERATED_URDF_RELATIVE_MESH_PREFIX):
        relative_path = mesh_filename.removeprefix(GENERATED_URDF_RELATIVE_MESH_PREFIX)
        return (get_generated_asset_root_dir() / relative_path).resolve(), "__generated__"

    if mesh_filename.startswith("package://"):
        package_path = mesh_filename.removeprefix("package://")
        package_name, relative_path = package_path.split("/", maxsplit=1)
        package_share_dir = Path(get_package_share_directory(package_name))
        return (package_share_dir / relative_path).resolve(), package_name

    if mesh_filename.startswith("file://"):
        return Path(mesh_filename.removeprefix("file://")).resolve(), None

    mesh_path = Path(mesh_filename)
    if mesh_path.is_absolute():
        return mesh_path.resolve(), None

    return (xacro_file_path.parent / mesh_path).resolve(), None


def get_asset_relative_path(source_mesh_path: Path, package_name: str | None) -> Path:
    if package_name is not None:
        if package_name == "__generated__":
            generated_asset_root_dir = get_generated_asset_root_dir().resolve()
            return Path("generated") / source_mesh_path.resolve().relative_to(generated_asset_root_dir)

        package_share_dir = Path(get_package_share_directory(package_name)).resolve()
        return Path(package_name) / source_mesh_path.resolve().relative_to(package_share_dir)

    if not source_mesh_path.is_absolute():
        raise ValueError(f"Expected an absolute mesh path, got: {source_mesh_path}")

    anchor = source_mesh_path.anchor
    if anchor == "/":
        safe_anchor_name = "posix_root"
    else:
        safe_anchor_name = sanitize_name(anchor.replace(":", ""))

    relative_parts = source_mesh_path.parts[1:]
    return Path("absolute_paths") / safe_anchor_name / Path(*relative_parts)


# MuJoCo supports binary STL, not arbitrary ASCII STL files.
def is_binary_stl(mesh_path: Path) -> bool:
    data = mesh_path.read_bytes()

    if len(data) < 84:
        return False

    triangle_count = int.from_bytes(data[80:84], byteorder="little", signed=False)
    expected_size = 84 + 50 * triangle_count
    return expected_size == len(data)


# Rewrite STL through trimesh so ASCII STL becomes binary STL.
def convert_mesh_to_binary_stl(source_mesh_path: Path, target_mesh_path: Path) -> None:
    loaded_mesh_or_scene = trimesh.load(str(source_mesh_path), force=None)

    if isinstance(loaded_mesh_or_scene, trimesh.Scene):
        geometries = list(loaded_mesh_or_scene.geometry.values())
        if not geometries:
            raise RuntimeError(f"Mesh scene contains no geometry: {source_mesh_path}")
        mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = loaded_mesh_or_scene

    if mesh.is_empty:
        raise RuntimeError(f"Mesh is empty after loading: {source_mesh_path}")

    target_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(target_mesh_path), file_type="stl")


# Convert unsupported visual mesh formats to OBJ because MuJoCo can load OBJ directly.
def convert_mesh_to_obj(source_mesh_path: Path, target_mesh_path: Path) -> None:
    loaded_mesh_or_scene = trimesh.load(str(source_mesh_path), force=None)

    if isinstance(loaded_mesh_or_scene, trimesh.Scene):
        geometries = list(loaded_mesh_or_scene.geometry.values())
        if not geometries:
            raise RuntimeError(f"Mesh scene contains no geometry: {source_mesh_path}")
        mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = loaded_mesh_or_scene

    target_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(target_mesh_path))


# Copy supported meshes as-is and convert only when MuJoCo cannot load the file as-is.
def copy_or_convert_mesh(
    source_mesh_path: Path,
    assets_dir: Path,
    package_name: str | None,
) -> Path:
    if not source_mesh_path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {source_mesh_path}")

    asset_relative_path = get_asset_relative_path(source_mesh_path, package_name)
    source_suffix = source_mesh_path.suffix.lower()
    target_mesh_path = assets_dir / asset_relative_path

    if source_suffix == ".stl":
        target_mesh_path.parent.mkdir(parents=True, exist_ok=True)

        if is_binary_stl(source_mesh_path):
            shutil.copy2(source_mesh_path, target_mesh_path)
        else:
            convert_mesh_to_binary_stl(source_mesh_path, target_mesh_path)

        return target_mesh_path.resolve()

    if source_suffix in {".obj", ".msh"}:
        target_mesh_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_mesh_path, target_mesh_path)
        return target_mesh_path.resolve()

    target_mesh_path = target_mesh_path.with_suffix(".obj")
    convert_mesh_to_obj(source_mesh_path, target_mesh_path)
    return target_mesh_path.resolve()


# Rewrite mesh filenames so the generated URDF/MJCF is self-contained.
def rewrite_mesh_paths(
    robot_element: ElementTree.Element,
    xacro_file_path: Path,
    output_dir: Path,
) -> None:
    assets_dir = output_dir / "assets"

    for mesh_element in robot_element.findall(".//mesh"):
        mesh_filename = mesh_element.attrib.get("filename")
        if mesh_filename is None:
            continue

        if not mesh_filename.strip():
            raise ValueError("Found <mesh> element with an empty filename after collision-fallback cleanup.")

        source_mesh_path, package_name = resolve_mesh_path(mesh_filename, xacro_file_path)
        target_mesh_path = copy_or_convert_mesh(source_mesh_path, assets_dir, package_name)
        mesh_element.set("filename", target_mesh_path.relative_to(output_dir).as_posix())


# Keep XML readable because the generated files should be reviewed manually.
def write_xml(tree: ElementTree.ElementTree, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


# Generate the cleaned URDF that MuJoCo should import.
def write_cleaned_urdf(
    xacro_file_path: Path,
    cleaned_urdf_path: Path,
    output_dir: Path,
    keep_visuals: bool,
    preserve_static_bodies: bool,
) -> None:
    rendered_urdf = run_xacro(xacro_file_path)
    robot_element = ElementTree.fromstring(rendered_urdf)

    if robot_element.tag != "robot":
        raise RuntimeError(f"Expected xacro to produce <robot>, got <{robot_element.tag}>.")

    strip_ros_only_urdf_tags(robot_element)
    ensure_mujoco_compiler_tag(
        robot_element=robot_element,
        keep_visuals=keep_visuals,
        preserve_static_bodies=preserve_static_bodies,
    )
    append_generated_gripper_attachment(
        robot_element=robot_element,
    )
    append_generated_wrist_camera_attachment(
        robot_element=robot_element,
    )
    add_configured_collision_fallbacks_from_visuals(
        robot_element=robot_element,
        fallback_link_names=FALLBACK_COLLISION_FROM_VISUAL_LINK_NAMES,
    )
    rewrite_mesh_paths(
        robot_element=robot_element,
        xacro_file_path=xacro_file_path,
        output_dir=output_dir,
    )

    write_xml(ElementTree.ElementTree(robot_element), cleaned_urdf_path)


# Save MuJoCo's compiled import result as editable MJCF.
def save_urdf_as_mjcf(cleaned_urdf_path: Path, robot_mjcf_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(cleaned_urdf_path))
    robot_mjcf_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        mujoco.mj_saveLastXML(str(robot_mjcf_path), model)
    except TypeError:
        error_buffer = bytearray(4096)
        result = mujoco.mj_saveLastXML(
            str(robot_mjcf_path),
            model,
            error_buffer,
            len(error_buffer),
        )
        if result != 1:
            error_text = error_buffer.decode("utf-8", errors="replace").strip("\x00").strip()
            raise RuntimeError(f"mj_saveLastXML failed: {error_text}")


# Parse numeric XML attributes without turning bad values into silent defaults.
def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    return float(value)


# Treat only explicit contype=0 and conaffinity=0 as definitely non-colliding.
def is_non_colliding_xml_geom(geom_element: ElementTree.Element) -> bool:
    contype = parse_float(geom_element.attrib.get("contype"))
    conaffinity = parse_float(geom_element.attrib.get("conaffinity"))
    return contype == 0.0 and conaffinity == 0.0


def is_collidable_xml_geom(geom_element: ElementTree.Element) -> bool:
    return not is_non_colliding_xml_geom(geom_element)


# Avoid duplicate geom names when editing generated MJCF.
def make_unique_name(candidate_name: str, existing_names: set[str]) -> str:
    if candidate_name not in existing_names:
        return candidate_name

    suffix = 2
    while f"{candidate_name}_{suffix}" in existing_names:
        suffix += 1

    return f"{candidate_name}_{suffix}"


# Add stable names to all generated collidable geoms for contact debugging.
def name_collidable_geoms(robot_mjcf_path: Path) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    existing_geom_names = {geom_element.attrib["name"] for geom_element in mujoco_element.findall(".//geom") if "name" in geom_element.attrib}

    renamed_count = 0

    for body_element in mujoco_element.findall(".//body"):
        body_name = body_element.attrib.get("name")
        if body_name is None:
            continue

        collidable_geom_elements = [geom_element for geom_element in body_element.findall("geom") if is_collidable_xml_geom(geom_element)]

        for index, geom_element in enumerate(collidable_geom_elements, start=1):
            if "name" in geom_element.attrib:
                continue

            safe_body_name = sanitize_name(body_name)
            candidate_name = f"{safe_body_name}_collision" if len(collidable_geom_elements) == 1 else f"{safe_body_name}_collision_{index}"

            geom_name = make_unique_name(candidate_name, existing_geom_names)
            geom_element.set("name", geom_name)
            existing_geom_names.add(geom_name)
            renamed_count += 1

    if renamed_count > 0:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Named {renamed_count} collidable geoms.")


# Insert <contact> before actuator/sensor/keyframe sections when possible.
def get_or_create_contact_element(mujoco_element: ElementTree.Element) -> ElementTree.Element:
    existing_contact_element = mujoco_element.find("contact")
    if existing_contact_element is not None:
        return existing_contact_element

    contact_element = ElementTree.Element("contact")
    insert_index = len(mujoco_element)

    for index, child_element in enumerate(list(mujoco_element)):
        if child_element.tag in {"actuator", "sensor", "keyframe"}:
            insert_index = index
            break

    mujoco_element.insert(insert_index, contact_element)
    return contact_element


def get_or_create_sensor_element(mujoco_element: ElementTree.Element) -> ElementTree.Element:
    existing_sensor_element = mujoco_element.find("sensor")
    if existing_sensor_element is not None:
        return existing_sensor_element

    sensor_element = ElementTree.Element("sensor")
    insert_index = len(mujoco_element)

    for index, child_element in enumerate(list(mujoco_element)):
        if child_element.tag == "keyframe":
            insert_index = index
            break

    mujoco_element.insert(insert_index, sensor_element)
    return sensor_element


def get_or_create_keyframe_element(mujoco_element: ElementTree.Element) -> ElementTree.Element:
    existing_keyframe_element = mujoco_element.find("keyframe")
    if existing_keyframe_element is not None:
        return existing_keyframe_element

    keyframe_element = ElementTree.Element("keyframe")
    mujoco_element.append(keyframe_element)
    return keyframe_element


def get_or_create_custom_element(mujoco_element: ElementTree.Element) -> ElementTree.Element:
    existing_custom_element = mujoco_element.find("custom")
    if existing_custom_element is not None:
        return existing_custom_element

    custom_element = ElementTree.Element("custom")
    insert_index = len(mujoco_element)

    for index, child_element in enumerate(list(mujoco_element)):
        if child_element.tag in {"asset", "worldbody", "contact", "actuator", "sensor", "keyframe"}:
            insert_index = index
            break

    mujoco_element.insert(insert_index, custom_element)
    return custom_element


def get_or_create_custom_numeric_element(
    custom_element: ElementTree.Element,
    numeric_name: str,
) -> ElementTree.Element:
    matching_numeric_elements = [
        numeric_element for numeric_element in custom_element.findall("numeric") if numeric_element.attrib.get("name") == numeric_name
    ]

    if len(matching_numeric_elements) > 1:
        raise RuntimeError(f"Expected at most one custom numeric named {numeric_name!r}, found {len(matching_numeric_elements)}.")

    if matching_numeric_elements:
        return matching_numeric_elements[0]

    numeric_element = ElementTree.SubElement(custom_element, "numeric")
    numeric_element.set("name", numeric_name)
    return numeric_element


def find_single_body_element(mujoco_element: ElementTree.Element, body_name: str) -> ElementTree.Element:
    matching_body_elements = [body_element for body_element in mujoco_element.findall(".//body") if body_element.attrib.get("name") == body_name]

    if not matching_body_elements:
        raise RuntimeError(f"Could not find body {body_name!r} in MJCF.")

    if len(matching_body_elements) > 1:
        raise RuntimeError(f"Expected one body named {body_name!r}, found {len(matching_body_elements)}.")

    return matching_body_elements[0]


def get_direct_child_by_name(parent_element: ElementTree.Element, tag_name: str, element_name: str) -> ElementTree.Element | None:
    for child_element in parent_element.findall(tag_name):
        if child_element.attrib.get("name") == element_name:
            return child_element
    return None


def ensure_unique_named_element_global(
    mujoco_element: ElementTree.Element, tag_name: str, element_name: str, allowed_parent: ElementTree.Element | None
) -> None:
    for element in mujoco_element.findall(f".//{tag_name}"):
        if element.attrib.get("name") != element_name:
            continue

        if allowed_parent is not None and element in list(allowed_parent):
            continue

        raise RuntimeError(f"Found existing <{tag_name}> named {element_name!r} outside the expected parent.")


def set_site_attributes(site_element: ElementTree.Element, touch_sensor_config: TouchSensorConfig) -> None:
    site_element.set("name", touch_sensor_config.site_name)
    site_element.set("type", "box")
    site_element.set("pos", format_xml_vector(touch_sensor_config.site_pos_xyz))
    site_element.set("quat", format_xml_quat_from_rpy(touch_sensor_config.site_rpy))
    site_element.set("size", format_xml_vector(touch_sensor_config.site_size_xyz))
    site_element.set("rgba", touch_sensor_config.site_rgba)


def set_gripper_tcp_site_attributes(site_element: ElementTree.Element) -> None:
    site_element.set("name", GRIPPER_TCP_SITE_NAME)
    site_element.set("type", "sphere")
    site_element.set("pos", format_xml_vector(get_gripper_tcp_site_pos_xyz()))
    site_element.set("size", format_xml_vector(GRIPPER_TCP_SITE_SIZE))
    site_element.set("rgba", GRIPPER_TCP_SITE_RGBA)


def add_or_update_touch_sensor(sensor_element: ElementTree.Element, touch_sensor_config: TouchSensorConfig) -> None:
    matching_touch_elements = [
        touch_element for touch_element in sensor_element.findall("touch") if touch_element.attrib.get("name") == touch_sensor_config.sensor_name
    ]

    if len(matching_touch_elements) > 1:
        raise RuntimeError(f"Expected at most one touch sensor named {touch_sensor_config.sensor_name!r}, found {len(matching_touch_elements)}.")

    if matching_touch_elements:
        touch_element = matching_touch_elements[0]
    else:
        touch_element = ElementTree.SubElement(sensor_element, "touch")

    touch_element.set("name", touch_sensor_config.sensor_name)
    touch_element.set("site", touch_sensor_config.site_name)


def validate_contact_sensor_config(contact_sensor_config: ContactSensorConfig) -> None:
    selector_attributes = (
        contact_sensor_config.subtree1,
        contact_sensor_config.subtree2,
        contact_sensor_config.geom1,
        contact_sensor_config.geom2,
        contact_sensor_config.body1,
        contact_sensor_config.body2,
    )
    configured_selector_count = sum(selector_attribute is not None for selector_attribute in selector_attributes)

    if configured_selector_count < 2:
        raise ValueError(
            f"Contact sensor {contact_sensor_config.sensor_name!r} must configure at least two selector attributes; got {configured_selector_count}."
        )

    if contact_sensor_config.num < 1:
        raise ValueError(f"Contact sensor {contact_sensor_config.sensor_name!r} must have num >= 1, got {contact_sensor_config.num}.")

    if not contact_sensor_config.data.strip():
        raise ValueError(f"Contact sensor {contact_sensor_config.sensor_name!r} has empty data attribute.")

    if not contact_sensor_config.reduce.strip():
        raise ValueError(f"Contact sensor {contact_sensor_config.sensor_name!r} has empty reduce attribute.")


def set_contact_sensor_attributes(contact_element: ElementTree.Element, contact_sensor_config: ContactSensorConfig) -> None:
    validate_contact_sensor_config(contact_sensor_config)

    contact_element.attrib.clear()
    contact_element.set("name", contact_sensor_config.sensor_name)

    optional_string_attributes = {
        "subtree1": contact_sensor_config.subtree1,
        "subtree2": contact_sensor_config.subtree2,
        "geom1": contact_sensor_config.geom1,
        "geom2": contact_sensor_config.geom2,
        "body1": contact_sensor_config.body1,
        "body2": contact_sensor_config.body2,
    }

    for attribute_name, attribute_value in optional_string_attributes.items():
        if attribute_value is not None:
            contact_element.set(attribute_name, attribute_value)

    contact_element.set("data", contact_sensor_config.data)
    contact_element.set("num", str(contact_sensor_config.num))
    contact_element.set("reduce", contact_sensor_config.reduce)


def add_or_update_contact_sensor(sensor_element: ElementTree.Element, contact_sensor_config: ContactSensorConfig) -> None:
    matching_contact_elements = [
        contact_element
        for contact_element in sensor_element.findall("contact")
        if contact_element.attrib.get("name") == contact_sensor_config.sensor_name
    ]

    if len(matching_contact_elements) > 1:
        raise RuntimeError(
            f"Expected at most one contact sensor named {contact_sensor_config.sensor_name!r}, found {len(matching_contact_elements)}."
        )

    if matching_contact_elements:
        contact_element = matching_contact_elements[0]
    else:
        contact_element = ElementTree.SubElement(sensor_element, "contact")

    set_contact_sensor_attributes(contact_element, contact_sensor_config)


def add_contact_sensors(
    xml_path: Path,
    contact_sensor_configs: tuple[ContactSensorConfig, ...],
    context_name: str,
) -> None:
    if not contact_sensor_configs:
        print(f"[INFO] No contact sensors configured for {context_name}.")
        return

    tree = ElementTree.parse(xml_path)
    mujoco_element = tree.getroot()
    sensor_element = get_or_create_sensor_element(mujoco_element)

    added_or_updated_count = 0

    for contact_sensor_config in contact_sensor_configs:
        add_or_update_contact_sensor(sensor_element, contact_sensor_config)
        added_or_updated_count += 1

    write_xml(tree, xml_path)

    print(f"[INFO] Added/updated {added_or_updated_count} contact sensor(s) for {context_name}:")
    for contact_sensor_config in contact_sensor_configs:
        selector_parts = []
        for attribute_name in ("subtree1", "subtree2", "geom1", "geom2", "body1", "body2"):
            attribute_value = getattr(contact_sensor_config, attribute_name)
            if attribute_value is not None:
                selector_parts.append(f"{attribute_name}={attribute_value}")

        print(
            f"  {contact_sensor_config.sensor_name}: "
            f"{', '.join(selector_parts)}, "
            f"data={contact_sensor_config.data}, "
            f"num={contact_sensor_config.num}, "
            f"reduce={contact_sensor_config.reduce}"
        )


def add_robot_mjcf_contact_sensors(robot_mjcf_path: Path) -> None:
    add_contact_sensors(
        xml_path=robot_mjcf_path,
        contact_sensor_configs=get_robot_mjcf_contact_sensor_configs(),
        context_name="robot MJCF",
    )


def add_scene_contact_sensors(scene_xml_path: Path) -> None:
    add_contact_sensors(
        xml_path=scene_xml_path,
        contact_sensor_configs=get_scene_contact_sensor_configs(),
        context_name=f"scene {scene_xml_path.name}",
    )


def add_gripper_touch_sites_and_sensors(robot_mjcf_path: Path) -> None:
    touch_sensor_configs = get_gripper_touch_sensor_configs()
    if not touch_sensor_configs:
        print("[INFO] No generated gripper touch sensors configured.")
        return

    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    sensor_element = get_or_create_sensor_element(mujoco_element)

    added_or_updated_sites = 0
    added_or_updated_sensors = 0

    for touch_sensor_config in touch_sensor_configs:
        body_element = find_single_body_element(mujoco_element, touch_sensor_config.body_name)
        ensure_unique_named_element_global(
            mujoco_element=mujoco_element,
            tag_name="site",
            element_name=touch_sensor_config.site_name,
            allowed_parent=body_element,
        )

        site_element = get_direct_child_by_name(body_element, "site", touch_sensor_config.site_name)
        if site_element is None:
            site_element = ElementTree.SubElement(body_element, "site")

        set_site_attributes(site_element, touch_sensor_config)
        add_or_update_touch_sensor(sensor_element, touch_sensor_config)

        added_or_updated_sites += 1
        added_or_updated_sensors += 1

    write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Added/updated {added_or_updated_sites} gripper touch site(s).")
    print(f"[INFO] Added/updated {added_or_updated_sensors} gripper touch sensor(s).")
    print("[INFO] Gripper touch sites:")
    for touch_sensor_config in touch_sensor_configs:
        print(
            f"  {touch_sensor_config.site_name} on body {touch_sensor_config.body_name}: "
            f"pos={format_xml_vector(touch_sensor_config.site_pos_xyz)}, "
            f"rpy={format_xml_vector(touch_sensor_config.site_rpy)}, "
            f"size={format_xml_vector(touch_sensor_config.site_size_xyz)}"
        )


def add_gripper_tcp_site(robot_mjcf_path: Path) -> None:
    if not ADD_GENERATED_GRIPPER:
        print("[INFO] No generated gripper TCP site configured.")
        return

    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    gripper_body_element = find_single_body_element(mujoco_element, GRIPPER_BODY_LINK_NAME)

    ensure_unique_named_element_global(
        mujoco_element=mujoco_element,
        tag_name="site",
        element_name=GRIPPER_TCP_SITE_NAME,
        allowed_parent=gripper_body_element,
    )

    site_element = get_direct_child_by_name(gripper_body_element, "site", GRIPPER_TCP_SITE_NAME)
    if site_element is None:
        site_element = ElementTree.SubElement(gripper_body_element, "site")

    set_gripper_tcp_site_attributes(site_element)
    write_xml(tree, robot_mjcf_path)

    print("[INFO] Added/updated fixed gripper TCP site.")
    print(
        f"  {GRIPPER_TCP_SITE_NAME} on body {GRIPPER_BODY_LINK_NAME}: "
        f"pos={format_xml_vector(get_gripper_tcp_site_pos_xyz())}, "
        f"z_offset={format_xml_float(GRIPPER_TCP_SITE_Z_OFFSET)}, "
        f"size={format_xml_vector(GRIPPER_TCP_SITE_SIZE)}"
    )


def add_wrist_camera_and_optical_site(robot_mjcf_path: Path) -> None:
    if not ADD_GENERATED_WRIST_CAMERA:
        print("[INFO] No generated wrist camera configured.")
        return

    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    wrist_camera_body_element = find_single_body_element(mujoco_element, WRIST_CAMERA_LINK_NAME)

    ensure_unique_named_element_global(
        mujoco_element=mujoco_element,
        tag_name="camera",
        element_name=WRIST_CAMERA_NAME,
        allowed_parent=wrist_camera_body_element,
    )

    camera_element = get_direct_child_by_name(wrist_camera_body_element, "camera", WRIST_CAMERA_NAME)
    if camera_element is None:
        camera_element = ElementTree.SubElement(wrist_camera_body_element, "camera")

    camera_element.attrib.clear()
    camera_element.set("name", WRIST_CAMERA_NAME)
    camera_element.set("pos", format_xml_vector(WRIST_CAMERA_POS_XYZ))
    camera_element.set("quat", format_xml_quat_from_rpy(WRIST_CAMERA_RPY))
    camera_element.set("fovy", format_xml_float(WRIST_CAMERA_FOVY))
    camera_element.set("resolution", format_xml_vector(WRIST_CAMERA_RESOLUTION))

    ensure_unique_named_element_global(
        mujoco_element=mujoco_element,
        tag_name="site",
        element_name=WRIST_CAMERA_OPTICAL_SITE_NAME,
        allowed_parent=wrist_camera_body_element,
    )

    optical_site_element = get_direct_child_by_name(wrist_camera_body_element, "site", WRIST_CAMERA_OPTICAL_SITE_NAME)
    if optical_site_element is None:
        optical_site_element = ElementTree.SubElement(wrist_camera_body_element, "site")

    optical_site_element.attrib.clear()
    optical_site_element.set("name", WRIST_CAMERA_OPTICAL_SITE_NAME)
    optical_site_element.set("type", "sphere")
    optical_site_element.set("pos", format_xml_vector(WRIST_CAMERA_POS_XYZ))
    optical_site_element.set("quat", format_xml_quat_from_rpy(WRIST_CAMERA_RPY))
    optical_site_element.set("size", format_xml_vector(WRIST_CAMERA_OPTICAL_SITE_SIZE))
    optical_site_element.set("rgba", WRIST_CAMERA_OPTICAL_SITE_RGBA)

    write_xml(tree, robot_mjcf_path)

    print("[INFO] Added/updated wrist camera and optical inspection site.")
    print(
        f"  {WRIST_CAMERA_NAME} on body {WRIST_CAMERA_LINK_NAME}: "
        f"pos={format_xml_vector(WRIST_CAMERA_POS_XYZ)}, "
        f"rpy={format_xml_vector(WRIST_CAMERA_RPY)}, "
        f"fovy={format_xml_float(WRIST_CAMERA_FOVY)}, "
        f"resolution={format_xml_vector(WRIST_CAMERA_RESOLUTION)}"
    )
    print(
        f"  {WRIST_CAMERA_OPTICAL_SITE_NAME} on body {WRIST_CAMERA_LINK_NAME}: "
        f"pos={format_xml_vector(WRIST_CAMERA_POS_XYZ)}, "
        f"rpy={format_xml_vector(WRIST_CAMERA_RPY)}, "
        f"size={format_xml_vector(WRIST_CAMERA_OPTICAL_SITE_SIZE)}"
    )


def add_home_keyframe(robot_mjcf_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(robot_mjcf_path))

    qpos = tuple(0.0 for _ in range(model.nq))
    qvel = tuple(0.0 for _ in range(model.nv))
    ctrl = tuple(0.0 for _ in range(model.nu))
    act = tuple(0.0 for _ in range(model.na))

    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    keyframe_element = get_or_create_keyframe_element(mujoco_element)

    matching_key_elements = [key_element for key_element in keyframe_element.findall("key") if key_element.attrib.get("name") == HOME_KEYFRAME_NAME]

    if len(matching_key_elements) > 1:
        raise RuntimeError(f"Expected at most one keyframe named {HOME_KEYFRAME_NAME!r}, found {len(matching_key_elements)}.")

    if matching_key_elements:
        key_element = matching_key_elements[0]
        for attribute_name in list(key_element.attrib):
            if attribute_name != "name":
                key_element.attrib.pop(attribute_name, None)
    else:
        key_element = ElementTree.SubElement(keyframe_element, "key")

    key_element.set("name", HOME_KEYFRAME_NAME)
    key_element.set("qpos", format_xml_vector(qpos))
    key_element.set("qvel", format_xml_vector(qvel))
    key_element.set("ctrl", format_xml_vector(ctrl))

    if model.na > 0:
        key_element.set("act", format_xml_vector(act))

    write_xml(tree, robot_mjcf_path)

    print(
        f"[INFO] Added/updated keyframe {HOME_KEYFRAME_NAME!r}: nq={model.nq}, nv={model.nv}, nu={model.nu}, na={model.na}; all values set to zero."
    )


# Add explicit body-pair exclusions for known internal assembly contacts.
def add_contact_excludes(
    robot_mjcf_path: Path,
    contact_excludes: list[tuple[str, str]],
) -> None:
    if not contact_excludes:
        print("[INFO] No contact excludes requested.")
        return

    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    contact_element = get_or_create_contact_element(mujoco_element)

    existing_excludes = set()
    for exclude_element in contact_element.findall("exclude"):
        body1 = exclude_element.attrib.get("body1")
        body2 = exclude_element.attrib.get("body2")
        if body1 is None or body2 is None:
            continue
        existing_excludes.add(tuple(sorted((body1, body2))))

    added_count = 0

    for body1, body2 in contact_excludes:
        if body1 == body2:
            raise ValueError(f"Invalid contact exclude with identical bodies: {body1}")

        exclude_key = tuple(sorted((body1, body2)))
        if exclude_key in existing_excludes:
            continue

        exclude_element = ElementTree.SubElement(contact_element, "exclude")
        exclude_element.set("body1", body1)
        exclude_element.set("body2", body2)
        existing_excludes.add(exclude_key)
        added_count += 1

    if added_count > 0:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Added {added_count} contact excludes.")


# Extract movable URDF joints so we can add a minimal controllable actuator block.
def get_movable_joint_limits(cleaned_urdf_path: Path) -> dict[str, dict[str, float | None]]:
    tree = ElementTree.parse(cleaned_urdf_path)
    robot_element = tree.getroot()
    joint_limits: dict[str, dict[str, float | None]] = {}

    for joint_element in robot_element.findall("joint"):
        joint_name = joint_element.attrib.get("name")
        joint_type = joint_element.attrib.get("type")

        if joint_name is None:
            continue

        if joint_type in {"fixed", "floating", "planar"}:
            continue

        limit_element = joint_element.find("limit")
        lower = None
        upper = None
        effort = None
        velocity = None

        if limit_element is not None:
            lower = parse_float(limit_element.attrib.get("lower"))
            upper = parse_float(limit_element.attrib.get("upper"))
            effort = parse_float(limit_element.attrib.get("effort"))
            velocity = parse_float(limit_element.attrib.get("velocity"))

        joint_limits[joint_name] = {
            "lower": lower,
            "upper": upper,
            "effort": effort,
            "velocity": velocity,
        }

    return joint_limits


def validate_finite_non_negative(
    joint_name: str,
    attribute_name: str,
    value: float,
) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{attribute_name} for joint {joint_name!r} is not finite: {value}")

    if value < 0.0:
        raise ValueError(f"{attribute_name} for joint {joint_name!r} must be non-negative: {value}")


def validate_range(
    joint_name: str,
    attribute_name: str,
    value_range: tuple[float, float],
    allow_equal: bool,
) -> None:
    lower, upper = value_range

    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError(f"{attribute_name} for joint {joint_name!r} is not finite: {value_range}")

    if allow_equal:
        if lower > upper:
            raise ValueError(f"{attribute_name} for joint {joint_name!r} must satisfy lower <= upper: {value_range}")
    else:
        if lower >= upper:
            raise ValueError(f"{attribute_name} for joint {joint_name!r} must satisfy lower < upper: {value_range}")


def get_joint_control_config(joint_name: str) -> JointControlConfig:
    return JOINT_CONTROL_CONFIG_BY_NAME.get(joint_name, DEFAULT_JOINT_CONTROL_CONFIG)


def validate_joint_control_config(
    joint_name: str,
    config: JointControlConfig,
) -> None:
    validate_finite_non_negative(joint_name, "actuator_kp", config.actuator_kp)
    validate_finite_non_negative(joint_name, "actuator_dampratio", config.actuator_dampratio)
    validate_finite_non_negative(joint_name, "joint_damping", config.joint_damping)
    validate_finite_non_negative(joint_name, "joint_frictionloss", config.joint_frictionloss)
    validate_finite_non_negative(joint_name, "joint_armature", config.joint_armature)

    if config.actuator_ctrlrange is not None:
        validate_range(joint_name, "actuator_ctrlrange", config.actuator_ctrlrange, allow_equal=False)

    if config.actuator_forcerange is not None:
        validate_range(joint_name, "actuator_forcerange", config.actuator_forcerange, allow_equal=True)

    if config.joint_actuatorfrcrange is not None:
        validate_range(joint_name, "joint_actuatorfrcrange", config.joint_actuatorfrcrange, allow_equal=False)

    if config.joint_hard_range is not None:
        validate_range(joint_name, "joint_hard_range", config.joint_hard_range, allow_equal=False)

    if config.joint_velocity_limit is not None:
        if not math.isfinite(config.joint_velocity_limit) or config.joint_velocity_limit <= 0.0:
            raise ValueError(f"joint_velocity_limit for joint {joint_name!r} must be finite and positive: {config.joint_velocity_limit}")


def resolve_actuator_ctrlrange(
    joint_name: str,
    limits: dict[str, float | None],
    config: JointControlConfig,
) -> tuple[float, float] | None:
    if config.actuator_ctrlrange is not None:
        return config.actuator_ctrlrange

    lower = limits["lower"]
    upper = limits["upper"]

    if lower is not None and upper is not None and lower < upper:
        return lower, upper

    print(f"[WARN] No actuator ctrlrange set for joint {joint_name!r}: no config override and no valid URDF lower/upper limits.")
    return None


def resolve_actuator_forcerange(
    limits: dict[str, float | None],
    config: JointControlConfig,
) -> tuple[float, float]:
    if config.actuator_forcerange is not None:
        return config.actuator_forcerange

    effort = limits["effort"]
    force_limit = effort if effort is not None and effort > 0.0 else DEFAULT_ACTUATOR_FORCE_LIMIT
    return -force_limit, force_limit


def resolve_joint_actuatorfrcrange(
    limits: dict[str, float | None],
    config: JointControlConfig,
) -> tuple[float, float]:
    if config.joint_actuatorfrcrange is not None:
        return config.joint_actuatorfrcrange

    return resolve_actuator_forcerange(limits, config)


def get_named_mjcf_joint_elements(mujoco_element: ElementTree.Element) -> dict[str, ElementTree.Element]:
    joint_elements_by_name: dict[str, ElementTree.Element] = {}

    for joint_element in mujoco_element.findall(".//joint"):
        joint_name = joint_element.attrib.get("name")
        if joint_name is None:
            continue

        if joint_name in joint_elements_by_name:
            raise RuntimeError(f"Duplicate MJCF joint name found: {joint_name!r}")

        joint_elements_by_name[joint_name] = joint_element

    return joint_elements_by_name


def warn_about_unused_joint_control_overrides(movable_joint_names: set[str]) -> None:
    unused_override_names = sorted(set(JOINT_CONTROL_CONFIG_BY_NAME) - movable_joint_names)

    if not unused_override_names:
        return

    print("[WARN] Joint-control overrides configured for non-movable or missing joints:")
    for joint_name in unused_override_names:
        print(f"  {joint_name}")


# Apply passive joint mechanics and joint-level total actuator torque limits.
def apply_joint_dynamics_and_limits(
    robot_mjcf_path: Path,
    cleaned_urdf_path: Path,
) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()

    movable_joint_limits = get_movable_joint_limits(cleaned_urdf_path)
    ordered_joint_names = get_ordered_movable_joint_names(movable_joint_limits)
    joint_elements_by_name = get_named_mjcf_joint_elements(mujoco_element)

    missing_joint_names: list[str] = []
    applied_count = 0

    for joint_name in ordered_joint_names:
        limits = movable_joint_limits[joint_name]
        joint_element = joint_elements_by_name.get(joint_name)
        if joint_element is None:
            missing_joint_names.append(joint_name)
            continue

        config = get_joint_control_config(joint_name)
        validate_joint_control_config(joint_name, config)

        # Passive/mechanical properties belong on <joint> because they affect
        # the DOF independently of the particular actuator/controller used.
        if config.joint_hard_range is not None:
            joint_element.set("range", format_xml_range(config.joint_hard_range))
            joint_element.set("limited", "true")

        joint_element.set("damping", format_xml_float(config.joint_damping))
        joint_element.set("frictionloss", format_xml_float(config.joint_frictionloss))
        joint_element.set("armature", format_xml_float(config.joint_armature))

        # Joint-level torque limiting clamps the total actuator force that reaches
        # the scalar joint. This is distinct from an individual actuator's own
        # forcerange, even though this generated model has one actuator per joint.
        joint_actuatorfrcrange = resolve_joint_actuatorfrcrange(limits, config)
        validate_range(joint_name, "resolved joint_actuatorfrcrange", joint_actuatorfrcrange, allow_equal=False)
        joint_element.set("actuatorfrcrange", format_xml_range(joint_actuatorfrcrange))
        joint_element.set("actuatorfrclimited", "true")

        applied_count += 1

    if missing_joint_names:
        missing_joint_list = ", ".join(sorted(missing_joint_names))
        raise RuntimeError(f"Could not find MJCF joint element(s) for movable URDF joint(s): {missing_joint_list}")

    warn_about_unused_joint_control_overrides(set(movable_joint_limits))

    if applied_count > 0:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Applied passive joint dynamics and joint torque limits to {applied_count} movable joints.")


# Add position actuators in explicit deterministic order.
def add_position_actuators(
    robot_mjcf_path: Path,
    cleaned_urdf_path: Path,
) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    joint_limits = get_movable_joint_limits(cleaned_urdf_path)
    ordered_joint_names = get_ordered_movable_joint_names(joint_limits)

    existing_actuator_element = mujoco_element.find("actuator")
    if existing_actuator_element is not None:
        mujoco_element.remove(existing_actuator_element)

    actuator_element = ElementTree.SubElement(mujoco_element, "actuator")

    for joint_name in ordered_joint_names:
        limits = joint_limits[joint_name]
        config = get_joint_control_config(joint_name)
        validate_joint_control_config(joint_name, config)

        position_element = ElementTree.SubElement(actuator_element, "position")
        position_element.set("name", f"{joint_name}_position")
        position_element.set("joint", joint_name)

        # Controller behavior belongs on <actuator>: kp/dampratio describe the
        # generated position servo, not passive mechanics of the physical joint.
        position_element.set("kp", format_xml_float(config.actuator_kp))
        position_element.set("dampratio", format_xml_float(config.actuator_dampratio))

        actuator_ctrlrange = resolve_actuator_ctrlrange(joint_name, limits, config)
        if actuator_ctrlrange is not None:
            position_element.set("ctrlrange", format_xml_range(actuator_ctrlrange))
            position_element.set("ctrllimited", "true")

        actuator_forcerange = resolve_actuator_forcerange(limits, config)
        validate_range(joint_name, "resolved actuator_forcerange", actuator_forcerange, allow_equal=True)
        position_element.set("forcerange", format_xml_range(actuator_forcerange))
        position_element.set("forcelimited", "true")

    write_xml(tree, robot_mjcf_path)

    print("[INFO] Generated actuator order:")
    for actuator_index, actuator_name in enumerate(get_expected_actuator_names()):
        print(f"  actuator[{actuator_index}] -> {actuator_name}")

    print("[INFO] Canonical arm actuator order (policy-critical):")
    for action_index, actuator_name in enumerate(get_canonical_arm_actuator_names()):
        print(f"  arm_action[{action_index}] -> {actuator_name}")

    if ADD_GENERATED_GRIPPER:
        print("[INFO] Auxiliary gripper actuators:")
        for actuator_name in get_expected_actuator_names()[len(CANONICAL_ARM_JOINT_NAMES) :]:
            print(f"  {actuator_name}")


def get_robco_actuator_custom_numeric_data(config: JointControlConfig) -> tuple[float, ...]:
    metadata = config.robco_actuator_metadata
    if metadata is None:
        raise ValueError("Cannot build RobCo actuator custom numeric data without metadata.")

    q_lower_safe, q_upper_safe = get_robco_safe_joint_range(metadata)

    return (
        metadata.rated_torque,
        metadata.peak_torque,
        get_robco_selected_torque_limit(metadata),
        metadata.max_velocity,
        metadata.q_lower_hard,
        metadata.q_upper_hard,
        q_lower_safe,
        q_upper_safe,
        metadata.q_safety_margin,
        metadata.gear_ratio,
        metadata.motor_inertia,
        get_robco_reflected_motor_inertia(metadata),
        metadata.friction_coulomb,
        metadata.friction_viscous,
        metadata.rated_current,
        metadata.peak_current,
        metadata.power,
        float(metadata.motor_encoder_resolution),
        float(metadata.link_encoder_resolution),
    )


def add_robco_actuator_metadata_custom_numerics(robot_mjcf_path: Path) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    custom_element = get_or_create_custom_element(mujoco_element)

    added_or_updated_count = 0

    for joint_name in CANONICAL_ARM_JOINT_NAMES:
        config = get_joint_control_config(joint_name)
        metadata = config.robco_actuator_metadata
        if metadata is None:
            continue

        validate_joint_control_config(joint_name, config)

        numeric_name = f"{joint_name}_robco_actuator_metadata"
        numeric_element = get_or_create_custom_numeric_element(custom_element, numeric_name)
        numeric_element.set("data", format_xml_vector(get_robco_actuator_custom_numeric_data(config)))
        added_or_updated_count += 1

    if added_or_updated_count > 0:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Added/updated {added_or_updated_count} RobCo actuator metadata custom numeric block(s).")
    print("[INFO] RobCo actuator custom numeric field order:")
    for field_index, field_name in enumerate(ROBCO_ACTUATOR_CUSTOM_NUMERIC_FIELD_NAMES):
        print(f"  data[{field_index}] -> {field_name}")

    print("[INFO] Configured RobCo arm actuator model:")
    print(f"  torque limit source: {ROBCO_ACTUATOR_TORQUE_LIMIT_SOURCE}")
    print("  max_velocity is stored as metadata only; enforce it in the MJX control wrapper if needed.")

    for joint_name in CANONICAL_ARM_JOINT_NAMES:
        config = get_joint_control_config(joint_name)
        metadata = config.robco_actuator_metadata
        if metadata is None:
            continue

        q_lower_safe, q_upper_safe = get_robco_safe_joint_range(metadata)
        selected_torque_limit = get_robco_selected_torque_limit(metadata)
        reflected_motor_inertia = get_robco_reflected_motor_inertia(metadata)

        print(
            f"  {joint_name}: module={metadata.module_name}, "
            f"torque_limit=±{format_xml_float(selected_torque_limit)} Nm, "
            f"rated=±{format_xml_float(metadata.rated_torque)} Nm, "
            f"peak=±{format_xml_float(metadata.peak_torque)} Nm, "
            f"max_velocity={format_xml_float(metadata.max_velocity)} rad/s, "
            f"hard_range=[{format_xml_float(metadata.q_lower_hard)}, {format_xml_float(metadata.q_upper_hard)}], "
            f"ctrlrange=[{format_xml_float(q_lower_safe)}, {format_xml_float(q_upper_safe)}], "
            f"damping={format_xml_float(metadata.friction_viscous)}, "
            f"frictionloss={format_xml_float(metadata.friction_coulomb)}, "
            f"armature={format_xml_float(reflected_motor_inertia)}"
        )


# Ensure primitive fitting to mesh assets uses an explicit compiler policy.
def ensure_mjcf_compiler_fitaabb(robot_mjcf_path: Path) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()

    compiler_element = mujoco_element.find("compiler")
    if compiler_element is None:
        compiler_element = ElementTree.Element("compiler")
        mujoco_element.insert(0, compiler_element)

    compiler_element.set("fitaabb", "true")
    write_xml(tree, robot_mjcf_path)


def get_mjcf_mesh_file_by_name(mujoco_element: ElementTree.Element) -> dict[str, str]:
    mesh_file_by_name: dict[str, str] = {}

    asset_element = mujoco_element.find("asset")
    if asset_element is None:
        return mesh_file_by_name

    for mesh_element in asset_element.findall("mesh"):
        mesh_name = mesh_element.attrib.get("name")
        mesh_file = mesh_element.attrib.get("file")

        if mesh_name is None or mesh_file is None:
            continue

        if mesh_name in mesh_file_by_name:
            raise RuntimeError(f"Duplicate MJCF mesh asset name found: {mesh_name!r}")

        mesh_file_by_name[mesh_name] = mesh_file.replace("\\", "/")

    return mesh_file_by_name


def find_single_named_geom(
    mujoco_element: ElementTree.Element,
    geom_name: str,
) -> ElementTree.Element | None:
    matching_geom_elements = [geom_element for geom_element in mujoco_element.findall(".//geom") if geom_element.attrib.get("name") == geom_name]

    if not matching_geom_elements:
        return None

    if len(matching_geom_elements) > 1:
        raise RuntimeError(f"Expected one geom named {geom_name!r}, found {len(matching_geom_elements)}.")

    return matching_geom_elements[0]


def apply_manual_tool_collision_override_if_needed(
    robot_mjcf_path: Path,
    geom_name: str,
    manual_collision_overrides: list[ManualCollisionOverride],
) -> bool:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()

    geom_element = find_single_named_geom(mujoco_element, geom_name)
    if geom_element is None:
        print(f"[WARN] Could not apply manual collision override: geom {geom_name!r} was not found.")
        return False

    mesh_name = geom_element.attrib.get("mesh")
    if mesh_name is None:
        print(f"[INFO] No manual collision override applied to {geom_name!r}: geom does not reference a mesh.")
        return False

    mesh_file_by_name = get_mjcf_mesh_file_by_name(mujoco_element)
    mesh_file = mesh_file_by_name.get(mesh_name)

    if mesh_file is None:
        print(f"[WARN] Could not apply manual collision override to {geom_name!r}: mesh asset {mesh_name!r} has no file entry.")
        return False

    normalized_mesh_file = mesh_file.replace("\\", "/")

    for manual_collision_override in manual_collision_overrides:
        if not normalized_mesh_file.endswith(manual_collision_override.mesh_file_suffix):
            continue

        # This override intentionally removes the mesh reference. Otherwise MuJoCo
        # treats a primitive with mesh="..." as a fitted primitive and may rotate it
        # according to the mesh asset's fitted/principal-axis frame. For this RobCo
        # 1002 tool, a simple body-frame cylinder is a better approximation.
        for attribute_name in [
            "mesh",
            "fitscale",
            "quat",
            "euler",
            "axisangle",
            "xyaxes",
            "zaxis",
            "fromto",
        ]:
            geom_element.attrib.pop(attribute_name, None)

        geom_element.set("type", manual_collision_override.geom_type)
        geom_element.set("pos", manual_collision_override.pos)
        geom_element.set("size", manual_collision_override.size)

        write_xml(tree, robot_mjcf_path)

        print(
            f"[INFO] Applied manual collision override to {geom_name!r} for mesh file "
            f"{normalized_mesh_file!r}: type={manual_collision_override.geom_type!r}, "
            f"pos={manual_collision_override.pos!r}, size={manual_collision_override.size!r}."
        )
        print(f"[INFO] Manual collision override reason: {manual_collision_override.reason}")

        return True

    print(f"[INFO] No manual collision override applied to {geom_name!r}: mesh file {normalized_mesh_file!r} does not match any configured override.")
    return False


# Replace a named collision mesh geom with a MuJoCo-fitted primitive.
def simplify_named_collision_mesh_geom(
    robot_mjcf_path: Path,
    geom_name: str,
    primitive_type: str,
    fitscale: float,
) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()

    matching_geom_elements = [geom_element for geom_element in mujoco_element.findall(".//geom") if geom_element.attrib.get("name") == geom_name]

    if not matching_geom_elements:
        print(f"[WARN] Could not simplify {geom_name}: geom was not found.")
        return

    if len(matching_geom_elements) > 1:
        raise RuntimeError(f"Expected one geom named {geom_name}, found {len(matching_geom_elements)}.")

    geom_element = matching_geom_elements[0]
    mesh_name = geom_element.attrib.get("mesh")

    if mesh_name is None:
        print(f"[WARN] Could not simplify {geom_name}: geom does not reference a mesh.")
        return

    if is_non_colliding_xml_geom(geom_element):
        print(f"[WARN] Could not simplify {geom_name}: geom is non-colliding.")
        return

    original_type = geom_element.attrib.get("type", "mesh")
    geom_element.set("type", primitive_type)
    geom_element.set("fitscale", f"{fitscale:g}")

    write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Simplified {geom_name}: type {original_type!r} -> {primitive_type!r}, mesh={mesh_name!r}, fitscale={fitscale:g}.")


# Put visual and collision geoms into predictable viewer groups.
def assign_geom_visualization_groups(
    robot_mjcf_path: Path,
    visual_group: int,
    collision_group: int,
    collision_rgba: str | None,
) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    changed = False

    for geom_element in mujoco_element.findall(".//geom"):
        if is_non_colliding_xml_geom(geom_element):
            if geom_element.attrib.get("group") != str(visual_group):
                geom_element.set("group", str(visual_group))
                changed = True
            continue

        if geom_element.attrib.get("group") != str(collision_group):
            geom_element.set("group", str(collision_group))
            changed = True

        if collision_rgba is not None and geom_element.attrib.get("rgba") != collision_rgba:
            geom_element.set("rgba", collision_rgba)
            changed = True

    if changed:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Assigned visual geoms to group {visual_group} and collision geoms to group {collision_group}.")


# Make mesh paths relative if MuJoCo saved absolute paths inside the generated MJCF.
def rewrite_mjcf_mesh_paths(robot_mjcf_path: Path, output_dir: Path) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    changed = False

    for mesh_element in mujoco_element.findall(".//mesh"):
        mesh_file = mesh_element.attrib.get("file")
        if mesh_file is None:
            continue

        mesh_path = Path(mesh_file)
        if not mesh_path.is_absolute():
            continue

        relative_mesh_path = mesh_path.resolve().relative_to(output_dir.resolve())
        mesh_element.set("file", relative_mesh_path.as_posix())
        changed = True

    if changed:
        write_xml(tree, robot_mjcf_path)


# Get a MuJoCo object name without leaking None into printed tables.
def get_mujoco_name(model: mujoco.MjModel, object_type: mujoco.mjtObj, object_id: int) -> str:
    name = mujoco.mj_id2name(model, object_type, object_id)
    if name is None:
        return f"<unnamed:{object_id}>"
    return name


# Resolve a required MuJoCo object by name.
def get_mujoco_id_or_raise(model: mujoco.MjModel, object_type: mujoco.mjtObj, object_name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, object_name)

    if object_id < 0:
        raise RuntimeError(f"MuJoCo model is missing required object {object_name!r} of type {object_type}.")

    return object_id


# Check the compiled actuator vector against the explicit actuator contract.
def assert_compiled_action_interface(model: mujoco.MjModel) -> None:
    expected_movable_joint_names = get_expected_movable_joint_names()
    expected_actuator_names = get_expected_actuator_names()

    if model.nu != len(expected_actuator_names):
        raise RuntimeError(
            f"Compiled MuJoCo model has the wrong number of actuators.\nExpected: {len(expected_actuator_names)}\nActual:   {model.nu}"
        )

    actual_actuator_names: list[str] = []
    for actuator_id in range(model.nu):
        actual_actuator_names.append(get_mujoco_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id))

    if tuple(actual_actuator_names) != expected_actuator_names:
        raise RuntimeError(
            "Compiled actuator order does not match the expected explicit actuator order.\n"
            f"Expected: {list(expected_actuator_names)}\n"
            f"Actual:   {actual_actuator_names}"
        )

    for actuator_id, expected_joint_name in enumerate(expected_movable_joint_names):
        expected_actuator_name = expected_actuator_names[actuator_id]
        expected_actuator_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_ACTUATOR, expected_actuator_name)
        expected_joint_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_JOINT, expected_joint_name)

        if expected_actuator_id != actuator_id:
            raise RuntimeError(
                f"Actuator {expected_actuator_name!r} exists, but not at the expected index.\n"
                f"Expected index: {actuator_id}\n"
                f"Actual index:   {expected_actuator_id}"
            )

        actuator_transmission_type = int(model.actuator_trntype[actuator_id])
        if actuator_transmission_type != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise RuntimeError(
                f"Actuator {expected_actuator_name!r} is not a joint-transmission actuator. Compiled transmission type: {actuator_transmission_type}"
            )

        actual_joint_id = int(model.actuator_trnid[actuator_id, 0])
        if actual_joint_id != expected_joint_id:
            actual_joint_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_JOINT, actual_joint_id)
            raise RuntimeError(
                f"Actuator {expected_actuator_name!r} drives the wrong joint.\n"
                f"Expected joint: {expected_joint_name!r} id={expected_joint_id}\n"
                f"Actual joint:   {actual_joint_name!r} id={actual_joint_id}"
            )

    print("[INFO] Compiled actuator interface:")
    for actuator_index, expected_joint_name in enumerate(expected_movable_joint_names):
        actuator_name = expected_actuator_names[actuator_index]
        joint_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_JOINT, expected_joint_name)
        qpos_address = int(model.jnt_qposadr[joint_id])
        qvel_address = int(model.jnt_dofadr[joint_id])
        print(f"  actuator[{actuator_index}] -> {actuator_name} -> {expected_joint_name} (qpos[{qpos_address}], qvel[{qvel_address}])")

    print("[INFO] Canonical arm actuator interface:")
    for arm_action_index, expected_joint_name in enumerate(CANONICAL_ARM_JOINT_NAMES):
        actuator_name = get_canonical_arm_actuator_names()[arm_action_index]
        joint_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_JOINT, expected_joint_name)
        qpos_address = int(model.jnt_qposadr[joint_id])
        qvel_address = int(model.jnt_dofadr[joint_id])
        print(f"  arm_action[{arm_action_index}] -> {actuator_name} -> {expected_joint_name} (qpos[{qpos_address}], qvel[{qvel_address}])")

    if ADD_GENERATED_GRIPPER:
        print("[INFO] Auxiliary gripper actuator interface:")
        for actuator_index, expected_joint_name in enumerate(GENERATED_GRIPPER_MOVABLE_JOINT_NAMES, start=len(CANONICAL_ARM_JOINT_NAMES)):
            actuator_name = expected_actuator_names[actuator_index]
            joint_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_JOINT, expected_joint_name)
            qpos_address = int(model.jnt_qposadr[joint_id])
            qvel_address = int(model.jnt_dofadr[joint_id])
            print(f"  aux_actuator[{actuator_index}] -> {actuator_name} -> {expected_joint_name} (qpos[{qpos_address}], qvel[{qvel_address}])")


def print_compiled_sensor_audit(model: mujoco.MjModel) -> None:
    if model.nsensor == 0:
        print("[INFO] Compiled sensor audit: no sensors.")
        return

    print("[INFO] Compiled sensor audit:")
    print(f"  total sensors: {model.nsensor}")

    for sensor_id in range(model.nsensor):
        sensor_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id)
        sensor_dim = int(model.sensor_dim[sensor_id])
        sensor_adr = int(model.sensor_adr[sensor_id])
        print(f"  sensor[{sensor_id}] {sensor_name}: adr={sensor_adr}, dim={sensor_dim}")


def assert_compiled_scene_sensors(
    model: mujoco.MjModel,
    required_sensor_names: tuple[str, ...],
) -> None:
    if not required_sensor_names:
        print("[INFO] No required scene sensors configured.")
        return

    print("[INFO] Required compiled scene sensor check:")

    for sensor_name in required_sensor_names:
        sensor_id = get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
        sensor_dim = int(model.sensor_dim[sensor_id])
        sensor_adr = int(model.sensor_adr[sensor_id])

        if sensor_dim != 1:
            raise RuntimeError(f"Required sensor {sensor_name!r} must be scalar for the current RL termination interface, got dim={sensor_dim}.")

        print(f"  {sensor_name}: sensor[{sensor_id}], adr={sensor_adr}, dim={sensor_dim}")

    get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_CONTACT_SUBTREE_BODY_NAME)
    get_mujoco_id_or_raise(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM_NAME)

    print(f"[INFO] Required contact-sensor references exist: body={ROBOT_CONTACT_SUBTREE_BODY_NAME!r}, geom={FLOOR_GEOM_NAME!r}")


# Match the compiled model's actual contact bitmask state.
def compiled_geom_can_collide(model: mujoco.MjModel, geom_id: int) -> bool:
    contype = int(model.geom_contype[geom_id])
    conaffinity = int(model.geom_conaffinity[geom_id])
    return contype != 0 or conaffinity != 0


# Match MuJoCo's contype/conaffinity compatibility rule.
def compiled_geoms_are_bitmask_compatible(model: mujoco.MjModel, geom1_id: int, geom2_id: int) -> bool:
    geom1_contype = int(model.geom_contype[geom1_id])
    geom1_conaffinity = int(model.geom_conaffinity[geom1_id])
    geom2_contype = int(model.geom_contype[geom2_id])
    geom2_conaffinity = int(model.geom_conaffinity[geom2_id])

    first_direction_matches = (geom1_contype & geom2_conaffinity) != 0
    second_direction_matches = (geom2_contype & geom1_conaffinity) != 0
    return first_direction_matches or second_direction_matches


# Make geom type printouts readable.
def get_geom_type_name(model: mujoco.MjModel, geom_id: int) -> str:
    geom_type = int(model.geom_type[geom_id])
    return GEOM_TYPE_NAMES.get(geom_type, f"unknown({geom_type})")


# Check only the compiled scene because that is what MJX will receive.
def print_compiled_geom_audit(
    model: mujoco.MjModel,
    collision_mesh_vertex_warning_threshold: int,
) -> None:
    collidable_type_counter: Counter[str] = Counter()
    collidable_mesh_count = 0
    unnamed_collidable_geoms: list[str] = []
    large_collision_meshes: list[str] = []

    for geom_id in range(model.ngeom):
        if not compiled_geom_can_collide(model, geom_id):
            continue

        geom_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        body_id = int(model.geom_bodyid[geom_id])
        body_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        geom_type_name = get_geom_type_name(model, geom_id)
        collidable_type_counter[geom_type_name] += 1

        if geom_name.startswith("<unnamed:"):
            unnamed_collidable_geoms.append(f"{geom_name}({body_name})")

        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            collidable_mesh_count += 1
            mesh_id = int(model.geom_dataid[geom_id])
            mesh_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            vertex_count = int(model.mesh_vertnum[mesh_id])
            face_count = int(model.mesh_facenum[mesh_id])

            if vertex_count > collision_mesh_vertex_warning_threshold:
                large_collision_meshes.append(f"{geom_name}({body_name}) uses {mesh_name}: {vertex_count} vertices, {face_count} faces")

    collidable_geom_count = sum(collidable_type_counter.values())

    print("[INFO] Compiled geom audit:")
    print(f"  total geoms:            {model.ngeom}")
    print(f"  collidable geoms:       {collidable_geom_count}")
    print(f"  collidable mesh geoms:  {collidable_mesh_count}")
    print(f"  unnamed collidable:     {len(unnamed_collidable_geoms)}")

    if collidable_type_counter:
        print("  collidable geom types:")
        for geom_type_name, count in sorted(collidable_type_counter.items()):
            print(f"    {geom_type_name:12} {count}")

    if unnamed_collidable_geoms:
        print("[WARN] Unnamed collidable geoms found:")
        for geom_description in unnamed_collidable_geoms:
            print(f"  {geom_description}")

    if large_collision_meshes:
        print(f"[WARN] Collision meshes above vertex threshold ({collision_mesh_vertex_warning_threshold} vertices):")
        for geom_description in large_collision_meshes:
            print(f"  {geom_description}")


def print_compiled_body_collision_coverage(
    model: mujoco.MjModel,
    max_bodies_to_print: int,
) -> None:
    collidable_geom_names_by_body_id: dict[int, list[str]] = {body_id: [] for body_id in range(model.nbody)}

    for geom_id in range(model.ngeom):
        if not compiled_geom_can_collide(model, geom_id):
            continue

        body_id = int(model.geom_bodyid[geom_id])
        geom_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        collidable_geom_names_by_body_id[body_id].append(geom_name)

    bodies_without_direct_collision: list[str] = []

    for body_id in range(1, model.nbody):
        body_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if not collidable_geom_names_by_body_id.get(body_id):
            bodies_without_direct_collision.append(body_name)

    print("[INFO] Compiled body collision coverage:")
    print("  Bodies are listed here if they own no collidable geom directly.")
    print("  Empty transform/helper bodies may be intentional, but unexpected gripper bodies are not.")
    print(f"  non-world bodies:                       {max(model.nbody - 1, 0)}")
    print(f"  bodies without direct collidable geoms: {len(bodies_without_direct_collision)}")

    if bodies_without_direct_collision:
        print("[WARN] Bodies without direct collidable geoms:")
        for body_name in bodies_without_direct_collision[:max_bodies_to_print]:
            print(f"  {body_name}")

        hidden_count = len(bodies_without_direct_collision) - max_bodies_to_print
        if hidden_count > 0:
            print(f"  ... {hidden_count} more bodies not printed")


# Print mesh sizes from the compiled model rather than guessing from XML.
def print_used_mesh_vertex_counts(model: mujoco.MjModel) -> None:
    used_meshes: dict[int, dict[str, object]] = {}

    for geom_id in range(model.ngeom):
        geom_type = int(model.geom_type[geom_id])
        if geom_type != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue

        mesh_id = int(model.geom_dataid[geom_id])
        geom_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        mesh_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        body_id = int(model.geom_bodyid[geom_id])
        body_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)

        if mesh_id not in used_meshes:
            used_meshes[mesh_id] = {
                "mesh_name": mesh_name,
                "vertex_count": int(model.mesh_vertnum[mesh_id]),
                "face_count": int(model.mesh_facenum[mesh_id]),
                "collision_refs": [],
                "visual_refs": [],
            }

        reference = f"{geom_name}({body_name})"
        if compiled_geom_can_collide(model, geom_id):
            used_meshes[mesh_id]["collision_refs"].append(reference)
        else:
            used_meshes[mesh_id]["visual_refs"].append(reference)

    print("[INFO] Used mesh vertex counts:")
    print(f"{'mesh':50} {'vertices':>10} {'faces':>10} {'collision refs':>15} {'visual refs':>12}")

    for mesh_id in sorted(used_meshes):
        mesh_info = used_meshes[mesh_id]
        mesh_name = str(mesh_info["mesh_name"])
        vertex_count = int(mesh_info["vertex_count"])
        face_count = int(mesh_info["face_count"])
        collision_refs = list(mesh_info["collision_refs"])
        visual_refs = list(mesh_info["visual_refs"])

        print(f"{mesh_name:50} {vertex_count:10d} {face_count:10d} {len(collision_refs):15d} {len(visual_refs):12d}")

        if collision_refs:
            print(f"  collision: {', '.join(collision_refs)}")

        if visual_refs:
            print(f"  visual:    {', '.join(visual_refs)}")


# Estimate broad collision-pair defaults from bitmasks only.
def print_collision_pair_audit(
    model: mujoco.MjModel,
    max_pair_examples_to_print: int,
) -> None:
    collidable_geom_ids = [geom_id for geom_id in range(model.ngeom) if compiled_geom_can_collide(model, geom_id)]
    possible_pair_count = 0
    possible_mesh_involved_pair_count = 0
    possible_mesh_mesh_pair_count = 0
    mesh_mesh_pair_examples: list[str] = []

    for first_index, geom1_id in enumerate(collidable_geom_ids):
        for geom2_id in collidable_geom_ids[first_index + 1 :]:
            if not compiled_geoms_are_bitmask_compatible(model, geom1_id, geom2_id):
                continue

            possible_pair_count += 1
            geom1_is_mesh = int(model.geom_type[geom1_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            geom2_is_mesh = int(model.geom_type[geom2_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)

            if geom1_is_mesh or geom2_is_mesh:
                possible_mesh_involved_pair_count += 1

            if geom1_is_mesh and geom2_is_mesh:
                possible_mesh_mesh_pair_count += 1

                if len(mesh_mesh_pair_examples) < max_pair_examples_to_print:
                    geom1_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id)
                    geom2_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id)
                    body1_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom1_id]))
                    body2_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom2_id]))
                    mesh_mesh_pair_examples.append(f"{geom1_name}({body1_name}) <-> {geom2_name}({body2_name})")

    print("[INFO] Collision-pair audit from contype/conaffinity only:")
    print("  This is an upper-bound-style check. Actual MuJoCo contact generation applies more filters.")
    print(f"  collidable geoms:                    {len(collidable_geom_ids)}")
    print(f"  bitmask-compatible pairs:            {possible_pair_count}")
    print(f"  pairs involving at least one mesh:   {possible_mesh_involved_pair_count}")
    print(f"  mesh-mesh compatible pairs:          {possible_mesh_mesh_pair_count}")

    if possible_mesh_mesh_pair_count > 0:
        print("[WARN] Mesh-mesh collision pairs are possible from the current bitmask defaults.")
        for pair_description in mesh_mesh_pair_examples:
            print(f"  {pair_description}")


# Use scalar limited joints for reproducible random-pose contact checks.
def get_scalar_limited_joint_ids(model: mujoco.MjModel) -> list[int]:
    joint_ids: list[int] = []

    for joint_id in range(model.njnt):
        joint_type = int(model.jnt_type[joint_id])
        if joint_type not in {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }:
            continue

        lower = float(model.jnt_range[joint_id, 0])
        upper = float(model.jnt_range[joint_id, 1])
        if lower < upper:
            joint_ids.append(joint_id)

    return joint_ids


# Reset all dynamic state before each diagnostic pose.
def reset_data_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0

    if model.nu > 0:
        data.ctrl[:] = 0.0

    mujoco.mj_forward(model, data)


# Randomize only scalar limited joints and keep a small margin away from limits.
def randomize_joint_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_ids: list[int],
    random_generator: random.Random,
) -> None:
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0

    if model.nu > 0:
        data.ctrl[:] = 0.0

    for joint_id in joint_ids:
        qpos_address = int(model.jnt_qposadr[joint_id])
        lower = float(model.jnt_range[joint_id, 0])
        upper = float(model.jnt_range[joint_id, 1])
        safety_margin = 0.05 * (upper - lower)
        sampled_lower = lower + safety_margin
        sampled_upper = upper - safety_margin

        if sampled_lower >= sampled_upper:
            sampled_lower = lower
            sampled_upper = upper

        data.qpos[qpos_address] = random_generator.uniform(sampled_lower, sampled_upper)

    mujoco.mj_forward(model, data)


# Make worst-case sampled poses reproducible from the printed output.
def format_joint_positions(
    model: mujoco.MjModel,
    qpos,
    joint_ids: list[int],
) -> str:
    if not joint_ids:
        return "<no scalar limited joints>"

    joint_positions: list[str] = []
    for joint_id in joint_ids:
        joint_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        qpos_address = int(model.jnt_qposadr[joint_id])
        joint_positions.append(f"{joint_name}={float(qpos[qpos_address]):.6g}")

    return ", ".join(joint_positions)


# Canonicalize contact pair ordering so the counter is stable.
def get_contact_pair(model: mujoco.MjModel, contact) -> ContactPair:
    geom1_id = int(contact.geom1)
    geom2_id = int(contact.geom2)

    geom1_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id)
    geom2_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id)
    body1_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom1_id]))
    body2_name = get_mujoco_name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom2_id]))

    first_pair = (geom1_name, body1_name)
    second_pair = (geom2_name, body2_name)

    if second_pair < first_pair:
        return ContactPair(
            geom1_name=geom2_name,
            body1_name=body2_name,
            geom2_name=geom1_name,
            body2_name=body1_name,
        )

    return ContactPair(
        geom1_name=geom1_name,
        body1_name=body1_name,
        geom2_name=geom2_name,
        body2_name=body2_name,
    )


# Treat world/floor contacts separately so they do not hide robot self-collisions.
def contact_pair_involves_floor_or_world(pair: ContactPair) -> bool:
    if pair.geom1_name == "floor" or pair.geom2_name == "floor":
        return True

    return pair.body1_name == "world" or pair.body2_name == "world"


# Print contact pairs without flooding the terminal.
def print_contact_pair_counter(
    title: str,
    pair_counter: Counter[ContactPair],
    max_pairs_to_print: int,
) -> None:
    print(f"  {title}:")

    if not pair_counter:
        print("    no contacts")
        return

    for pair, count in pair_counter.most_common(max_pairs_to_print):
        print(f"    {count:5d}x | {pair.geom1_name}({pair.body1_name}) <-> {pair.geom2_name}({pair.body2_name})")

    hidden_count = len(pair_counter) - max_pairs_to_print
    if hidden_count > 0:
        print(f"    ... {hidden_count} more unique contact pairs not printed")


# Split contacts into all, floor/world, and robot-only counters.
def get_contact_pair_counters(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[Counter[ContactPair], Counter[ContactPair], Counter[ContactPair]]:
    all_pair_counter: Counter[ContactPair] = Counter()
    floor_or_world_pair_counter: Counter[ContactPair] = Counter()
    robot_only_pair_counter: Counter[ContactPair] = Counter()

    for contact_index in range(data.ncon):
        pair = get_contact_pair(model, data.contact[contact_index])
        all_pair_counter[pair] += 1

        if contact_pair_involves_floor_or_world(pair):
            floor_or_world_pair_counter[pair] += 1
        else:
            robot_only_pair_counter[pair] += 1

    return all_pair_counter, floor_or_world_pair_counter, robot_only_pair_counter


# Check contacts at a specific qpos.
def print_contacts_at_current_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    title: str,
    max_pairs_to_print: int,
) -> None:
    all_pair_counter, floor_or_world_pair_counter, robot_only_pair_counter = get_contact_pair_counters(model, data)
    minimum_contact_distance: float | None = None

    for contact_index in range(data.ncon):
        contact_distance = float(data.contact[contact_index].dist)
        if minimum_contact_distance is None or contact_distance < minimum_contact_distance:
            minimum_contact_distance = contact_distance

    print(f"[INFO] Contacts at {title}:")
    print(f"  ncon: {data.ncon}")
    print(f"  nefc: {data.nefc}")
    print(f"  floor/world ncon: {sum(floor_or_world_pair_counter.values())}")
    print(f"  robot-only ncon:  {sum(robot_only_pair_counter.values())}")

    if minimum_contact_distance is not None:
        print(f"  minimum contact distance: {minimum_contact_distance:.8g}")

    print_contact_pair_counter("all contacts", all_pair_counter, max_pairs_to_print)
    print_contact_pair_counter("floor/world contacts", floor_or_world_pair_counter, max_pairs_to_print)
    print_contact_pair_counter("robot-only contacts", robot_only_pair_counter, max_pairs_to_print)


# Random-pose sampling catches accidental constant self-collisions.
def sample_contacts(
    model: mujoco.MjModel,
    random_sample_count: int,
    random_seed: int,
    max_pairs_to_print: int,
) -> ContactSamplingSummary:
    data = mujoco.MjData(model)
    random_generator = random.Random(random_seed)
    joint_ids = get_scalar_limited_joint_ids(model)

    reset_data_state(model, data)
    print_contacts_at_current_state(
        model=model,
        data=data,
        title="neutral qpos0",
        max_pairs_to_print=max_pairs_to_print,
    )

    neutral_all_counter, neutral_floor_counter, neutral_robot_counter = get_contact_pair_counters(model, data)

    max_ncon = int(data.ncon)
    max_nefc = int(data.nefc)
    max_floor_or_world_ncon = sum(neutral_floor_counter.values())
    max_robot_only_ncon = sum(neutral_robot_counter.values())

    worst_ncon_sample_index = -1
    worst_nefc_sample_index = -1
    worst_floor_or_world_sample_index = -1
    worst_robot_only_sample_index = -1

    worst_ncon_qpos = data.qpos.copy()
    worst_nefc_qpos = data.qpos.copy()
    worst_floor_or_world_qpos = data.qpos.copy()
    worst_robot_only_qpos = data.qpos.copy()

    aggregate_all_pair_counter: Counter[ContactPair] = Counter(neutral_all_counter)
    aggregate_floor_or_world_pair_counter: Counter[ContactPair] = Counter(neutral_floor_counter)
    aggregate_robot_only_pair_counter: Counter[ContactPair] = Counter(neutral_robot_counter)

    if random_sample_count <= 0:
        return ContactSamplingSummary(
            max_ncon=max_ncon,
            max_nefc=max_nefc,
            max_floor_or_world_ncon=max_floor_or_world_ncon,
            max_robot_only_ncon=max_robot_only_ncon,
        )

    if not joint_ids:
        print("[WARN] No scalar limited joints found for random contact sampling.")

    for sample_index in range(random_sample_count):
        randomize_joint_positions(
            model=model,
            data=data,
            joint_ids=joint_ids,
            random_generator=random_generator,
        )

        all_pair_counter, floor_or_world_pair_counter, robot_only_pair_counter = get_contact_pair_counters(model, data)

        current_ncon = int(data.ncon)
        current_nefc = int(data.nefc)
        current_floor_or_world_ncon = sum(floor_or_world_pair_counter.values())
        current_robot_only_ncon = sum(robot_only_pair_counter.values())

        if current_ncon > max_ncon:
            max_ncon = current_ncon
            worst_ncon_sample_index = sample_index
            worst_ncon_qpos = data.qpos.copy()

        if current_nefc > max_nefc:
            max_nefc = current_nefc
            worst_nefc_sample_index = sample_index
            worst_nefc_qpos = data.qpos.copy()

        if current_floor_or_world_ncon > max_floor_or_world_ncon:
            max_floor_or_world_ncon = current_floor_or_world_ncon
            worst_floor_or_world_sample_index = sample_index
            worst_floor_or_world_qpos = data.qpos.copy()

        if current_robot_only_ncon > max_robot_only_ncon:
            max_robot_only_ncon = current_robot_only_ncon
            worst_robot_only_sample_index = sample_index
            worst_robot_only_qpos = data.qpos.copy()

        aggregate_all_pair_counter.update(all_pair_counter)
        aggregate_floor_or_world_pair_counter.update(floor_or_world_pair_counter)
        aggregate_robot_only_pair_counter.update(robot_only_pair_counter)

    print("[INFO] Random-pose contact sampling:")
    print(f"  samples:                         {random_sample_count}")
    print(f"  seed:                            {random_seed}")
    print(f"  worst ncon:                      {max_ncon}")
    print(f"  worst ncon sample index:         {worst_ncon_sample_index}")
    print(f"  worst nefc:                      {max_nefc}")
    print(f"  worst nefc sample index:         {worst_nefc_sample_index}")
    print(f"  worst floor/world ncon:          {max_floor_or_world_ncon}")
    print(f"  worst floor/world sample index:  {worst_floor_or_world_sample_index}")
    print(f"  worst robot-only ncon:           {max_robot_only_ncon}")
    print(f"  worst robot-only sample index:   {worst_robot_only_sample_index}")
    print(f"  worst ncon qpos:                 {format_joint_positions(model, worst_ncon_qpos, joint_ids)}")
    print(f"  worst nefc qpos:                 {format_joint_positions(model, worst_nefc_qpos, joint_ids)}")
    print(f"  worst floor/world qpos:          {format_joint_positions(model, worst_floor_or_world_qpos, joint_ids)}")
    print(f"  worst robot-only qpos:           {format_joint_positions(model, worst_robot_only_qpos, joint_ids)}")
    print_contact_pair_counter("most common sampled all contacts", aggregate_all_pair_counter, max_pairs_to_print)
    print_contact_pair_counter("most common sampled floor/world contacts", aggregate_floor_or_world_pair_counter, max_pairs_to_print)
    print_contact_pair_counter("most common sampled robot-only contacts", aggregate_robot_only_pair_counter, max_pairs_to_print)

    return ContactSamplingSummary(
        max_ncon=max_ncon,
        max_nefc=max_nefc,
        max_floor_or_world_ncon=max_floor_or_world_ncon,
        max_robot_only_ncon=max_robot_only_ncon,
    )


# Compare CPU-side sampled contact/constraint counts to the selected allocation values.
def print_mjx_allocation_observation_check(
    contact_sampling_summary: ContactSamplingSummary,
    mjx_warp_naconmax: int,
    mjx_warp_njmax: int,
    planned_mjx_world_count: int,
    allocation_headroom: float,
) -> None:
    recommended_naconmax = math.ceil(contact_sampling_summary.max_ncon * planned_mjx_world_count * allocation_headroom)
    recommended_njmax_per_world = math.ceil(contact_sampling_summary.max_nefc * allocation_headroom)
    conservative_global_njmax = math.ceil(contact_sampling_summary.max_nefc * planned_mjx_world_count * allocation_headroom)

    print("[INFO] MJX-Warp allocation observation check:")
    print(f"  observed max ncon:              {contact_sampling_summary.max_ncon}")
    print(f"  observed max nefc:              {contact_sampling_summary.max_nefc}")
    print(f"  observed max floor/world ncon:  {contact_sampling_summary.max_floor_or_world_ncon}")
    print(f"  observed max robot-only ncon:   {contact_sampling_summary.max_robot_only_ncon}")
    print(f"  planned MJX world count:        {planned_mjx_world_count}")
    print(f"  allocation headroom:            {allocation_headroom:g}")
    print(f"  requested naconmax:             {mjx_warp_naconmax}")
    print(f"  requested njmax:                {mjx_warp_njmax}")
    print(f"  suggested naconmax:             {recommended_naconmax}")
    print(f"  suggested njmax per-world:      {recommended_njmax_per_world}")
    print(f"  conservative global njmax:      {conservative_global_njmax}")
    print("  Treat suggested values as diagnostics, not final training values.")

    if recommended_naconmax > mjx_warp_naconmax:
        print("[WARN] Requested naconmax is below the sampled-count recommendation for the planned world count.")

    if recommended_njmax_per_world > mjx_warp_njmax:
        print("[WARN] Requested njmax is below the sampled per-world nefc recommendation.")


# Fail early if the generated scene cannot be copied to MJX-Warp.
def check_mjx_warp(
    model: mujoco.MjModel,
    mjx_warp_naconmax: int,
    mjx_warp_njmax: int,
) -> None:
    try:
        mjx.put_model(model, impl="warp")
        mjx.make_data(
            model,
            impl="warp",
            naconmax=mjx_warp_naconmax,
            njmax=mjx_warp_njmax,
        )
        print("[INFO] MJX-Warp put_model check passed.")
        print("[INFO] MJX-Warp make_data allocation check passed.")
    except Exception as exception:
        print(f"[WARN] MJX-Warp check failed: {exception}")


def write_scene_text(scene_xml_path: Path, scene_xml: str) -> Path:
    scene_xml_path.write_text(scene_xml, encoding="utf-8")
    return scene_xml_path


# Write the default neutral scene used for visualization and robot diagnostics.
def write_visualization_scene_xml(output_dir: Path, model_name: str, enable_gravity: bool) -> Path:
    visualization_scene_xml_path = output_dir / "robco_visualization_scene.xml"
    robot_xml_filename = f"{model_name}.xml"
    gravity = MUJOCO_DEFAULT_GRAVITY if enable_gravity else MUJOCO_DISABLED_GRAVITY

    visualization_scene_xml = f"""<?xml version="1.0"?>
<mujoco model="{model_name}_visualization_scene">
  <include file="{robot_xml_filename}"/>

  <statistic center="0 0 0.4" extent="1.5"/>

  <option gravity="{format_xml_vector(gravity)}"/>

  <visual>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <worldbody>
    <light name="key_light" pos="0 -1.5 2.5" dir="0 1 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.8 0.8 0.8 1"/>
  </worldbody>
</mujoco>
"""

    return write_scene_text(visualization_scene_xml_path, visualization_scene_xml)


# Write a reach-task scene next to the neutral visualization scene.
def write_reach_scene_xml(output_dir: Path, model_name: str, enable_gravity: bool) -> Path:
    reach_scene_xml_path = output_dir / "robco_reach_scene.xml"
    robot_xml_filename = f"{model_name}.xml"
    gravity = MUJOCO_DEFAULT_GRAVITY if enable_gravity else MUJOCO_DISABLED_GRAVITY

    reach_scene_xml = f"""<?xml version="1.0"?>
<mujoco model="{model_name}_reach_scene">
  <include file="{robot_xml_filename}"/>

  <statistic center="0 0 0.4" extent="1.5"/>

  <option gravity="{format_xml_vector(gravity)}" iterations="5" ls_iterations="8" integrator="implicitfast">
    <flag eulerdamp="disable"/>
  </option>

  <visual>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <worldbody>
    <light name="key_light" pos="0 -1.5 2.5" dir="0 1 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.8 0.8 0.8 1"/>

    <body name="target" mocap="true" pos="0.45 0.0 0.35">
      <site name="target_site" type="sphere" size="0.015" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

    return write_scene_text(reach_scene_xml_path, reach_scene_xml)


# Write a camera-guided find-object scene. It intentionally mirrors the reach
# scene structure while replacing the target-only marker with a visible object
# and a camprojection sensor that projects the object site into the wrist camera.
def write_find_object_scene_xml(output_dir: Path, model_name: str, enable_gravity: bool) -> Path:
    find_object_scene_xml_path = output_dir / "robco_find_object_scene.xml"
    robot_xml_filename = f"{model_name}.xml"
    gravity = MUJOCO_DEFAULT_GRAVITY if enable_gravity else MUJOCO_DISABLED_GRAVITY

    find_object_scene_xml = f"""<?xml version="1.0"?>
<mujoco model="{model_name}_find_object_scene">
  <include file="{robot_xml_filename}"/>

  <statistic center="0 0 0.4" extent="1.5"/>

  <option gravity="{format_xml_vector(gravity)}" iterations="5" ls_iterations="8" integrator="implicitfast">
    <flag eulerdamp="disable"/>
  </option>

  <visual>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <worldbody>
    <light name="key_light" pos="0 -1.5 2.5" dir="0 1 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.8 0.8 0.8 1"/>

    <body name="object" mocap="true" pos="0.45 0.0 0.15">
      <geom name="object_geom" type="box" size="0.025 0.025 0.025" rgba="0.9 0.2 0.1 1"/>
      <site name="object_site" type="sphere" size="0.015" rgba="1 0 0 1"/>
    </body>
  </worldbody>

  <sensor>
    <camprojection name="{FIND_OBJECT_CAMPROJECTION_SENSOR_NAME}" camera="{WRIST_CAMERA_NAME}" site="object_site"/>
    <framepos
      name="{FIND_OBJECT_FRAMEPOS_SENSOR_NAME}"
      objtype="site"
      objname="object_site"
      reftype="camera"
      refname="{WRIST_CAMERA_NAME}"/>
  </sensor>
</mujoco>
"""

    return write_scene_text(find_object_scene_xml_path, find_object_scene_xml)


# Keep the CLI explicit because this script will be reused for different modular robots.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a RobCo xacro file into a self-contained MuJoCo MJCF directory.")
    parser.add_argument(
        "--xacro-file",
        type=Path,
        help="Path to the xacro file to convert.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Name of the output subdirectory and generated MJCF model.",
    )
    parser.add_argument(
        "--discard-visuals",
        action="store_true",
        help="Ask MuJoCo to discard visual geoms during URDF import.",
    )
    parser.add_argument(
        "--fuse-static-bodies",
        action="store_true",
        help="Allow MuJoCo to fuse static bodies during URDF import.",
    )
    parser.add_argument(
        "--enable-gravity",
        action="store_true",
        help="Enable MuJoCo default Earth gravity in generated scenes. Gravity is disabled by default.",
    )
    parser.add_argument(
        "--skip-default-contact-excludes",
        action="store_true",
        help="Do not add the script's default internal contact excludes.",
    )
    parser.add_argument(
        "--contact-exclude",
        nargs=2,
        action="append",
        metavar=("BODY1", "BODY2"),
        default=[],
        help="Add a MuJoCo <contact><exclude body1='BODY1' body2='BODY2'/> entry. Can be repeated.",
    )
    parser.add_argument(
        "--collision-mesh-vertex-warning-threshold",
        type=int,
        default=500,
        help="Warn when a collidable mesh has more vertices than this.",
    )
    parser.add_argument(
        "--contact-random-samples",
        type=int,
        default=20000,
        help="Number of random joint configurations used for contact sampling.",
    )
    parser.add_argument(
        "--contact-random-seed",
        type=int,
        default=0,
        help="Seed used for random contact sampling.",
    )
    parser.add_argument(
        "--max-contact-pairs-to-print",
        type=int,
        default=40,
        help="Maximum number of contact/collision pair examples to print per report.",
    )
    parser.add_argument(
        "--planned-mjx-world-count",
        type=int,
        default=4096,
        help="Planned number of parallel MJX-Warp worlds used for allocation recommendations.",
    )
    parser.add_argument(
        "--allocation-headroom",
        type=float,
        default=1.5,
        help="Safety factor used when printing suggested naconmax/njmax values.",
    )
    parser.add_argument(
        "--mjx-warp-naconmax",
        type=int,
        default=512,
        help="naconmax passed to mjx.make_data(..., impl='warp').",
    )
    parser.add_argument(
        "--mjx-warp-njmax",
        type=int,
        default=512,
        help="njmax passed to mjx.make_data(..., impl='warp').",
    )
    parser.add_argument(
        "--skip-contact-sampling",
        action="store_true",
        help="Skip neutral/random-pose CPU MuJoCo contact sampling.",
    )
    parser.add_argument(
        "--skip-mjx-check",
        action="store_true",
        help="Skip mjx.put_model and MJX-Warp allocation checks.",
    )
    parser.add_argument(
        "--tool-collision-primitive",
        choices=["box", "sphere", "capsule", "cylinder", "ellipsoid"],
        default="box",
        help="Primitive type used when simplifying tool_collision.",
    )
    parser.add_argument(
        "--tool-collision-fitscale",
        type=float,
        default=1.0,
        help="Scale applied to the fitted tool collision primitive.",
    )
    return parser.parse_args()


# Keep argument validation explicit so bad check settings fail before conversion.
def validate_args(args: argparse.Namespace) -> None:
    if args.xacro_file is None:
        raise SystemExit("xacro file path is empty.")

    if args.fuse_static_bodies and (ADD_GENERATED_GRIPPER or ADD_GENERATED_WRIST_CAMERA):
        raise ValueError("--fuse-static-bodies is not allowed while generated gripper/camera attachments are enabled.")

    if args.collision_mesh_vertex_warning_threshold < 0:
        raise ValueError("--collision-mesh-vertex-warning-threshold must be non-negative.")

    if args.contact_random_samples < 0:
        raise ValueError("--contact-random-samples must be non-negative.")

    if args.max_contact_pairs_to_print < 1:
        raise ValueError("--max-contact-pairs-to-print must be at least 1.")

    if args.planned_mjx_world_count < 1:
        raise ValueError("--planned-mjx-world-count must be at least 1.")

    if args.allocation_headroom < 1.0:
        raise ValueError("--allocation-headroom must be at least 1.0.")

    if args.mjx_warp_naconmax < 1:
        raise ValueError("--mjx-warp-naconmax must be at least 1.")

    if args.mjx_warp_njmax < 1:
        raise ValueError("--mjx-warp-njmax must be at least 1.")

    if args.tool_collision_fitscale <= 0.0:
        raise ValueError("--tool-collision-fitscale must be positive.")


def get_generated_gripper_contact_excludes() -> list[tuple[str, str]]:
    if not ADD_GENERATED_GRIPPER:
        return []

    # Exclude known internal assembly contacts inside the generated gripper.
    # Finger-finger contact is excluded intentionally because the generated
    # fingers now use simplified box collisions and the desired closure limit is
    # defined kinematically rather than by self-contact.
    return [
        (GRIPPER_PARENT_LINK_NAME, GRIPPER_BODY_LINK_NAME),
        (GRIPPER_PARENT_LINK_NAME, GRIPPER_LEFT_FINGER_LINK_NAME),
        (GRIPPER_PARENT_LINK_NAME, GRIPPER_RIGHT_FINGER_LINK_NAME),
        (GRIPPER_BODY_LINK_NAME, GRIPPER_LEFT_FINGER_LINK_NAME),
        (GRIPPER_BODY_LINK_NAME, GRIPPER_RIGHT_FINGER_LINK_NAME),
        (GRIPPER_LEFT_FINGER_LINK_NAME, GRIPPER_RIGHT_FINGER_LINK_NAME),
    ]


# Combine default and user-requested contact excludes.
def get_requested_contact_excludes(args: argparse.Namespace) -> list[tuple[str, str]]:
    contact_excludes: list[tuple[str, str]] = []

    if not args.skip_default_contact_excludes:
        contact_excludes.extend(DEFAULT_CONTACT_EXCLUDES)

    contact_excludes.extend(get_generated_gripper_contact_excludes())

    if ADD_GENERATED_WRIST_CAMERA:
        contact_excludes.append((GRIPPER_BODY_LINK_NAME, WRIST_CAMERA_LINK_NAME))

    for body1, body2 in args.contact_exclude:
        contact_excludes.append((body1, body2))

    return contact_excludes


def main() -> int:
    args = parse_args()
    validate_args(args)

    xacro_file_path = args.xacro_file.expanduser().resolve()
    if not xacro_file_path.is_file():
        raise FileNotFoundError(f"xacro file does not exist: {xacro_file_path}")

    if args.output_name is None:
        output_name = sanitize_name(xacro_file_path.name.removesuffix(".xacro").removesuffix(".urdf"))
    else:
        output_name = sanitize_name(args.output_name)

    output_dir = get_default_output_root_dir() / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_urdf_path = output_dir / f"{output_name}.cleaned.urdf"
    robot_mjcf_path = output_dir / f"{output_name}.xml"
    gravity = MUJOCO_DEFAULT_GRAVITY if args.enable_gravity else MUJOCO_DISABLED_GRAVITY

    print(f"Output dir: {output_dir}")
    print(f"cleaned_urdf_path: {cleaned_urdf_path}")
    print(f"robot_mjcf_path: {robot_mjcf_path}")
    print(f"gravity: {'enabled' if args.enable_gravity else 'disabled'} ({format_xml_vector(gravity)})")

    write_cleaned_urdf(
        xacro_file_path=xacro_file_path,
        cleaned_urdf_path=cleaned_urdf_path,
        output_dir=output_dir,
        keep_visuals=not args.discard_visuals,
        preserve_static_bodies=not args.fuse_static_bodies,
    )

    print("Finished writing cleaned URDF.")

    save_urdf_as_mjcf(
        cleaned_urdf_path=cleaned_urdf_path,
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished saving urdf as mjcf.")

    rewrite_mjcf_mesh_paths(
        robot_mjcf_path=robot_mjcf_path,
        output_dir=output_dir,
    )

    print("Finished rewriting mesh paths.")

    name_collidable_geoms(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished naming collidable geoms.")

    manual_tool_collision_override_applied = apply_manual_tool_collision_override_if_needed(
        robot_mjcf_path=robot_mjcf_path,
        geom_name="tool_collision",
        manual_collision_overrides=MANUAL_TOOL_COLLISION_OVERRIDES,
    )

    if not manual_tool_collision_override_applied:
        ensure_mjcf_compiler_fitaabb(
            robot_mjcf_path=robot_mjcf_path,
        )

        simplify_named_collision_mesh_geom(
            robot_mjcf_path=robot_mjcf_path,
            geom_name="tool_collision",
            primitive_type=args.tool_collision_primitive,
            fitscale=args.tool_collision_fitscale,
        )

        print("Finished simplifying tool collision geom with generic MuJoCo mesh fitting.")
    else:
        print("Finished simplifying tool collision geom with a manual mesh-specific override.")

    assign_geom_visualization_groups(
        robot_mjcf_path=robot_mjcf_path,
        visual_group=1,
        collision_group=3,
        collision_rgba="1 0 0 0.25",
    )

    print("Finished assigning geom visualization groups.")

    apply_joint_dynamics_and_limits(
        robot_mjcf_path=robot_mjcf_path,
        cleaned_urdf_path=cleaned_urdf_path,
    )

    print("Finished applying joint dynamics and joint torque limits.")

    add_position_actuators(
        robot_mjcf_path=robot_mjcf_path,
        cleaned_urdf_path=cleaned_urdf_path,
    )

    print("Finished adding position actuators.")

    add_robco_actuator_metadata_custom_numerics(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding RobCo actuator metadata custom numerics.")

    add_contact_excludes(
        robot_mjcf_path=robot_mjcf_path,
        contact_excludes=get_requested_contact_excludes(args),
    )

    print("Finished adding contact excludes.")

    add_robot_mjcf_contact_sensors(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding robot MJCF contact sensors.")

    add_gripper_touch_sites_and_sensors(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding gripper touch sites and sensors.")

    add_gripper_tcp_site(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding fixed gripper TCP site.")

    add_wrist_camera_and_optical_site(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding wrist camera and optical inspection site.")

    add_home_keyframe(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished adding home keyframe.")

    visualization_scene_xml_path = write_visualization_scene_xml(
        output_dir=output_dir,
        model_name=output_name,
        enable_gravity=args.enable_gravity,
    )

    print("Finished writing visualization scene xml.")

    add_scene_contact_sensors(
        scene_xml_path=visualization_scene_xml_path,
    )

    print("Finished adding visualization scene contact sensors.")

    reach_scene_xml_path = write_reach_scene_xml(
        output_dir=output_dir,
        model_name=output_name,
        enable_gravity=args.enable_gravity,
    )

    print("Finished writing reach scene xml.")

    add_scene_contact_sensors(
        scene_xml_path=reach_scene_xml_path,
    )

    print("Finished adding reach scene contact sensors.")

    find_object_scene_xml_path = write_find_object_scene_xml(
        output_dir=output_dir,
        model_name=output_name,
        enable_gravity=args.enable_gravity,
    )

    print("Finished writing find_object scene xml.")

    add_scene_contact_sensors(
        scene_xml_path=find_object_scene_xml_path,
    )

    print("Finished adding find_object scene contact sensors.")

    compiled_visualization_scene_model = mujoco.MjModel.from_xml_path(str(visualization_scene_xml_path))
    print("Finished compiling visualization scene xml.")

    compiled_reach_scene_model = mujoco.MjModel.from_xml_path(str(reach_scene_xml_path))
    print("Finished compiling reach scene xml.")

    mujoco.MjModel.from_xml_path(str(find_object_scene_xml_path))
    print("Finished compiling find_object scene xml.")

    assert_compiled_action_interface(
        model=compiled_visualization_scene_model,
    )

    print("Finished checking compiled action interface.")

    print_compiled_sensor_audit(
        model=compiled_visualization_scene_model,
    )

    assert_compiled_scene_sensors(
        model=compiled_visualization_scene_model,
        required_sensor_names=get_required_compiled_scene_sensor_names(),
    )

    print("Finished checking compiled visualization scene sensors.")

    assert_compiled_scene_sensors(
        model=compiled_reach_scene_model,
        required_sensor_names=get_required_compiled_scene_sensor_names(),
    )

    print("Finished checking compiled reach scene sensors.")

    print_used_mesh_vertex_counts(
        model=compiled_visualization_scene_model,
    )

    print_compiled_geom_audit(
        model=compiled_visualization_scene_model,
        collision_mesh_vertex_warning_threshold=args.collision_mesh_vertex_warning_threshold,
    )

    print_compiled_body_collision_coverage(
        model=compiled_visualization_scene_model,
        max_bodies_to_print=args.max_contact_pairs_to_print,
    )

    print_collision_pair_audit(
        model=compiled_visualization_scene_model,
        max_pair_examples_to_print=args.max_contact_pairs_to_print,
    )

    if not args.skip_contact_sampling:
        contact_sampling_summary = sample_contacts(
            model=compiled_visualization_scene_model,
            random_sample_count=args.contact_random_samples,
            random_seed=args.contact_random_seed,
            max_pairs_to_print=args.max_contact_pairs_to_print,
        )

        print_mjx_allocation_observation_check(
            contact_sampling_summary=contact_sampling_summary,
            mjx_warp_naconmax=args.mjx_warp_naconmax,
            mjx_warp_njmax=args.mjx_warp_njmax,
            planned_mjx_world_count=args.planned_mjx_world_count,
            allocation_headroom=args.allocation_headroom,
        )

    if not args.skip_mjx_check:
        check_mjx_warp(
            model=compiled_visualization_scene_model,
            mjx_warp_naconmax=args.mjx_warp_naconmax,
            mjx_warp_njmax=args.mjx_warp_njmax,
        )

    print("[INFO] Generated files:")
    print(f"  output dir:            {output_dir}")
    print(f"  cleaned URDF:          {cleaned_urdf_path}")
    print(f"  robot MJCF:            {robot_mjcf_path}")
    print(f"  visualization scene:   {visualization_scene_xml_path}")
    print(f"  reach scene:           {reach_scene_xml_path}")
    print(f"  find_object scene:     {find_object_scene_xml_path}")
    print("[INFO] Inspect with:")
    print(f"  uv run python -m mujoco.viewer --mjcf {visualization_scene_xml_path}")
    print(f"  uv run python -m mujoco.viewer --mjcf {reach_scene_xml_path}")
    print(f"  uv run python -m mujoco.viewer --mjcf {find_object_scene_xml_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
