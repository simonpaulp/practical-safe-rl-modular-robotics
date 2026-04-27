#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
import trimesh
from ament_index_python.packages import get_package_share_directory
from mujoco import mjx

TOP_LEVEL_URDF_TAGS_TO_KEEP = {"link", "joint", "material", "mujoco"}
DEFAULT_XACRO_RELATIVE_PATH = Path("ros2_ws/src/robco_ros2/robco_description/urdf/demo_robot.urdf.xacro")


def get_repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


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


# ROS-only tags are irrelevant for MuJoCo and may confuse the importer.
def strip_ros_only_urdf_tags(robot_element: ElementTree.Element) -> None:
    for child_element in list(robot_element):
        tag_without_namespace = child_element.tag.split("}", maxsplit=1)[-1]
        if tag_without_namespace not in TOP_LEVEL_URDF_TAGS_TO_KEEP:
            robot_element.remove(child_element)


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


# Resolve only the path formats we actually expect from ROS descriptions.
def resolve_mesh_path(mesh_filename: str, xacro_file_path: Path) -> tuple[Path, str | None]:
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


# Preserve package-relative layout instead of hiding path bugs.
def get_asset_relative_path(source_mesh_path: Path, package_name: str | None) -> Path:
    if package_name is not None:
        package_share_dir = Path(get_package_share_directory(package_name)).resolve()
        return Path(package_name) / source_mesh_path.resolve().relative_to(package_share_dir)

    if not source_mesh_path.is_absolute():
        raise ValueError(f"Expected an absolute mesh path, got: {source_mesh_path}")

    safe_anchor_name = sanitize_name(source_mesh_path.anchor.replace(":", ""))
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

    if source_suffix in {".obj", ".msh"}:  # No STL because mujoco only supports binary STL so we also need to convert ASCII STL files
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


# Name only mesh geoms that can participate in collision.
def is_collision_mesh_xml_geom(geom_element: ElementTree.Element) -> bool:
    geom_type = geom_element.attrib.get("type")
    mesh_name = geom_element.attrib.get("mesh")

    if geom_type != "mesh":
        return False

    if mesh_name is None:
        return False

    return not is_non_colliding_xml_geom(geom_element)


# Avoid duplicate geom names when editing generated MJCF.
def make_unique_name(candidate_name: str, existing_names: set[str]) -> str:
    if candidate_name not in existing_names:
        return candidate_name

    suffix = 2
    while f"{candidate_name}_{suffix}" in existing_names:
        suffix += 1

    return f"{candidate_name}_{suffix}"


# Add stable names to generated collision mesh geoms for contact debugging.
def name_collision_mesh_geoms(robot_mjcf_path: Path) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    existing_geom_names = {geom_element.attrib["name"] for geom_element in mujoco_element.findall(".//geom") if "name" in geom_element.attrib}

    renamed_count = 0

    for body_element in mujoco_element.findall(".//body"):
        body_name = body_element.attrib.get("name")
        if body_name is None:
            continue

        collision_mesh_geom_elements = [geom_element for geom_element in body_element.findall("geom") if is_collision_mesh_xml_geom(geom_element)]

        for index, geom_element in enumerate(collision_mesh_geom_elements, start=1):
            if "name" in geom_element.attrib:
                continue

            safe_body_name = sanitize_name(body_name)

            if len(collision_mesh_geom_elements) == 1:
                candidate_name = f"{safe_body_name}_collision"
            else:
                candidate_name = f"{safe_body_name}_collision_{index}"

            geom_name = make_unique_name(candidate_name, existing_geom_names)
            geom_element.set("name", geom_name)
            existing_geom_names.add(geom_name)
            renamed_count += 1

    if renamed_count > 0:
        write_xml(tree, robot_mjcf_path)

    print(f"[INFO] Named {renamed_count} collision mesh geoms.")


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

        if limit_element is not None:
            lower = parse_float(limit_element.attrib.get("lower"))
            upper = parse_float(limit_element.attrib.get("upper"))
            effort = parse_float(limit_element.attrib.get("effort"))

        joint_limits[joint_name] = {
            "lower": lower,
            "upper": upper,
            "effort": effort,
        }

    return joint_limits


# Add basic position actuators so the converted robot can be moved immediately.
def add_position_actuators(
    robot_mjcf_path: Path,
    cleaned_urdf_path: Path,
    actuator_kp: float,
    fallback_force_limit: float,
) -> None:
    tree = ElementTree.parse(robot_mjcf_path)
    mujoco_element = tree.getroot()
    joint_limits = get_movable_joint_limits(cleaned_urdf_path)

    existing_actuator_element = mujoco_element.find("actuator")
    if existing_actuator_element is not None:
        mujoco_element.remove(existing_actuator_element)

    actuator_element = ElementTree.SubElement(mujoco_element, "actuator")

    for joint_name, limits in joint_limits.items():
        position_element = ElementTree.SubElement(actuator_element, "position")
        position_element.set("name", f"{joint_name}_position")
        position_element.set("joint", joint_name)
        position_element.set("kp", f"{actuator_kp:g}")

        # Critical damping ratio for the generated position servo.
        # This is exclusive with kv, which this script does not set.
        position_element.set("dampratio", "1.0")

        lower = limits["lower"]
        upper = limits["upper"]
        if lower is not None and upper is not None and lower < upper:
            position_element.set("ctrlrange", f"{lower:g} {upper:g}")

        effort = limits["effort"]
        force_limit = effort if effort is not None and effort > 0.0 else fallback_force_limit
        position_element.set("forcerange", f"{-force_limit:g} {force_limit:g}")

    write_xml(tree, robot_mjcf_path)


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


# Match the compiled model's actual contact bitmask state.
def compiled_geom_can_collide(model: mujoco.MjModel, geom_id: int) -> bool:
    contype = int(model.geom_contype[geom_id])
    conaffinity = int(model.geom_conaffinity[geom_id])
    return contype != 0 or conaffinity != 0


# Print mesh sizes from the compiled model rather than guessing from XML.
def print_used_mesh_vertex_counts(mjcf_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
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


# Write the smallest useful scene wrapper around the converted robot.
def write_scene_xml(output_dir: Path, model_name: str) -> Path:
    scene_xml_path = output_dir / "scene.xml"
    robot_xml_filename = f"{model_name}.xml"

    scene_xml = f"""<?xml version="1.0"?>
<mujoco model="{model_name}_scene">
  <include file="{robot_xml_filename}"/>

  <statistic center="0 0 0.4" extent="1.5"/>

  <visual>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <worldbody>
    <light name="key_light" pos="0 -1.5 2.5" dir="0 1 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.8 0.8 0.8 1"/>
  </worldbody>
</mujoco>
"""

    scene_xml_path.write_text(scene_xml, encoding="utf-8")
    return scene_xml_path


# Fail early if the generated scene cannot even be copied to MJX.
def check_mjx(scene_xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(scene_xml_path))

    mjx.put_model(model, impl="jax")
    print("[INFO] MJX JAX check passed.")

    try:
        mjx.put_model(model, impl="warp")
        print("[INFO] MJX Warp check passed.")
    except Exception as exception:
        print(f"[WARN] MJX Warp check failed: {exception}")


# Keep the CLI explicit because this script will be reused for different modular robots.
def parse_args() -> argparse.Namespace:
    repo_root_dir = get_repo_root_dir()
    default_xacro_file_path = repo_root_dir / DEFAULT_XACRO_RELATIVE_PATH

    parser = argparse.ArgumentParser(description="Convert a RobCo xacro file into a self-contained MuJoCo MJCF directory.")
    parser.add_argument(
        "--xacro",
        type=Path,
        default=default_xacro_file_path,
        help="Path to the xacro file to convert.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Name of the output subdirectory and generated MJCF model.",
    )
    parser.add_argument(
        "--actuator-kp",
        type=float,
        default=100.0,
        help="kp value for generated position actuators.",
    )
    parser.add_argument(
        "--fallback-force-limit",
        type=float,
        default=50.0,
        help="Force limit used when the URDF joint has no effort limit.",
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
        "--skip-mjx-check",
        action="store_true",
        help="Skip mjx.put_model checks.",
    )
    return parser.parse_args()


# One conversion run should produce a complete, self-contained output directory.
def main() -> int:
    args = parse_args()

    xacro_file_path = args.xacro.expanduser().resolve()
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

    print(f"Output dir: {output_dir}")
    print(f"cleaned_urdf_path: {cleaned_urdf_path}")
    print(f"robot_mjcf_path: {robot_mjcf_path}")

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

    name_collision_mesh_geoms(
        robot_mjcf_path=robot_mjcf_path,
    )

    print("Finished naming collision mesh geoms.")

    add_position_actuators(
        robot_mjcf_path=robot_mjcf_path,
        cleaned_urdf_path=cleaned_urdf_path,
        actuator_kp=args.actuator_kp,
        fallback_force_limit=args.fallback_force_limit,
    )

    print("Finished adding position actuators.")

    scene_xml_path = write_scene_xml(
        output_dir=output_dir,
        model_name=output_name,
    )

    print("Finished writing scene xml.")

    print_used_mesh_vertex_counts(
        mjcf_path=scene_xml_path,
    )

    if not args.skip_mjx_check:
        check_mjx(scene_xml_path)

    print("[INFO] Generated files:")
    print(f"  output dir:   {output_dir}")
    print(f"  cleaned URDF: {cleaned_urdf_path}")
    print(f"  robot MJCF:   {robot_mjcf_path}")
    print(f"  scene MJCF:   {scene_xml_path}")
    print("[INFO] Inspect with:")
    print(f" uv run python -m mujoco.viewer --mjcf {scene_xml_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exception:
        print(f"[ERROR] {exception}", file=sys.stderr)
        raise SystemExit(1)
