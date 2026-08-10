#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

LINK_PATCH_MARKER = "CRISP_LOCAL_JAZZY_PINOCCHIO_LINK_PATCH"
PATCH_MARKER = "CRISP_LOCAL_JAZZY_PINOCCHIO_PATCH"


CMAKE_LINK_PATCH_BLOCK = """
# CRISP_LOCAL_JAZZY_PINOCCHIO_LINK_PATCH
#
# ament_target_dependencies(... pinocchio ...) is not sufficient here on this
# Jazzy/Pinocchio setup: libcrisp_controllers.so can still end up with unresolved
# Pinocchio URDF parser symbols at runtime. Link Pinocchio explicitly so the
# generated shared library records the required libpinocchio dependency.
if(TARGET pinocchio::pinocchio)
  target_link_libraries(${PROJECT_NAME}
    PUBLIC
      pinocchio::pinocchio
  )
elseif(TARGET pinocchio)
  target_link_libraries(${PROJECT_NAME}
    PUBLIC
      pinocchio
  )
elseif(DEFINED pinocchio_LIBRARIES AND NOT "${pinocchio_LIBRARIES}" STREQUAL "")
  target_link_libraries(${PROJECT_NAME}
    PUBLIC
      ${pinocchio_LIBRARIES}
  )
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(PINOCCHIO REQUIRED pinocchio)

  target_include_directories(${PROJECT_NAME}
    SYSTEM PUBLIC
      ${PINOCCHIO_INCLUDE_DIRS}
  )

  target_link_directories(${PROJECT_NAME}
    PUBLIC
      ${PINOCCHIO_LIBRARY_DIRS}
  )

  target_link_libraries(${PROJECT_NAME}
    PUBLIC
      ${PINOCCHIO_LIBRARIES}
  )

  target_compile_options(${PROJECT_NAME}
    PUBLIC
      ${PINOCCHIO_CFLAGS_OTHER}
  )
endif()
"""

CMAKE_INCLUDE_BLOCK = """target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
"""

CMAKE_PATCH_BLOCK = """
# CRISP_LOCAL_JAZZY_PINOCCHIO_PATCH
target_include_directories(${PROJECT_NAME}
    SYSTEM PRIVATE
        /opt/ros/$ENV{ROS_DISTRO}/include/pinocchio/deprecated
)

target_compile_definitions(${PROJECT_NAME}
    PUBLIC
        BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS
        BOOST_MPL_LIMIT_LIST_SIZE=30
        BOOST_MPL_LIMIT_VECTOR_SIZE=30
        PINOCCHIO_BOOST_MPL_LIMIT_CONTAINER_SIZE=30
)
"""

PCH_BLOCK_BEFORE = """target_precompile_headers(${PROJECT_NAME} 
        PRIVATE
        include/crisp_controllers/pch.hpp
    )"""

PCH_BLOCK_AFTER = """target_precompile_headers(${PROJECT_NAME} 
        PRIVATE
        <pinocchio/fwd.hpp>
        include/crisp_controllers/pch.hpp
    )"""


def write_text_if_changed(path: Path, new_text: str) -> bool:
    old_text = path.read_text()

    if new_text == old_text:
        return False

    path.write_text(new_text)
    return True


def get_patchable_source_files(package_dir: Path) -> list[Path]:
    source_files: list[Path] = []

    source_dir = package_dir / "src"
    if source_dir.exists():
        source_files.extend(source_dir.glob("*.cpp"))

    header_dir = package_dir / "include" / "crisp_controllers"
    if header_dir.exists():
        source_files.extend(header_dir.glob("*.hpp"))

    return sorted(source_files)


def source_uses_deprecated_pinocchio_headers(source_files: list[Path]) -> bool:
    deprecated_headers = (
        "pinocchio/multibody/data.hpp",
        "pinocchio/spatial/explog.hpp",
    )

    for path in source_files:
        text = path.read_text()
        if any(header in text for header in deprecated_headers):
            return True

    return False

def patch_cmake(package_dir: Path, source_files: list[Path]) -> bool:
    cmake_file = package_dir / "CMakeLists.txt"

    if not cmake_file.exists():
        raise FileNotFoundError(f"Could not find CMakeLists.txt at: {cmake_file}")

    text = cmake_file.read_text()
    original_text = text

    needs_deprecated_pinocchio_include_dir = source_uses_deprecated_pinocchio_headers(source_files)
    needs_pch_disable = 'option(USE_PRECOMPILED_HEADERS "Use precompiled headers" ON)' in text

    if PATCH_MARKER not in text:
        text = text.replace(
            'option(USE_PRECOMPILED_HEADERS "Use precompiled headers" ON)',
            'option(USE_PRECOMPILED_HEADERS "Use precompiled headers" OFF)',
        )

        if needs_deprecated_pinocchio_include_dir:
            if CMAKE_INCLUDE_BLOCK not in text:
                raise RuntimeError(
                    "CRISP still appears to use deprecated Pinocchio headers, "
                    "but the expected target_include_directories block was not found."
                )

            text = text.replace(
                CMAKE_INCLUDE_BLOCK,
                CMAKE_INCLUDE_BLOCK + CMAKE_PATCH_BLOCK,
            )

        text = text.replace(PCH_BLOCK_BEFORE, PCH_BLOCK_AFTER)

    if LINK_PATCH_MARKER not in text:
        link_anchor = """target_link_libraries(${PROJECT_NAME}
  PRIVATE
    project_compile_options
)
"""

        if link_anchor not in text:
            raise RuntimeError(
                "Could not find expected project_compile_options target_link_libraries "
                "block for inserting explicit Pinocchio link patch."
            )

        text = text.replace(
            link_anchor,
            link_anchor + CMAKE_LINK_PATCH_BLOCK,
        )

    changed = write_text_if_changed(cmake_file, text)

    if changed:
        print(f"Patched {cmake_file}")

    return changed

def patch_source_file(path: Path) -> bool:
    old_text = path.read_text()
    new_text = old_text

    if (
        "pinocchio/" not in new_text
        and "<binders.h>" not in new_text
        and "Eigen/src/Core/Matrix.h" not in new_text
    ):
        return False

    new_text = new_text.replace("#include <binders.h>\n", "")
    new_text = new_text.replace("#include <binders.h>\r\n", "")

    new_text = new_text.replace(
        "#include <Eigen/src/Core/Matrix.h> // NOLINT(build/include_order)",
        "#include <Eigen/Dense> // NOLINT(build/include_order)",
    )
    new_text = new_text.replace(
        "#include <Eigen/src/Core/Matrix.h>",
        "#include <Eigen/Dense>",
    )

    lines = new_text.splitlines()

    has_pinocchio_include = any("pinocchio/" in line for line in lines)
    has_pinocchio_fwd_include = any(
        line.strip() == "#include <pinocchio/fwd.hpp>"
        for line in lines
    )

    if has_pinocchio_include and not has_pinocchio_fwd_include:
        insert_index = 0

        if lines and lines[0].strip() == "#pragma once":
            insert_index = 1

            while insert_index < len(lines) and lines[insert_index].strip() == "":
                insert_index += 1

        lines.insert(insert_index, "#include <pinocchio/fwd.hpp>")
        lines.insert(insert_index + 1, "")

    new_text = "\n".join(lines) + "\n"

    if new_text == old_text:
        return False

    path.write_text(new_text)
    print(f"Patched {path}")
    return True


def patch_sources(source_files: list[Path]) -> int:
    changed_count = 0

    for path in source_files:
        if patch_source_file(path):
            changed_count += 1

    return changed_count


def patch_crisp_controllers(package_dir: Path) -> int:
    package_dir = package_dir.resolve()

    if not package_dir.exists():
        raise FileNotFoundError(f"crisp_controllers directory does not exist: {package_dir}")

    source_files = get_patchable_source_files(package_dir)

    cmake_changed = patch_cmake(package_dir, source_files)
    source_changed_count = patch_sources(source_files)

    total_changed_count = int(cmake_changed) + source_changed_count

    if total_changed_count == 0:
        print("crisp_controllers patch not required or already applied.")
    else:
        print(f"crisp_controllers patch complete. Changed {total_changed_count} file(s).")

    return total_changed_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch external crisp_controllers for ROS Jazzy / Pinocchio 4 compatibility."
    )
    parser.add_argument(
        "package_dir",
        type=Path,
        help="Path to the crisp_controllers package directory.",
    )

    args = parser.parse_args()
    patch_crisp_controllers(args.package_dir)


if __name__ == "__main__":
    main()
