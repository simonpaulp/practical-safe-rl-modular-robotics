#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco


def print_geom_table(model: mujoco.MjModel) -> None:
    print("Geom table:")
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        body_id = model.geom_bodyid[geom_id]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        contype = model.geom_contype[geom_id]
        conaffinity = model.geom_conaffinity[geom_id]
        print(f"  g{geom_id}: geom='{geom_name}', body='{body_name}', contype={contype}, conaffinity={conaffinity}")


def print_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_forward(model, data)

    print(f"\nNumber of contacts at qpos0: {data.ncon}")

    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]

        geom1_id = contact.geom1
        geom2_id = contact.geom2

        geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id)
        geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id)

        body1_id = model.geom_bodyid[geom1_id]
        body2_id = model.geom_bodyid[geom2_id]

        body1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1_id)
        body2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2_id)

        print(
            f"  contact {contact_index}: "
            f"g{geom1_id} '{geom1_name}' on body '{body1_name}'  <->  "
            f"g{geom2_id} '{geom2_name}' on body '{body2_name}', "
            f"dist={contact.dist:g}, "
            f"pos=({contact.pos[0]:g}, {contact.pos[1]:g}, {contact.pos[2]:g})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("xml", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    print_geom_table(model)
    print_contacts(model, data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
