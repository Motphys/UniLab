"""Build the EnJade G1WalkFlat training asset from Unitree dynamics and UniLab collision data."""

from __future__ import annotations

import argparse
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from unilab import ROOT_PATH
from unilab.utils.math import np_matrix_from_quat


def prepare(urdf: Path, output: Path) -> None:
    """Use the engine's URDF loader for articulation, including the standing pose."""
    import mujoco
    from enjade.model.mesh import planes
    from enjade.model.primitive import Primitive
    from enjade.model.robot import load_urdf

    assets = ROOT_PATH / "assets/robots/g1"
    scene = ET.parse(assets / "scene_flat.xml")
    key = scene.find("./keyframe/key[@name='stand']")
    if key is None:
        raise ValueError("G1 scene is missing the stand keyframe")
    stand = np.fromstring(key.attrib["qpos"], sep=" ")
    # Let MuJoCo resolve inherited sizes, fromto axes and actuator defaults.
    # Visual meshes play no role in either engine's training model.
    xml = ET.parse(assets / "g1.xml")
    for parent in xml.iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and child.get("class") == "visual"):
                parent.remove(child)
    task = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    names = [task.joint(i).name for i in range(1, task.njnt)]
    positions = dict(zip(names, stand[7:], strict=True))
    # Retain inertias and fixed links. Replace the vendor's mesh collisions
    # with the task's spheres and capsules before compiling the native model.
    source = ET.parse(urdf)
    for link in source.findall("link"):
        for shape in link.findall("collision") + link.findall("visual"):
            link.remove(shape)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "g1.urdf"
        source.write(path)
        robot = load_urdf(
            path,
            fixed_base=False,
            position=stand[:3],
            quaternion=stand[3:7],
            joint_positions=positions,
            analytic=True,
        )
    if list(robot.joint_ids) != names:
        raise ValueError("Expected Unitree G1 29-DoF URDF in G1WalkFlat joint order")
    for joint in robot.joints:
        actuator = task.actuator(joint.name)
        joint.kp = float(actuator.gainprm[0])
        joint.kd = -float(actuator.biasprm[2])
        joint.target = positions[joint.name]

    for i in range(task.ngeom):
        geom = task.geom(i)
        name = task.body(int(task.geom_bodyid[i])).name
        body = robot.bodies[robot.body_ids[name]]
        frame = np.asarray(robot.link_frames[name])
        pose = dict(translation=geom.pos, rotation=np_matrix_from_quat(geom.quat))
        if task.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
            shape = Primitive.sphere(geom.size[0], **pose)
        elif task.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            shape = Primitive.capsule(*geom.size[:2], **pose)
        else:
            raise ValueError(f"Unsupported G1 collision geometry {geom.name}")
        body.primitives += (shape.transformed(np_matrix_from_quat(frame[3:]), frame[:3]),)
        if "_foot_contact_" in geom.name:
            expected = f"{name.split('_')[0]}_foot_contact_{len(body.primitives) - 1}_geom"
            if geom.name != expected:
                raise ValueError("G1 foot sensor order changed")

    model = robot.to_model()
    model.planes = planes(np.array([[0, 0, 1, 0]], np.float32))
    model.contact.plane_friction = 0.6
    model.contact.self_contact = True
    model.data.excluded_body_pairs = np.asarray(
        [
            sorted(model.body_id(pair.attrib[k]) for k in ("body1", "body2"))
            for pair in xml.findall("./contact/exclude")
        ],
        dtype=np.int32,
    )
    model.validate()
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f"Saved {output} with {len(names)} joints and {task.ngeom} collision shapes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT_PATH.parents[1] / "cache/enjade/g1.npz")
    args = parser.parse_args()
    prepare(args.urdf, args.output)
