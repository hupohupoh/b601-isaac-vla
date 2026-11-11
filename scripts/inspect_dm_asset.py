"""Fetch a pinned minimal DM asset subset and inspect it without Isaac/Kit/GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

PROJECT = Path(__file__).resolve().parents[1]
SHA = "51aa87625e6aaa1ccb8514b0d0c66e3aa1c711bf"
SOURCE = PROJECT / "sources" / "reBot-Isaacsim"


def fetch_subset(download: bool) -> list[dict]:
    tree = json.loads((PROJECT / "reports" / "seeed_asset_tree.json").read_text(encoding="utf-8"))
    if tree["sha"] != SHA or tree["truncated"]:
        raise ValueError("Expected a complete tree at the pinned commit")
    wanted = [item for item in tree["tree"] if item["type"] == "blob" and (
        item["path"].startswith("usd/reBot_B601_DM/")
        or item["path"] in {
            "urdf/reBot_B601_DM/urdf/reBot_B601_DM.urdf",
            "urdf/reBot_B601_DM/config/joint_names_reBot_B601_DM.yaml",
            "LICENSE", "README.md",
        }
    )]
    records = []
    for item in wanted:
        relative = Path(item["path"])
        target = SOURCE / relative
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in source tree")
        url = f"https://raw.githubusercontent.com/Seeed-Projects/reBot-Isaacsim/{SHA}/{item['path']}"
        if download and not target.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            blob_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if blob_sha != item["sha"] or len(data) != item["size"]:
                raise ValueError(f"Downloaded blob mismatch: {item['path']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        data = target.read_bytes()
        blob_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob_sha != item["sha"] or len(data) != item["size"]:
            raise ValueError(f"Local blob mismatch: {item['path']}")
        records.append({
            "path": item["path"], "url": url, "bytes": len(data),
            "git_blob_sha1": blob_sha, "sha256": hashlib.sha256(data).hexdigest(),
            "verified_against_tree": True,
        })
    return records


def inspect_urdf() -> dict:
    path = SOURCE / "urdf/reBot_B601_DM/urdf/reBot_B601_DM.urdf"
    root = ET.parse(path).getroot()
    joints = []
    for joint in root.findall("joint"):
        record = dict(joint.attrib)
        for tag in ("parent", "child", "origin", "axis", "limit", "mimic", "dynamics"):
            element = joint.find(tag)
            record[tag] = dict(element.attrib) if element is not None else None
        record["position_unit"] = "rad" if record["type"] in ("revolute", "continuous") else (
            "m" if record["type"] == "prismatic" else None
        )
        joints.append(record)
    links = []
    for link in root.findall("link"):
        inertial = link.find("inertial")
        links.append({
            "name": link.get("name"),
            "inertial": {child.tag: dict(child.attrib) for child in inertial} if inertial is not None else None,
            "visual_count": len(link.findall("visual")), "collision_count": len(link.findall("collision")),
        })
    meshes = sorted({mesh.get("filename") for mesh in root.findall(".//mesh")})
    return {"robot": root.get("name"), "joints": joints, "links": links,
            "mesh_references": meshes,
            "mesh_files_downloaded": False,
            "note": "URDF is inspected as XML only; standalone URDF import needs the omitted STL files."}


def json_value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    try:
        return [json_value(item) for item in value]
    except TypeError:
        return str(value)


def inspect_usd() -> dict:
    # Standalone OpenUSD only. Do not import isaacsim, omni or SimulationApp here.
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    path = SOURCE / "usd/reBot_B601_DM/reBot_B601_DM.usda"
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError("Could not compose the pinned DM USD stage")
    joints, masses, collisions, mimic_properties = [], [], [], []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            attributes = {attr.GetName(): json_value(attr.Get())
                          for attr in prim.GetAttributes() if attr.HasAuthoredValueOpinion()}
            drives = {}
            for drive_type in ("angular", "linear"):
                drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
                if drive:
                    drives[drive_type] = {
                        attr.GetName(): {"value": json_value(attr.Get()),
                                         "authored": attr.HasAuthoredValueOpinion()}
                        for attr in (drive.GetTypeAttr(), drive.GetMaxForceAttr(), drive.GetStiffnessAttr(),
                                     drive.GetDampingAttr(), drive.GetTargetPositionAttr(), drive.GetTargetVelocityAttr())
                    }
            joints.append({"name": prim.GetName(), "path": str(prim.GetPath()),
                           "type": prim.GetTypeName(), "schemas": list(prim.GetAppliedSchemas()),
                           "authored_api_schemas": list(prim.GetMetadata("apiSchemas").GetAppliedItems()),
                           "body0": [str(p) for p in joint.GetBody0Rel().GetTargets()],
                           "body1": [str(p) for p in joint.GetBody1Rel().GetTargets()],
                           "attributes": attributes, "drives": drives,
                           "position_unit": "deg" if prim.IsA(UsdPhysics.RevoluteJoint) else (
                               "m" if prim.IsA(UsdPhysics.PrismaticJoint) else None)})
        if prim.HasAPI(UsdPhysics.MassAPI):
            masses.append({"path": str(prim.GetPath()), "mass_kg": UsdPhysics.MassAPI(prim).GetMassAttr().Get()})
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions.append({"path": str(prim.GetPath()), "type": prim.GetTypeName(),
                               "schemas": list(prim.GetAppliedSchemas()),
                               "attributes": {attr.GetName(): json_value(attr.Get()) for attr in prim.GetAttributes()
                                              if attr.HasAuthoredValueOpinion() and ("collision" in attr.GetName().lower()
                                                                                     or "approximation" in attr.GetName().lower())}})
        for prop in prim.GetProperties():
            if "mimic" in prop.GetName().lower():
                mimic_properties.append(str(prop.GetPath()))
    references = []
    for filename in sorted((SOURCE / "usd/reBot_B601_DM").rglob("*.usd*")):
        layer = Sdf.Layer.FindOrOpen(str(filename))
        if layer is None:
            raise RuntimeError(f"Could not read USD layer: {filename}")
        targets = []
        for reference in sorted(layer.GetExternalReferences()):
            resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, reference)
            targets.append({"reference": reference, "resolved": resolved,
                            "exists": Path(resolved).is_file(),
                            "inside_downloaded_subset": Path(resolved).resolve().is_relative_to(SOURCE.resolve())})
        references.append({"layer": filename.relative_to(SOURCE).as_posix(), "references": targets})
    dependency_layers, dependency_assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    return {"openusd_version": list(Usd.GetVersion()), "stage_opened_without_kit_or_gpu": True,
            "schema_scope": "Stock OpenUSD; PhysX/Isaac schemas are recorded as authored metadata, not runtime-validated.",
            "default_prim": str(stage.GetDefaultPrim().GetPath()),
            "physics_variant": stage.GetDefaultPrim().GetVariantSet("Physics").GetVariantSelection(),
            "physics_variants": stage.GetDefaultPrim().GetVariantSet("Physics").GetVariantNames(),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "kilograms_per_unit": stage.GetRootLayer().pseudoRoot.GetInfo("kilogramsPerUnit"),
            "joints": joints, "mass_prims": masses, "collision_prims": collisions,
            "mimic_properties": mimic_properties, "layer_reference_graph": references,
            "missing_layer_references": [target for row in references for target in row["references"] if not target["exists"]],
            "dependency_scan": {"layers": sorted(layer.identifier for layer in dependency_layers),
                                "assets": sorted(dependency_assets), "unresolved": sorted(unresolved)},
            "used_layers": sorted(layer.identifier for layer in stage.GetUsedLayers() if not layer.anonymous)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    records = fetch_subset(args.download)
    result = {"repository": "Seeed-Projects/reBot-Isaacsim", "commit": SHA,
              "files": records, "total_bytes": sum(row["bytes"] for row in records),
              "physical_validation": False, "runtime_articulation_validation": False}
    result["urdf"] = inspect_urdf()
    result["usd"] = inspect_usd()
    result["unit_comparison"] = []
    for urdf_joint in result["urdf"]["joints"]:
        usd_joint = next((row for row in result["usd"]["joints"] if row["name"] == urdf_joint["name"]), None)
        if urdf_joint["limit"] and usd_joint:
            factor = 180.0 / math.pi if urdf_joint["position_unit"] == "rad" else 1.0
            result["unit_comparison"].append({
                "joint": urdf_joint["name"], "urdf_limits_in_usd_units": [float(urdf_joint["limit"][key]) * factor for key in ("lower", "upper")],
                "usd_limits": [usd_joint["attributes"].get(f"physics:{key}Limit") for key in ("lower", "upper")],
            })
    result["observations"] = [
        "Six revolute arm joints and two independent prismatic finger joints; no authored URDF/USD mimic constraint found.",
        "USD angular limits use degrees, URDF angular limits use radians; runtime articulation unit contract is unverified.",
        "All eight drives author maxForce only; stiffness and damping are unauthored with stock USD fallback 0.",
        "Finger URDF velocity=15 m/s while authored physxJoint:maxJointVelocity=859.4367 (15*180/pi); review conversion before control.",
        "Ten collision mesh instance proxies use convexHull; contact geometry, friction and grasp reliability remain untested.",
        "The root asset includes saved Render/viewport settings; use a clean task wrapper rather than treating saved renderer state as validated.",
    ]
    (PROJECT / "reports" / "b601_asset_static.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"verified_files": len(records), "total_bytes": result["total_bytes"]}))


if __name__ == "__main__":
    main()
