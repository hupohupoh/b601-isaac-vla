"""Bounded school-HPC RGB rendering check. Only the coordinator launches this."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys
import traceback
import zlib


def write_png(path: Path, rgb: bytes, width: int, height: int) -> None:
    if len(rgb) != width * height * 3:
        raise ValueError("RGB byte count does not match image dimensions")

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    rows = b"".join(b"\0" + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def evaluate_rgb(rgb: bytes, width: int, height: int) -> dict:
    """Reject empty/flat buffers and require a central, bounded red object."""
    if len(rgb) != width * height * 3:
        return {"valid_rgb": False, "reason": "invalid_byte_count"}
    red_pixels = []
    for pixel in range(width * height):
        r, g, b = rgb[3 * pixel:3 * pixel + 3]
        if r > 60 and r > g + 30 and r > b + 30:
            red_pixels.append((pixel % width, pixel // width))
    result = {"valid_rgb": False, "minimum": min(rgb), "maximum": max(rgb),
              "red_pixel_count": len(red_pixels), "red_fraction": len(red_pixels) / (width * height)}
    if not red_pixels:
        result["reason"] = "no_red_object"
        return result
    xs, ys = zip(*red_pixels)
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    center_x, center_y = (left + right + 1) / (2 * width), (top + bottom + 1) / (2 * height)
    result["red_bbox_xyxy"] = [left, top, right, bottom]
    result["valid_rgb"] = (
        result["maximum"] - result["minimum"] > 30
        and 0.005 <= result["red_fraction"] <= 0.75
        and 0.2 <= center_x <= 0.8 and 0.2 <= center_y <= 0.8
        and right - left + 1 >= width * 0.1 and bottom - top + 1 >= height * 0.1
    )
    return result


def passed_capture(frames: list[dict], error=None) -> bool:
    return error is None and sum(frame.get("valid_rgb") is True for frame in frames) >= 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--active-gpu", type=int, required=True,
                        help="Coordinator-preflighted Vulkan index; no implicit GPU 0")
    parser.add_argument("--size", type=int, choices=(128, 256), default=128)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=45)
    args = parser.parse_args(argv)
    if args.active_gpu < 0 or not 3 <= args.frames <= 60 or not 30 <= args.warmup <= 60:
        parser.error("Require active-gpu>=0, frames in [3,60], warmup in [30,60]")
    args.output_dir = args.output_dir.resolve()
    project = Path(__file__).resolve().parents[2]
    if not args.output_dir.is_relative_to(project):
        parser.error("Output must stay within this project")
    if (args.output_dir / "result.json").exists():
        parser.error("Output already contains result.json; use a new run directory")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "starting", "utc_started": datetime.now(timezone.utc).isoformat(),
        "active_gpu_requested": args.active_gpu, "size": [args.size, args.size],
        "warmup_requested": args.warmup, "frames_requested": args.frames,
        "frames": [], "warmup": [], "api_fallback_used": False,
        "api_path": "SimulationManager CPU step(update_fabric=True) then RenderingManager.render; direct RGB annotator",
        "physics_device_requested": "cpu", "task_success": False,
        "scope": "Rendered USD test-cube animation, not robot dynamics or a physical demonstration",
        "shutdown_completed": False,
    }
    app = annotator = render_product = None
    captured = False

    def save():
        (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    save()
    print(f"SCHOOL_RGB_OUTPUT={output}", flush=True)
    try:
        from isaacsim import SimulationApp

        app = SimulationApp({
            "headless": True, "hide_ui": True, "active_gpu": args.active_gpu,
            "multi_gpu": False, "max_gpu_count": 1,
            "width": args.size, "height": args.size,
            "window_width": 640, "window_height": 480,
            "renderer": "RaytracedLighting", "anti_aliasing": 0,
            "denoiser": False, "limit_cpu_threads": 2, "fast_shutdown": False,
            "extra_args": [f"--/log/file={output / 'kit.log'}",
                           "--/app/settings/persistent=false",
                           "--/rtx-transient/dlssg/enabled=false",
                           "--/rtx-transient/dldenoiser/enabled=false"],
        })
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        import usdrt
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, UsdGeom, UsdLux, UsdShade

        report["runtime_api_modules"] = {
            "RenderingManager": RenderingManager.__module__,
            "SimulationManager": SimulationManager.__module__,
        }
        settings = carb.settings.get_settings()
        for key, value in {"/rtx/post/aa/op": 0, "/rtx-transient/dlssg/enabled": False,
                           "/rtx-transient/dldenoiser/enabled": False,
                           "/rtx/ambientOcclusion/enabled": False}.items():
            settings.set(key, value)
        report["runtime_settings"] = {key: settings.get(key) for key in (
            "/renderer/activeGpu", "/rtx/post/aa/op", "/rtx/hydra/supportMultiTickRate",
            "/rtx-transient/dlssg/enabled", "/rtx-transient/dldenoiser/enabled")}
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("SimulationApp did not create a USD stage")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        cube = UsdGeom.Cube.Define(stage, "/World/RedCube")
        cube.CreateSizeAttr(0.6)
        rotation = cube.AddRotateZOp()
        rotation.Set(0.0)
        material = UsdShade.Material.Define(stage, "/World/RedMaterial")
        shader = UsdShade.Shader.Define(stage, "/World/RedMaterial/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        from pxr import Sdf

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.015, 0.015))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        light = UsdLux.DistantLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(2000.0)
        UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-30, -30, 0))
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateFocalLengthAttr(24.0)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(20.955)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(1.8, 1.8, 1.4), Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1)).GetInverse())

        # Official CPU physics path supplies increasing time to Fabric; no rigid body
        # is attached to the cube. Its later rotation is an authored USD animation.
        SimulationManager.setup_simulation(dt=1 / 60, device="cpu")
        SimulationManager.enable_fabric(True)
        RenderingManager.set_dt(1 / 60)
        SimulationManager.initialize_physics()
        report["physics_device_actual"] = str(SimulationManager.get_device())
        if not SimulationManager.get_device().is_cpu:
            raise RuntimeError("Physics device is not CPU")
        report["fabric_enabled"] = bool(SimulationManager.is_fabric_enabled())
        render_product = rep.create.render_product("/World/Camera", (args.size, args.size), name="SchoolRGB")
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(render_product)
        stage.GetRootLayer().Export(str(output / "scene.usda"))
        fabric_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())

        def step():
            before = float(SimulationManager.get_simulation_time())
            SimulationManager.step(update_fabric=True)
            RenderingManager.render()
            after = float(SimulationManager.get_simulation_time())
            prim = fabric_stage.GetPrimAtPath("/ExternalSimulationTime")
            clock = float(prim.GetAttribute("omni:time").Get()) if prim and prim.HasAttribute("omni:time") else None
            if after <= before:
                raise RuntimeError("CPU simulation clock did not advance")
            if clock is None or abs(clock - after) > 1e-5:
                raise RuntimeError(f"Fabric clock is missing or differs from CPU time: {clock} vs {after}")
            return {"simulation_time_s": after, "fabric_time_s": clock}

        report["status"] = "warming_up"
        save()
        for index in range(args.warmup):
            report["warmup"].append({"index": index, **step()})
            save()
        report["status"] = "capturing"
        save()
        for index in range(args.frames):
            rotation.Set(float(index * 7))
            frame = {"index": index, "cube_authored_rotation_deg": index * 7, **step()}
            data = np.asarray(annotator.get_data())
            frame.update(shape=list(data.shape), dtype=str(data.dtype), valid_rgb=False)
            if data.ndim == 3 and data.shape[:2] == (args.size, args.size) and data.shape[2] >= 3 and data.dtype == np.uint8:
                rgb = np.ascontiguousarray(data[:, :, :3]).tobytes()
                frame.update(evaluate_rgb(rgb, args.size, args.size))
                filename = f"rgb_{index:03d}.png"
                write_png(output / filename, rgb, args.size, args.size)
                frame.update(file=filename, pixel_sha256=hashlib.sha256(rgb).hexdigest())
            (output / f"frame_{index:03d}.json").write_text(json.dumps(frame, indent=2), encoding="utf-8")
            report["frames"].append(frame)
            save()
        report["valid_rgb_frames"] = sum(row["valid_rgb"] for row in report["frames"])
        report["distinct_pixel_hashes"] = len({row["pixel_sha256"] for row in report["frames"] if "pixel_sha256" in row})
        captured = passed_capture(report["frames"])
        if not captured:
            raise RuntimeError("Fewer than three valid RGB frames containing the central red cube")
        report["status"] = "captured_pending_shutdown"
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        (output / "error.txt").write_text(report["error"], encoding="utf-8")
    finally:
        save()
        if app is not None:
            try:
                if annotator is not None:
                    annotator.detach()
                if render_product is not None:
                    render_product.destroy()
            except Exception:
                report["cleanup_error"] = traceback.format_exc()
            try:
                app.close(wait_for_replicator=False)
                report["shutdown_completed"] = True
            except Exception:
                report["shutdown_error"] = traceback.format_exc()
        passed = captured and report["shutdown_completed"] and not any(
            key in report for key in ("error", "cleanup_error", "shutdown_error"))
        report.update(status="passed_rgb_smoke" if passed else "failed", exit_code=0 if passed else 1)
        save()
        print(json.dumps({"status": report["status"], "output": str(output)}), flush=True)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
