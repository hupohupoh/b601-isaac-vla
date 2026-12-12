"""Bounded, local-only Isaac Sim RGB check; importing this file does not launch Kit."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import struct
import sys
import traceback
import zlib


def write_png(path: Path, rgb) -> None:
    """Write an 8-bit RGB PNG without adding image-library dependencies."""
    height, width, _ = rgb.shape

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    pixels = b"".join(b"\x00" + row.tobytes() for row in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.frames <= 20:
        parser.error("--frames must be between 1 and 20")

    project = Path(__file__).resolve().parents[1]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = project / "reports" / "local_camera" / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting", "utc_run_id": run_id,
        "python": sys.version, "executable": sys.executable,
        "size": [args.size, args.size], "requested_frames": args.frames,
        "frames": [], "scene": "local USD red cube, distant light, one camera",
        "scope": "RGB rendering only; no robot, physics task, VLA, or dataset validation",
    }
    app = annotator = render_product = None
    exit_code = 1

    def save_report() -> None:
        (output / "result.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    save_report()
    print(f"SMOKE_OUTPUT={output}", flush=True)
    try:
        report["isaacsim_distribution"] = importlib.metadata.version("isaacsim")
        # Kit must start before importing omni, pxr, or Replicator.
        from isaacsim import SimulationApp

        app = SimulationApp({
            "headless": True, "hide_ui": True, "multi_gpu": False,
            "active_gpu": 0, "max_gpu_count": 1,
            "width": args.size, "height": args.size,
            "window_width": args.size, "window_height": args.size,
            "disable_viewport_updates": True,
            "renderer": "RaytracedLighting", "anti_aliasing": 0,
            "samples_per_pixel_per_frame": 1, "denoiser": False,
            "max_bounces": 1, "max_specular_transmission_bounces": 0,
            "max_volume_bounces": 0, "limit_cpu_threads": 4,
            "enable_crashreporter": False,
            "extra_args": [
                f"--/log/file={output / 'kit.log'}",
                "--/app/settings/persistent=false",
                # Render-only scene has no physics clock; multi-tick can stall waiting
                # for Fabric /ExternalSimulationTime before any viewport initializes.
                "--/rtx/hydra/supportMultiTickRate=false",
                "--/rtx-transient/dlssg/enabled=false",
                "--/rtx-transient/dldenoiser/enabled=false",
                "--/rtx/reflections/enabled=false",
                "--/rtx/indirectDiffuse/enabled=false",
                "--/rtx/ambientOcclusion/enabled=false",
                "--/rtx/shadows/enabled=false",
            ],
        })

        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        settings = carb.settings.get_settings()
        # Reapply after startup so loaded defaults do not re-enable costly features.
        for key, value in {
            "/rtx/post/aa/op": 0,
            "/rtx-transient/dlssg/enabled": False,
            "/rtx-transient/dldenoiser/enabled": False,
            "/rtx/reflections/enabled": False,
            "/rtx/indirectDiffuse/enabled": False,
            "/rtx/ambientOcclusion/enabled": False,
            "/rtx/shadows/enabled": False,
        }.items():
            settings.set(key, value)
        report["renderer"] = "RaytracedLighting"
        report["anti_aliasing"] = settings.get("/rtx/post/aa/op")
        report["multi_tick_enabled"] = settings.get("/rtx/hydra/supportMultiTickRate")
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        report["startup_viewport_frame_info"] = repr(viewport.frame_info) if viewport else None

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("SimulationApp did not create a USD stage")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        cube = UsdGeom.Cube.Define(stage, "/World/RedCube")
        cube.CreateSizeAttr(0.5)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.03, 0.03)])
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.25))
        light = UsdLux.DistantLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(3000.0)
        UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-30, -30, 0))
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateFocalLengthAttr(24.0)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
        view = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(1.5, 1.5, 1.1), Gf.Vec3d(0, 0, 0.25), Gf.Vec3d(0, 0, 1)
        )
        camera.AddTransformOp().Set(view.GetInverse())
        stage.GetRootLayer().Export(str(output / "scene.usda"))

        rep.orchestrator.set_capture_on_play(False)
        render_product = rep.create.render_product(
            "/World/Camera", (args.size, args.size),
            name="LocalSmokeRGB", render_vars=["LdrColor"],
        )
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(render_product)
        report["status"] = "capturing"
        save_report()
        for index in range(args.frames):
            # Exactly one requested subframe per capture; no unbounded simulation loop.
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
            data = np.asarray(annotator.get_data())
            frame = {"index": index, "shape": list(data.shape), "dtype": str(data.dtype)}
            if data.ndim == 3 and data.shape[:2] == (args.size, args.size) and data.shape[2] >= 3:
                if data.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected RGB dtype: {data.dtype}")
                rgb = np.ascontiguousarray(data[:, :, :3])
                filename = f"rgb_{index:03d}.png"
                write_png(output / filename, rgb)
                red = rgb[:, :, 0].astype(np.int16)
                green = rgb[:, :, 1].astype(np.int16)
                blue = rgb[:, :, 2].astype(np.int16)
                frame.update({
                    "file": filename, "min": int(rgb.min()), "max": int(rgb.max()),
                    "std": float(rgb.std()),
                    "red_pixel_fraction": float(((red > green + 15) & (red > blue + 15)).mean()),
                })
                frame["valid_rgb"] = frame["std"] > 1.0 and frame["red_pixel_fraction"] > 0.001
            else:
                frame["valid_rgb"] = False
            report["frames"].append(frame)
            save_report()

        report["valid_frames"] = sum(frame["valid_rgb"] for frame in report["frames"])
        if report["valid_frames"] == 0:
            raise RuntimeError("No nonconstant RGB image containing red pixels was captured")
        report["status"] = "passed_rgb_smoke"
        exit_code = 0
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        (output / "error.txt").write_text(report["error"], encoding="utf-8")
        traceback.print_exc()
    finally:
        report["exit_code"] = exit_code
        save_report()
        print(f"SMOKE_RESULT={report['status']} OUTPUT={output}", flush=True)
        if app is not None:
            # Parent owns wall-clock timeout, including native startup/capture/shutdown hangs.
            try:
                if annotator is not None:
                    annotator.detach()
                if render_product is not None:
                    render_product.destroy()
            except Exception:
                (output / "cleanup_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            app.close(wait_for_replicator=False, exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
