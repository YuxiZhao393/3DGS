"""Exploratory pipeline copied from the baseline round driver; separate entry point."""
import gc
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from ...engine import export_ply, seed_all
from ...pipeline import save_rgb
from ...protocol import ROOT, read_json, write_json, sha256, verify_training_package, submitted_cpu_preflight, validate_r0_reuse, view_selection_mode, round_step_counts
from ...view_targets import validate_target_plan
from ...supervision import pseudo_supervision_mode
from .config import validate_config, baseline_configuration
from .engine import Scene
from .generation import generate
from .artifacts import verify_generated_views

def run(cfg, prepared, output, r0_from_run=None):
    validate_config(cfg)
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    round_steps = round_step_counts(cfg)
    manifest = verify_training_package(prepared)
    if cfg["dataset"] != manifest["dataset"]:
        raise ValueError("Config/prepared dataset mismatch")
    receipt = submitted_cpu_preflight(prepared, cfg["dataset"])
    if receipt.get("consistency_fusion") != cfg["consistency_fusion"]:
        raise ValueError("Prepared exploratory configuration differs from CPU receipt")
    if cfg["consistency_fusion"]["matcher"] == "mast3r" and not receipt.get("matcher_resources"):
        raise ValueError("Missing CPU-prepared MASt3R resource receipt")
    vendor = receipt["vendor"]
    weight_receipt = receipt["weights"]
    if cfg["reference_depth"] == "external" and not (prepared / "reference_depths/provenance.json").is_file():
        raise FileNotFoundError("Run part3 depths in the existing i3dgs environment first")
    r0_reuse = validate_r0_reuse(baseline_configuration(cfg), prepared, r0_from_run) if r0_from_run is not None else None
    official = view_selection_mode(cfg) == "geoquery_official"
    view_plan = None
    if official:
        plan_file = prepared / "view_targets.json"
        if receipt.get("target_plan_sha256") != sha256(plan_file):
            raise ValueError("Target plan differs from the CPU submission receipt")
        view_plan = validate_target_plan(read_json(plan_file), manifest, sha256(prepared / "training.json"))
    output.mkdir(parents=True, exist_ok=False)
    if official:
        write_json(output / "view_targets.json", view_plan)
    write_json(output / "config.json", cfg)
    write_json(output / "training_manifest.json", manifest)
    write_json(output / "provenance.json", {"vendor": vendor, "prepared": str(prepared), "training_sha256": sha256(prepared / "training.json"),
               "initial_splats_sha256": sha256(prepared / "initial_splats.npz"), "test_images_or_poses_used_for_training": official,
               "test_rgb_used_for_training": False, "test_camera_poses_used_for_view_planning": official,
               "view_selection": view_selection_mode(cfg),
               "target_plan_sha256": sha256(output / "view_targets.json") if official else None, "weights": weight_receipt,
               "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in Path(__file__).parent.rglob("*.py")},
               "r0_reuse": r0_reuse, "exploratory_extension": "BRPO-inspired consistency fusion", "baseline_driver": "pipeline.py",
               "matcher_resources": receipt.get("matcher_resources"), "consistency_config": cfg["consistency_fusion"]})
    status = {"status": "running", "dataset": cfg["dataset"], "rounds_completed": 0, "stages": [],
              "pseudo_supervision": pseudo_supervision_mode(cfg), "round_steps": round_steps}
    status["reference_depth_preparation_seconds"] = read_json(prepared / "reference_depths/provenance.json").get("preparation_seconds") if cfg["reference_depth"] == "external" else 0.0
    write_json(output / "status.json", status)
    width, height = manifest["width"], manifest["height"]
    start = time.perf_counter()
    try:
        arrays = dict(np.load(prepared / "initial_splats.npz"))
        torch.cuda.reset_peak_memory_stats()
        seed_all(cfg["seed"])
        scene = Scene(arrays, manifest["cameras"], cfg)
        # Converted native model is saved separately from warmed-up Part3 R0.
        scene.save(output / "converted/model.pt")
        status["stages"].append({"stage": "converted", "step": 0, "model_sha256": sha256(output / "converted/model.pt")})
        write_json(output / "status.json", status)
        torch.cuda.synchronize()
        before_start = time.perf_counter()
        if r0_reuse is None:
            scene.train_steps(cfg["warmup_steps"], width, height, output / "warmup_loss.jsonl")
        else:
            (output / "R0").mkdir()
            shutil.copyfile(r0_reuse["checkpoint"], output / "R0/model.pt")
            if sha256(output / "R0/model.pt") != r0_reuse["sha256"]:
                raise ValueError("Copied R0 checkpoint differs from the baseline")
            scene.load(output / "R0/model.pt")
            # Copy, never append to or link the baseline's loss file.
            old_log = Path(r0_reuse["baseline_run"]) / "warmup_loss.jsonl"
            if old_log.is_file():
                shutil.copyfile(old_log, output / "warmup_loss.jsonl")
            else:
                (output / "warmup_loss.jsonl").touch()
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - before_start
        if r0_reuse is None:
            scene.save(output / "R0/model.pt")
        export_ply(scene, output / "R0/model.ply")
        status["stages"].append({"stage": "R0", "training_seconds": warmup_seconds, "step": scene.step,
                                 "model_sha256": sha256(output / "R0/model.pt"), "reused": r0_reuse is not None})
        if r0_reuse is not None:
            status["stages"][-1].update(training_seconds=0.0, reuse_loading_seconds=warmup_seconds, reuse=r0_reuse)
        write_json(output / "status.json", status)
        del scene
        gc.collect()
        torch.cuda.empty_cache()

        # Run real-only arm first; each generated arm starts with the same R0
        # checkpoint, optimizer state and random state. Save both equal-step endpoints.
        if cfg["real_only_control"]:
            control_start = time.perf_counter()
            control = Scene(arrays, manifest["cameras"], cfg)
            control.load(output / "R0/model.pt")
            for index, updates in enumerate(round_steps, 1):
                torch.cuda.synchronize()
                tic = time.perf_counter()
                stats = control.train_steps(updates, width, height, output / "control_loss.jsonl")
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - tic
                control.save(output / f"control_R{index}/model.pt")
                status["stages"].append({"stage": f"control_R{index}", "training_seconds": elapsed, "step": control.step,
                                         "model_sha256": sha256(output / f"control_R{index}/model.pt"), **stats})
                write_json(output / "status.json", status)
            del control
            gc.collect()
            torch.cuda.empty_cache()
            status["control_arm_wall_seconds"] = time.perf_counter() - control_start

        scene = Scene(arrays, manifest["cameras"], cfg)
        scene.load(output / "R0/model.pt")
        previous_views = None
        for index, updates in enumerate(round_steps, 1):
            checkpoint = output / (f"R{index-1}/model.pt")
            # Preserve reconstruction RNG across stochastic generation so round
            # generation seeds do not accidentally change the training RNG stream.
            import random
            rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            tic = time.perf_counter()
            generated, generation_stats = generate(scene, manifest, cfg, prepared, output / f"round_{index}", index, checkpoint,
                                                   view_plan=view_plan, previous_views=previous_views,
                                                   matcher_resources=receipt.get("matcher_resources"))
            selected_views = read_json(output / f"round_{index}/selected_views.json")["views"]
            verify_generated_views(generated, manifest, output / f"round_{index}", mode=pseudo_supervision_mode(cfg),
                                   expected_views=selected_views if official else None, cfg=cfg)
            previous_views = selected_views
            generation_wall = time.perf_counter() - tic
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state_all(rng[3])
            torch.cuda.synchronize()
            tic = time.perf_counter()
            stats = scene.train_steps(updates, width, height, output / f"round_{index}/loss.jsonl", pseudo=generated)
            torch.cuda.synchronize()
            training_seconds = time.perf_counter() - tic
            scene.save(output / f"R{index}/model.pt")
            export_ply(scene, output / f"R{index}/model.ply")
            for view in generated:
                updated_rgb, _, _ = scene.render_numpy(view, width, height)
                save_rgb(output / f"round_{index}" / (view["id"] + "_after_reconstruction.png"), updated_rgb)
            status["rounds_completed"] = index
            status["stages"].append({"stage": f"R{index}", "generation_seconds": generation_wall, "training_seconds": training_seconds,
                                    "step": scene.step, "model_sha256": sha256(output / f"R{index}/model.pt"), **stats, **generation_stats})
            write_json(output / "status.json", status)
        total = time.perf_counter() - start
        status.update(status="completed", total_seconds=total,
                      generative_arm_wall_seconds=total - status.get("control_arm_wall_seconds", 0),
                      timing_scope="Part3 pipeline only; total includes real-only control; input i3dgs and DA3 preparation and evaluation excluded",
                      peak_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30)
        if r0_reuse is not None:
            status["timing_scope"] += "; exact baseline R0 reused, historical warmup cost excluded"
        write_json(output / "status.json", status)
        return status
    except BaseException as exc:
        import traceback
        status.update(status="failed", error=str(exc), traceback=traceback.format_exc(), total_seconds=time.perf_counter() - start)
        write_json(output / "status.json", status)
        raise
