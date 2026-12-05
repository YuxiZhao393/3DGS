"""Explicit generation/reconstruction rounds, plus a matched real-only arm."""
from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .engine import Scene, export_ply, seed_all
from .protocol import ROOT, read_json, write_json, sha256, verify_training_package, submitted_cpu_preflight, validate_r0_reuse, view_selection_mode, round_step_counts
from .views import select_views, select_official_views, project_overlap
from .view_targets import validate_target_plan
from .artifacts import verify_generated_views
from .supervision import alpha_coverage, encode_alpha, pseudo_supervision_mode, read_alpha_mask


def save_rgb(path, image):
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def generate(scene, manifest, cfg, prepared, output, round_index, checkpoint, view_plan=None, previous_views=None):
    from .enhance import GeoQueryRestorer

    output.mkdir(exist_ok=False)
    width, height = manifest["width"], manifest["height"]
    # Selection uses current-model depth, while GeoQuery's geometric reference
    # uses independent DA3 depth by default. Both share estimated scene scale.
    depth_cache = {}

    def depth_provider(camera):
        if camera["name"] not in depth_cache:
            _, depth, _ = scene.render_numpy(camera, width, height)
            depth_cache[camera["name"]] = depth
        return depth_cache[camera["name"]]

    official = view_selection_mode(cfg) == "geoquery_official"
    if official:
        if view_plan is None:
            raise ValueError("Official camera selection requires a CPU-prepared target plan")
        selected, selection_info = select_official_views(manifest["cameras"], view_plan, round_index,
                                                        previous_views, cfg.get("official_shift_distance", .5))
    else:
        selected, selection_info = select_views(manifest["cameras"], round_index, cfg["views_per_round"], depth_provider,
                                                min_overlap=cfg["min_projected_overlap"], max_rotation_degrees=cfg["max_rotation_degrees"],
                                                input_names=manifest.get("sparse_input_names"))
    mode = pseudo_supervision_mode(cfg)
    source_sha256 = sha256(checkpoint)
    refs = {row["name"]: row for row in manifest["cameras"]}
    # Persist every input before model construction; failures are inspectable.
    generation_inputs = []
    for view in selected:
        ref = refs[view["reference_name"]]
        if official:
            # Diagnostic only: never reject, rank or replace upstream selections.
            view["projected_overlap"] = project_overlap(depth_provider(ref), ref["K"], np.asarray(ref["c2w"]), np.asarray(view["c2w"]))
        rgb, depth, alpha = scene.render_numpy(view, width, height)
        save_rgb(output / (view["id"] + "_before.png"), rgb)
        geometry = output / (view["id"] + "_geometry.npz")
        np.savez_compressed(geometry, depth=depth, alpha=alpha)
        alpha_image = output / (view["id"] + "_alpha.png")
        Image.fromarray(encode_alpha(alpha)).save(alpha_image)
        view.update(alpha_coverage(alpha), alpha_image=str(alpha_image.resolve()), alpha_sha256=sha256(alpha_image),
                    geometry=str(geometry.resolve()), geometry_sha256=sha256(geometry), alpha_source_sha256=source_sha256)
        # Fixed evidence from the parent checkpoint, never the current training alpha.
        # Reject an empty loss rather than silently skipping or fabricating an update.
        if mode == "alpha_masked":
            read_alpha_mask(alpha_image, width, height)
        if cfg["reference_depth"] == "external":
            depth_file = prepared / "reference_depths" / (Path(ref["name"]).stem + ".npy")
            provenance = read_json(prepared / "reference_depths/provenance.json")
            if provenance["training_sha256"] != sha256(prepared / "training.json") or sha256(depth_file) != provenance["images"][ref["name"]]["sha256"]:
                raise ValueError("Reference depth provenance mismatch")
            reference_depth = np.load(depth_file)
        else:
            reference_depth = depth_provider(ref)
        np.save(output / (view["id"] + "_reference_depth.npy"), reference_depth)
        generation_inputs.append((view, ref, reference_depth))
    write_json(output / "selected_views.json", {"round": round_index, "source_checkpoint": str(checkpoint), "source_sha256": source_sha256,
               "views": selected, "selection": selection_info, "test_cameras_used": official,
               "test_rgb_used": False})
    torch.cuda.synchronize()
    start = time.perf_counter()
    restorer = GeoQueryRestorer()
    initialization_seconds = time.perf_counter() - start
    generated = []
    for index, (view, ref, depth) in enumerate(generation_inputs):
        seed_all(cfg["seed"] + 10000 * round_index + index)
        before = Image.open(output / (view["id"] + "_before.png")).convert("RGB")
        reference = Image.open(ref["image"]).convert("RGB")
        fixed, forward_seconds = restorer.restore(before, reference, depth, view["K"], ref["c2w"], view["c2w"])
        path = output / (view["id"] + "_restored.png")
        fixed.save(path)
        reference.save(output / (view["id"] + "_reference.png"))
        generated.append({**view, "image": str(path.resolve()), "sha256": sha256(path), "forward_seconds": forward_seconds,
                          "reference_depth": cfg["reference_depth"], "generator": "official GeoQuery.sample, pretrained window3_down1"})
        write_json(output / "generated_views.json", {"round": round_index, "initialization_seconds": initialization_seconds, "views": generated})
    del restorer
    gc.collect()
    torch.cuda.empty_cache()
    if len(generated) != len(selected):
        raise RuntimeError("Incomplete generation round")
    return generated, {"initialization_seconds": initialization_seconds, "forward_seconds": sum(row["forward_seconds"] for row in generated), "generated_views": len(generated)}


def run(cfg, prepared, output, r0_from_run=None):
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    round_steps = round_step_counts(cfg)
    manifest = verify_training_package(prepared)
    if cfg["dataset"] != manifest["dataset"]:
        raise ValueError("Config/prepared dataset mismatch")
    receipt = submitted_cpu_preflight(prepared, cfg["dataset"])
    vendor = receipt["vendor"]
    weight_receipt = receipt["weights"]
    if cfg["reference_depth"] == "external" and not (prepared / "reference_depths/provenance.json").is_file():
        raise FileNotFoundError("Run part3 depths in the existing i3dgs environment first")
    r0_reuse = validate_r0_reuse(cfg, prepared, r0_from_run) if r0_from_run is not None else None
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
               "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in Path(__file__).parent.glob("*.py")},
               "r0_reuse": r0_reuse})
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
                                                   view_plan=view_plan, previous_views=previous_views)
            selected_views = read_json(output / f"round_{index}/selected_views.json")["views"]
            verify_generated_views(generated, manifest, output / f"round_{index}", mode=pseudo_supervision_mode(cfg),
                                   expected_views=selected_views if official else None)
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
