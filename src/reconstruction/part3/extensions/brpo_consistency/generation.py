"""Two GeoQuery calls per target, followed by auditable geometric fusion."""
import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ...engine import seed_all
from ...pipeline import save_rgb
from ...protocol import sha256, read_json, write_json
from ...supervision import encode_alpha, alpha_coverage
from ...views import select_official_views
from .geometry import select_references, splat_reference_depth, nearest_depth_union, camera_spacing, overlap_confidence, fuse_residuals
from .matcher import make_matcher, verify_correspondences, confidence_mask


def load_reference_depths(prepared, manifest):
    provenance = read_json(prepared/"reference_depths/provenance.json")
    if provenance["training_sha256"] != sha256(prepared/"training.json"):
        raise ValueError("Independent depth manifest mismatch")
    result = {}
    for camera in manifest["cameras"]:
        path = prepared/"reference_depths"/(Path(camera["name"]).stem+".npy")
        if sha256(path) != provenance["images"][camera["name"]]["sha256"]:
            raise ValueError("Independent real-reference depth changed")
        depth = np.load(path)
        if depth.shape != (manifest["height"], manifest["width"]) or not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError("Invalid independent reference depth")
        result[camera["name"]] = depth
    return result


def save_confidence_visuals(folder, identity, rgb, mask):
    Image.fromarray(np.round(mask*255).astype(np.uint8)).save(folder/(identity+"_confidence.png"))
    color = np.stack([1-mask, mask, np.zeros_like(mask)], axis=-1)
    save_rgb(folder/(identity+"_confidence_overlay.png"), .65*rgb+.35*color)


def generate(scene, manifest, cfg, prepared, output, round_index, checkpoint, view_plan=None, previous_views=None,
             matcher_resources=None):
    from ...enhance import GeoQueryRestorer

    output.mkdir(exist_ok=False)
    options = cfg["consistency_fusion"]
    width, height = manifest["width"], manifest["height"]
    cameras = manifest["cameras"]
    depths = load_reference_depths(prepared, manifest)
    spacing = camera_spacing(cameras)
    selected, selection = select_official_views(cameras, view_plan, round_index, previous_views, cfg["official_shift_distance"])
    source_hash = sha256(checkpoint)
    # Persist the parent checkpoint and target state before constructing models.
    for view in selected:
        rgb, depth, alpha = scene.render_numpy(view, width, height)
        save_rgb(output/(view["id"]+"_before.png"), rgb)
        geometry = output/(view["id"]+"_geometry.npz")
        np.savez_compressed(geometry, depth=depth, alpha=alpha)
        alpha_image = output/(view["id"]+"_alpha.png")
        Image.fromarray(encode_alpha(alpha)).save(alpha_image)
        view.update(alpha_coverage(alpha), alpha_image=str(alpha_image), alpha_sha256=sha256(alpha_image),
                    geometry=str(geometry), geometry_sha256=sha256(geometry), alpha_source_sha256=source_hash)
    write_json(output/"selected_views.json", dict(round=round_index, source_checkpoint=str(checkpoint),
               source_sha256=source_hash, views=selected, selection=selection, test_cameras_used=True, test_rgb_used=False))
    torch.cuda.synchronize(); started = time.perf_counter()
    restorer = GeoQueryRestorer()
    initialization_seconds = time.perf_counter()-started
    real_rgb = {row["name"]: np.asarray(Image.open(row["image"]).convert("RGB")) for row in cameras}
    pending = []
    for index, view in enumerate(selected):
        tick = time.perf_counter()
        refs, selection_meta = select_references(view, cameras, depths, width, height)
        projected = [splat_reference_depth(ref, depths[ref["name"]], view, width, height) for ref in refs]
        independent_depth = nearest_depth_union(projected)
        scores, visibility = zip(*(overlap_confidence(view, independent_depth, ref, depths[ref["name"]],
                                   options["depth_tolerance"], spacing*options["translation_tau_spacing"]) for ref in refs))
        before = Image.open(output/(view["id"]+"_before.png")).convert("RGB")
        candidates, forwards = [], []
        evidence = {}
        def bind(path):
            evidence[path.name] = sha256(path)
        bind(output/(view["id"]+"_before.png"))
        for branch, ref in enumerate(refs):
            seed_all(cfg["seed"]+10000*round_index+index)  # same noise across reference conditions
            reference = Image.fromarray(real_rgb[ref["name"]])
            fixed, seconds = restorer.restore(before, reference, depths[ref["name"]], view["K"], ref["c2w"], view["c2w"])
            path = output/(view["id"]+f"_candidate_{branch}.png")
            fixed.save(path); bind(path)
            ref_image = output/(view["id"]+("_reference.png" if branch == 0 else "_reference_1.png"))
            reference.save(ref_image); bind(ref_image)
            depth_path = output/(view["id"]+f"_reference_depth_{branch}.npy")
            np.save(depth_path, depths[ref["name"]]); bind(depth_path)
            candidates.append(np.asarray(fixed, dtype=np.float32)/255)
            forwards.append(float(seconds))
        # Use the exact quantized render supplied to both diffusion calls.
        base = np.asarray(before, dtype=np.float32)/255
        fused, left_weight, right_weight = fuse_residuals(base, *candidates, *scores)
        path = output/(view["id"]+"_restored.png")
        save_rgb(path, fused); bind(path)
        pending.append(dict(view=view, refs=refs, selection_meta=selection_meta, independent_depth=independent_depth,
                            scores=scores, visibility=visibility, left_weight=left_weight, right_weight=right_weight,
                            evidence=evidence, forwards=forwards, generation_seconds=time.perf_counter()-tick))
    # Diffusion and MASt3R never occupy the GPU together. This is actual workload
    # staging, not a startup test. The Gaussian scene remains resident.
    del restorer
    gc.collect(); torch.cuda.empty_cache()
    matcher_started = time.perf_counter()
    matcher = (make_matcher(options, expected_resources=matcher_resources)
               if options["matcher"] == "mast3r" and matcher_resources is not None else make_matcher(options))
    matcher_initialization_seconds = time.perf_counter()-matcher_started
    generated = []
    try:
        if options["matcher"] == "mast3r" and matcher_resources is not None and matcher.provenance != matcher_resources:
            raise ValueError("MASt3R source/weights differ from the CPU submission receipt")
        for item in pending:
            view, refs = item["view"], item["refs"]
            selection_meta, independent_depth = item["selection_meta"], item["independent_depth"]
            scores, visibility = item["scores"], item["visibility"]
            left_weight, right_weight, evidence = item["left_weight"], item["right_weight"], item["evidence"]
            path = output/(view["id"]+"_restored.png")
            tick = time.perf_counter()
            def bind(path):
                evidence[path.name] = sha256(path)
            # Match the exact saved image later used as the training target.
            fused_u8 = np.asarray(Image.open(path).convert("RGB"))
            supports, matching_meta, pair_metadata = [], [], []
            for branch, ref in enumerate(refs):
                query, real = matcher.match(fused_u8, real_rgb[ref["name"]], ref["name"])
                pair_metadata.append(getattr(matcher, "last_metadata", None))
                support, stats, data = verify_correspondences(query, real, view, ref, independent_depth, depths[ref["name"]],
                        visibility[branch], options["reprojection_px_256"]*max(width, height)/256,
                        options["depth_tolerance"], round(options["support_radius_256"]*max(width, height)/256))
                matches = output/(view["id"]+f"_matches_{branch}.npz")
                np.savez_compressed(matches, **data); bind(matches)
                matching_meta.append(stats); supports.append(support)
            confidence = confidence_mask(*supports)
            confidence_path = output/(view["id"]+"_confidence.npy")
            np.save(confidence_path, confidence); bind(confidence_path)
            evidence_path = output/(view["id"]+"_fusion_evidence.npz")
            np.savez_compressed(evidence_path, independent_target_depth=independent_depth,
                                score_left=scores[0], score_right=scores[1], visible_left=visibility[0], visible_right=visibility[1],
                                weight_left=left_weight, weight_right=right_weight,
                                support_left=supports[0], support_right=supports[1])
            bind(evidence_path)
            save_confidence_visuals(output, view["id"], fused_u8/255, confidence)
            bind(output/(view["id"]+"_confidence.png"))
            bind(output/(view["id"]+"_confidence_overlay.png"))
            row = dict(**view, image=str(path), sha256=sha256(path), forward_seconds=sum(item["forwards"]),
                       generator="two official GeoQuery.sample calls + BRPO-inspired confidence fusion",
                       reference_depth="external", confidence_file=str(confidence_path), confidence_sha256=sha256(confidence_path),
                       confidence_mean=float(confidence.mean()), confidence_coverage=float((confidence > 0).mean()),
                       no_verified_support=not bool(confidence.any()),
                       rejected=options["supervision"] == "confidence" and not bool(confidence.any()),
                       fusion=dict(version=options["version"], reference_names=[r["name"] for r in refs], reference_selection=selection_meta,
                                   reference_image_sha256=[r["sha256"] for r in refs], matcher=options["matcher"],
                                   camera_spacing=spacing, match_stats=matching_meta, evidence=evidence,
                                   alpha_loss_mask=False, target_depth_source="z-buffered independent real DA3 depth",
                                   seconds=item["generation_seconds"]+time.perf_counter()-tick))
            if options["matcher"] == "mast3r":
                # Small per-view identity; full source/weight receipt is in provenance.
                row["fusion"].update(matcher_identity={k:matcher.provenance[k] for k in
                                         ("source_commits", "revision", "files_sha256")},
                                     matcher_options={k:options[k] for k in
                                         ("image_size", "reciprocal_stride", "border", "block_size")},
                                     pair_metadata=pair_metadata)
            generated.append(row)
            write_json(output/"generated_views.json", dict(round=round_index, initialization_seconds=initialization_seconds, views=generated))
    finally:
        if hasattr(matcher, "close"):
            matcher.close()
    del matcher, pending
    gc.collect(); torch.cuda.empty_cache()
    return generated, dict(initialization_seconds=initialization_seconds, matcher_initialization_seconds=matcher_initialization_seconds,
                           forward_seconds=sum(row["forward_seconds"] for row in generated),
                           generated_views=len(generated), diffusion_calls=2*len(generated),
                           rejected_views=sum(row["rejected"] for row in generated),
                           mean_confidence=float(np.mean([row["confidence_mean"] for row in generated])))
