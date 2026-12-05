"""CPU-only preparation and resource verification before requesting a GPU."""
from reconstruction.common.resources import resource
import time
from pathlib import Path

from .protocol import ROOT, load_config, sha256, verify_vendor, verify_training_package, write_json, view_selection_mode
from .prepare import prepare
from .weights import verify_weights

_depth_signature = None
_depth_digest = None


def prepare_for_submission(dataset, output, config):
    global _depth_signature, _depth_digest
    started = time.perf_counter()
    cfg = load_config(config)
    if cfg['dataset'] != dataset:
        raise ValueError('Submission configuration and dataset differ')
    # Resource checks happen here, before sbatch, and never invoke CUDA.
    vendor = verify_vendor()
    weights = verify_weights()
    depth_weights = resource('weights.i3dgs_da3') / 'model.safetensors'
    stat = depth_weights.stat()
    signature = (str(depth_weights), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if signature != _depth_signature:
        _depth_digest = sha256(depth_weights)
        _depth_signature = signature
    prepare(dataset, output)
    training = verify_training_package(output)
    view_plan = None
    if view_selection_mode(cfg) == "geoquery_official":
        from .view_targets import prepare_target_plan, validate_target_plan
        view_plan = prepare_target_plan(output)
        validate_target_plan(view_plan, training, sha256(Path(output) / "training.json"))
    receipt = dict(passed=True, dataset=dataset, execution='CPU before GPU submission',
                   vendor=vendor, weights=weights, depth_weights_sha256=_depth_digest,
                   config_sha256=sha256(config), training_cameras=len(training['cameras']),
                   training_sha256=sha256(Path(output) / 'training.json'),
                   preparation_seconds=time.perf_counter()-started)
    receipt['view_selection'] = view_selection_mode(cfg)
    if view_plan is not None:
        receipt.update(target_plan_sha256=sha256(Path(output) / "view_targets.json"),
                       target_camera_count=len(view_plan["targets"]), known_target_camera_poses_used=True,
                       test_rgb_used_for_training=False)
    write_json(Path(output) / 'cpu_preflight.json', receipt)
    return receipt
