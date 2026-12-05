"""Offline official MASt3R descriptors + reciprocal matching, without vendor edits."""
from reconstruction.common.resources import resource
import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from ...protocol import ROOT, sha256

SOURCE_COMMITS = {
    "mast3r": "f5209afc300cec36239a7ac992263f36847bbba0",
    "dust3r": "3cc8c88c413bb9e34c41db0e0eef99c2ee010b12",
    "croco": "d7de0705845239092414480bd829228723bf20de",
}
WEIGHT_SHA256 = "0a615eb05fa9db654050aa655945ee5696e7c6c1b7f93f1ee8c37249010f6feb"
CONFIG_SHA256 = "718eb93dc4f9e4332b60cc0041af962d712cbd346d7770ce35c5b22cff68eae4"
REVISION = "06e7259f34c3060f322df5cb0c7b9094f57e41fc"
_resource_cache = None


def verify_resources(expected=None):
    """Verify pinned source bytes on CPU; workers use the frozen resource receipt."""
    global _resource_cache
    vendor = ROOT/"third_party/mast3r"
    model = resource("weights.part3")/"mast3r"
    if expected is None:
        # Source archives have no nested Git metadata. Verify the pinned source
        # bytes instead of accidentally reading the public project's HEAD.
        source_manifest = ROOT/'configs/part3/mast3r_source_sha256.json'
        frozen = json.loads(source_manifest.read_text())
        if frozen['source_commits'] != SOURCE_COMMITS:
            raise ValueError('Different pinned MASt3R source revisions')
        for name, digest in frozen['files'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe MASt3R manifest path')
            if sha256(vendor/relative) != digest:
                raise ValueError('Official MASt3R source changed: '+name)
        commits = dict(SOURCE_COMMITS)
    else:
        if expected.get("source_commits") != SOURCE_COMMITS or expected.get("revision") != REVISION:
            raise ValueError("Different CPU-prepared MASt3R revision")
        if not expected.get("source_files_sha256"):
            raise ValueError("Missing CPU-prepared MASt3R source hashes")
        commits = dict(SOURCE_COMMITS)
    files = [model/"config.json", model/"model.safetensors"]
    signature = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in files)
    if _resource_cache is None or _resource_cache[0] != signature:
        hashes = {p.name: sha256(p) for p in files}
        if hashes != {"config.json": CONFIG_SHA256, "model.safetensors": WEIGHT_SHA256}:
            raise ValueError("MASt3R local weights/config differ from pinned official checkpoint")
        if files[1].stat().st_size != 2754661648:
            raise ValueError("Truncated MASt3R model")
        _resource_cache = signature, hashes
    source_files = {}
    for folder in (vendor/"mast3r", vendor/"dust3r/dust3r", vendor/"dust3r/croco/models"):
        for path in sorted(folder.rglob("*.py")):
            source_files[str(path.relative_to(vendor))] = sha256(path)
    actual = dict(source_commits=commits, source_files_sha256=source_files,
                repository="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
                revision=REVISION, files_sha256=dict(_resource_cache[1]),
                local_directory=str(model), offline=True)
    if expected is not None and actual != expected:
        raise ValueError("MASt3R source/weights differ from the CPU submission receipt")
    return actual


def import_official():
    vendor = ROOT/"third_party/mast3r"
    # CroCo uses the generic top-level name `models`; never silently use another repo's.
    existing = sys.modules.get("models")
    if existing is not None:
        # CroCo's models directory is a namespace package (__file__ is None).
        locations = list(getattr(existing, "__path__", []))
        if getattr(existing, "__file__", None):
            locations.append(str(Path(existing.__file__).parent))
        expected = (vendor/"dust3r/croco/models").resolve()
        if not locations or any(Path(p).resolve() != expected for p in locations):
            raise RuntimeError("Conflicting top-level models module before official MASt3R import")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from mast3r.model import AsymmetricMASt3R
    from mast3r.fast_nn import fast_reciprocal_NNs
    from dust3r.inference import inference
    from dust3r.utils.image import load_images
    return AsymmetricMASt3R, fast_reciprocal_NNs, inference, load_images


def preprocessing_geometry(original_size, image_size=512):
    """Mirror pinned load_images(size=512,square_ok=False) crop geometry only.

    Actual pixel preprocessing is performed by the official loader. Coordinates
    follow integer pixel centers, including PIL's half-pixel resize convention.
    """
    w, h = original_size
    if min(w, h) <= 0:
        raise ValueError("Invalid input image size")
    rw, rh = (round(x*image_size/max(w, h)) for x in (w, h))
    cx, cy = rw//2, rh//2
    halfw, halfh = (2*cx)//16*8, (2*cy)//16*8
    if rw == rh:
        halfh = 3*halfw//4
    return dict(original_size=[w, h], resized_size=[rw, rh],
                crop_offset=[cx-halfw, cy-halfh], output_size=[2*halfw, 2*halfh])


def original_coordinates(xy, geometry):
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return ((xy+np.asarray(geometry["crop_offset"])+.5) *
            (np.asarray(geometry["original_size"])/np.asarray(geometry["resized_size"]))-.5)


class MASt3RMatcher:
    def __init__(self, options, device="cuda", expected_resources=None):
        import torch
        self.options = dict(options)
        self.device = device
        self.provenance = verify_resources(expected=expected_resources)
        cls, self.reciprocal, self.inference, self.loader = import_official()
        # HubMixin accepts a LOCAL directory and strict=True. No online identifier.
        self.model = cls.from_pretrained(self.provenance["local_directory"],
                                         local_files_only=True, strict=True).eval().to(device)
        self.model.requires_grad_(False)
        self.last_metadata = None

    def match(self, generated, real, reference_name):
        import torch
        arrays = [np.asarray(generated, dtype=np.uint8), np.asarray(real, dtype=np.uint8)]
        geometry = [preprocessing_geometry((a.shape[1], a.shape[0]), self.options["image_size"]) for a in arrays]
        with tempfile.TemporaryDirectory(prefix="cv_mast3r_pair_") as directory:
            paths = [str(Path(directory)/f"{i}.png") for i in range(2)]
            for a, p in zip(arrays, paths):
                Image.fromarray(a).save(p)
            views = self.loader(paths, size=self.options["image_size"], square_ok=False, verbose=False)
        for view, transform in zip(views, geometry):
            if list(view["true_shape"][0][::-1]) != transform["output_size"]:
                raise ValueError("Official MASt3R preprocessing geometry changed")
        with torch.inference_mode():
            output = self.inference([tuple(views)], self.model, self.device, batch_size=1, verbose=False)
            desc = [output[key]["desc"].squeeze(0).detach() for key in ("pred1", "pred2")]
            if not all(torch.isfinite(d).all() for d in desc):
                raise FloatingPointError("Nonfinite MASt3R descriptors; no SIFT fallback")
            xy = self.reciprocal(*desc, subsample_or_initxy1=self.options["reciprocal_stride"],
                                 device=self.device, dist="dot", block_size=self.options["block_size"])
        valid = np.ones(len(xy[0]), dtype=bool)
        border = self.options["border"]
        for points, transform in zip(xy, geometry):
            w, h = transform["output_size"]
            valid &= (points[:, 0] >= border) & (points[:, 0] < w-border)
            valid &= (points[:, 1] >= border) & (points[:, 1] < h-border)
        result = [original_coordinates(points[valid], transform) for points, transform in zip(xy, geometry)]
        valid_original = np.ones(len(result[0]), dtype=bool)
        for points, a in zip(result, arrays):
            valid_original &= np.isfinite(points).all(axis=1)
            valid_original &= (points[:, 0] >= 0) & (points[:, 0] <= a.shape[1]-1)
            valid_original &= (points[:, 1] >= 0) & (points[:, 1] <= a.shape[0]-1)
        self.last_metadata = dict(preprocessing=geometry, reciprocal_matches=len(xy[0]),
                                  retained_matches=int(valid_original.sum()), reference_name=reference_name,
                                  descriptor="desc24", distance="dot", amp=False)
        return tuple(points[valid_original] for points in result)

    def close(self):
        import torch
        del self.model
        gc.collect()
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()
