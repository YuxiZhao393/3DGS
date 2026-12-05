"""Load the unchanged official GeoQuery model using verified local weights."""
from __future__ import annotations

from reconstruction.common.resources import resource
import contextlib
import importlib.util
import sys
from unittest.mock import patch

from .protocol import ROOT


def install_torch_amp_compat(torch):
    """Provide torch>=2.4 ``torch.amp.custom_fwd/custom_bwd`` on torch 2.3.

    Official GeoQuery (softsplat.py) uses the 2.4 device-generic decorators; on the
    pinned torch 2.3.1 only the CUDA-specific ``torch.cuda.amp`` versions exist. In
    2.4 the latter are just deprecated aliases for ``device_type='cuda'``, so mapping
    them back is behaviour-identical and keeps third_party/GeoQuery unmodified.
    """
    if hasattr(torch.amp, "custom_fwd") and hasattr(torch.amp, "custom_bwd"):
        return False
    import functools

    def custom_fwd(fwd=None, *, device_type, cast_inputs=None):
        if device_type != "cuda":
            raise ValueError(f"torch 2.3 compat shim only supports device_type='cuda', got {device_type!r}")
        if fwd is None:
            return functools.partial(custom_fwd, device_type=device_type, cast_inputs=cast_inputs)
        return torch.cuda.amp.custom_fwd(fwd, cast_inputs=cast_inputs)

    def custom_bwd(bwd=None, *, device_type):
        if device_type != "cuda":
            raise ValueError(f"torch 2.3 compat shim only supports device_type='cuda', got {device_type!r}")
        if bwd is None:
            return functools.partial(custom_bwd, device_type=device_type)
        return torch.cuda.amp.custom_bwd(bwd)

    torch.amp.custom_fwd = custom_fwd
    torch.amp.custom_bwd = custom_bwd
    return True


class GeoQueryRestorer:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, CLIPTextModel
        from diffusers import AutoencoderKL, DDPMScheduler

        install_torch_amp_compat(torch)
        base = resource("weights.part3")
        source = ROOT / "third_party/GeoQuery/src"
        sys.path.insert(0, str(source))
        spec = importlib.util.spec_from_file_location("part3_official_geoquery_model", source / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from geoquery_unet import UNet2DConditionModel

        def redirect(original):
            def load(identifier, *args, **kwargs):
                if identifier != "stabilityai/sd-turbo":
                    raise ValueError(f"Unexpected pretrained model request: {identifier}")
                kwargs["local_files_only"] = True
                return original(str(base / "sd-turbo"), *args, **kwargs)
            return load

        # Only remap model identifiers during construction; do not edit vendor.
        with contextlib.ExitStack() as stack:
            for cls in (AutoTokenizer, CLIPTextModel, AutoencoderKL, DDPMScheduler, UNet2DConditionModel):
                original = cls.from_pretrained
                stack.enter_context(patch.object(cls, "from_pretrained", side_effect=redirect(original)))
            self.model = module.GeoQuery(pretrained_path=str(base / "geoquery/geoquery_window_size3_down1.pkl"),
                                         neighborhood_size=3, low_res_only=True, timestep=199)
        self.model.set_eval()
        self.model.cuda()

    def restore(self, target, reference, depth, K, reference_pose, target_pose):
        import numpy as np
        if not np.isfinite(depth).all() or np.count_nonzero(depth > 0) < 64:
            raise ValueError("Missing/nonfinite/insufficient reference depth; refusing identity fallback")
        image, seconds = self.model.sample(target_image=target, reference_image=reference, reference_depth=depth,
                                           K=np.asarray(K, dtype=np.float32), reference_pose=np.asarray(reference_pose, dtype=np.float32),
                                           target_pose=np.asarray(target_pose, dtype=np.float32))
        if image.size != target.size:
            raise ValueError("GeoQuery changed the output image dimensions")
        return image, float(seconds)
