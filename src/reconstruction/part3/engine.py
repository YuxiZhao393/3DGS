"""gsplat reconstruction adapter based on GeoQuery's official gsplat example.

Keeps the official rasterizer/DefaultStrategy (with the documented 1.5.3
opacity-reset predicate correction), Adam LR settings, 70/30
real/pseudo sampling and real/pseudo loss multipliers 1.5/0.3. This is an
explicit project adapter, not the unmodified official benchmark runner.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .protocol import gsplat_intrinsics, draw_training_sample
from .supervision import pseudo_supervision_mode, read_alpha_mask


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ssim(a, b):
    """Standard 3DGS SSIM: 11x11 Gaussian window, sigma=1.5, zero padding."""
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = torch.exp(-x.square() / (2 * 1.5**2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :])[None, None].expand(a.shape[1], 1, 11, 11).contiguous()
    conv = lambda v: F.conv2d(v, window, padding=5, groups=a.shape[1])
    mu_a, mu_b = conv(a), conv(b)
    var_a, var_b = conv(a * a) - mu_a.square(), conv(b * b) - mu_b.square()
    cov = conv(a * b) - mu_a * mu_b
    score = ((2 * mu_a * mu_b + 0.01**2) * (2 * cov + 0.03**2)) / ((mu_a.square() + mu_b.square() + 0.01**2) * (var_a + var_b + 0.03**2))
    return score.mean()


def image_tensor(path, device="cuda"):
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"), copy=True)).float().to(device) / 255


def reconstruction_loss(predicted, target, ssim_lambda, mask=None):
    """Mask both images, then use the existing full-image L1/SSIM reduction.

    This follows the upstream alpha-mask operation; no valid-pixel rescaling
    or change to this project's existing SSIM implementation is introduced.
    """
    if mask is not None:
        predicted = predicted * mask
        target = target * mask
    l1 = (predicted - target).abs().mean()
    structural = 1 - ssim(predicted.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None])
    return (1 - ssim_lambda) * l1 + ssim_lambda * structural, l1, structural


def tensor_tree(value, device):
    """Move nested tensor state without changing Python/NumPy RNG objects."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: tensor_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [tensor_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(tensor_tree(item, device) for item in value)
    return value


class Scene:
    def __init__(self, arrays, cameras, cfg, device="cuda"):
        from .strategy import ReconstructionStrategy

        self.cfg = cfg
        self.device = torch.device(device)
        self.splats = torch.nn.ParameterDict({key: torch.nn.Parameter(torch.as_tensor(value, dtype=torch.float32, device=self.device).clone()) for key, value in arrays.items()})
        centers = np.asarray([row["c2w"] for row in cameras])[:, :3, 3]
        self.scene_scale = float(np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1))) * 1.1
        if self.scene_scale < 1e-8:
            raise ValueError("Degenerate estimated camera extent")
        rates = {"means": 1.6e-5 * self.scene_scale, "scales": 1e-3, "quats": 2e-4, "opacities": 1e-2, "sh0": 5e-5, "shN": 2.5e-6}
        self.optimizers = {key: torch.optim.Adam([{"params": value, "lr": rates[key], "name": key}], eps=1e-15, betas=(0.9, 0.999)) for key, value in self.splats.items()}
        self.strategy = ReconstructionStrategy(verbose=False, **cfg.get("strategy", {}))
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)
        self.step = 0
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizers["means"], gamma=0.01 ** (1 / cfg["lr_decay_steps"]))
        self.real_cameras = cameras
        self.real_images = {row["name"]: image_tensor(row["image"], self.device) for row in cameras}
        self.validate()

    def render(self, camera, width, height, depth=False):
        from gsplat import rasterization

        output, alpha, info = rasterization(
            means=self.splats["means"], quats=self.splats["quats"], scales=self.splats["scales"].exp(),
            opacities=self.splats["opacities"].sigmoid(), colors=torch.cat([self.splats["sh0"], self.splats["shN"]], dim=1),
            viewmats=torch.linalg.inv(torch.tensor(camera["c2w"], dtype=torch.float32, device=self.device))[None],
            Ks=torch.tensor(gsplat_intrinsics(camera["K"]), dtype=torch.float32, device=self.device)[None], width=width, height=height,
            sh_degree=int(round(math.sqrt(self.splats["shN"].shape[1] + 1) - 1)),
            packed=False, absgrad=self.strategy.absgrad, near_plane=self.cfg["near_plane"], far_plane=self.cfg["far_plane"],
            render_mode="RGB+ED" if depth else "RGB", rasterize_mode="classic")
        return output, alpha, info

    @torch.no_grad()
    def render_numpy(self, camera, width, height):
        output, alpha, _ = self.render(camera, width, height, depth=True)
        if not torch.isfinite(output[..., :3]).all() or not torch.isfinite(alpha).all():
            raise FloatingPointError("Nonfinite RGB/opacity rendering before clamping")
        rgb = output[0, ..., :3].clamp(0, 1).cpu().numpy()
        z = output[0, ..., 3].cpu().numpy()
        a = alpha[0, ..., 0].cpu().numpy()
        if not np.isfinite(rgb).all() or not np.isfinite(a).all():
            raise FloatingPointError("Nonfinite RGB/opacity rendering")
        valid = np.isfinite(z) & (z > self.cfg["near_plane"]) & (a >= self.cfg["depth_alpha_threshold"])
        z = np.where(valid, z, 0).astype(np.float32)
        return rgb, z, a

    def train_steps(self, count, width, height, log_path, pseudo=()):
        # Construct batches identically in real-only and generated branches;
        # draws for the real camera stream occur even on pseudo updates.
        images = {row["id"]: image_tensor(row["image"], self.splats["means"].device) for row in pseudo}
        mode = pseudo_supervision_mode(self.cfg)
        masks = {}
        if mode == "alpha_masked":
            for row in pseudo:
                mask = read_alpha_mask(row["alpha_image"], width, height)
                masks[row["id"]] = torch.as_tensor(mask.copy(), device=self.splats["means"].device)[..., None]
        pseudo_updates = 0
        with Path(log_path).open("a") as log:
            for local_step in range(count):
                real_id, pseudo_id, generated = draw_training_sample(random, len(self.real_cameras), len(pseudo), self.cfg["pseudo_probability"])
                row = pseudo[pseudo_id] if generated else self.real_cameras[real_id]
                target = images[row["id"]] if generated else self.real_images[row["name"]]
                output, _, info = self.render(row, width, height)
                predicted = output[0, ..., :3]
                self.strategy.step_pre_backward(self.splats, self.optimizers, self.strategy_state, self.step, info)
                mask = masks[row["id"]] if generated and mode == "alpha_masked" else None
                loss, l1, structural = reconstruction_loss(predicted, target, self.cfg["ssim_lambda"], mask)
                loss = loss * (self.cfg["pseudo_weight"] if generated else self.cfg["real_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {self.step}; no update applied")
                loss.backward()
                for key, parameter in self.splats.items():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f"Nonfinite {key} gradient at step {self.step}; no update applied")
                for optimizer in self.optimizers.values():
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.strategy.step_post_backward(self.splats, self.optimizers, self.strategy_state, self.step, info)
                self.step += 1
                pseudo_updates += int(generated)
                if self.step % 20 == 0 or local_step == count - 1:
                    import json
                    log.write(json.dumps({"step": self.step, "loss": loss.item(), "L1": l1.item(), "SSIM_loss": structural.item(), "generated": generated, "gaussians": len(self.splats["means"]),
                                          "supervision": mode if generated else "real_image",
                                          "mask_coverage": float(mask.float().mean().item()) if mask is not None else None}) + "\n")
                    log.flush()
                    print(f"step={self.step} loss={loss.item():.5f} pseudo={generated} gaussians={len(self.splats['means'])}", flush=True)
        if pseudo and pseudo_updates == 0:
            raise RuntimeError("Round performed no generated-view updates")
        return {"updates": count, "pseudo_updates": pseudo_updates, "real_updates": count - pseudo_updates}

    def save(self, path):
        self.validate()
        value = {"schema": 2, "splats": {key: value.detach().cpu() for key, value in self.splats.items()}, "optimizers": tensor_tree({key: opt.state_dict() for key, opt in self.optimizers.items()}, "cpu"),
                 "scheduler": self.scheduler.state_dict(), "strategy_state": tensor_tree(self.strategy_state, "cpu"), "step": self.step,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else []}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(value, temporary)
        temporary.replace(path)

    def load(self, path, restore_rng=True):
        # Load CPU-first: ordinary Adam's scalar `step` must remain on CPU.
        # Optimizer.load_state_dict moves moments to the parameter device.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if set(checkpoint["splats"]) != set(self.splats):
            raise ValueError("Checkpoint Gaussian parameter keys differ")
        for key, value in checkpoint["splats"].items():
            self.splats[key] = torch.nn.Parameter(value.to(self.device))
            self.optimizers[key].param_groups[0]["params"] = [self.splats[key]]
            self.optimizers[key].load_state_dict(checkpoint["optimizers"][key])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.strategy_state = tensor_tree(checkpoint["strategy_state"], self.device)
        self.step = checkpoint["step"]
        if restore_rng:
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if self.device.type == "cuda":
                torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        self.validate()

    def validate(self):
        if len(self.splats["means"]) == 0:
            raise ValueError("Scene contains no Gaussians")
        for key, value in self.splats.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite parameter: {key}")
        if torch.any(torch.linalg.norm(self.splats["quats"], dim=1) < 1e-8):
            raise FloatingPointError("Degenerate Gaussian rotation")
        scales = self.splats["scales"].exp()
        if not torch.isfinite(scales).all() or torch.any(scales <= 0):
            raise FloatingPointError("Nonfinite activated Gaussian scale")
        for name, optimizer in self.optimizers.items():
            for state in optimizer.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                        raise FloatingPointError(f"Nonfinite optimizer state: {name}/{key}")


def export_ply(scene, path):
    """Standard 3DGS PLY, channel-major SH; does not modify checkpoints."""
    from plyfile import PlyData, PlyElement
    p = {key: value.detach().cpu().numpy() for key, value in scene.splats.items()}
    fields = [(axis, p["means"][:, i]) for i, axis in enumerate(("x", "y", "z"))]
    fields += [(f"f_dc_{i}", p["sh0"][:, 0, i]) for i in range(3)]
    rest = p["shN"].transpose(0, 2, 1).reshape(len(p["means"]), -1)
    fields += [(f"f_rest_{i}", rest[:, i]) for i in range(rest.shape[1])]
    fields += [("opacity", p["opacities"])]
    fields += [(f"scale_{i}", p["scales"][:, i]) for i in range(3)]
    fields += [(f"rot_{i}", p["quats"][:, i]) for i in range(4)]
    data = np.empty(len(p["means"]), dtype=[(name, "f4") for name, _ in fields])
    for name, value in fields:
        data[name] = value
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))
