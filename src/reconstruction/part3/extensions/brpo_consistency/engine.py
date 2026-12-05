"""Opt-in Scene subclass: the original gsplat adapter is never patched."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from ...engine import Scene as BaseScene, image_tensor, reconstruction_loss
from ...protocol import draw_training_sample, sha256
from .losses import confidence_reconstruction_loss


class Scene(BaseScene):
    def train_steps(self, count, width, height, log_path, pseudo=()):
        if not pseudo:
            return super().train_steps(count, width, height, log_path)
        device = self.splats["means"].device
        images, masks = {}, {}
        for row in pseudo:
            if sha256(row["confidence_file"]) != row["confidence_sha256"]:
                raise ValueError("Confidence changed before training")
            weight = np.load(row["confidence_file"])
            if weight.shape != (height, width) or not np.isfinite(weight).all() or not np.isin(weight, [0, .5, 1]).all():
                raise ValueError("Invalid discrete confidence mask")
            masks[row["id"]] = torch.as_tensor(weight, device=device)
            images[row["id"]] = image_tensor(row["image"], device)
        weighted = self.cfg["consistency_fusion"]["supervision"] == "confidence"
        pseudo_updates, rejected_draws, pseudo_draws = 0, 0, 0
        with Path(log_path).open("a") as log:
            for local in range(count):
                real_id, pseudo_id, generated = draw_training_sample(random, len(self.real_cameras), len(pseudo), self.cfg["pseudo_probability"])
                candidate = pseudo[pseudo_id] if generated else None
                rejected = bool(generated and weighted and not bool(torch.any(masks[candidate["id"]] > 0)))
                pseudo_draws += int(generated)
                rejected_draws += int(rejected)
                generated = generated and not rejected
                row = candidate if generated else self.real_cameras[real_id]
                target = images[row["id"]] if generated else self.real_images[row["name"]]
                output, _, info = self.render(row, width, height)
                predicted = output[0, ..., :3]
                self.strategy.step_pre_backward(self.splats, self.optimizers, self.strategy_state, self.step, info)
                weight = masks[row["id"]] if generated else None
                if generated and weighted:
                    loss, l1, structural = confidence_reconstruction_loss(predicted, target, weight, self.cfg["ssim_lambda"])
                else:
                    loss, l1, structural = reconstruction_loss(predicted, target, self.cfg["ssim_lambda"])
                loss = loss*(self.cfg["pseudo_weight"] if generated else self.cfg["real_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite consistency loss; update not applied")
                loss.backward()
                for key, parameter in self.splats.items():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError("Nonfinite consistency gradient: "+key)
                for optimizer in self.optimizers.values():
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.strategy.step_post_backward(self.splats, self.optimizers, self.strategy_state, self.step, info)
                self.step += 1
                pseudo_updates += int(generated)
                if self.step % 20 == 0 or local == count-1:
                    record = dict(step=self.step, loss=loss.item(), L1=l1.item(), SSIM_loss=structural.item(),
                                  generated=generated, pseudo_draw_rejected=rejected,
                                  gaussians=len(self.splats["means"]),
                                  supervision="brpo_confidence" if generated and weighted else "fused_whole_image" if generated else "real_image",
                                  confidence_mean=float(weight.mean()) if weight is not None else None)
                    log.write(json.dumps(record)+"\n"); log.flush()
                    print(f"step={self.step} loss={loss.item():.5f} pseudo={generated} rejected={rejected}", flush=True)
        # Complete rejection is a scientific outcome, never silently label it
        # successful generative fusion. The independent extension audit reports it.
        return dict(updates=count, pseudo_updates=pseudo_updates, pseudo_draws=pseudo_draws,
                    rejected_pseudo_draws=rejected_draws, real_updates=count-pseudo_updates,
                    fusion_outcome="all_rejected" if pseudo_updates == 0 else "applied")
