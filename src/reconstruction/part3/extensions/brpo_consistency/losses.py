"""Confidence-weighted L1 and local SSIM without black-image masking."""
import torch
import torch.nn.functional as F


def confidence_reconstruction_loss(predicted, target, confidence, ssim_lambda):
    if predicted.shape != target.shape or confidence.shape != predicted.shape[:2]:
        raise ValueError("Confidence and RGB dimensions differ")
    if not torch.isfinite(confidence).all() or torch.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Invalid confidence weights")
    # Full-image denominator keeps a poorly supported view globally weak.
    l1 = ((predicted-target).abs().mean(-1)*confidence).mean()
    a, b = predicted.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
    weight = confidence[None, None]
    x = torch.arange(11, device=a.device, dtype=a.dtype)-5
    g = torch.exp(-x.square()/(2*1.5**2)); g = g/g.sum()
    kernel = (g[:, None]*g[None, :])[None, None]
    conv = lambda v: F.conv2d(v, kernel.expand(v.shape[1], 1, 11, 11).contiguous(), padding=5, groups=v.shape[1])
    # Padding corresponds to standard SSIM's fixed zero-valued border. Give
    # that border unit weight so all-ones confidence equals the old loss.
    mass = F.conv2d(F.pad(weight, (5, 5, 5, 5), value=1), kernel).clamp_min(1e-8)
    ma, mb = conv(a*weight)/mass, conv(b*weight)/mass
    va = conv(a*a*weight)/mass-ma.square()
    vb = conv(b*b*weight)/mass-mb.square()
    cov = conv(a*b*weight)/mass-ma*mb
    score = ((2*ma*mb+0.01**2)*(2*cov+0.03**2))/((ma.square()+mb.square()+0.01**2)*(va+vb+0.03**2))
    structural = ((1-score).mean(1, keepdim=True)*weight).mean()
    return (1-ssim_lambda)*l1+ssim_lambda*structural, l1, structural
