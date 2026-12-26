"""EMA-based fixed-threshold Mean Teacher and bidirectional copy-paste."""

from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .augment import StrongIntensityAugmentation, StrongIntensityAugmentation3D
from .losses import masked_pseudo_dice_ce_loss, probability_consistency_loss, sigmoid_rampup


class EMAModel(nn.Module):
    """Detached evaluation copy, updated only after successful optimizer steps."""

    def __init__(self, student, ema_decay=.99):
        super().__init__()
        if not 0 <= ema_decay <= 1:
            raise ValueError("EMA decay must be in [0, 1]")
        self.teacher = deepcopy(student).requires_grad_(False).eval()
        self.decay = ema_decay
        self.step = 0

    @torch.no_grad()
    def update(self, student):
        alpha = min(1 - 1 / (self.step + 1), self.decay)
        for dst, src in zip(self.teacher.parameters(), student.parameters(), strict=True):
            dst.lerp_(src, 1 - alpha)
        for dst, src in zip(self.teacher.buffers(), student.buffers(), strict=True):
            dst.copy_(src)
        self.step += 1

    @torch.no_grad()
    def forward(self, image):
        return self.teacher.eval()(image)


def compute_confidence(logits, method="maxprob"):
    prob = logits.float().softmax(1)
    if method == "maxprob":
        return prob.amax(1)
    if method == "entropy":
        entropy = -torch.special.xlogy(prob, prob).sum(1)
        return (1 - entropy / math.log(prob.shape[1])).clamp(0, 1)
    raise ValueError("Expected maxprob or entropy")


def generate_cutmix_mask(shape, ratio_range=(.3, .6), device="cpu"):
    """One spatial box shared across channels. Ratios specify side lengths."""
    lo, hi = ratio_range
    if len(shape) not in (2, 3) or not 0 < lo <= hi <= 1:
        raise ValueError("Expected HW or HWD shape and ratios in (0, 1]")
    mask = torch.zeros(shape, device=device)
    box = []
    for n in shape:
        size = max(1, round(n * torch.empty(()).uniform_(lo, hi).item()))
        start = torch.randint(n - size + 1, ()).item()
        box.append(slice(start, start + size))
    mask[tuple(box)] = 1
    return mask


class _TeacherMethod(nn.Module):
    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__()
        self.options = cfg["ssl"]
        self.student = model.to(device)
        self.ema = EMAModel(model, self.options["ema_decay"])
        self.sup_loss = sup_loss_fn
        self.weights = cfg.get("loss", {}).get("deep_supervision_weights", [1., .5, .25])

    @torch.no_grad()
    def pseudo(self, images):
        logits = self.ema(images)
        reliable = compute_confidence(logits) >= self.options["pseudo_threshold"]
        return logits, logits.argmax(1), reliable

    def masked(self, logits, labels, mask):
        return masked_pseudo_dice_ce_loss(logits, labels, mask,
                                          self.options["pseudo_dice_weight"],
                                          self.options["pseudo_ce_weight"])


class MeanTeacherMethod(_TeacherMethod):
    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__(cfg, model, sup_loss_fn, device)
        aug = (StrongIntensityAugmentation3D if cfg["model"]["name"] == "resunet3d"
               else StrongIntensityAugmentation)
        self.strong = aug(seed=cfg.get("seed", 42), **cfg.get("augment", {}).get("strong", {}))

    def forward(self, labeled, unlabeled, epoch):
        device = next(self.student.parameters()).device
        x = labeled["image"].to(device)
        y = labeled["label"].to(device)
        weak = unlabeled["image"]
        strong = torch.stack([self.strong(sample) for sample in weak])
        teacher, pseudo, valid = self.pseudo(weak.to(device))
        supervised = self.sup_loss(self.student(x), y)
        outputs = self.student(strong.to(device))
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        consistency = probability_consistency_loss(logits, teacher)
        unsup = self.masked(logits, pseudo, valid) + self.options["consistency_weight"] * consistency
        ramp = sigmoid_rampup(epoch, self.options["rampup_epochs"])
        return supervised + self.options["lambda_u"] * ramp * unsup


class BCPMethod(_TeacherMethod):
    def forward(self, labeled, unlabeled, epoch):
        device = next(self.student.parameters()).device
        x, y = labeled["image"].to(device), labeled["label"].to(device)
        u = unlabeled["image"].to(device)
        # Pair unequal final batches without dropping either stream's samples.
        n = max(len(x), len(u))
        idx = torch.arange(n, device=device)
        _, pseudo, valid = self.pseudo(u)
        mask = generate_cutmix_mask(y.shape[1:], self.options["cutmix_ratio_range"], device).bool()
        labeled_region = torch.cat([mask.expand(n, *mask.shape), (~mask).expand(n, *mask.shape)])
        li, ui = idx.repeat(2) % len(x), idx.repeat(2) % len(u)
        mixed = torch.where(labeled_region[:, None], x[li], u[ui])
        labels = torch.where(labeled_region, y[li], pseudo[ui])
        reliable = ~labeled_region & valid[ui]
        outputs = self.student(mixed)
        heads = [outputs[0], *outputs[1]] if isinstance(outputs, tuple) else [outputs]
        weights = self.weights[:len(heads)]
        alpha = self.options["unlabeled_alpha"] * sigmoid_rampup(epoch, self.options["rampup_epochs"])
        targets = torch.stack([labels, labeled_region, reliable], 1).float()
        loss = 0.
        for weight, logits in zip(weights, heads, strict=True):
            truth, known, accepted = F.interpolate(
                targets, size=logits.shape[2:], mode="nearest").unbind(1)
            loss += weight * (masked_pseudo_dice_ce_loss(logits, truth, known)
                              + alpha * self.masked(logits, truth, accepted))
        return loss / sum(weights)


def build_ssl_method(cfg, model, sup_loss_fn, device):
    methods = {"mt": MeanTeacherMethod, "bcp": BCPMethod}
    return methods[cfg["method"]](cfg, model, sup_loss_fn, device)
