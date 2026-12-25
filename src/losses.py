"""Batch foreground overlap and differentiable centerline supervision."""

import torch
from torch import nn
import torch.nn.functional as F


class BatchDiceLoss(nn.Module):
    def __init__(self, include_background=False, smooth=1e-5):
        super().__init__()
        self.start = 0 if include_background else 1
        self.smooth = smooth

    def forward(self, logits, target):
        pred = logits.float().softmax(1)[:, self.start:]
        truth = F.one_hot(target, logits.shape[1]).movedim(-1, 1)[:, self.start:].float()
        axes = (0, *range(2, logits.ndim))
        mass = truth.sum(axes)
        dice = (2 * (pred * truth).sum(axes) + self.smooth) / (
            pred.sum(axes) + mass + self.smooth)
        present = mass > 0
        return ((1 - dice) * present).sum() / present.sum().clamp_min(1)


def _erode(x):
    if x.ndim == 5:
        neg = -x
        h = F.max_pool3d(neg, (3, 1, 1), 1, (1, 0, 0))
        w = F.max_pool3d(neg, (1, 3, 1), 1, (0, 1, 0))
        d = F.max_pool3d(neg, (1, 1, 3), 1, (0, 0, 1))
        return -torch.maximum(torch.maximum(h, w), d)
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                         -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_skel(x, iterations=3):
    """Accumulate positive residuals of successive soft morphological openings."""
    pool = F.max_pool3d if x.ndim == 5 else F.max_pool2d
    skeleton = torch.zeros_like(x)
    for _ in range(iterations + 1):
        eroded = _erode(x)
        delta = F.relu(x - pool(eroded, 3, 1, 1))
        skeleton = skeleton + delta * (1 - skeleton)
        x = eroded
    return skeleton


class SoftclDiceLoss(nn.Module):
    def __init__(self, iterations=3, smooth=1e-5, target_classes=(1,)):
        super().__init__()
        self.iterations, self.smooth = iterations, smooth
        self.classes = list(target_classes)

    def forward(self, logits, target):
        pred = logits.float().softmax(1)[:, self.classes]
        truth = torch.stack([target == c for c in self.classes], 1).float()
        axes = (0, *range(2, logits.ndim))

        def coverage(mask, other):
            skel = soft_skel(mask, self.iterations)
            return ((skel * other).sum(axes) + self.smooth) / (skel.sum(axes) + self.smooth)

        precision, recall = coverage(pred, truth), coverage(truth, pred)
        score = 2 * precision * recall / (precision + recall).clamp_min(self.smooth)
        present = truth.sum(axes) > 0
        return ((1 - score) * present).sum() / present.sum().clamp_min(1)


class BatchDiceCELoss(nn.Module):
    def __init__(self, dice_weight=1., ce_weight=1.):
        super().__init__()
        self.dice = BatchDiceLoss()
        self.ce = nn.CrossEntropyLoss()
        self.dice_weight, self.ce_weight = dice_weight, ce_weight

    def forward(self, logits, target):
        return (self.dice_weight * self.dice(logits, target)
                + self.ce_weight * self.ce(logits.float(), target))


class DiceCECLDiceLoss(BatchDiceCELoss):
    def __init__(self, dice_weight=1., ce_weight=1., cldice_weight=.2):
        super().__init__(dice_weight, ce_weight)
        self.cldice = SoftclDiceLoss()
        self.weight = cldice_weight

    def forward(self, logits, target):
        loss = super().forward(logits, target)
        return loss + self.weight * self.cldice(logits, target) if self.weight else loss


class DeepSupervisionWrapper(nn.Module):
    def __init__(self, base_loss, weights=(1., .5, .25)):
        super().__init__()
        self.base_loss, self.weights = base_loss, weights
        if not weights or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Invalid deep supervision weights")

    def forward(self, outputs, target):
        if torch.is_tensor(outputs):
            return self.base_loss(outputs, target)
        main, aux = outputs
        if len(aux) + 1 != len(self.weights):
            raise ValueError("Expected one weight per head")
        loss = self.weights[0] * self.base_loss(main, target)
        for weight, logits in zip(self.weights[1:], aux):
            labels = F.interpolate(target[:, None].float(), size=logits.shape[2:],
                                   mode="nearest")[:, 0].long()
            loss = loss + weight * self.base_loss(logits, labels)
        return loss / sum(self.weights)


DeepSupervisionLoss = DeepSupervisionWrapper


def build_supervised_loss(cfg):
    options = dict(cfg.get("loss", cfg))
    weights = options.pop("deep_supervision_weights", (1., .5, .25))
    return DeepSupervisionWrapper(DiceCECLDiceLoss(**options), weights)
