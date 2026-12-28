"""Semi-supervised segmentation objectives for axial and volumetric patches."""

from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .models import build_model
from .augment import (StrongIntensityAugmentation, StrongIntensityAugmentation3D,
                      apply_boundary_uncertainty_augmentation)
from .losses import (class_balanced_pseudo_dice_ce_loss, masked_pseudo_dice_ce_loss,
                     probability_consistency_loss, sigmoid_rampup, topological_consistency_loss)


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


class _SSLMethod(nn.Module):
    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__()
        self.options = cfg["ssl"]
        self.student = model.to(device)
        self.sup_loss = sup_loss_fn
        self.weights = cfg.get("loss", {}).get("deep_supervision_weights", [1., .5, .25])

    def inputs(self, labeled, unlabeled):
        device = next(self.student.parameters()).device
        return (labeled["image"].to(device), labeled["label"].to(device),
                unlabeled["image"].to(device))

    def weight(self, epoch):
        return self.options["lambda_u"] * sigmoid_rampup(epoch, self.options["rampup_epochs"])


class _TeacherMethod(_SSLMethod):
    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__(cfg, model, sup_loss_fn, device)
        self.ema = EMAModel(self.student, self.options["ema_decay"])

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


def _main(outputs):
    return outputs[0] if isinstance(outputs, tuple) else outputs


class UAMTMethod(_TeacherMethod):
    """Gate full-resolution consistency by entropy of the mean stochastic prediction."""

    @torch.no_grad()
    def mc_prediction(self, images):
        teacher = self.ema.teacher.eval()
        passes = self.options["mc_passes"]
        if passes < 1:
            raise ValueError("mc_passes must be positive")
        for layer in teacher.modules():
            if isinstance(layer, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                layer.train()
        try:
            total = 0
            for _ in range(passes):
                total = total + teacher(images).float().softmax(1)
            mean = total / passes
        finally:
            teacher.eval()
        entropy = -(mean * (mean + 1e-8).log()).sum(1) / math.log(mean.shape[1])
        return mean, entropy

    def forward(self, labeled, unlabeled, epoch):
        x, y, u = self.inputs(labeled, unlabeled)
        mean, entropy = self.mc_prediction(u)
        start = self.options["uncertainty_threshold_start"]
        end = self.options["uncertainty_threshold_end"]
        ramp = sigmoid_rampup(epoch, self.options["rampup_epochs"])
        valid = entropy < start + (end - start) * ramp
        supervised = self.sup_loss(self.student(x), y)
        prob = _main(self.student(u)).float().softmax(1)
        error = (prob - mean).square().mean(1)
        consistency = (error * valid).sum() / valid.sum().clamp_min(1)
        return supervised + self.weight(epoch) * consistency


class CPSMethod(_SSLMethod):
    """Two independently initialized networks exchange detached hard labels."""

    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__(cfg, model, sup_loss_fn, device)
        # Initialize on CPU without disturbing the primary model's RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.get("seed", 42) + 1)
            self.model_b = build_model(cfg).to(device)

    @property
    def model_a(self):
        return self.student

    def forward(self, labeled, unlabeled, epoch):
        x, y, u = self.inputs(labeled, unlabeled)
        supervised = self.sup_loss(self.model_a(x), y) + self.sup_loss(self.model_b(x), y)
        a, b = _main(self.model_a(u)), _main(self.model_b(u))
        valid = torch.ones_like(a[:, 0], dtype=torch.bool)

        def cross(logits, other):
            return masked_pseudo_dice_ce_loss(logits, other.detach().argmax(1), valid,
                                              self.options["pseudo_dice_weight"],
                                              self.options["pseudo_ce_weight"])

        return supervised + self.weight(epoch) * (cross(a, b) + cross(b, a))


class MCNetMethod(_SSLMethod):
    """Two decoder branches exchange temperature-sharpened soft targets."""

    def forward(self, labeled, unlabeled, epoch):
        x, y, u = self.inputs(labeled, unlabeled)
        first, second = self.student(x)
        supervised = .5 * (self.sup_loss(first, y) + self.sup_loss(second, y))
        a, b = (_main(branch).float() for branch in self.student(u))
        temperature = self.options["temperature"]
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        def mutual(logits, other):
            # softmax(logits / T) equals normalized softmax(logits) ** (1/T).
            target = (other.detach() / temperature).softmax(1)
            return F.mse_loss(logits.softmax(1), target)

        return supervised + self.weight(epoch) * .5 * (mutual(a, b) + mutual(b, a))


class URPCMethod(_SSLMethod):
    """Uncertainty-rectified agreement across three deep-supervision scales."""

    def forward(self, labeled, unlabeled, epoch):
        x, y, u = self.inputs(labeled, unlabeled)
        supervised = self.sup_loss(self.student(x), y)
        main, aux = self.student(u)
        mode = "trilinear" if main.ndim == 5 else "bilinear"
        probs = [main.float().softmax(1)]
        for logits in aux:
            probs.append(F.interpolate(logits.float(), size=main.shape[2:], mode=mode,
                                       align_corners=False).softmax(1))
        avg = sum(probs) / len(probs)
        eps = self.options["eps"]
        log_avg = avg.clamp_min(eps).log()
        consistency = 0
        for p in probs:
            kl = (p * (p.clamp_min(eps).log() - log_avg)).sum(1).clamp_min(0)
            mse = (p - avg).square().mean(1)
            consistency = consistency + (torch.exp(-kl) * mse + kl).mean()
        return supervised + self.weight(epoch) * consistency / len(probs)


class TasselV2Method(MeanTeacherMethod):
    """Mean Teacher with four independently switchable extensions."""

    def __init__(self, cfg, model, sup_loss_fn, device):
        super().__init__(cfg, model, sup_loss_fn, device)
        classes = cfg["model"]["num_classes"]
        self.register_buffer("tau_g", torch.zeros((), device=device))
        self.register_buffer("p_c", torch.zeros(classes, device=device))
        self.diagnostics = {}

    @torch.no_grad()
    def update_thresholds(self, probabilities):
        """EMA of mean maximum confidence and class marginals, initialized on first use."""
        opt = self.options
        if not opt["use_class_adaptive_threshold"]:
            return torch.full_like(self.p_c, opt["fixed_threshold"])
        axes = (0, *range(2, probabilities.ndim))
        # A valid batch always has positive mean maximum probability.
        rate = torch.where(self.tau_g == 0, 1., 1. - opt["thresh_ema"])
        self.tau_g.lerp_(probabilities.amax(1).mean(), rate)
        self.p_c.lerp_(probabilities.mean(axes), rate)
        return (self.tau_g * self.p_c / self.p_c.max().clamp_min(1e-8)).clamp(
            opt["thresh_min"], opt["thresh_max"])

    def masked(self, logits, labels, mask):
        if not self.options["use_class_balanced_pseudo"]:
            return super().masked(logits, labels, mask)
        return class_balanced_pseudo_dice_ce_loss(
            logits, labels, mask, bg_weight=self.options.get("bg_pseudo_weight"),
            dice_weight=self.options["pseudo_dice_weight"], ce_weight=self.options["pseudo_ce_weight"],
            class_weights=self.options.get("pseudo_class_weights"))

    def _paste_loss(self, x, y, strong, pseudo, reliable):
        """Exchange a reliable subregion both ways. Score only the two pasted regions."""
        n = min(len(x), len(strong))
        box = generate_cutmix_mask(y.shape[1:], self.options["cutmix_ratio_range"], x.device)
        selected = reliable[:n] & box.bool()
        if not selected.any():
            return x.new_zeros(())
        into_l = torch.where(selected[:, None], strong[:n], x[:n])
        into_u = torch.where(selected[:, None], x[:n], strong[:n])
        logits = _main(self.student(torch.cat([into_l, into_u])))
        pseudo_loss = self.masked(logits[:n], pseudo[:n], selected)
        known_loss = masked_pseudo_dice_ce_loss(logits[n:], y[:n], selected)
        return .5 * (pseudo_loss + known_loss)

    def forward(self, labeled, unlabeled, epoch):
        opt = self.options
        x, y, weak = self.inputs(labeled, unlabeled)
        teacher = self.ema(weak)
        probabilities = teacher.float().softmax(1)
        confidence, pseudo = probabilities.max(1)
        thresholds = self.update_thresholds(probabilities)
        valid = confidence >= thresholds[pseudo]
        self.diagnostics = {f"thr_c{c}": t for c, t in enumerate(thresholds)}
        for c in (1, 2):
            predicted = pseudo == c
            self.diagnostics[f"cov_c{c}"] = (valid & predicted).sum() / predicted.sum().clamp_min(1)

        strong = torch.stack([self.strong(sample) for sample in unlabeled["image"]]).to(x.device)
        if opt["use_targeted_aug"]:
            strong = apply_boundary_uncertainty_augmentation(
                strong, pseudo, confidence, opt["boundary_radius"], opt["boundary_emphasis"],
                opt["target_noise_std"], opt["target_intensity_scale"])
        supervised = self.sup_loss(self.student(x), y)
        logits = _main(self.student(strong))
        unsup = self.masked(logits, pseudo, valid)
        unsup = unsup + opt["consistency_weight"] * probability_consistency_loss(logits, teacher)
        if opt["use_targeted_aug"] and opt["use_confident_copypaste"]:
            if torch.rand(()).item() < opt["copypaste_prob"]:
                unsup = unsup + self._paste_loss(x, y, strong, pseudo, valid)
        if opt["use_topo_consistency"]:
            unsup = unsup + opt["topo_weight"] * topological_consistency_loss(logits, teacher)
        return supervised + self.weight(epoch) * unsup


SSL_METHODS = {"tassel_v2": TasselV2Method, "mt": MeanTeacherMethod, "bcp": BCPMethod, "uamt": UAMTMethod,
               "cps": CPSMethod, "mcnet": MCNetMethod, "urpc": URPCMethod}


def build_ssl_method(cfg, model, sup_loss_fn, device):
    name = cfg["method"]
    if (name == "mcnet") != getattr(model, "multi_decoder", False):
        raise ValueError("Only MC-Net requires model.multi_decoder=true")
    if name == "urpc" and not model.deep_supervision:
        raise ValueError("URPC requires deep supervision")
    return SSL_METHODS[name](cfg, model, sup_loss_fn, device)
