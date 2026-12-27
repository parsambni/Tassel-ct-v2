"""Supervised and semi-supervised patch training and foreground-only checkpoint selection."""

import csv
from itertools import islice, product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


def foreground_dice_counts(prediction, target):
    """Pool overlap per class only over patches containing that target class."""
    result = []
    for c in (1, 2):
        truth = target == c
        pred = (prediction == c) & truth.any(dim=tuple(range(1, truth.ndim)), keepdim=True)
        result.append(torch.stack([2 * (pred & truth).sum(), pred.sum() + truth.sum()]))
    return torch.stack(result)


def _repeat_batches(loader):
    """Restart the sampler on exhaustion without retaining any previous batches."""
    while True:
        batches = iter(loader)
        first = next(batches, None)
        if first is None:
            raise ValueError("Cannot cycle an empty training loader")
        yield first
        del first
        yield from batches


class SupervisedEngine:
    def __init__(self, model, criterion, cfg, device, output_dir, *, secondary=None, steps_per_epoch: int | None = None):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.cfg = cfg
        train = cfg["train"]
        if steps_per_epoch is not None:
            train["steps_per_epoch"] = steps_per_epoch
        self.steps_per_epoch = train.get("steps_per_epoch")
        if self.steps_per_epoch is not None and (
                type(self.steps_per_epoch) is not int or self.steps_per_epoch < 1):
            raise ValueError("steps_per_epoch must be a positive integer or None")
        self.steps = 0
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.epochs = train["epochs"]
        self.epoch = 0
        self.best_score = -float("inf")
        self.history = []
        self.clip = train["grad_clip_norm"]
        self.amp = self.device.type == "cuda" and train["use_amp"]
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        if train["optimizer"] != "adamw":
            raise ValueError("Expected adamw")
        self.trainable = list(self.model.parameters())
        if secondary is not None:
            self.trainable.extend(secondary.parameters())
        self.optimizer = torch.optim.AdamW(self.trainable, lr=train["lr"],
                                           weight_decay=train["weight_decay"])
        self.optimizer.register_step_post_hook(self._count_step)
        if train["scheduler"] == "poly":
            self.scheduler = torch.optim.lr_scheduler.PolynomialLR(
                self.optimizer, total_iters=self.epochs, power=.9)
        elif train["scheduler"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs)
        else:
            raise ValueError("Expected poly or cosine")

    def _training_loss(self, batch):
        logits = self.model(batch["image"].to(self.device))
        target = batch["label"].to(self.device)
        if getattr(self.model, "multi_decoder", False):
            return .5 * sum(self.criterion(branch, target) for branch in logits)
        return self.criterion(logits, target)

    def _count_step(self, optimizer, args, kwargs):
        # GradScaler skips optimizer.step on overflow.
        self.steps += 1

    def _training_batches(self, loader):
        if self.steps_per_epoch is None:
            yield from loader
            return
        batches = _repeat_batches(loader)
        while self.steps < self.steps_per_epoch:
            yield next(batches)

    def _validation_model(self):
        return self.model

    def _epoch(self, loader, training):
        self.model.train(training)
        total = torch.zeros((), device=self.device)
        counts = torch.zeros((2, 2), device=self.device, dtype=torch.long)
        n = 0
        if training:
            self.steps = 0
            skipped = 0
        batches = self._training_batches(loader) if training else loader
        for batch in batches:
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.amp.autocast("cuda", enabled=self.amp):
                    if training:
                        loss = self._training_loss(batch)
                    else:
                        y = batch["label"].to(self.device)
                        outputs = self._validation_model()(batch["image"].to(self.device))
                        loss = self.criterion(outputs, y)
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    clip_grad_norm_(self.trainable, self.clip)
                    previous_steps = self.steps
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.steps_per_epoch is not None and self.steps == previous_steps:
                        skipped += 1
                        if skipped >= 32 or not loss.isfinite():
                            raise FloatingPointError("Unable to complete optimizer step under AMP")
                        continue
                    skipped = 0
                else:
                    counts += foreground_dice_counts(outputs.argmax(1), y)
            size = len(batch["image"])
            total += loss.detach() * size
            n += size
        if not n or not total.isfinite():
            raise ValueError("Empty epoch or nonfinite loss")
        return total.item() / n, counts.tolist()

    def load_checkpoint(self, checkpoint_path):
        """Restore completed epochs, including the post-step scheduler and CSV rows."""
        path = Path(checkpoint_path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        previous = state["config"]
        for key in ("train_ids", "val_ids", "unlabeled_ids", "method"):
            if previous.get(key) != self.cfg.get(key):
                raise ValueError(f"Cannot resume with different {key}")
        if previous["train"]["scheduler"] != self.cfg["train"]["scheduler"]:
            raise ValueError("Cannot change scheduler type when resuming")
        self.epoch = state["epoch"]
        if self.epoch > self.epochs:
            raise ValueError("Epoch budget is earlier than checkpoint")
        self._restore_models(state)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.amp and state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.best_score = state["best"]
        train = self.cfg["train"]
        # Extending a finished run must not inherit its terminal zero learning rate.
        if any(train[k] != previous["train"][k] for k in ("epochs", "lr")):
            import math

            progress = self.epoch / self.epochs
            if train["scheduler"] == "poly":
                self.scheduler.total_iters = self.epochs
                factor = (1 - progress) ** self.scheduler.power
            else:
                self.scheduler.T_max = self.epochs
                factor = (1 + math.cos(math.pi * progress)) / 2
            self.scheduler.base_lrs = [train["lr"]]
            self.optimizer.param_groups[0].update(initial_lr=train["lr"], lr=train["lr"] * factor)
            self.scheduler._last_lr = [train["lr"] * factor]

        # New checkpoints carry their own history. Older runs use the adjacent CSV.
        rows = state.get("history", [])
        source = path.with_name("metrics.csv")
        if not rows and source.exists():
            with source.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        by_epoch = {int(r["epoch"]): r for r in rows if 0 < int(r["epoch"]) <= self.epoch}
        by_epoch[self.epoch] = state["metrics"]
        self.history = [by_epoch[i] for i in sorted(by_epoch)]
        # Pre-budget checkpoints do not contain measured step counts.
        for row in self.history:
            row.setdefault("steps", None)
        tmp = self.output / "metrics.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as log:
            writer = csv.DictWriter(log, fieldnames=list(state["metrics"]))
            writer.writeheader()
            writer.writerows(self.history)
        tmp.replace(self.output / "metrics.csv")
        return self.epoch

    def _restore_models(self, state):
        self.model.load_state_dict(state["model"])

    def _model_state(self):
        return {"model": self.model.state_dict()}

    def _save(self, name, row):
        tmp = self.output / (name + ".tmp")
        torch.save(dict(epoch=self.epoch, **self._model_state(), config=self.cfg,
                        optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                        scaler=self.scaler.state_dict(), best=self.best_score, metrics=row,
                        history=self.history), tmp)
        tmp.replace(self.output / name)

    def fit(self, train_loader, val_loader):
        mode = "a" if self.epoch else "x"
        with (self.output / "metrics.csv").open(mode, newline="", encoding="utf-8") as log:
            for epoch in range(self.epoch + 1, self.epochs + 1):
                started = perf_counter()
                # Epoch-specific streams avoid replaying epoch one on a restart.
                seed = self.cfg.get("seed", 42) + epoch - 1
                torch.manual_seed(seed)
                dataset = train_loader.dataset
                if hasattr(dataset, "rng"):
                    dataset.rng = np.random.default_rng(seed)
                    if getattr(getattr(dataset, "transform", None), "rng", None) is not None:
                        dataset.transform.rng = np.random.default_rng(seed)
                lr = self.optimizer.param_groups[0]["lr"]
                self.diagnostic_sums = {}
                self.diagnostic_steps = 0
                train_loss, _ = self._epoch(train_loader, True)
                val_loss, counts = self._epoch(val_loader, False)
                scores = [a / b if b else None for a, b in counts]
                present = [s for s in scores if s is not None]
                mean = sum(present) / len(present) if present else None
                row = dict(epoch=epoch, lr=lr, train_loss=train_loss, val_loss=val_loss,
                           val_dice_c1=scores[0], val_dice_c2=scores[1], val_dice_mean=mean)
                row.update({key: (value / self.diagnostic_steps).item()
                            for key, value in self.diagnostic_sums.items()})
                row["steps"] = self.steps
                writer = csv.DictWriter(log, fieldnames=list(row))
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                self.scheduler.step()
                self.epoch = epoch
                self.history.append(row)
                if mean is not None and mean > self.best_score:
                    self.best_score = mean
                    self._save("best.pt", row)
                self._save("last.pt", row)
                print(" ".join(f"{k}={v:.6g}" if v is not None else f"{k}=NA"
                               for k, v in row.items()),
                      f"epoch_sec={perf_counter() - started:.3f}", flush=True)


class SSLEngine(SupervisedEngine):
    """Pair independent training streams for a fixed budget or one pass over the longer stream."""

    def __init__(self, model, criterion, cfg, device, output_dir, unlabeled_loader, *,
                 steps_per_epoch: int | None = None):
        from .methods import build_ssl_method

        self.unlabeled_loader = unlabeled_loader
        self.method = build_ssl_method(cfg, model, criterion, device)
        self.secondary = getattr(self.method, "model_b", None)
        self.ema = getattr(self.method, "ema", None)
        super().__init__(model, criterion, cfg, device, output_dir, secondary=self.secondary,
                         steps_per_epoch=steps_per_epoch)
        # GradScaler skips optimizer.step on overflow, so this hook also skips EMA.
        if self.ema is not None:
            self.optimizer.register_step_post_hook(self._update_teacher)

    def _update_teacher(self, optimizer, args, kwargs):
        self.method.ema.update(self.model)

    def _validation_model(self):
        if self.ema is not None and self.cfg["ssl"].get("eval_teacher", True):
            return self.ema
        return self.model

    def _training_batches(self, loader):
        if self.secondary is not None:
            self.secondary.train()
        other = self.unlabeled_loader
        if not len(loader) or not len(other):
            raise ValueError("SSL requires both labeled and unlabeled batches")
        seed = self.cfg.get("seed", 42) + self.epoch
        if hasattr(other.dataset, "rng"):
            other.dataset.rng = np.random.default_rng(seed + 10000)
        if getattr(other.dataset, "transform", None) is not None:
            other.dataset.transform.rng = np.random.default_rng(seed + 20000)
        if hasattr(self.method, "strong"):
            self.method.strong.rng = np.random.default_rng(seed + 30000)

        unlabeled = _repeat_batches(other)
        if self.steps_per_epoch is None:
            labeled = islice(_repeat_batches(loader), max(len(loader), len(other)))
        else:
            labeled = super()._training_batches(loader)
        for batch in labeled:
            yield {**batch, "unlabeled_image": next(unlabeled)["image"]}

    def _training_loss(self, batch):
        loss = self.method(batch, {"image": batch["unlabeled_image"]}, self.epoch)
        for key, value in getattr(self.method, "diagnostics", {}).items():
            self.diagnostic_sums[key] = self.diagnostic_sums.get(key, 0.) + value.detach()
        self.diagnostic_steps += 1
        return loss

    def _model_state(self):
        student = self.model.state_dict()
        state = dict(model=student, model_state_dict=student)
        # Only method-local buffers: student and teacher have separate checkpoint keys.
        buffers = dict(self.method.named_buffers(recurse=False))
        if buffers:
            state["method_state_dict"] = buffers
        if self.ema is not None:
            state.update(teacher_state_dict=self.ema.teacher.state_dict(), ema_step=self.ema.step)
        if self.secondary is not None:
            state["model_b_state_dict"] = self.secondary.state_dict()
        return state

    def _restore_models(self, state):
        self.model.load_state_dict(state["model_state_dict"])
        for key, buffer in self.method.named_buffers(recurse=False):
            buffer.copy_(state["method_state_dict"][key])
        if self.ema is not None:
            self.ema.teacher.load_state_dict(state["teacher_state_dict"])
            self.ema.step = state["ema_step"]
        if self.secondary is not None:
            self.secondary.load_state_dict(state["model_b_state_dict"])


def _window_starts(length, width, overlap):
    step = max(1, round(width * (1 - overlap)))
    return [*range(0, length - width, step), length - width]


def _flip_views(mode, enabled, spatial_dims):
    """Width is axis 3 for both BCHW and BCHWD tensors."""
    if mode is None:
        mode = "all" if enabled else "none"
    if mode not in ("none", "lr", "all"):
        raise ValueError("Expected TTA mode none, lr or all")
    if mode == "lr":
        return [(), (3,)]
    views = [()]
    if mode == "all":
        for axis in range(2, 2 + spatial_dims):
            views += [dims + (axis,) for dims in views]
    return views


@torch.inference_mode()
def sliding_window_predict_volume(model, image_vol, patch_size=(256, 256), slice_context=5,
                                  overlap=.5, num_classes=3, batch_size=8, device="cpu",
                                  use_amp=False, tta_flips=False, gaussian_sigma_scale=.125,
                                  return_probs=True, tta_mode=None):
    """Blend axial probabilities. Return HWD labels and optional float32 CHWD probabilities."""
    if not 0 <= overlap < 1 or gaussian_sigma_scale <= 0 or batch_size < 1:
        raise ValueError("Invalid overlap, sigma or batch size")
    if slice_context < 1 or slice_context % 2 != 1 or min(patch_size) < 1:
        raise ValueError("Expected positive patch sizes and odd slice context")
    h, w, depth = image_vol.shape
    ph, pw = patch_size
    height, width = max(h, ph), max(w, pw)
    top, left = (height - h) // 2, (width - w) // 2
    tiles = [(i, j) for i in _window_starts(height, ph, overlap)
             for j in _window_starts(width, pw, overlap)]
    y, x = np.ogrid[:ph, :pw]
    radius = ((y - (ph - 1) / 2) / ph)**2 + ((x - (pw - 1) / 2) / pw)**2
    weight = np.exp(-radius / (2 * gaussian_sigma_scale**2)).clip(min=1e-6).astype(np.float32)
    norm = np.zeros((height, width), np.float32)
    for i, j in tiles:
        norm[i:i+ph, j:j+pw] += weight
    device = torch.device(device)
    flips = _flip_views(tta_mode, tta_flips, 2)
    pred = np.empty((h, w, depth), dtype=np.uint8)
    probs = np.empty((num_classes, h, w, depth), np.float32) if return_probs else None
    context = np.arange(slice_context) - slice_context // 2
    training = model.training
    model.eval()
    try:
        for z in range(depth):
            indices = np.clip(z + context, 0, depth - 1)
            stack = np.stack([image_vol[:, :, k] for k in indices])
            if height != h or width != w:
                stack = np.pad(stack, ((0, 0), (top, height-h-top), (left, width-w-left)),
                               mode="edge")
            blended = np.zeros((num_classes, height, width), np.float32)
            for offset in range(0, len(tiles), batch_size):
                chunk = tiles[offset:offset + batch_size]
                patches = np.stack([stack[:, i:i+ph, j:j+pw] for i, j in chunk])
                batch = torch.as_tensor(patches, device=device, dtype=torch.float32)
                total = 0
                for dims in flips:
                    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                        logits = model(batch.flip(dims) if dims else batch)
                    scores = logits.float().softmax(1)
                    total = total + (scores.flip(dims) if dims else scores)
                for (i, j), scores in zip(chunk, (total / len(flips)).cpu().numpy()):
                    blended[:, i:i+ph, j:j+pw] += scores * weight
            blended /= norm
            cropped = blended[:, top:top+h, left:left+w]
            if not np.isfinite(cropped).all():
                raise ValueError(f"Nonfinite predictions at slice {z}")
            pred[:, :, z] = cropped.argmax(0)
            if return_probs:
                probs[:, :, :, z] = cropped
    finally:
        model.train(training)
    return pred, probs


@torch.inference_mode()
def sliding_window_predict_volume_3d(model, image_vol, patch_size=(128, 128, 48),
                                     overlap=.5, num_classes=3, batch_size=1, device="cpu",
                                     use_amp=False, tta_flips=False, gaussian_sigma_scale=.125,
                                     return_probs=True, tta_mode=None):
    """Blend Gaussian-weighted CHWD probabilities on a padded HWD grid."""
    if (len(patch_size) != 3 or min(patch_size) < 1 or image_vol.ndim != 3
            or min(image_vol.shape) < 1 or batch_size < 1 or not 0 <= overlap < 1
            or gaussian_sigma_scale <= 0):
        raise ValueError("Invalid 3D input or sliding-window parameters")
    device = torch.device(device)
    padding = []
    weight = np.ones(patch_size, dtype=np.float32)
    for axis, (n, p) in enumerate(zip(image_vol.shape, patch_size)):
        gap = max(0, p - n)
        padding.append((gap // 2, gap - gap // 2))
        x = (np.arange(p) - (p - 1) / 2) / (p * gaussian_sigma_scale)
        shape = [1, 1, 1]
        shape[axis] = p
        weight *= np.exp(-.5 * x**2).reshape(shape)
    np.maximum(weight, 1e-6, out=weight)
    image = np.pad(image_vol, padding, mode="edge") if any(a+b for a, b in padding) else image_vol
    starts = [_window_starts(n, p, overlap) for n, p in zip(image.shape, patch_size)]
    boxes = [tuple(slice(i, i + p) for i, p in zip(start, patch_size))
             for start in product(*starts)]
    norm = np.zeros(image.shape, dtype=np.float32)
    scores = np.zeros((num_classes, *image.shape), dtype=np.float32)
    flips = _flip_views(tta_mode, tta_flips, 3)
    training = model.training
    model.eval()
    try:
        for offset in range(0, len(boxes), batch_size):
            chunk = boxes[offset:offset + batch_size]
            patches = np.stack([image[box] for box in chunk])[:, None]
            batch = torch.as_tensor(patches, dtype=torch.float32, device=device)
            total = 0
            for dims in flips:
                with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                    logits = model(batch.flip(dims) if dims else batch)
                prob = logits.float().softmax(1)
                total = total + (prob.flip(dims) if dims else prob)
            for box, prob in zip(chunk, (total / len(flips)).cpu().numpy()):
                scores[(slice(None), *box)] += prob * weight
                norm[box] += weight
    finally:
        model.train(training)
    scores /= norm
    crop = tuple(slice(a, a+n) for (a, _), n in zip(padding, image_vol.shape))
    scores = scores[(slice(None), *crop)]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite volume predictions")
    return scores.argmax(0).astype(np.uint8), scores if return_probs else None
