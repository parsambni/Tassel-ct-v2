"""Supervised patch training and foreground-only checkpoint selection."""

import csv
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_


def foreground_dice_counts(prediction, target):
    """Pool overlap per class only over patches containing that target class."""
    result = []
    for c in (1, 2):
        truth = target == c
        pred = (prediction == c) & truth.any(dim=(1, 2), keepdim=True)
        result.append(torch.stack([2 * (pred & truth).sum(), pred.sum() + truth.sum()]))
    return torch.stack(result)


class SupervisedEngine:
    def __init__(self, model, criterion, cfg, device, output_dir):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.cfg = cfg
        train = cfg["train"]
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.epochs = train["epochs"]
        self.clip = train["grad_clip_norm"]
        self.amp = self.device.type == "cuda" and train["use_amp"]
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        if train["optimizer"] != "adamw":
            raise ValueError("Expected adamw")
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=train["lr"],
                                           weight_decay=train["weight_decay"])
        if train["scheduler"] == "poly":
            self.scheduler = torch.optim.lr_scheduler.PolynomialLR(
                self.optimizer, total_iters=self.epochs, power=.9)
        elif train["scheduler"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs)
        else:
            raise ValueError("Expected poly or cosine")

    def _epoch(self, loader, training):
        self.model.train(training)
        total = torch.zeros((), device=self.device)
        counts = torch.zeros((2, 2), device=self.device, dtype=torch.long)
        n = 0
        for batch in loader:
            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.amp.autocast("cuda", enabled=self.amp):
                    outputs = self.model(x)
                    loss = self.criterion(outputs, y)
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    clip_grad_norm_(self.model.parameters(), self.clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    counts += foreground_dice_counts(outputs.argmax(1), y)
            total += loss.detach() * len(x)
            n += len(x)
        if not n or not total.isfinite():
            raise ValueError("Empty epoch or nonfinite loss")
        return total.item() / n, counts.tolist()

    def _save(self, name, epoch, best, row):
        tmp = self.output / (name + ".tmp")
        torch.save(dict(epoch=epoch, model=self.model.state_dict(), config=self.cfg,
                        optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                        scaler=self.scaler.state_dict(), best=best, metrics=row), tmp)
        tmp.replace(self.output / name)

    def fit(self, train_loader, val_loader):
        best = -float("inf")
        with (self.output / "metrics.csv").open("x", newline="", encoding="utf-8") as log:
            for epoch in range(1, self.epochs + 1):
                lr = self.optimizer.param_groups[0]["lr"]
                train_loss, _ = self._epoch(train_loader, True)
                val_loss, counts = self._epoch(val_loader, False)
                scores = [a / b if b else None for a, b in counts]
                present = [s for s in scores if s is not None]
                mean = sum(present) / len(present) if present else None
                row = dict(epoch=epoch, lr=lr, train_loss=train_loss, val_loss=val_loss,
                           val_dice_c1=scores[0], val_dice_c2=scores[1], val_dice_mean=mean)
                if epoch == 1:
                    writer = csv.DictWriter(log, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                self.scheduler.step()
                if mean is not None and mean > best:
                    best = mean
                    self._save("best.pt", epoch, best, row)
                self._save("last.pt", epoch, best, row)
                print(" ".join(f"{k}={v:.6g}" if v is not None else f"{k}=NA"
                               for k, v in row.items()), flush=True)
