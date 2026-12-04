"""Minimal Colab-only experiment: pretrained ResNet18 U-Net on Oxford-IIIT Pet.

Reuses the validated acquisition, atomic I/O and Experiment checkpoint manager.
Importing this module performs no acquisition or experiment execution.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from .config import config_hash
from .data import acquire, read_split, validate
from .device import seed_everything, select_device
from .experiments import Experiment
from .io import digest, write_json


def object_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_colab() -> None:
    """Experiments run in Colab; local syntax/unit checks need no runtime access."""
    import importlib.util
    if importlib.util.find_spec("google") is None or importlib.util.find_spec("google.colab") is None:
        raise RuntimeError("Run acquisition/training in Google Colab. Local use is limited to software checks.")


def deterministic_splits(trainval: list, test: list, seed: int = 42, validation_fraction: float = .2) -> dict:
    """Breed-stratified seeded split; official test IDs are copied without changes."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie in (0,1)")
    strata: dict[int, list[str]] = {}
    ids = [row[0] for row in trainval] + [row[0] for row in test]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate identity or official split overlap")
    for name, category, *_ in trainval:
        strata.setdefault(category, []).append(name)
    train, validation = [], []
    for category, names in sorted(strata.items()):
        if len(names) < 2:
            raise ValueError(f"Breed {category} cannot be split independently")
        names.sort(key=lambda name: hashlib.sha256(f"{seed}|{name}".encode()).hexdigest())
        n = min(len(names) - 1, max(1, round(len(names) * validation_fraction)))
        validation.extend(names[:n])
        train.extend(names[n:])
    result = {"seed": seed, "validation_fraction": validation_fraction,
              "train": sorted(train), "validation": sorted(validation), "test": [row[0] for row in test],
              "test_policy": "membership reserved; no test dataset or test evaluation in this notebook"}
    result["fingerprint"] = object_hash(result)
    return result


def prepare_data(data_root: str | Path, persistent_root: str | Path, seed: int = 42) -> dict:
    require_colab()
    data_root, persistent_root = Path(data_root), Path(persistent_root)
    acquire(data_root)
    trainval, test = read_split(data_root, "trainval"), read_split(data_root, "test")
    # Only trainval pixels/boxes are decoded. Test archive contents remain uninspected.
    report = validate(data_root, sample_ids=[row[0] for row in trainval])
    report["scope"] = "all official trainval samples; test pixels and annotations not evaluated"
    write_json(persistent_root / "manifests" / "minimal-validation.json", report)
    if not report["valid"]:
        raise ValueError("Trainval validation failed; inspect minimal-validation.json before training")
    splits = deterministic_splits(trainval, test, seed)
    fingerprints = {name: {"image": digest(data_root / "images" / f"{name}.jpg"),
                           "mask": digest(data_root / "annotations/trimaps" / f"{name}.png")}
                    for name, *_ in trainval}
    # Fail visibly if byte-identical image copies cross training/validation.
    # Near-duplicate analysis is deferred; this minimal check makes no such claim.
    train_hashes = {fingerprints[name]["image"] for name in splits["train"]}
    overlap = [name for name in splits["validation"] if fingerprints[name]["image"] in train_hashes]
    write_json(persistent_root / "manifests" / "minimal-exact-duplicates.json",
               {"cross_train_validation": overlap, "near_duplicate_screening": "not implemented in minimal milestone",
                "test_images_inspected": False})
    if overlap:
        raise ValueError("Exact duplicates cross train/validation; inspect report and define a grouped split amendment")
    splits["dataset_fingerprint"] = object_hash(fingerprints)
    splits["trainval_checksums"] = fingerprints
    destination = persistent_root / "manifests" / f"minimal-splits-{splits['fingerprint'][:12]}.json"
    if destination.exists() and json.loads(destination.read_text()) != splits:
        raise ValueError("Saved split/data fingerprint changed; preserve existing evidence and investigate")
    write_json(destination, splits)
    write_json(persistent_root / "manifests" / "minimal-acquisition.json",
               json.loads((data_root / "acquisition.json").read_text()))
    return splits


def binary_target(trimap: np.ndarray) -> np.ndarray:
    """Oxford: 1=foreground, 2=background, 3=ambiguous (ignored=255)."""
    if not set(np.unique(trimap)).issubset({1, 2, 3}):
        raise ValueError("Unexpected trimap labels")
    return np.where(trimap == 3, 255, (trimap == 1).astype(np.int64)).astype(np.int64)


class PetForeground(Dataset):
    def __init__(self, root, ids, official_trainval, size=224):
        if not set(ids).issubset(set(official_trainval)):
            raise ValueError("This milestone only permits trainval images, never official test images")
        self.root, self.ids, self.size = Path(root), list(ids), size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        with Image.open(self.root / "images" / f"{name}.jpg") as image:
            x = np.asarray(image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        with Image.open(self.root / "annotations/trimaps" / f"{name}.png") as image:
            trimap = np.asarray(image.resize((self.size, self.size), Image.Resampling.NEAREST))
        return {"image": torch.from_numpy(x.copy()).permute(2, 0, 1),
                "target": torch.from_numpy(binary_target(trimap)), "id": name}


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU())


class ResNet18UNet(nn.Module):
    """ImageNet-pretrained ResNet18 encoder with four U-Net skip connections."""
    def __init__(self, pretrained=True):
        super().__init__()
        encoder = resnet18(weights=None)
        if pretrained:
            require_colab()
            encoder.load_state_dict(ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True, weights_only=True))
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4
        self.up3, self.up2, self.up1, self.up0 = conv_block(512 + 256, 256), conv_block(256 + 128, 128), conv_block(128 + 64, 64), conv_block(64 + 64, 32)
        self.final = nn.Sequential(conv_block(32, 16), nn.Conv2d(16, 2, 1))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image):
        x0 = self.stem((image - self.mean) / self.std)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        def up(value, skip, block):
            return block(torch.cat([F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        value = up(x4, x3, self.up3)
        value = up(value, x2, self.up2)
        value = up(value, x1, self.up1)
        value = up(value, x0, self.up0)
        return self.final(F.interpolate(value, size=image.shape[-2:], mode="bilinear", align_corners=False))


def foreground_scores(prediction, target):
    """Per-image foreground IoU/Dice. Ambiguous pixels excluded from both masks."""
    prediction, target = np.asarray(prediction, dtype=bool), np.asarray(target)
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("Expected matching 2D prediction and target")
    valid = target != 255
    if not valid.any():
        raise ValueError("All pixels are ambiguous")
    actual = target == 1
    intersection = int((prediction & actual & valid).sum())
    predicted = int((prediction & valid).sum())
    truth = int((actual & valid).sum())
    union = predicted + truth - intersection
    return {"iou": intersection / union if union else 1.,
            "dice": 2 * intersection / (predicted + truth) if predicted + truth else 1.}


@torch.no_grad()
def evaluate_validation(model, dataset, device, batch_size=8, amp=True):
    model.eval()
    scores = []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(batch["image"].to(device))
        predicted = logits.argmax(1).cpu().numpy()
        for name, prediction, target in zip(batch["id"], predicted, batch["target"].numpy()):
            scores.append({"id": name, **foreground_scores(prediction, target)})
    if not scores:
        raise ValueError("Empty validation split")
    return {"mean_foreground_iou": float(np.mean([s["iou"] for s in scores])),
            "mean_foreground_dice": float(np.mean([s["dice"] for s in scores])), "per_image": scores}


def train_colab(cfg: dict, splits: dict, run_id: str, max_batches_this_session: int = 0) -> dict:
    """Resume from optimizer-step boundaries; retains every published checkpoint.

    A disconnection replays only minibatches since the last checkpoint. All
    training occurs in Colab, including CPU fallback when explicitly selected.
    """
    require_colab()
    device = select_device(cfg["device"])
    seed_everything(cfg["seed"])
    if device.type == "cuda":
        # Bilinear decoder backward has no deterministic CUDA implementation
        # on some versions. Emit warnings instead of making the notebook fail.
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("CUDA determinism is warn-only for bilinear gradients; exact replay across hardware is not guaranteed.", flush=True)
    if cfg["dataset_fingerprint"] != splits["dataset_fingerprint"] or cfg["split_fingerprint"] != splits["fingerprint"]:
        raise ValueError("Training configuration and data/split identities disagree")
    if cfg["batch_size"] < 2 or cfg["epochs"] < 1 or cfg["checkpoint_every_batches"] < 1:
        raise ValueError("Require batch_size>=2, positive epochs and checkpoint interval")
    official = splits["train"] + splits["validation"]
    train_data = PetForeground(cfg["data_root"], splits["train"], official, cfg["image_size"])
    val_data = PetForeground(cfg["data_root"], splits["validation"], official, cfg["image_size"])
    with Experiment(cfg, run_id) as run:
        # Keep an orphan left between checkpoint publication and sidecar
        # publication, while allowing replay from the previous valid step.
        for orphan in run.path.glob("step-*.pt"):
            if not orphan.with_suffix(".json").exists():
                recovery = run.path / "recovery"
                recovery.mkdir(exist_ok=True)
                orphan.rename(recovery / f"{orphan.stem}-{time.time_ns()}.orphan.pt")
        # Reconstruct without downloading initialization again when resuming.
        model = ResNet18UNet(pretrained=not any(run.path.glob("step-*.pt"))).to(device)
        pretrained_file = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet18_Weights.IMAGENET1K_V1.url).name
        if pretrained_file.exists() and not (run.path / "pretrained.json").exists():
            write_json(run.path / "pretrained.json", {"weights": "ResNet18_Weights.IMAGENET1K_V1",
                       "url": ResNet18_Weights.IMAGENET1K_V1.url, "sha256": digest(pretrained_file),
                       "source_code": "torchvision 0.24.1; source BSD-3-Clause; weight/training-data terms may differ"})
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"] and device.type == "cuda")
        state = run.load_latest(model, optimizer=optimizer, scaler=scaler)
        if run.completed:
            return json.loads((run.path / "completed.json").read_text()) | {"reused": True}
        progress = state["extra"] if state else {"epoch": 0, "cursor": 0, "history": [], "epoch_loss_sum": 0.,
                  "epoch_batches": 0, "optimizer_updates": 0, "best_iou": -1., "best_step": None}
        step = state["step"] if state else 0
        session_batches = 0
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        initial_weight = model.final[-1].weight.detach().clone()
        def save():
            return run.save(step, model, optimizer=optimizer, scaler=scaler, extra=progress)
        while progress["epoch"] < cfg["epochs"]:
            epoch = progress["epoch"]
            generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
            order = torch.randperm(len(train_data), generator=generator).tolist()
            remaining = order[progress["cursor"]:]
            # A final singleton is valid at 224px but batchnorm can be fragile at tiny sizes.
            loader = DataLoader(train_data, batch_size=cfg["batch_size"], sampler=remaining,
                                num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                                generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
            model.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                inputs, target = batch["image"].to(device), batch["target"].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=cfg["mixed_precision"] and device.type == "cuda"):
                    loss = F.cross_entropy(model(inputs), target, ignore_index=255)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss; prior checkpoints preserved")
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                progress["optimizer_updates"] += int(scaler.get_scale() >= old_scale)
                step += 1
                session_batches += 1
                progress["cursor"] += len(batch["id"])
                progress["epoch_loss_sum"] += float(loss.detach())
                progress["epoch_batches"] += 1
                epoch_done = progress["cursor"] == len(train_data)
                pause = max_batches_this_session > 0 and session_batches >= max_batches_this_session
                if not epoch_done and (step % cfg["checkpoint_every_batches"] == 0 or pause):
                    save()
                if pause and not epoch_done:
                    return {"status": "paused", "epoch": epoch, "cursor": progress["cursor"], "step": step,
                            "run_id": run_id, "instruction": "Rerun the same training cell/config/run ID to resume"}
            metrics = evaluate_validation(model, val_data, device, cfg["batch_size"], cfg["mixed_precision"])
            row = {"epoch": epoch + 1, "train_cross_entropy": progress["epoch_loss_sum"] / progress["epoch_batches"],
                   "validation_iou": metrics["mean_foreground_iou"], "validation_dice": metrics["mean_foreground_dice"],
                   "batch_step": step, "optimizer_updates": progress["optimizer_updates"]}
            progress["history"].append(row)
            improved = row["validation_iou"] > progress["best_iou"]
            if improved:
                progress["best_iou"], progress["best_step"] = row["validation_iou"], step
            progress.update(epoch=epoch + 1, cursor=0, epoch_loss_sum=0., epoch_batches=0)
            checkpoint = save()
            # Checkpoint is authoritative; these summaries may be regenerated after reconnect.
            write_json(run.path / "learning-curve.json", progress["history"])
            write_json(run.path / f"validation-epoch-{epoch + 1:03d}.json", metrics)
            if improved:
                write_json(run.path / "best.json", {"checkpoint": checkpoint.name, "iou": progress["best_iou"]})
            print(json.dumps(row), flush=True)
            if max_batches_this_session > 0 and session_batches >= max_batches_this_session and progress["epoch"] < cfg["epochs"]:
                return {"status": "paused", "epoch": progress["epoch"], "step": step, "run_id": run_id}
        result = {"status": "complete", "run_id": run_id, "best_step": progress["best_step"],
                  "best_validation_iou": progress["best_iou"], "history": progress["history"],
                  "optimizer_updates": progress["optimizer_updates"], "source_commit": cfg["source_commit"],
                  "session_seconds": time.perf_counter() - start,
                  "decoder_changed_during_this_session": bool(not torch.equal(initial_weight, model.final[-1].weight)),
                  "peak_cuda_allocated_bytes_this_session": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                  "test_evaluated": False}
        write_json(run.path / "best.json", {"checkpoint": f"step-{progress['best_step']:08d}.pt", "iou": progress["best_iou"]})
        write_json(run.path / "learning-curve.json", progress["history"])
        run.complete(result)
        return result


def load_best(cfg: dict, run_id: str):
    """Verify and reconstruct the best saved validation checkpoint for display."""
    root = Path(cfg["output_root"]) / run_id
    # Latest checkpoint contains authoritative best-step progress, even if a
    # disconnection occurred before best.json was updated.
    with Experiment(cfg, run_id) as run:
        model = ResNet18UNet(pretrained=False)
        latest = run.load_latest(model)
        if latest is None or latest["extra"]["best_step"] is None:
            raise FileNotFoundError("No completed validation epoch yet; resume training first")
        checkpoint = root / f"step-{latest['extra']['best_step']:08d}.pt"
        expected = json.loads(checkpoint.with_suffix(".json").read_text())["sha256"]
        if digest(checkpoint) != expected:
            raise ValueError("Best checkpoint integrity failure")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config_sha256"] != config_hash(cfg):
            raise ValueError("Best checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        write_json(root / "best.json", {"checkpoint": checkpoint.name, "iou": latest["extra"]["best_iou"]})
    return model
