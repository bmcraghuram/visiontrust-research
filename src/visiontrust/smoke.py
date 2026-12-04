"""Real-data forward/checkpoint smoke only; no optimizer or training loop."""
import torch
from torch import nn

from .data import load_sample
from .device import seed_everything, select_device
from .experiments import Experiment
from .io import digest


def run_smoke(cfg, run_id, stop_after_checkpoint=False):
    seed_everything(cfg["seed"])
    device = select_device(cfg["device"])
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 3, 1)).to(device)
    x, y = load_sample(cfg["data_root"], cfg["sample_id"], cfg["image_size"])
    inputs = torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
    labels = torch.from_numpy(y.copy()).unsqueeze(0).to(device)
    provenance = {
        "image_sha256": digest(f'{cfg["data_root"]}/images/{cfg["sample_id"]}.jpg'),
        "mask_sha256": digest(f'{cfg["data_root"]}/annotations/trimaps/{cfg["sample_id"]}.png'),
    }
    with Experiment(cfg, run_id) as run:
        resumed = run.load_latest(model)
        if resumed and resumed["extra"]["input_sha256"] != provenance:
            raise ValueError("Input data changed since checkpoint creation")
        if run.completed:
            return {"status": "already_complete", "run_id": run_id}
        model.eval()
        with torch.no_grad():
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss) or logits.shape != (1, 3, cfg["image_size"], cfg["image_size"]):
            raise RuntimeError("Forward smoke failed")
        if resumed is None:
            run.save(0, model, extra={"input_sha256": provenance})
        if stop_after_checkpoint:
            return {"status": "checkpointed", "run_id": run_id}
        result = {"status": "complete", "kind": "infrastructure_smoke_untrained_forward",
                  "training_steps": 0, "device": str(device), "sample_id": cfg["sample_id"],
                  "input_sha256": provenance, "logits_shape": list(logits.shape),
                  "finite_loss": bool(torch.isfinite(loss)), "resumed": resumed is not None,
                  "note": "No accuracy/IoU claim; random initialization and no optimization."}
        run.complete(result)
        return result
