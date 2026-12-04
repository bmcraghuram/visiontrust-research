import copy
import io
import json
import os
import random
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from filelock import Timeout
from PIL import Image

from visiontrust.config import config_hash, load_config
from visiontrust.data import load_sample, safe_extract, validate
from visiontrust.device import seed_everything, select_device
from visiontrust.experiments import Experiment
from visiontrust.io import atomic_write, write_json
from visiontrust.smoke import run_smoke

ROOT = Path(__file__).resolve().parents[1]


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = load_config(ROOT / "configs/smoke.json")
        self.cfg["output_root"] = self.tmp.name
        seed_everything(42)

    def test_device_auto_cpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(select_device()), "cpu")
            with self.assertRaises(RuntimeError):
                select_device("cuda")

    def test_device_auto_cuda_detection(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(str(select_device()), "cuda")
            self.assertEqual(str(select_device("cpu")), "cpu")

    def test_invalid_device(self):
        with self.assertRaises(ValueError):
            select_device("gpu")

    def test_config_rejects_pretrained_and_unknown_keys(self):
        for update in ({"pretrained_weights": "DEFAULT"}, {"typo": 3}, {"name": "../bad"}, {"image_size": True}):
            cfg = {**self.cfg, **update}
            p = Path(self.tmp.name) / "config.json"
            write_json(p, cfg)
            with self.assertRaises(ValueError):
                load_config(p)

    def test_config_portable_paths(self):
        other = {**self.cfg, "device": "cpu", "data_root": "/content/data", "output_root": "/drive/runs"}
        self.assertEqual(config_hash(self.cfg), config_hash(other))
        other["seed"] += 1
        self.assertNotEqual(config_hash(self.cfg), config_hash(other))

    def test_atomic_failure_preserves_previous_file(self):
        path = Path(self.tmp.name) / "state.json"
        write_json(path, {"ok": True})
        def fail(stream):
            stream.write(b"broken")
            raise RuntimeError("simulated crash")
        with self.assertRaises(RuntimeError):
            atomic_write(path, fail)
        self.assertTrue(json.loads(path.read_text())["ok"])
        self.assertFalse(list(path.parent.glob(".partial-*")))

    def test_archive_rejects_traversal_and_links(self):
        for name, link in (("../escaped", False), ("/absolute", False), ("images/link", True)):
            archive = Path(self.tmp.name) / "bad.tar"
            with tarfile.open(archive, "w") as tar:
                item = tarfile.TarInfo(name)
                if link:
                    item.type = tarfile.SYMTYPE
                    item.linkname = "../../escaped"
                tar.addfile(item)
            with self.assertRaises(ValueError):
                safe_extract(archive, Path(self.tmp.name) / "extract")

    def test_safe_archive_extract(self):
        archive = Path(self.tmp.name) / "ok.tar"
        with tarfile.open(archive, "w") as tar:
            item = tarfile.TarInfo("images/example.txt")
            item.size = 2
            tar.addfile(item, io.BytesIO(b"ok"))
        safe_extract(archive, Path(self.tmp.name) / "extract")
        self.assertEqual((Path(self.tmp.name) / "extract/images/example.txt").read_text(), "ok")

    def fixture_dataset(self):
        root = Path(self.tmp.name) / "fixture"
        (root / "annotations/trimaps").mkdir(parents=True)
        (root / "images").mkdir()
        for split, count, prefix in (("trainval", 3680, "train"), ("test", 3669, "test")):
            (root / "annotations" / f"{split}.txt").write_text("".join(
                f"{prefix}_{i} {i % 37 + 1} 1 1\n" for i in range(count)))
        Image.new("L", (4, 4), color=128).save(root / "images/train_0.jpg")
        Image.new("L", (4, 4), color=1).save(root / "annotations/trimaps/train_0.png")
        return root

    def test_schema_partial_validation_labeled(self):
        result = validate(self.fixture_dataset(), limit=1)
        self.assertTrue(result["valid"])
        self.assertFalse(result["full_validation"])
        self.assertEqual(result["checked_samples"], 1)

    def test_schema_invalid_mask_reported(self):
        root = self.fixture_dataset()
        Image.new("L", (4, 4), color=4).save(root / "annotations/trimaps/train_0.png")
        result = validate(root, limit=1)
        self.assertFalse(result["valid"])
        self.assertEqual(result["errors"][0]["sample_id"], "train_0")

    def test_schema_split_leakage_rejected(self):
        root = self.fixture_dataset()
        path = root / "annotations/test.txt"
        path.write_text(path.read_text().replace("test_0 ", "train_0 ", 1))
        with self.assertRaises(ValueError):
            validate(root, limit=1)

    def test_loader_converts_grayscale_to_rgb(self):
        x, y = load_sample(self.fixture_dataset(), "train_0", 16)
        self.assertEqual(x.shape, (16, 16, 3))
        self.assertEqual(y.shape, (16, 16))
        self.assertEqual(int(y.max()), 0)

    def test_exact_resume_optimizer_scheduler_and_rng(self):
        # Synthetic tensors are unit-test fixtures only, never research evidence.
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
        x = torch.tensor([[0.2, 0.7]])
        def step():
            opt.zero_grad()
            model(x).square().mean().backward()
            opt.step()
            scheduler.step()
        step()
        with Experiment(self.cfg, "resume") as run:
            run.save(1, model, opt, scheduler=scheduler)
        expected_rng = (random.random(), np.random.rand(), torch.rand(2))
        step()
        expected = copy.deepcopy(model.state_dict())
        with Experiment(self.cfg, "resume") as run:
            state = run.load_latest(model, opt, scheduler=scheduler)
            self.assertEqual(state["step"], 1)
        self.assertEqual(expected_rng[0], random.random())
        self.assertEqual(expected_rng[1], np.random.rand())
        self.assertTrue(torch.equal(expected_rng[2], torch.rand(2)))
        step()
        for key in expected:
            self.assertTrue(torch.equal(expected[key], model.state_dict()[key]))

    def test_existing_checkpoint_and_completed_run_immutable(self):
        model = torch.nn.Linear(1, 1)
        with Experiment(self.cfg, "immutable") as run:
            target = run.save(0, model)
            before = target.read_bytes()
            with self.assertRaises(FileExistsError):
                run.save(0, model)
            run.complete({"test": True})
            with self.assertRaises(FileExistsError):
                run.save(1, model)
            self.assertEqual(target.read_bytes(), before)

    def test_changed_config_rejected(self):
        with Experiment(self.cfg, "config"):
            pass
        changed = {**self.cfg, "seed": 7}
        with self.assertRaises(ValueError):
            with Experiment(changed, "config"):
                pass

    def test_corrupt_checkpoint_rejected(self):
        model = torch.nn.Linear(1, 1)
        with Experiment(self.cfg, "corrupt") as run:
            path = run.save(0, model)
            path.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                run.load_latest(model)

    def test_orphan_checkpoint_not_loaded(self):
        model = torch.nn.Linear(1, 1)
        with Experiment(self.cfg, "orphan") as run:
            path = run.save(0, model)
            path.with_suffix(".json").unlink()
            self.assertIsNone(run.load_latest(model))

    def test_concurrent_writer_rejected(self):
        with Experiment(self.cfg, "lock"):
            with self.assertRaises(Timeout):
                with Experiment(self.cfg, "lock"):
                    pass

    def test_context_required(self):
        run = Experiment(self.cfg, "unlocked")
        with self.assertRaises(RuntimeError):
            run.save(0, torch.nn.Linear(1, 1))

    def test_unsafe_run_id(self):
        with self.assertRaises(ValueError):
            Experiment(self.cfg, "../../escape")

    def test_real_dataset_resume(self):
        root = Path(os.environ.get("VISIONTRUST_DATA_ROOT", str(ROOT / "data/oxford-iiit-pet")))
        if not (root / "annotations/trainval.txt").exists():
            self.skipTest("Official dataset not acquired")
        self.cfg["data_root"] = str(root)
        if not (root / "images" / f'{self.cfg["sample_id"]}.jpg').exists():
            self.cfg["sample_id"] = "boxer_16"
        if not (root / "images" / f'{self.cfg["sample_id"]}.jpg').exists():
            self.skipTest("Real sample image unavailable")
        first = run_smoke(self.cfg, "real", stop_after_checkpoint=True)
        self.assertEqual(first["status"], "checkpointed")
        resumed = run_smoke(self.cfg, "real")
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["training_steps"], 0)
        self.assertEqual(run_smoke(self.cfg, "real")["status"], "already_complete")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware unavailable")
    def test_cuda_tensor_execution(self):
        device = select_device("cuda")
        x = torch.ones(4, device=device)
        self.assertEqual(float((x * 2).sum().cpu()), 8)

    def test_notebook_clean_valid_code(self):
        notebook = json.loads((ROOT / "notebooks/01_colab_pipeline.ipynb").read_text())
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), "<notebook>", "exec")


if __name__ == "__main__":
    unittest.main()
