"""Lightweight synthetic software tests: no downloads or model optimization."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from visiontrust.colab_minimal import (PetForeground, ResNet18UNet, binary_target,
                                     deterministic_splits, foreground_scores, require_colab)

ROOT = Path(__file__).resolve().parents[1]


class MinimalColabTests(unittest.TestCase):
    def test_split_reproducible_and_official_test_reserved(self):
        rows = [(f"breed{c}_{i}", c, 1, 1) for c in (1, 2) for i in range(10)]
        official_test = [("reserved_1", 1, 1, 1), ("reserved_2", 2, 1, 1)]
        split = deterministic_splits(rows, official_test)
        self.assertEqual(split, deterministic_splits(list(reversed(rows)), official_test))
        self.assertEqual(len(split["train"]), 16)
        self.assertEqual(len(split["validation"]), 4)
        self.assertEqual(split["test"], ["reserved_1", "reserved_2"])
        self.assertFalse(set(split["train"]) & set(split["validation"]))
        self.assertFalse((set(split["train"]) | set(split["validation"])) & set(split["test"]))

    def test_split_rejects_overlap(self):
        with self.assertRaises(ValueError):
            deterministic_splits([("a", 1), ("b", 1)], [("a", 1)])

    def test_seed_changes_training_membership(self):
        rows = [(f"image_{i}", 1) for i in range(30)]
        self.assertNotEqual(deterministic_splits(rows, [], 21)["validation"], deterministic_splits(rows, [], 42)["validation"])

    def test_test_images_rejected_by_training_dataset(self):
        with self.assertRaises(ValueError):
            PetForeground("unused", ["test_image"], ["train_image"])

    def test_trimap_foreground_and_boundary(self):
        actual = binary_target(np.array([[1, 2, 3]], dtype=np.uint8))
        np.testing.assert_array_equal(actual, [[1, 0, 255]])
        with self.assertRaises(ValueError):
            binary_target(np.array([[0]]))

    def test_metrics_known_counts_ignore_ambiguous(self):
        result = foreground_scores(np.array([[1, 1], [0, 1]]), np.array([[1, 0], [1, 255]]))
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertAlmostEqual(result["dice"], 1 / 2)

    def test_metrics_empty_foreground_convention(self):
        self.assertEqual(foreground_scores(np.zeros((2, 2)), np.zeros((2, 2))), {"iou": 1., "dice": 1.})
        with self.assertRaises(ValueError):
            foreground_scores(np.zeros((2, 2)), np.full((2, 2), 255))

    def test_unet_output_shape_without_weight_download(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with patch("visiontrust.colab_minimal.require_colab", side_effect=AssertionError("Download forbidden")):
                model = ResNet18UNet(pretrained=False).eval()
                with torch.no_grad():
                    out = model(torch.zeros(1, 3, 64, 64))
                self.assertEqual(tuple(out.shape), (1, 2, 64, 64))
        finally:
            torch.set_num_threads(previous)

    def test_notebook_code_compiles_and_outputs_are_empty(self):
        notebook = json.loads((ROOT / "notebooks/VisionTrust_GPU_Research_Pipeline.ipynb").read_text())
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), f'<cell:{cell["id"]}>', "exec")


if __name__ == "__main__":
    unittest.main()
