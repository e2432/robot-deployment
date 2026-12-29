"""Offline interface tests. No model weights, camera access or robot commands."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import detect
from grounded_sam import GroundedSAM, Instance, prompts_from_instruction, select_mask, unpack_dino


class DetectionTests(unittest.TestCase):
    def test_instruction(self):
        text = "pick up the black bowl next to the ramekin and place it on the plate"
        self.assertEqual(prompts_from_instruction(text),
                         {"target": "black bowl next to the ramekin", "destination": "plate"})
        with self.assertRaises(ValueError):
            prompts_from_instruction("move forward")
        _, phrases = detect.parse_args(["--camera", "0", "--labels", "cola can", "tea tin"])
        self.assertEqual(list(phrases.values()), ["cola can", "tea tin"])

    def test_legacy_checkpoint(self):
        import torch

        state = unpack_dino({"model.attn.in_proj_bias": torch.arange(6),
                             "model.input_proj_text.weight": 1})
        for i, part in enumerate(("query", "key", "value")):
            self.assertEqual(state[f"model.attn.{part}.bias"].tolist(), [2*i, 2*i+1])
        self.assertEqual(state["model.text_projection.weight"], 1)

    def test_mask_scoring_and_empty_mask(self):
        item = Instance("target", "can", .8, (2., 2., 6., 6.))
        masks = np.zeros((3, 8, 8), dtype=bool)
        masks[0, 2:6, 2:6] = True
        masks[1, 2:6, 2:5] = True
        select_mask(item, masks, [.5, .95, .1])
        self.assertEqual(item.mask.sum(), 12)
        self.assertAlmostEqual(item.mask_quality, .65 * .95 + .35 * .75, places=6)
        empty = Instance("target", "can", .7, (2., 2., 6., 6.))
        select_mask(empty, np.zeros_like(masks), [.9, .3, .2])
        self.assertIsNone(empty.mask)

    def test_image_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            photo, output = folder / "photo.png", folder / "run"
            bgr = np.full((48, 64, 3), (1, 2, 3), np.uint8)
            detect.write_png(photo, bgr)
            args, prompts = detect.parse_args(["--image", str(photo), "--target", "butter",
                                               "--destination", "basket", "--output", str(output)])
            mask = np.zeros((48, 64), dtype=bool)
            mask[2:10, 4:12] = True
            model = Mock(device="cpu")
            model.predict.return_value = [
                Instance("target", "butter", .87, (4, 2, 12, 10), mask),
                Instance("target", "butter", .6, (30, 20, 40, 35)),
                Instance("destination", "basket", .4, (32, 10, 50, 40)),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                result = detect.run(args, prompts, model)
            np.testing.assert_array_equal(model.predict.call_args.args[0], bgr[..., ::-1])
            self.assertEqual(result["prompts"]["target"]["box_frames"], 1)
            self.assertEqual(result["prompts"]["destination"]["mask_frames"], 0)
            record = json.loads((output / "frames.jsonl").read_text())
            self.assertEqual(record["detections"][0]["mask_pixels"], 64)
            mask_path = output / record["detections"][0]["mask_file"]
            saved = cv2.imdecode(np.fromfile(mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(saved, mask * 255)
            self.assertTrue((output / "00000_overlay.png").is_file())
            with self.assertRaises(FileExistsError):
                detect.run(args, prompts, model)

    def test_camera_no_detection_and_release(self):
        args, prompts = detect.parse_args(["--camera", "0", "--target", "can", "--frames", "2"])
        camera = Mock()
        camera.read.return_value = True, np.zeros((48, 64, 3), np.uint8)
        model = Mock()
        model.predict.return_value = []
        with patch.object(cv2, "VideoCapture", return_value=camera), contextlib.redirect_stdout(io.StringIO()):
            summary = detect.run(args, prompts, model)
        self.assertEqual(summary["prompts"]["target"]["box_frames"], 0)
        self.assertEqual(camera.read.call_count, 7)
        camera.release.assert_called_once()

    def test_realsense_release_on_failure(self):
        args, _ = detect.parse_args(["--realsense", "--serial", "test", "--target", "can"])
        rs = Mock()
        rs.pipeline.return_value.wait_for_frames.side_effect = RuntimeError("timeout")
        with patch.dict(sys.modules, {"pyrealsense2": rs}):
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                with detect.frame_source(args) as read:
                    read()
        rs.config.return_value.enable_device.assert_called_once_with("test")
        rs.pipeline.return_value.stop.assert_called_once()

    def test_processors(self):
        """Real DINO/SAM processors, synthetic logits. Requires local config files only."""
        from transformers import AutoProcessor, SamProcessor
        import torch

        root = detect.DEFAULT_ROOT
        if not (root / "grounding_dino/tokenizer.json").exists() or not (root / "sam/config.json").exists():
            self.skipTest("Run prepare_models.py first to test official processors")
        model = GroundedSAM.__new__(GroundedSAM)
        model.device = "cpu"
        model.box_threshold, model.text_threshold, model.max_per_prompt = .25, .2, 3
        model.dino_processor = AutoProcessor.from_pretrained(
            root / "grounding_dino", local_files_only=True, use_fast=False)
        model.sam_processor = SamProcessor.from_pretrained(root / "sam", local_files_only=True)
        logits = torch.full((1, 2, 256), -50.)
        logits[0, 0, 1] = 3.
        boxes = torch.tensor([[[.5, .5, .5, .5], [.35, .35, .1, .1]]])
        model.dino = Mock(return_value=SimpleNamespace(pred_boxes=boxes, logits=logits))
        masks = torch.full((1, 2, 3, 256, 256), -5.)
        masks[:, :, 1, 48:144, 64:192] = 5.
        scores = torch.tensor([[[0., .9, 0.], [0., .9, 0.]]])
        model.sam = Mock(return_value=SimpleNamespace(pred_masks=masks, iou_scores=scores))
        image = np.zeros((480, 640, 3), np.uint8)
        result = model.predict(image, {"target": "butter", "destination": "basket"})
        self.assertEqual([item.role for item in result], ["target", "destination"])
        for item in result:
            self.assertEqual(item.mask.shape, (480, 640))
            self.assertEqual(item.box, (160., 120., 480., 360.))
            self.assertGreater(item.mask_quality, .90)
        logits.fill_(-50.)
        self.assertEqual(model.predict(image, {"target": "butter"}), [])
        model.sam.assert_called_once()


if __name__ == "__main__":
    unittest.main()
