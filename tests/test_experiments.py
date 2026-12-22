"""Offline checks use small random Transformers with the same interfaces."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from transformers import (CLIPVisionConfig, CLIPVisionModelWithProjection,
                          XLMRobertaConfig, XLMRobertaModel)

from meme_fusion.__main__ import main
from meme_fusion.ablate import blur_words
from meme_fusion.data import Memes
from meme_fusion.model import MODELS, MemeFusion


def tiny_clip(*args, **kwargs):
    return CLIPVisionModelWithProjection(CLIPVisionConfig(
        hidden_size=16, intermediate_size=24, num_attention_heads=2, num_hidden_layers=3,
        projection_dim=12, image_size=224, patch_size=32,
    ))


def tiny_bge(*args, **kwargs):
    return XLMRobertaModel(XLMRobertaConfig(
        hidden_size=16, intermediate_size=24, num_attention_heads=2,
        num_hidden_layers=5, vocab_size=100,
    ))


def tokenize(text, **kwargs):
    return {"input_ids": torch.tensor([[0, 4, 2, 1]]), "attention_mask": torch.tensor([[1, 1, 1, 0]])}


class Experiments(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.csv = self.root / "text.csv"
        self.labels = self.root / "labels.csv"
        self.names = [f"{i}.png" for i in range(6)]
        self.csv.write_text("index,text\n" + "".join(f"{n},नेपाल 🌄\n" for n in self.names),
                            encoding="utf-8")
        self.labels.write_text("index,label\n" + "".join(
            f"{i}.png,{i % 3}\n" for i in reversed(range(6))))
        for i, name in enumerate(self.names):
            Image.new("RGB", (40, 32), (i * 10, 0, 0)).save(self.root / name)
        for target, side_effect in (
            ("CLIPVisionModelWithProjection.from_pretrained", tiny_clip),
            ("AutoModel.from_pretrained", tiny_bge),
            ("AutoTokenizer.from_pretrained", lambda *a, **kw: tokenize),
        ):
            mock = patch("meme_fusion.model." + target, side_effect=side_effect)
            mock.start()
            self.addCleanup(mock.stop)

    def test_heads_and_gradients(self):
        for name in MODELS:
            with self.subTest(model=name):
                model = MemeFusion(name, 2)
                batch = {}
                if name != "M1":
                    batch["pixels"] = torch.randn(1, 3, 224, 224)
                if name not in ("M2", "M3"):
                    batch.update(tokenize("नेपाल"))
                logits = model(**batch)
                self.assertEqual(logits.shape, (1, 2))
                if name == "M5":
                    torch.testing.assert_close(logits.exp().sum(1), torch.ones(1))
                logits[0, 0].backward()
                for key, parameter in model.named_parameters():
                    self.assertEqual(parameter.grad is not None, parameter.requires_grad, key)
                if name == "M7":
                    _, gates = model.head(torch.rand(2, 12), torch.rand(2, 16))
                    torch.testing.assert_close(gates.sum(1), torch.ones(2))
                    self.assertFalse(model.image.vision_model.encoder.layers[0].mlp.fc1.weight.requires_grad)
                    self.assertFalse(model.text.encoder.layer[0].output.dense.weight.requires_grad)

    def test_alignment_and_invalid_input(self):
        data = Memes(self.csv, "M8", "B", ablated_images=self.root, labels=self.labels)
        self.assertEqual(data.labels, [0, 1, 2] * 2)
        self.assertEqual(data.texts[0], "नेपाल 🌄")
        with self.assertRaises(ValueError):
            Memes(self.csv, "M8", "B", images=self.root, labels=self.labels)
        with self.assertRaises(ValueError):
            Memes(self.csv, "M1", "A", labels=self.labels)
        for invalid in ("0.png,1\n", "0.png,1\n0.png,2\n", "../other.png,1\n"):
            self.labels.write_text("index,label\n" + invalid)
            with self.assertRaises(ValueError):
                Memes(self.csv, "M1", "B", labels=self.labels)

    def test_blur_is_local(self):
        image = Image.new("RGB", (40, 40))
        image.putpixel((10, 12), (255, 255, 255))
        result = blur_words(image, "level\tleft\ttop\twidth\theight\ttext\n5\t9\t9\t8\t8\tनेपाल\n")
        self.assertNotEqual(image.getpixel((10, 12)), result.getpixel((10, 12)))
        self.assertEqual(image.getpixel((8, 12)), result.getpixel((8, 12)))

    def test_bagged_train_reload_submit(self):
        run = self.root / "run"
        output = self.root / "result.csv"
        common = ["--device", "cpu", "--csv", str(self.csv), "--images", str(self.root),
                  "--run", str(run)]
        main(["train", "--model", "M6", "--task", "B", "--folds", "2", "--epochs", "1",
              "--labels", str(self.labels), *common])
        summary = json.loads((run / "run.json").read_text())
        self.assertEqual(len(summary["scores"]), 2)
        self.assertEqual(len(list(run.glob("*.pt"))), 6)
        rows = self.csv.read_text(encoding="utf-8").splitlines()
        self.csv.write_text("\n".join([rows[0], *reversed(rows[1:])]), encoding="utf-8")
        main(["predict", "--output", str(output), *common])
        with output.open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([row["index"] for row in rows], self.names)
        self.assertTrue(all(row["label"] in ("0", "1", "2") for row in rows))
        ordered = self.root / "ordered.csv"
        votes = torch.eye(3)[[0, 1, 2, 0, 1, 2]]
        with patch("meme_fusion.train.probabilities", return_value=votes):
            main(["predict", "--output", str(ordered), *common])
        with ordered.open() as source:
            self.assertEqual([int(r["label"]) for r in csv.DictReader(source)], [2, 1, 0] * 2)
        with self.assertRaises(FileExistsError):
            main(["predict", "--output", str(output), *common])


if __name__ == "__main__":
    unittest.main()
