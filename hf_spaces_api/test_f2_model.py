import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from f2_model import F2Model
import model_core
from model_core import infer_on_image, preprocess_image_pil


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.embeddings = nn.Linear(3, 4)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([FakeEncoderLayer()])

    def forward(self, pixel_values):
        pooled = pixel_values.mean(dim=(2, 3))
        cls_token = self.embeddings(pooled)
        patch_tokens = cls_token.unsqueeze(1).expand(-1, 4, -1)
        return SimpleNamespace(
            last_hidden_state=torch.cat((cls_token.unsqueeze(1), patch_tokens), dim=1)
        )


class FakeEncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        self.attention.attention = nn.Module()
        self.attention.attention.query = nn.Linear(4, 4)
        self.attention.attention.key = nn.Linear(4, 4)
        self.attention.attention.value = nn.Linear(4, 4)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(4, 4)


class F2ModelTests(unittest.TestCase):
    def make_model(self):
        model = F2Model(
            model_name="facebook/dinov2-base",
            num_classes=4,
            num_cultures=2,
            num_types=2,
            image_size=224,
            temperature=0.7,
            backbone=FakeBackbone(),
        )
        model.culture_names = ["tomato", "rice"]
        model.type_names = ["maladie", "ravageur"]
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
            model.aux_culture.weight.zero_()
            model.aux_culture.bias.copy_(torch.tensor([0.0, 1.0]))
            model.aux_type.weight.zero_()
            model.aux_type.bias.copy_(torch.tensor([0.0, 1.0]))
        return model.eval()

    def test_forward_returns_three_f2_heads(self):
        model = self.make_model()
        main, culture, category = model(torch.zeros(2, 3, 224, 224))
        self.assertEqual(tuple(main.shape), (2, 4))
        self.assertEqual(tuple(culture.shape), (2, 2))
        self.assertEqual(tuple(category.shape), (2, 2))

    def test_inference_applies_mode_and_culture_filters(self):
        model = self.make_model()
        classes = [
            "tomato__healthy",
            "tomato__blight",
            "ravageur__aphid",
            "rice__rust",
        ]
        result = infer_on_image(
            model,
            classes,
            Image.new("RGB", (160, 90), (50, 150, 50)),
            torch.device("cpu"),
            top_k=5,
            diagnostic_mode="disease",
            culture="tomato",
            tta=False,
        )

        self.assertEqual(
            [item["disease"] for item in result["topk_prototypes"]],
            ["tomato__blight", "tomato__healthy"],
        )
        self.assertEqual(result["culture_predicted"], "rice")
        self.assertEqual(result["type_predicted"], "ravageur")
        self.assertEqual(
            tuple(preprocess_image_pil(Image.new("RGB", (5, 5))).shape),
            (3, 224, 224),
        )

    def test_invalid_culture_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Culture inconnue"):
            infer_on_image(
                self.make_model(),
                ["tomato__healthy"],
                Image.new("RGB", (10, 10)),
                torch.device("cpu"),
                culture="not-a-culture",
                tta=False,
            )

    def test_loads_f2_checkpoint_from_published_subfolder(self):
        classes = ["tomato__healthy", "ravageur__aphid"]
        metadata = {
            "classe": classes,
            "culture": ["tomato", "rice"],
            "type": ["maladie", "ravageur"],
            "modele": "facebook/dinov2-base",
            "res": 224,
            "temperature": 0.7,
            "run": "f2_run1",
            "wise_alpha": 1.0,
        }
        checkpoint_meta = {
            key: metadata[key]
            for key in ("classe", "culture", "type", "modele", "res", "run", "wise_alpha")
        }

        with tempfile.TemporaryDirectory(prefix="f2-loader-test-") as temp:
            root = Path(temp)
            artifact_dir = root / "f2_run1"
            artifact_dir.mkdir()
            (artifact_dir / "f2_run1_meta.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (artifact_dir / "f2_run1_classes.json").write_text(
                json.dumps(classes), encoding="utf-8"
            )

            source_model = F2Model(
                model_name="facebook/dinov2-base",
                num_classes=len(classes),
                num_cultures=len(metadata["culture"]),
                num_types=len(metadata["type"]),
                image_size=metadata["res"],
                temperature=metadata["temperature"],
                backbone=FakeBackbone(),
            )
            state = {
                key: value
                for key, value in source_model.state_dict().items()
                if not key.startswith("bb.embeddings.")
            }
            checkpoint_key_replacements = (
                (".attention.attention.query.", ".attention.q_proj."),
                (".attention.attention.key.", ".attention.k_proj."),
                (".attention.attention.value.", ".attention.v_proj."),
                (".attention.output.dense.", ".attention.o_proj."),
            )
            state = {
                next_key: value
                for key, value in state.items()
                for next_key in [
                    self._checkpoint_key(key, checkpoint_key_replacements)
                ]
            }
            checkpoint = {
                "model": state,
                "meta": checkpoint_meta,
                "epoch": -1,
                "best": 0.79,
            }
            torch.save(checkpoint, artifact_dir / "f2_run1_ckpt_final.pt")

            class FakeHfApi:
                def __init__(self, **kwargs):
                    pass

                def list_repo_files(self, **kwargs):
                    return [
                        f"f2_run1/{name}"
                        for name in (
                            "f2_run1_ckpt_final.pt",
                            "f2_run1_meta.json",
                            "f2_run1_classes.json",
                        )
                    ]

            def fake_download(**kwargs):
                return str(root / kwargs["filename"])

            real_model = F2Model

            def make_fake_loaded_model(**kwargs):
                return real_model(**kwargs, backbone=FakeBackbone())

            with (
                patch.object(model_core, "HfApi", FakeHfApi),
                patch.object(model_core, "hf_hub_download", fake_download),
                patch.object(model_core, "F2Model", side_effect=make_fake_loaded_model),
            ):
                model, loaded_classes, device = model_core.load_model_and_metadata()

            self.assertEqual(loaded_classes, classes)
            self.assertEqual(model.image_size, 224)
            self.assertEqual(model.temperature, 0.7)
            self.assertEqual(device, torch.device("cpu"))
            self.assertTrue(
                torch.equal(
                    model.bb.encoder.layer[0].attention.attention.query.weight,
                    source_model.bb.encoder.layer[0].attention.attention.query.weight,
                )
            )

    @staticmethod
    def _checkpoint_key(key, replacements):
        for source, target in replacements:
            key = key.replace(source, target)
        return key


if __name__ == "__main__":
    unittest.main()
