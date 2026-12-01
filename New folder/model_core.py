"""F2 model loading and image inference shared by the FastAPI endpoints."""

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import torch
from torchvision import transforms

from f2_model import F2Model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_REPO = "mohamedsamake8322/maladie-plantes-dinov2"
F2_ARTIFACTS = (
    "f2_run1_ckpt_final.pt",
    "f2_run1_meta.json",
    "f2_run1_classes.json",
)
LOADED_MODEL_PATH: str | None = None


def _find_artifact_prefix(api: HfApi) -> str:
    files = set(api.list_repo_files(repo_id=MODEL_REPO, repo_type="model"))
    for prefix in ("", "f2_run1"):
        expected = {
            f"{prefix}/{name}" if prefix else name for name in F2_ARTIFACTS
        }
        if expected.issubset(files):
            return prefix
    expected_paths = [
        f"f2_run1/{name}" for name in F2_ARTIFACTS
    ]
    raise FileNotFoundError(
        f"Fichiers F2 introuvables dans {MODEL_REPO}. "
        f"Chemins attendus à la racine ou sous f2_run1/: {expected_paths}"
    )


def _download_artifact(name: str, prefix: str, token: str | None) -> Path:
    filename = f"{prefix}/{name}" if prefix else name
    return Path(
        hf_hub_download(
            repo_id=MODEL_REPO,
            repo_type="model",
            filename=filename,
            token=token,
        )
    )


def _normalize_checkpoint_keys(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    key_replacements = (
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
    )
    normalized: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if not isinstance(key, str):
            raise ValueError("Les clés du state_dict F2 doivent être des chaînes.")
        normalized_key = key
        for source, target in key_replacements:
            normalized_key = normalized_key.replace(source, target)
        if normalized_key in normalized:
            raise ValueError(
                f"Collision de clés après normalisation du checkpoint : {normalized_key}."
            )
        normalized[normalized_key] = value
    return normalized


def load_model_and_metadata() -> Tuple[F2Model, List[str], torch.device]:
    """Load the F2 checkpoint and its class metadata from the model repository."""
    global LOADED_MODEL_PATH

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    prefix = _find_artifact_prefix(api)
    checkpoint_path = _download_artifact(
        "f2_run1_ckpt_final.pt", prefix, token
    )
    metadata_path = _download_artifact("f2_run1_meta.json", prefix, token)
    classes_path = _download_artifact("f2_run1_classes.json", prefix, token)

    with metadata_path.open(encoding="utf-8-sig") as file:
        metadata = json.load(file)
    with classes_path.open(encoding="utf-8-sig") as file:
        class_names = json.load(file)
    if not isinstance(class_names, list) or not all(
        isinstance(name, str) for name in class_names
    ):
        raise ValueError("f2_run1_classes.json doit contenir une liste de chaînes.")
    if metadata.get("classe") != class_names:
        raise ValueError(
            "L'ordre des classes diffère entre f2_run1_meta.json "
            "et f2_run1_classes.json."
        )

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model"), dict
    ):
        raise ValueError("Le checkpoint F2 doit contenir un dictionnaire 'model'.")
    checkpoint_meta = checkpoint.get("meta")
    if not isinstance(checkpoint_meta, dict):
        raise ValueError("Le checkpoint F2 ne contient pas les métadonnées 'meta'.")
    for key in ("classe", "culture", "type", "modele", "res"):
        if checkpoint_meta.get(key) != metadata.get(key):
            raise ValueError(
                f"Métadonnée incohérente dans le checkpoint F2 : {key}."
            )

    image_size = int(metadata["res"])
    temperature = float(metadata.get("temperature", 1.0))
    culture_names = metadata.get("culture")
    type_names = metadata.get("type")
    model_name = metadata.get("modele")
    if not model_name or not culture_names or not type_names:
        raise ValueError("Métadonnées F2 incomplètes pour construire le modèle.")
    if image_size <= 0 or temperature <= 0:
        raise ValueError("La résolution et la température doivent être positives.")

    model = F2Model(
        model_name=model_name,
        num_classes=len(class_names),
        num_cultures=len(culture_names),
        num_types=len(type_names),
        image_size=image_size,
        temperature=temperature,
    )
    state_dict = _normalize_checkpoint_keys(checkpoint["model"])
    load_result = model.load_state_dict(state_dict, strict=False)
    missing_base_embeddings = [
        key
        for key in load_result.missing_keys
        if not key.startswith("bb.embeddings.")
    ]
    if load_result.unexpected_keys or missing_base_embeddings:
        raise RuntimeError(
            "Le checkpoint F2 ne correspond pas à l'architecture attendue. "
            f"Clés inattendues: {load_result.unexpected_keys}; "
            f"poids manquants hors embeddings préentraînés: {missing_base_embeddings}"
        )

    model.culture_names = list(culture_names)
    model.type_names = list(type_names)
    model = model.to(DEVICE).eval()
    LOADED_MODEL_PATH = str(checkpoint_path)
    del checkpoint
    return model, class_names, DEVICE


@lru_cache(maxsize=4)
def _image_transform(size: int):
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def preprocess_image_pil(image: Image.Image, size: int = 224) -> torch.Tensor:
    """Apply the same resize and normalization used by the F2 inference code."""
    tensor = _image_transform(size)(image.convert("RGB"))
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Le prétraitement F2 n'a pas produit de tenseur.")
    return tensor


def _allowed_class_indices(
    class_names: Sequence[str], mode: str, culture: str | None
) -> List[int]:
    mode_aliases = {
        "auto": "all",
        "all": "all",
        "disease": "disease",
        "insect": "insect",
    }
    if mode not in mode_aliases:
        raise ValueError("mode doit être auto, disease, insect ou all.")
    mode = mode_aliases[mode]

    allowed = []
    for index, name in enumerate(class_names):
        crop = name.split("__", maxsplit=1)[0]
        is_pest = crop == "ravageur"
        if mode == "disease" and is_pest:
            continue
        if mode == "insect" and not is_pest:
            continue
        if culture and not is_pest and crop != culture:
            continue
        allowed.append(index)
    return allowed


def infer_on_image(
    model: F2Model,
    idx_to_class: Sequence[str],
    image: Image.Image,
    device: torch.device,
    top_k: int = 5,
    diagnostic_mode: str = "auto",
    culture: str | None = None,
    tta: bool = True,
) -> Dict[str, Any]:
    if culture and culture not in model.culture_names:
        raise ValueError(f"Culture inconnue pour le modèle F2 : {culture!r}.")
    allowed = _allowed_class_indices(idx_to_class, diagnostic_mode, culture)
    if not allowed:
        raise ValueError(
            f"Aucune classe disponible pour mode={diagnostic_mode!r}, "
            f"culture={culture!r}."
        )

    batch = preprocess_image_pil(image, model.image_size).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits, culture_logits, type_logits = model(batch)
        if tta:
            flipped_logits = model(torch.flip(batch, dims=[3]))
            logits = (logits + flipped_logits[0]) / 2
            culture_logits = (culture_logits + flipped_logits[1]) / 2
            type_logits = (type_logits + flipped_logits[2]) / 2

        selected_logits = logits[0, allowed].float() / model.temperature
        probabilities = torch.softmax(selected_logits, dim=0)
        count = min(max(top_k, 1), len(allowed))
        ranked_positions = torch.argsort(probabilities, descending=True)[:count]

        topk = []
        for rank, position in enumerate(ranked_positions.tolist(), start=1):
            label = allowed[position]
            topk.append(
                {
                    "rank": rank,
                    "label": label,
                    "disease": idx_to_class[label],
                    "similarity": float(probabilities[position].item()),
                }
            )

        culture_index = int(culture_logits[0].argmax().item())
        type_index = int(type_logits[0].argmax().item())

    return {
        "predicted_label": topk[0]["label"],
        "predicted_disease": topk[0]["disease"],
        "predicted_similarity": topk[0]["similarity"],
        "is_unknown": False,
        "topk_prototypes": topk,
        "topk_neighbors": [],
        "culture_predicted": model.culture_names[culture_index],
        "type_predicted": model.type_names[type_index],
    }


def infer_batch(
    model: F2Model,
    images: List[Image.Image],
    device: torch.device,
) -> np.ndarray:
    """Return temperature-scaled F2 class probabilities for a batch."""
    if not images:
        return np.empty((0, 0), dtype="float32")

    batch = torch.stack(
        [preprocess_image_pil(image, model.image_size) for image in images]
    ).to(device)
    with torch.inference_mode():
        logits, _, _ = model(batch)
        probabilities = torch.softmax(
            logits.float() / model.temperature, dim=1
        )
    return probabilities.cpu().numpy()


__all__ = [
    "DEVICE",
    "MODEL_REPO",
    "LOADED_MODEL_PATH",
    "load_model_and_metadata",
    "preprocess_image_pil",
    "infer_on_image",
    "infer_batch",
]
