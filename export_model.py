"""Stage and optionally upload the F2 Run 1 artifacts to Hugging Face."""

import argparse
from importlib import import_module
import json
import os
import shutil
import sys
from pathlib import Path


DEFAULT_REPO_ID = "mohamedsamake8322/maladie-plantes-dinov2"
REQUIRED_ARTIFACTS = (
    "f2_run1_ckpt_final.pt",
    "f2_run1_meta.json",
    "f2_run1_classes.json",
)
OPTIONAL_ARTIFACTS = (
    "classes.json",
    "f2_run1_prototypes.npz",
    "f2_run1_familles_ravageurs.*",
)
REMOTE_DELETE_PATTERNS = (
    "dinov2_v7_infer.pt",
    "dinov2_v7_infer.classes.json",
    "f2_run1/*",
)
LEGACY_REMOTE_FILES = {
    "dinov2_v7_infer.pt",
    "dinov2_v7_infer.classes.json",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prépare les artefacts F2 et les envoie sur Hugging Face."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(os.environ.get("MODEL_INPUT_DIR", "/kaggle/input")),
        help="Dossier Kaggle contenant les fichiers f2_run1_*.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "MODEL_OUTPUT_DIR", "/kaggle/working/f2_run1_hf_upload"
            )
        ),
        help="Dossier local où copier les fichiers sélectionnés.",
    )
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID),
        help="Dépôt Hugging Face de type model (défaut: dépôt utilisé auparavant).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Confirme l'envoi vers Hugging Face. Sans cette option, préparation seule.",
    )
    if argv is None:
        argv = sys.argv[1:]
    argv = strip_kernel_connection_args(argv)
    return parser.parse_args(argv)


def strip_kernel_connection_args(argv):
    cleaned = []
    index = 0
    while index < len(argv):
        if (
            argv[index] == "-f"
            and index + 1 < len(argv)
            and Path(argv[index + 1]).name.startswith("kernel-")
            and Path(argv[index + 1]).suffix.lower() == ".json"
        ):
            index += 2
            continue
        cleaned.append(argv[index])
        index += 1
    return cleaned


def find_unique(root: Path, pattern: str, required: bool) -> Path | None:
    matches = sorted(path for path in root.rglob(pattern) if path.is_file())
    if not matches:
        if required:
            raise FileNotFoundError(
                f"Fichier requis introuvable : {pattern} sous {root}"
            )
        return None
    if len(matches) > 1:
        locations = "\n".join(f"  - {path}" for path in matches)
        raise RuntimeError(
            f"Plusieurs fichiers correspondent à {pattern}; "
            f"précisez --input-dir pour choisir le bon dossier:\n{locations}"
        )
    return matches[0]


def collect_artifacts(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier d'entrée introuvable : {input_dir}. "
            "Dans Kaggle, vérifiez que le dataset F2 est attaché avec « Add Input »."
        )

    artifacts = []
    for name in REQUIRED_ARTIFACTS:
        path = find_unique(input_dir, name, required=True)
        if path is None:
            raise RuntimeError(f"Fichier requis introuvable : {name}")
        artifacts.append(path)

    for pattern in OPTIONAL_ARTIFACTS:
        path = find_unique(input_dir, pattern, required=False)
        if path is not None:
            artifacts.append(path)

    checkpoint = next(
        path for path in artifacts if path.name == "f2_run1_ckpt_final.pt"
    )
    if checkpoint.stat().st_size == 0:
        raise ValueError(f"Le checkpoint est vide : {checkpoint}")

    for filename in ("f2_run1_meta.json", "f2_run1_classes.json", "classes.json"):
        matching = next((path for path in artifacts if path.name == filename), None)
        if matching is not None:
            with matching.open(encoding="utf-8-sig") as file:
                json.load(file)

    return artifacts


def stage_artifacts(artifacts: list[Path], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    for source in artifacts:
        destination = output_dir / source.name
        shutil.copy2(source, destination)
        staged.append(destination)
    return staged


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    try:
        secrets_module = import_module("kaggle_secrets")
    except ModuleNotFoundError as error:
        if error.name != "kaggle_secrets":
            raise
        raise RuntimeError(
            "HF_TOKEN est absent. Définissez cette variable d'environnement "
            "ou ajoutez un secret Kaggle nommé HF_TOKEN."
        ) from error

    secrets_client = getattr(secrets_module, "UserSecretsClient")()
    token = secrets_client.get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError("Le secret HF_TOKEN est vide.")
    return token


def upload_artifacts(staged: list[Path], repo_id: str) -> None:
    try:
        hub_module = import_module("huggingface_hub")
    except ModuleNotFoundError as error:
        if error.name != "huggingface_hub":
            raise
        raise RuntimeError(
            "huggingface_hub n'est pas installé. Installez-le avec "
            "`pip install huggingface_hub` avant l'envoi."
        ) from error

    token = get_hf_token()
    api = getattr(hub_module, "HfApi")(token=token)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(staged[0].parent),
        allow_patterns=[path.name for path in staged],
        delete_patterns=list(REMOTE_DELETE_PATTERNS),
        commit_message="Add Sènè Disease F2 Run 1 artifacts",
    )

    info = api.model_info(repo_id, files_metadata=True)
    remote_sizes = {
        sibling.rfilename: sibling.size for sibling in info.siblings
    }
    for local_path in staged:
        remote_path = local_path.name
        remote_size = remote_sizes.get(remote_path)
        if remote_size != local_path.stat().st_size:
            raise RuntimeError(
                f"Vérification Hugging Face échouée pour {remote_path}: "
                f"taille locale={local_path.stat().st_size}, distante={remote_size}"
            )
        print(f"Vérifié sur Hugging Face : {remote_path}")

    remaining_legacy_files = sorted(
        name
        for name in remote_sizes
        if name in LEGACY_REMOTE_FILES or name.startswith("f2_run1/")
    )
    if remaining_legacy_files:
        raise RuntimeError(
            "Les anciens fichiers distants n'ont pas tous été supprimés : "
            + ", ".join(remaining_legacy_files)
        )
    print("Anciens poids DINOv2 et dossier f2_run1/ supprimés.")


def main(argv=None) -> None:
    args = parse_args(argv)
    artifacts = collect_artifacts(args.input_dir)
    staged = stage_artifacts(artifacts, args.output_dir)

    total_bytes = sum(path.stat().st_size for path in staged)
    print(f"Artefacts préparés dans {args.output_dir}:")
    for path in staged:
        print(f"  - {path.name} ({path.stat().st_size / 1e6:.1f} Mo)")
    print(f"Taille totale : {total_bytes / 1e9:.2f} Go")

    if not args.upload:
        print(
            f"Mode préparation seule. Pour envoyer à la racine de "
            f"{args.repo_id} et remplacer les anciens poids, relancez avec --upload."
        )
        return

    upload_artifacts(staged, args.repo_id)
    print(
        f"Terminé : https://huggingface.co/{args.repo_id}/tree/main"
    )


if __name__ == "__main__":
    main()
