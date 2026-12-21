import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import PIL
from PIL import Image, ImageFile
from tqdm import tqdm


EXPECTED_COUNTS = {
    "train": 187385,
    "val": 40121,
    "test": 40737,
}
EXPECTED_CLASSES = {f"nat{i:04d}" for i in range(1010)}
IMAGE_SIZE = (224, 224)

# Une image illisible doit être signalée, pas ignorée
ImageFile.LOAD_TRUNCATED_IMAGES = False


def atomic_json(path, content):
    """Remplace un JSON uniquement lorsque son écriture est terminée."""
    descriptor, temporary = tempfile.mkstemp(
        prefix=".prepare-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(content, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_splits(root):
    """Lit les listes MBM et vérifie les classes, doublons et effectifs."""
    jobs = []
    seen = set()
    digest = hashlib.sha256()

    for split, expected_count in EXPECTED_COUNTS.items():
        directory = root / split
        lists = sorted(directory.glob("*.txt"))

        if {path.stem for path in lists} != EXPECTED_CLASSES:
            raise ValueError(
                f"{directory} doit contenir les listes nat0000.txt "
                "à nat1009.txt."
            )

        count = 0
        for list_path in lists:
            content = list_path.read_bytes()
            digest.update(
                str(list_path.relative_to(root)).encode("utf-8")
            )
            digest.update(b"\0")
            digest.update(content)

            names = content.decode("utf-8-sig").splitlines()
            names = [name.strip() for name in names if name.strip()]

            if not names:
                raise ValueError(f"Liste vide : {list_path}")

            for name in names:
                # Les listes doivent contenir des noms, pas des chemins
                if (
                    Path(name).name != name
                    or "\\" in name
                    or not name.lower().endswith(".jpg")
                ):
                    raise ValueError(
                        f"Nom d'image inattendu dans {list_path} : {name}"
                    )

                if name in seen:
                    raise ValueError(
                        f"Image présente plusieurs fois dans les listes : {name}"
                    )

                seen.add(name)
                jobs.append((split, list_path.stem, name))
                count += 1

        if count != expected_count:
            raise ValueError(
                f"{split} : {count} images dans les listes, "
                f"mais {expected_count} attendues."
            )

        print(f"{split}: {count:,} images, 1 010 classes", flush=True)

    return jobs, digest.hexdigest()


def index_sources(root, required_names):
    """Parcourt les sous-dossiers une seule fois."""
    index = {}

    def on_error(error):
        raise error

    print("Recherche des images originales...", flush=True)

    for directory, _, filenames in os.walk(root, onerror=on_error):
        for name in filenames:
            if name not in required_names:
                continue

            path = Path(directory) / name
            if name in index:
                raise ValueError(
                    f"Nom ambigu, présent à deux endroits : {name}\n"
                    f"  {index[name]}\n  {path}"
                )
            index[name] = path

    missing = sorted(required_names - index.keys())
    if missing:
        examples = "\n".join(missing[:20])
        raise FileNotFoundError(
            f"{len(missing)} images introuvables dans {root}.\n"
            f"Premiers exemples :\n{examples}\n"
            "Aucune conversion n'a été lancée."
        )

    print(f"{len(index):,} images originales retrouvées.", flush=True)
    return index


def source_fingerprint(root, index):
    """Empreinte des chemins, tailles et dates, pas du contenu des images."""
    digest = hashlib.sha256()
    for name in sorted(index):
        path = index[name]
        info = path.stat()
        record = [
            str(path.relative_to(root)),
            info.st_size,
            info.st_mtime_ns,
        ]
        digest.update(json.dumps(record).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def check_destination(root, expected_paths):
    """Refuse les images étrangères et les liens dans les splits."""
    found_image = False

    for split in EXPECTED_COUNTS:
        directory = root / split
        if directory.is_symlink():
            raise ValueError(f"Dossier de destination symbolique : {directory}")
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"Ce chemin n'est pas un dossier : {directory}")
        if not directory.exists():
            continue

        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Lien symbolique dans la destination : {path}")

            if path.is_file() and path.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }:
                found_image = True
                relative = path.relative_to(root).as_posix()
                if relative not in expected_paths:
                    raise ValueError(
                        f"Image non prévue par les listes MBM : {path}"
                    )

    return found_image


def convert_image(source, destination):
    """Retourne True si créée, False si déjà présente et lisible."""
    if destination.exists():
        with Image.open(destination) as image:
            if (
                image.size != IMAGE_SIZE
                or image.mode != "RGB"
                or image.format != "JPEG"
            ):
                raise ValueError(
                    f"Image existante au format inattendu : {destination}"
                )
            image.load()
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source) as image:
        # Taille exacte : étirement, sans crop ni bordures
        resized = image.convert("RGB").resize(
            IMAGE_SIZE, resample=Image.Resampling.LANCZOS
        )

        descriptor, temporary = tempfile.mkstemp(
            prefix=".prepare-", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)

        try:
            resized.save(
                temporary,
                format="JPEG",
                quality=95,
                subsampling=0,
            )
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
            resized.close()

    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="~/datasets/inaturalist-19/train_val2019",
        help="Dossier des images originales.",
    )
    parser.add_argument(
        "--splits",
        default=(
            "~/datasets/inaturalist-19-h/"
            "metadata/splits_inat19"
        ),
        help="Dossier contenant les listes train/val/test.",
    )
    parser.add_argument(
        "--output",
        default="~/datasets/inaturalist-19-h",
        help="Destination des images préparées.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Vérifier les listes et chemins, sans écrire de fichiers.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Traiter seulement les N premières entrées pour un essai.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être supérieur à zéro.")

    source = Path(args.source).expanduser().resolve()
    splits = Path(args.splits).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Dossier source absent : {source}")
    if not splits.is_dir():
        raise FileNotFoundError(f"Dossier des listes absent : {splits}")

    if (
        source == output
        or source in output.parents
        or output in source.parents
    ):
        raise ValueError(
            "Les dossiers source et destination doivent être séparés."
        )

    print(f"Source      : {source}")
    print(f"Listes MBM  : {splits}")
    print(f"Destination : {output}")

    jobs, split_hash = read_splits(splits)
    index = index_sources(source, {name for _, _, name in jobs})
    expected_paths = {
        f"{split}/{category}/{name}"
        for split, category, name in jobs
    }

    if args.dry_run:
        check_destination(output, expected_paths)
        print(
            "\nVérification terminée : listes cohérentes et images retrouvées.\n"
            "Aucun fichier créé. Le décodage des images sera vérifié "
            "pendant la conversion."
        )
        return

    output.mkdir(parents=True, exist_ok=True)

    # Empêche deux conversions simultanées dans la même destination
    with (output / ".preparation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Une autre conversion utilise déjà cette destination."
            )

        marker = output / "preparation_config.json"
        settings = {
            "format_version": 1,
            "source": str(source),
            "splits_sha256": split_hash,
            "source_index_sha256": source_fingerprint(source, index),
            "size": list(IMAGE_SIZE),
            "resampling": "Pillow LANCZOS",
            "jpeg_quality": 95,
            "jpeg_subsampling": 0,
            "pillow_version": PIL.__version__,
        }

        has_images = check_destination(output, expected_paths)

        if marker.exists():
            previous = json.loads(marker.read_text(encoding="utf-8"))
            if previous != settings:
                raise ValueError(
                    "La source, les listes ou les réglages ont changé "
                    "depuis le début de cette préparation. "
                    "Rétablis-les ou choisis un nouveau --output."
                )
        else:
            if has_images:
                raise ValueError(
                    "La destination contient déjà des images sans "
                    "preparation_config.json. Utilise une destination vide."
                )
            atomic_json(marker, settings)

        selected = jobs if args.limit is None else jobs[:args.limit]
        created = 0
        reused = 0

        for split, category, name in tqdm(
            selected, desc="Préparation", unit="image"
        ):
            original = index[name]
            destination = output / split / category / name

            try:
                if convert_image(original, destination):
                    created += 1
                else:
                    reused += 1
            except Exception as error:
                raise RuntimeError(
                    f"Arrêt sur l'image : {original}\n"
                    f"Destination : {destination}\n"
                    f"Cause : {error}\n"
                    "Les images déjà terminées sont conservées."
                ) from error

        print(f"\nImages créées : {created:,}")
        print(f"Images déjà présentes et vérifiées : {reused:,}")

        if len(selected) == len(jobs):
            atomic_json(
                output / "preparation_complete.json",
                {
                    "counts": EXPECTED_COUNTS,
                    "total": len(jobs),
                    "settings": settings,
                },
            )
            print("Préparation complète des 268 243 images terminée.")
        else:
            print(
                "Essai limité terminé. Relance sans --limit "
                "pour préparer l'ensemble du dataset."
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nInterruption. Relance la même commande pour reprendre.",
            file=sys.stderr,
        )
        sys.exit(130)
    except Exception as error:
        print(f"\nERREUR : {error}", file=sys.stderr)
        sys.exit(1)
