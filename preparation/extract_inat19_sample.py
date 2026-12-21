#!/usr/bin/env python3
"""Extract a diverse visual sample from iNaturalist-19-H.

The default selection contains 100 images:
  - 34 Animalia
  - 33 Plantae
  - 33 Fungi

Within each kingdom, taxonomic classes and species are sampled in rotation to
avoid obtaining 100 very similar images. Images are copied into one folder per
kingdom, a CSV manifest is written, and optional contact sheets are generated.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import textwrap
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_QUOTAS = {"Animalia": 34, "Plantae": 33, "Fungi": 33}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a diverse 100-image sample from iNaturalist-19-H.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("~/datasets/inaturalist-19-h"),
        help="Directory containing train/, val/, test/ and metadata/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/run/inat19_visual_sample"),
        help="Destination directory. A numbered suffix is added if it already exists.",
    )
    parser.add_argument(
        "--categories-json",
        type=Path,
        default=None,
        help="Official unobfuscated iNaturalist 2019 categories.json.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Dataset split from which images are sampled.",
    )
    parser.add_argument("--animalia", type=int, default=DEFAULT_QUOTAS["Animalia"])
    parser.add_argument("--plantae", type=int, default=DEFAULT_QUOTAS["Plantae"])
    parser.add_argument("--fungi", type=int, default=DEFAULT_QUOTAS["Fungi"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="Copy images and create the CSV, but do not generate contact sheets.",
    )
    parser.add_argument(
        "--sheet-columns",
        type=int,
        default=5,
        help="Number of columns on each contact sheet.",
    )
    parser.add_argument(
        "--sheet-rows",
        type=int,
        default=5,
        help="Number of rows on each contact sheet.",
    )
    return parser.parse_args()


def expanded(path: Path) -> Path:
    return path.expanduser().resolve()


def choose_output_directory(requested: Path) -> Path:
    """Avoid mixing a new selection with files from an earlier run."""
    if not requested.exists() or not any(requested.iterdir()):
        requested.mkdir(parents=True, exist_ok=True)
        return requested

    counter = 2
    while True:
        candidate = requested.with_name(f"{requested.name}_{counter}")
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
        counter += 1


def find_categories_json(dataset_root: Path, explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(expanded(explicit))
    candidates.extend(
        [
            dataset_root / "metadata" / "categories.json",
            dataset_root / "categories.json",
            Path.home() / "projects" / "inat19_dataset_tables" / "metadata" / "categories.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "categories.json was not found. Paths checked:\n  - "
        + searched
        + "\nPass its location with --categories-json."
    )


def load_categories(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("categories")
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected categories format in {path}")

    required = {"id", "kingdom", "class", "order", "family", "genus", "name"}
    categories = []
    for category in payload:
        if not isinstance(category, dict) or not required.issubset(category):
            raise ValueError("A category is missing required taxonomic fields.")
        categories.append(category)
    return categories


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_records(
    categories: list[dict[str, object]],
    split_directory: Path,
    wanted_kingdoms: set[str],
) -> dict[str, list[dict[str, object]]]:
    records: dict[str, list[dict[str, object]]] = defaultdict(list)

    for category in categories:
        kingdom = str(category["kingdom"])
        if kingdom not in wanted_kingdoms:
            continue

        class_id = f"nat{int(category['id']):04d}"
        class_directory = split_directory / class_id
        if not class_directory.is_dir():
            continue

        images = image_files(class_directory)
        if not images:
            continue

        records[kingdom].append(
            {
                "class_id": class_id,
                "kingdom": kingdom,
                "class": str(category["class"]),
                "order": str(category["order"]),
                "family": str(category["family"]),
                "genus": str(category["genus"]),
                "species": str(category["name"]),
                "images": images,
            }
        )
    return records


def select_diverse_images(
    kingdom_records: list[dict[str, object]],
    quota: int,
    rng: random.Random,
) -> list[dict[str, object]]:
    """Round-robin over classes, then species, before repeating a species."""
    by_class: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in kingdom_records:
        images = list(record["images"])
        rng.shuffle(images)
        copied_record = dict(record)
        copied_record["images"] = images
        copied_record["next_image"] = 0
        by_class[str(record["class"])].append(copied_record)

    class_names = sorted(by_class)
    rng.shuffle(class_names)
    species_pointers = {class_name: 0 for class_name in class_names}
    for class_name in class_names:
        rng.shuffle(by_class[class_name])

    selected: list[dict[str, object]] = []
    while len(selected) < quota:
        progress = False
        for class_name in class_names:
            species_records = by_class[class_name]
            for _ in range(len(species_records)):
                pointer = species_pointers[class_name] % len(species_records)
                species_pointers[class_name] += 1
                record = species_records[pointer]
                next_image = int(record["next_image"])
                images = record["images"]
                if next_image >= len(images):
                    continue

                choice = {key: value for key, value in record.items() if key not in {"images", "next_image"}}
                choice["source_path"] = images[next_image]
                record["next_image"] = next_image + 1
                selected.append(choice)
                progress = True
                break

            if len(selected) >= quota:
                break
        if not progress:
            break

    if len(selected) < quota:
        raise RuntimeError(
            f"Only {len(selected)} images could be selected, but {quota} were requested."
        )
    return selected


def safe_name(value: str, maximum: int = 50) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("_")[:maximum] or "unknown"


def copy_selection(
    selections: dict[str, list[dict[str, object]]],
    output_directory: Path,
    split: str,
) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    global_index = 1

    for kingdom in ("Animalia", "Plantae", "Fungi"):
        kingdom_directory = output_directory / kingdom
        kingdom_directory.mkdir(parents=True, exist_ok=True)

        for choice in selections.get(kingdom, []):
            source = Path(choice["source_path"])
            extension = source.suffix.lower() or ".jpg"
            filename = (
                f"{global_index:03d}_"
                f"{safe_name(str(choice['class']), 25)}_"
                f"{safe_name(str(choice['species']), 45)}"
                f"{extension}"
            )
            destination = kingdom_directory / filename
            shutil.copy2(source, destination)

            row = {
                "index": global_index,
                "kingdom": kingdom,
                "class": choice["class"],
                "order": choice["order"],
                "family": choice["family"],
                "genus": choice["genus"],
                "species": choice["species"],
                "class_id": choice["class_id"],
                "split": split,
                "source_path": str(source),
                "copied_path": str(destination),
            }
            manifest.append(row)
            global_index += 1
    return manifest


def write_manifest(rows: list[dict[str, object]], destination: Path) -> None:
    fields = [
        "index",
        "kingdom",
        "class",
        "order",
        "family",
        "genus",
        "species",
        "class_id",
        "split",
        "source_path",
        "copied_path",
    ]
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_font(size: int):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def create_contact_sheets(
    manifest: list[dict[str, object]],
    output_directory: Path,
    columns: int,
    rows: int,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError:
        print(
            "[warning] Pillow is not installed: contact sheets were skipped. "
            "Run: python -m pip install pillow",
            file=sys.stderr,
        )
        return

    sheets_directory = output_directory / "contact_sheets"
    sheets_directory.mkdir(parents=True, exist_ok=True)
    per_sheet = columns * rows
    thumb_width, thumb_height, caption_height, margin = 260, 190, 58, 12
    cell_width = thumb_width + 2 * margin
    cell_height = thumb_height + caption_height + 2 * margin
    font = load_font(17)
    small_font = load_font(14)

    for kingdom in ("Animalia", "Plantae", "Fungi"):
        group = [row for row in manifest if row["kingdom"] == kingdom]
        for page_start in range(0, len(group), per_sheet):
            page = group[page_start : page_start + per_sheet]
            page_number = page_start // per_sheet + 1
            canvas = Image.new(
                "RGB",
                (columns * cell_width, rows * cell_height),
                "white",
            )
            draw = ImageDraw.Draw(canvas)

            for cell_index, item in enumerate(page):
                column = cell_index % columns
                row_index = cell_index // columns
                x = column * cell_width + margin
                y = row_index * cell_height + margin

                try:
                    with Image.open(item["copied_path"]) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                        image.thumbnail((thumb_width, thumb_height))
                        paste_x = x + (thumb_width - image.width) // 2
                        paste_y = y + (thumb_height - image.height) // 2
                        canvas.paste(image, (paste_x, paste_y))
                except Exception as exc:
                    draw.rectangle(
                        (x, y, x + thumb_width, y + thumb_height),
                        fill="#E5E7EB",
                    )
                    draw.text((x + 8, y + 8), f"Unreadable: {exc}", fill="#991B1B", font=small_font)

                species = textwrap.shorten(str(item["species"]), width=32, placeholder="…")
                taxonomy = textwrap.shorten(
                    f"{item['class']} / {item['order']}",
                    width=38,
                    placeholder="…",
                )
                draw.text(
                    (x, y + thumb_height + 4),
                    f"{int(item['index']):03d} — {species}",
                    fill="#14213D",
                    font=font,
                )
                draw.text(
                    (x, y + thumb_height + 30),
                    taxonomy,
                    fill="#5F6B7A",
                    font=small_font,
                )

            path = sheets_directory / f"{kingdom}_{page_number:02d}.jpg"
            canvas.save(path, quality=92, optimize=True)
            print(f"[contact sheet] {path}")


def main() -> int:
    args = parse_args()
    dataset_root = expanded(args.dataset_root)
    split_directory = dataset_root / args.split
    if not split_directory.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_directory}")

    quotas = {
        "Animalia": args.animalia,
        "Plantae": args.plantae,
        "Fungi": args.fungi,
    }
    if any(value < 0 for value in quotas.values()) or sum(quotas.values()) == 0:
        raise ValueError("Kingdom quotas must be non-negative and their sum must be positive.")
    if args.sheet_columns < 1 or args.sheet_rows < 1:
        raise ValueError("Contact-sheet dimensions must be positive.")

    categories_path = find_categories_json(dataset_root, args.categories_json)
    categories = load_categories(categories_path)
    records = build_records(categories, split_directory, set(quotas))
    rng = random.Random(args.seed)

    selections = {}
    for kingdom, quota in quotas.items():
        selections[kingdom] = select_diverse_images(records.get(kingdom, []), quota, rng)
        species_count = len({item["species"] for item in selections[kingdom]})
        class_count = len({item["class"] for item in selections[kingdom]})
        print(
            f"[selection] {kingdom}: {quota} images, "
            f"{species_count} species, {class_count} classes"
        )

    output_directory = choose_output_directory(expanded(args.output_dir))
    manifest = copy_selection(selections, output_directory, args.split)
    write_manifest(manifest, output_directory / "selection_manifest.csv")

    if not args.no_contact_sheets:
        create_contact_sheets(
            manifest,
            output_directory,
            columns=args.sheet_columns,
            rows=args.sheet_rows,
        )

    print("\nSample ready")
    print("------------")
    print(f"Images : {len(manifest)}")
    print(f"Seed   : {args.seed}")
    print(f"Output : {output_directory}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
