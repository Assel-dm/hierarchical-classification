#!/usr/bin/env python3
"""Copy a small reproducible sample of existing images for a report.

Python 3.9+, standard library only. Point --source at ONE split's image folder.
No resizing, crop, augmentation, source modification, or archive extraction.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import shutil

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def image_paths(source, group):
    """Walk deterministically; optionally filter official iNat21 class folders."""
    roots = [source]
    if group:
        # Official format: ID_kingdom_phylum_class_order_family_genus_epithet.
        roots = []
        for folder in sorted(source.iterdir()):
            fields = folder.name.split("_", 7)
            if folder.is_dir() and len(fields) == 8 and fields[0].isdigit():
                if fields[3] == group:
                    roots.append(folder)
        if not roots:
            raise ValueError(
                f"No official iNat21 {group} folders in {source}. "
                "Point --source at inaturalist-21/train, or omit --inat21-class "
                "when using an already filtered subset."
            )
    for root in roots:
        def fail(error):
            raise error
        for directory, folders, files in os.walk(root, onerror=fail):
            folders.sort()
            for name in sorted(files):
                path = Path(directory) / name
                if path.suffix.lower() in EXTENSIONS and path.is_file():
                    yield path


def choose_images(paths, number, rng, one_per_folder):
    """Reservoir sampling: bounded memory; optional folder-balanced selection."""
    selected, count = [], 0
    if one_per_folder:
        # One uniformly selected image per parent folder; then sample folders.
        candidates, counts = {}, {}
        for path in paths:
            count += 1
            parent = path.parent
            counts[parent] = counts.get(parent, 0) + 1
            if rng.randrange(counts[parent]) == 0:
                candidates[parent] = path
        pool = [candidates[key] for key in sorted(candidates)]
        if len(pool) < number:
            raise ValueError(f"Only {len(pool)} image folders for {number} requested images.")
        selected = rng.sample(pool, number)
    else:
        for path in paths:
            count += 1
            if len(selected) < number:
                selected.append(path)
            else:
                position = rng.randrange(count)
                if position < number:
                    selected[position] = path
        if count < number:
            raise ValueError(f"Only {count} images found for {number} requested images.")
    return sorted(selected), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Image directory for ONE split")
    parser.add_argument("--output", type=Path, required=True, help="New export directory")
    parser.add_argument("--n", type=int, default=10, help="Total images to copy (default: 10)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inat21-class", choices=["Insecta", "Mammalia"],
                        help="Filter OFFICIAL iNat21 folder names; not a generic taxonomy parser")
    parser.add_argument("--one-per-folder", action="store_true",
                        help="Choose distinct parent folders; useful when one folder = one class")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    try:
        if args.n <= 0:
            raise ValueError("--n must be positive.")
        if not source.is_dir():
            raise ValueError(f"Source directory not found: {source}")
        if output == source or source in output.parents:
            raise ValueError("Choose an output directory OUTSIDE the source image tree.")
        if output.exists():
            raise ValueError(f"Output already exists; choose a new directory: {output}")
        print(f"Scanning {source} ...", flush=True)
        paths, total = choose_images(
            image_paths(source, args.inat21_class), args.n,
            random.Random(args.seed), args.one_per_folder,
        )
        output.mkdir(parents=True)
        rows = []
        for index, path in enumerate(paths, start=1):
            filename = f"{index:02d}_{path.name}"
            shutil.copy2(path, output / filename)
            rows.append({"exported_file": filename,
                         "source_relative_path": path.relative_to(source).as_posix(),
                         "parent_folder": path.parent.name})
        with (output / "image_sources.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        info = {"source": str(source), "seed": args.seed, "n": args.n,
                "inat21_class": args.inat21_class, "one_per_folder": args.one_per_folder,
                "candidate_images": total,
                "note": "Parent folders are identifiers, not verified scientific names. "
                        "This export does not retrieve photographer credits or licenses."}
        (output / "selection.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Copied {len(rows)} of {total} candidate images to {output}")
        print("Original image bytes retained. Sources: image_sources.csv")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
