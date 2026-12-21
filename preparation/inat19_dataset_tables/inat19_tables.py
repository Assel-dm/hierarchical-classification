#!/usr/bin/env python3
"""Create publication-ready statistics tables for iNaturalist-19-H.

The script links the ``natXXXX`` directory names used by Making Better
Mistakes to the official, unobfuscated iNaturalist 2019 taxonomy, counts the
images in each split, validates the prepared dataset when split lists are
available, and exports both machine-readable and publication-ready tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import textwrap
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb


CATEGORIES_URL = (
    "https://ml-inat-competition-datasets.s3.amazonaws.com/"
    "2019/categories.json.tar.gz"
)
DEFAULT_SPLITS = ("train", "val", "test")
CLASS_ID_PATTERN = re.compile(r"nat\d{4}$")
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
REQUIRED_TAXONOMY_FIELDS = {
    "id",
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "name",
}

GLOBAL_GROUP_ORDER = [
    "Plantae",
    "Fungi",
    "Insecta",
    "Aves",
    "Reptilia",
    "Amphibia",
]

GROUP_COLORS = {
    "Plantae": "#4F9D69",
    "Fungi": "#8E5EA2",
    "Insecta": "#E76F51",
    "Aves": "#3A86C8",
    "Reptilia": "#2A9D8F",
    "Amphibia": "#38A3A5",
    "Agaricomycetes": "#8E5EA2",
    "Liliopsida": "#7CB342",
    "Magnoliopsida": "#4F9D69",
    "Pinopsida": "#2E7D32",
    "Polypodiopsida": "#66A061",
}

TEXT = {
    "en": {
        "global_title": "iNaturalist-19-H — global dataset composition",
        "global_subtitle": "Display groups follow the compact convention used in iNaturalist summaries",
        "class_title": "iNaturalist-19-H — composition by taxonomic class",
        "class_subtitle": "Image counts in the prepared Making Better Mistakes splits",
        "order_title": "iNaturalist-19-H — composition by taxonomic order",
        "order_subtitle": "Species and image counts for each order",
        "detail_title": "iNaturalist-19-H — species grouped by order",
        "group": "Group",
        "kingdom": "Kingdom",
        "class": "Class",
        "order": "Order",
        "family": "Family",
        "genus": "Genus",
        "species": "Species",
        "classes": "Classes",
        "orders": "Orders",
        "families": "Families",
        "species_count": "Species",
        "train": "Train",
        "val": "Val",
        "test": "Test",
        "total": "Total",
        "page": "page",
        "images": "images",
    },
    "fr": {
        "global_title": "iNaturalist-19-H — composition globale du jeu de données",
        "global_subtitle": "Les groupes d’affichage suivent la convention compacte des résumés iNaturalist",
        "class_title": "iNaturalist-19-H — composition par classe taxonomique",
        "class_subtitle": "Nombre d’images dans les partitions préparées pour Making Better Mistakes",
        "order_title": "iNaturalist-19-H — composition par ordre taxonomique",
        "order_subtitle": "Nombre d’espèces et d’images pour chaque ordre",
        "detail_title": "iNaturalist-19-H — espèces regroupées par ordre",
        "group": "Groupe",
        "kingdom": "Règne",
        "class": "Classe",
        "order": "Ordre",
        "family": "Famille",
        "genus": "Genre",
        "species": "Espèce",
        "classes": "Classes",
        "orders": "Ordres",
        "families": "Familles",
        "species_count": "Espèces",
        "train": "Train",
        "val": "Val",
        "test": "Test",
        "total": "Total",
        "page": "page",
        "images": "images",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count iNaturalist-19-H images and create CSV, PNG and PDF "
            "tables grouped by taxonomic level."
        ),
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
        default=Path("~/run/inat19_tables"),
        help="Directory in which all generated results are written.",
    )
    parser.add_argument(
        "--categories-json",
        type=Path,
        default=None,
        help=(
            "Official unobfuscated categories.json. If omitted, the script "
            "looks in metadata/ and downloads it when necessary."
        ),
    )
    parser.add_argument(
        "--count-source",
        choices=("auto", "files", "split-lists"),
        default="auto",
        help=(
            "Count actual image files, count lines in metadata split lists, "
            "or automatically prefer image files."
        ),
    )
    parser.add_argument(
        "--language",
        choices=("en", "fr"),
        default="en",
        help="Language used in publication-ready figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution of PNG exports.",
    )
    parser.add_argument(
        "--rows-per-page",
        type=int,
        default=28,
        help="Maximum number of species rows on each detailed PDF page.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Never download categories.json; fail if it is not already local.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Do not compare actual file counts against metadata split lists.",
    )
    parser.add_argument(
        "--no-detailed-pdf",
        action="store_true",
        help="Skip the multi-page PDF containing all 1,010 species.",
    )
    return parser.parse_args()


def expand(path: Path) -> Path:
    return path.expanduser().resolve()


def download_categories_json(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[metadata] Downloading official categories from {CATEGORIES_URL}")

    request = urllib.request.Request(
        CATEGORIES_URL,
        headers={"User-Agent": "inat19-dataset-tables/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive_file:
                shutil.copyfileobj(response, archive_file)
                archive_file.flush()
                with tarfile.open(archive_file.name, mode="r:gz") as archive:
                    members = [
                        member
                        for member in archive.getmembers()
                        if member.isfile()
                        and Path(member.name).name == "categories.json"
                    ]
                    if len(members) != 1:
                        raise RuntimeError(
                            "The official archive does not contain exactly one "
                            "categories.json file."
                        )
                    source = archive.extractfile(members[0])
                    if source is None:
                        raise RuntimeError("Unable to read categories.json from archive.")
                    with destination.open("wb") as output:
                        shutil.copyfileobj(source, output)
    except (urllib.error.URLError, TimeoutError, tarfile.TarError) as exc:
        raise RuntimeError(
            "Unable to download the official iNaturalist 2019 categories. "
            "Download categories.json.tar.gz manually or pass "
            "--categories-json /path/to/categories.json."
        ) from exc

    print(f"[metadata] Saved {destination}")
    return destination


def resolve_categories_json(
    dataset_root: Path,
    explicit_path: Path | None,
    offline: bool,
) -> Path:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(expand(explicit_path))
    candidates.extend(
        [
            dataset_root / "metadata" / "categories.json",
            dataset_root / "categories.json",
            Path(__file__).resolve().parent / "metadata" / "categories.json",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if explicit_path is not None:
        raise FileNotFoundError(f"categories.json not found: {candidates[0]}")
    if offline:
        raise FileNotFoundError(
            "categories.json is missing and --offline was specified. Expected: "
            f"{dataset_root / 'metadata' / 'categories.json'}"
        )
    return download_categories_json(dataset_root / "metadata" / "categories.json")


def load_categories(path: Path) -> list[dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read taxonomy file {path}: {exc}") from exc

    if isinstance(payload, dict) and "categories" in payload:
        payload = payload["categories"]
    if not isinstance(payload, list) or not payload:
        raise ValueError("categories.json must contain a non-empty list.")

    categories: list[dict[str, object]] = []
    seen_ids: set[int] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Category at index {index} is not a JSON object.")
        missing = REQUIRED_TAXONOMY_FIELDS.difference(item)
        if missing:
            raise ValueError(
                f"Category at index {index} is missing fields: {sorted(missing)}"
            )
        category_id = int(item["id"])
        if category_id in seen_ids:
            raise ValueError(f"Duplicate category id: {category_id}")
        seen_ids.add(category_id)
        categories.append(dict(item))

    categories.sort(key=lambda item: int(item["id"]))
    print(f"[metadata] Loaded {len(categories):,} species from {path}")
    return categories


def count_images_recursively(directory: Path) -> int:
    count = 0
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=True):
                            stack.append(Path(entry.path))
                        elif (
                            entry.is_file(follow_symlinks=True)
                            and Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS
                        ):
                            count += 1
                    except OSError:
                        continue
        except OSError as exc:
            raise RuntimeError(f"Cannot scan directory {current}: {exc}") from exc
    return count


def count_from_files(
    dataset_root: Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    counts: dict[str, dict[str, int]] = {split: {} for split in splits}
    warnings: list[str] = []

    for split in splits:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        class_directories = sorted(path for path in split_dir.iterdir() if path.is_dir())
        valid_directories = [
            path for path in class_directories if CLASS_ID_PATTERN.fullmatch(path.name)
        ]
        ignored = sorted(path.name for path in class_directories if path not in valid_directories)
        if ignored:
            warnings.append(
                f"{split}: ignored non-nat directories: {', '.join(ignored[:10])}"
            )
        print(f"[count] {split}: scanning {len(valid_directories):,} class directories")
        for class_dir in valid_directories:
            counts[split][class_dir.name] = count_images_recursively(class_dir)
        print(f"[count] {split}: {sum(counts[split].values()):,} images")
    return counts, warnings


def count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        return sum(1 for line in stream if line.strip())


def count_from_split_lists(
    dataset_root: Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    lists_root = dataset_root / "metadata" / "splits_inat19"
    counts: dict[str, dict[str, int]] = {split: {} for split in splits}
    warnings: list[str] = []

    for split in splits:
        split_dir = lists_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split-list directory: {split_dir}")
        list_files = sorted(split_dir.glob("nat*.txt"))
        valid_files = [
            path for path in list_files if CLASS_ID_PATTERN.fullmatch(path.stem)
        ]
        print(f"[count] {split}: reading {len(valid_files):,} split lists")
        for list_file in valid_files:
            counts[split][list_file.stem] = count_nonempty_lines(list_file)
        print(f"[count] {split}: {sum(counts[split].values()):,} listed images")
    return counts, warnings


def has_image_splits(dataset_root: Path) -> bool:
    return all((dataset_root / split).is_dir() for split in DEFAULT_SPLITS)


def has_split_lists(dataset_root: Path) -> bool:
    root = dataset_root / "metadata" / "splits_inat19"
    return all((root / split).is_dir() for split in DEFAULT_SPLITS)


def compare_counts(
    file_counts: Mapping[str, Mapping[str, int]],
    list_counts: Mapping[str, Mapping[str, int]],
) -> list[dict[str, object]]:
    differences: list[dict[str, object]] = []
    for split in DEFAULT_SPLITS:
        class_ids = sorted(set(file_counts[split]) | set(list_counts[split]))
        for class_id in class_ids:
            actual = int(file_counts[split].get(class_id, 0))
            expected = int(list_counts[split].get(class_id, 0))
            if actual != expected:
                differences.append(
                    {
                        "split": split,
                        "class_id": class_id,
                        "actual_files": actual,
                        "split_list_entries": expected,
                        "difference": actual - expected,
                    }
                )
    return differences


def choose_counts(
    dataset_root: Path,
    source: str,
    skip_validation: bool,
) -> tuple[
    dict[str, dict[str, int]],
    str,
    list[str],
    list[dict[str, object]],
]:
    images_available = has_image_splits(dataset_root)
    lists_available = has_split_lists(dataset_root)

    if source == "files" and not images_available:
        raise FileNotFoundError("train/, val/ and test/ are required for --count-source files.")
    if source == "split-lists" and not lists_available:
        raise FileNotFoundError(
            "metadata/splits_inat19/{train,val,test} is required for "
            "--count-source split-lists."
        )

    chosen_source = source
    if source == "auto":
        if images_available:
            chosen_source = "files"
        elif lists_available:
            chosen_source = "split-lists"
        else:
            raise FileNotFoundError(
                "No image split directories or metadata split lists were found."
            )

    if chosen_source == "files":
        main_counts, warnings = count_from_files(dataset_root)
    else:
        main_counts, warnings = count_from_split_lists(dataset_root)

    differences: list[dict[str, object]] = []
    if (
        not skip_validation
        and images_available
        and lists_available
    ):
        if chosen_source == "files":
            list_counts, list_warnings = count_from_split_lists(dataset_root)
            differences = compare_counts(main_counts, list_counts)
            warnings.extend(list_warnings)
        else:
            file_counts, file_warnings = count_from_files(dataset_root)
            differences = compare_counts(file_counts, main_counts)
            warnings.extend(file_warnings)

    return main_counts, chosen_source, warnings, differences


def global_group(category: Mapping[str, object]) -> str:
    kingdom = str(category["kingdom"])
    if kingdom in {"Plantae", "Fungi"}:
        return kingdom
    return str(category["class"])


def build_species_frame(
    categories: Sequence[Mapping[str, object]],
    counts: Mapping[str, Mapping[str, int]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for category in categories:
        category_id = int(category["id"])
        class_id = f"nat{category_id:04d}"
        row: dict[str, object] = {
            "category_id": category_id,
            "class_id": class_id,
            "global_group": global_group(category),
            "kingdom": str(category["kingdom"]),
            "phylum": str(category["phylum"]),
            "class": str(category["class"]),
            "order": str(category["order"]),
            "family": str(category["family"]),
            "genus": str(category["genus"]),
            "species": str(category["name"]),
        }
        for split in DEFAULT_SPLITS:
            row[split] = int(counts[split].get(class_id, 0))
        row["total"] = sum(int(row[split]) for split in DEFAULT_SPLITS)
        rows.append(row)

    frame = pd.DataFrame(rows)
    known = set(frame["class_id"])
    unexpected = sorted(
        {
            class_id
            for split in DEFAULT_SPLITS
            for class_id in counts[split]
            if class_id not in known
        }
    )
    if unexpected:
        raise ValueError(
            "The dataset contains class directories absent from categories.json: "
            + ", ".join(unexpected[:20])
        )

    group_order = {name: index for index, name in enumerate(GLOBAL_GROUP_ORDER)}
    frame["_group_sort"] = frame["global_group"].map(
        lambda value: group_order.get(value, len(group_order))
    )
    frame = frame.sort_values(
        ["_group_sort", "class", "order", "family", "genus", "species"],
        kind="stable",
    ).drop(columns="_group_sort")
    return frame.reset_index(drop=True)


def summarize(
    species: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    grouped = species.groupby(list(group_columns), sort=False, dropna=False)
    summary = grouped.agg(
        classes=("class", "nunique"),
        orders=("order", "nunique"),
        families=("family", "nunique"),
        species_count=("species", "nunique"),
        train=("train", "sum"),
        val=("val", "sum"),
        test=("test", "sum"),
        total=("total", "sum"),
    )
    return summary.reset_index()


def export_csv_tables(
    output_dir: Path,
    species: pd.DataFrame,
    global_summary: pd.DataFrame,
    class_summary: pd.DataFrame,
    order_summary: pd.DataFrame,
) -> None:
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "species_counts.csv": species,
        "global_group_summary.csv": global_summary,
        "class_summary.csv": class_summary,
        "order_summary.csv": order_summary,
    }
    for filename, frame in tables.items():
        path = csv_dir / filename
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"[export] {path}")


def blend(color: str, white_ratio: float = 0.84) -> tuple[float, float, float]:
    red, green, blue = to_rgb(color)
    return (
        red * (1.0 - white_ratio) + white_ratio,
        green * (1.0 - white_ratio) + white_ratio,
        blue * (1.0 - white_ratio) + white_ratio,
    )


def group_color(name: str) -> str:
    return GROUP_COLORS.get(name, "#607D8B")


def format_integer(value: object, language: str) -> str:
    integer = int(value)
    if language == "fr":
        return f"{integer:,}".replace(",", "\u202f")
    return f"{integer:,}"


def render_summary_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
    labels: Sequence[str],
    output_stem: Path,
    title: str,
    subtitle: str,
    row_color_column: str,
    language: str,
    dpi: int,
    figsize: tuple[float, float],
    font_size: float,
    column_widths: Sequence[float] | None = None,
) -> None:
    numeric_columns = {
        "classes",
        "orders",
        "families",
        "species_count",
        "train",
        "val",
        "test",
        "total",
    }
    table_rows: list[list[str]] = []
    for _, row in frame.iterrows():
        table_rows.append(
            [
                format_integer(row[column], language)
                if column in numeric_columns
                else str(row[column])
                for column in columns
            ]
        )

    total_row: list[str] = []
    for column in columns:
        if column == columns[0]:
            total_row.append("Total")
        elif column == "classes":
            total_row.append(format_integer(frame["classes"].sum(), language))
        elif column == "orders":
            total_row.append(format_integer(frame["orders"].sum(), language))
        elif column == "families":
            total_row.append(format_integer(frame["families"].sum(), language))
        elif column == "species_count":
            total_row.append(format_integer(frame["species_count"].sum(), language))
        elif column in {"train", "val", "test", "total"}:
            total_row.append(format_integer(frame[column].sum(), language))
        else:
            total_row.append("—")
    table_rows.append(total_row)

    fig, axis = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#F5F7FA")
    axis.set_facecolor("#F5F7FA")
    axis.axis("off")
    fig.text(
        0.055,
        0.958,
        title,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color="#15395B",
    )
    fig.text(
        0.055,
        0.900,
        subtitle,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#5F6B7A",
    )

    table = axis.table(
        cellText=table_rows,
        colLabels=labels,
        cellLoc="right",
        colLoc="center",
        colWidths=column_widths,
        bbox=[0.04, 0.03, 0.92, 0.84],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)

    row_count = len(table_rows)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#D8DEE8")
        cell.set_linewidth(0.55)
        cell.PAD = 0.045
        if row_index == 0:
            cell.set_facecolor("#15395B")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_ha("center")
            continue

        data_index = row_index - 1
        if data_index == row_count - 1:
            cell.set_facecolor("#2F4858")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            row_key = str(frame.iloc[data_index][row_color_column])
            base = group_color(row_key)
            if column_index == 0:
                cell.set_facecolor(blend(base, 0.72))
                cell.get_text().set_color("#14213D")
                cell.get_text().set_fontweight("bold")
            elif data_index % 2:
                cell.set_facecolor("#F8FAFC")
            else:
                cell.set_facecolor("white")

        if column_index == 0:
            cell.get_text().set_ha("left")

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(f"[export] {output_stem.with_suffix('.png')}")
    print(f"[export] {output_stem.with_suffix('.pdf')}")


def render_species_pdf(
    species: pd.DataFrame,
    output_path: Path,
    language: str,
    rows_per_page: int,
) -> None:
    labels = TEXT[language]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output_path) as pdf:
        for order_name, order_frame in species.groupby("order", sort=False):
            order_frame = order_frame.reset_index(drop=True)
            pages = max(1, math.ceil(len(order_frame) / rows_per_page))
            tax_class = str(order_frame.iloc[0]["class"])
            group_name = str(order_frame.iloc[0]["global_group"])
            accent = group_color(group_name)

            for page_index in range(pages):
                start = page_index * rows_per_page
                page_frame = order_frame.iloc[start : start + rows_per_page]
                rows = []
                for _, row in page_frame.iterrows():
                    rows.append(
                        [
                            str(row["species"]),
                            str(row["family"]),
                            str(row["genus"]),
                            format_integer(row["train"], language),
                            format_integer(row["val"], language),
                            format_integer(row["test"], language),
                            format_integer(row["total"], language),
                        ]
                    )

                fig, axis = plt.subplots(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("#F5F7FA")
                axis.axis("off")
                fig.text(
                    0.055,
                    0.965,
                    labels["detail_title"],
                    ha="left",
                    va="top",
                    fontsize=15,
                    fontweight="bold",
                    color="#15395B",
                )
                fig.text(
                    0.055,
                    0.927,
                    f"{tax_class}  ›  {order_name}",
                    ha="left",
                    va="top",
                    fontsize=13,
                    fontweight="bold",
                    color=accent,
                )
                summary = (
                    f"{len(order_frame):,} {labels['species_count'].lower()} · "
                    f"{int(order_frame['total'].sum()):,} {labels['images']} · "
                    f"{labels['page']} {page_index + 1}/{pages}"
                )
                if language == "fr":
                    summary = summary.replace(",", "\u202f")
                fig.text(
                    0.055,
                    0.900,
                    summary,
                    ha="left",
                    va="top",
                    fontsize=9,
                    color="#5F6B7A",
                )

                table = axis.table(
                    cellText=rows,
                    colLabels=[
                        labels["species"],
                        labels["family"],
                        labels["genus"],
                        labels["train"],
                        labels["val"],
                        labels["test"],
                        labels["total"],
                    ],
                    cellLoc="right",
                    colLoc="center",
                    colWidths=[0.26, 0.18, 0.17, 0.095, 0.085, 0.085, 0.105],
                    bbox=[0.04, 0.055, 0.92, 0.80],
                )
                table.auto_set_font_size(False)
                table.set_fontsize(7.5)

                for (row_index, column_index), cell in table.get_celld().items():
                    cell.set_edgecolor("#D8DEE8")
                    cell.set_linewidth(0.45)
                    cell.PAD = 0.035
                    if row_index == 0:
                        cell.set_facecolor("#15395B")
                        cell.get_text().set_color("white")
                        cell.get_text().set_fontweight("bold")
                        cell.get_text().set_ha("center")
                    else:
                        cell.set_facecolor("#F8FAFC" if row_index % 2 == 0 else "white")
                        if column_index in {0, 1, 2}:
                            cell.get_text().set_ha("left")
                        if column_index == 0:
                            cell.get_text().set_fontstyle("italic")

                pdf.savefig(fig, bbox_inches="tight", facecolor=fig.get_facecolor())
                plt.close(fig)
    print(f"[export] {output_path}")


def write_validation_outputs(
    output_dir: Path,
    source: str,
    species: pd.DataFrame,
    categories_path: Path,
    warnings: Sequence[str],
    differences: Sequence[Mapping[str, object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if differences:
        difference_path = output_dir / "count_mismatches.csv"
        pd.DataFrame(differences).to_csv(
            difference_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[validation] {len(differences):,} mismatches: {difference_path}")

    zero_count = species.loc[species["total"] == 0, "class_id"].tolist()
    lines = [
        "iNaturalist-19-H dataset statistics validation",
        "=" * 49,
        f"Count source: {source}",
        f"Taxonomy file: {categories_path}",
        f"Species: {len(species):,}",
        f"Orders: {species['order'].nunique():,}",
        f"Classes: {species['class'].nunique():,}",
        f"Train images: {int(species['train'].sum()):,}",
        f"Validation images: {int(species['val'].sum()):,}",
        f"Test images: {int(species['test'].sum()):,}",
        f"Total images: {int(species['total'].sum()):,}",
        f"Species with zero images: {len(zero_count):,}",
        f"File/list mismatches: {len(differences):,}",
        "",
    ]
    if zero_count:
        lines.extend(["Classes with zero images:", *[f"- {value}" for value in zero_count], ""])
    if warnings:
        lines.extend(["Warnings:", *[f"- {value}" for value in warnings], ""])
    if differences:
        lines.append("See count_mismatches.csv for details.")
    else:
        lines.append("Validation status: OK")

    report_path = output_dir / "validation_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[export] {report_path}")


def render_all_figures(
    output_dir: Path,
    species: pd.DataFrame,
    global_summary: pd.DataFrame,
    class_summary: pd.DataFrame,
    order_summary: pd.DataFrame,
    language: str,
    dpi: int,
    rows_per_page: int,
    detailed_pdf: bool,
) -> None:
    labels = TEXT[language]
    figures_dir = output_dir / "figures"

    render_summary_table(
        global_summary,
        columns=(
            "global_group",
            "classes",
            "orders",
            "species_count",
            "train",
            "val",
            "test",
            "total",
        ),
        labels=(
            labels["group"],
            labels["classes"],
            labels["orders"],
            labels["species_count"],
            labels["train"],
            labels["val"],
            labels["test"],
            labels["total"],
        ),
        output_stem=figures_dir / "global_summary",
        title=labels["global_title"],
        subtitle=labels["global_subtitle"],
        row_color_column="global_group",
        language=language,
        dpi=dpi,
        figsize=(12.5, 5.7),
        font_size=9.2,
        column_widths=(0.18, 0.09, 0.09, 0.105, 0.13, 0.11, 0.11, 0.13),
    )

    render_summary_table(
        class_summary,
        columns=(
            "class",
            "orders",
            "families",
            "species_count",
            "train",
            "val",
            "test",
            "total",
        ),
        labels=(
            labels["class"],
            labels["orders"],
            labels["families"],
            labels["species_count"],
            labels["train"],
            labels["val"],
            labels["test"],
            labels["total"],
        ),
        output_stem=figures_dir / "class_summary",
        title=labels["class_title"],
        subtitle=labels["class_subtitle"],
        row_color_column="class",
        language=language,
        dpi=dpi,
        figsize=(12.5, 7.2),
        font_size=8.9,
        column_widths=(0.20, 0.09, 0.09, 0.105, 0.13, 0.11, 0.11, 0.13),
    )

    render_summary_table(
        order_summary,
        columns=(
            "order",
            "families",
            "species_count",
            "train",
            "val",
            "test",
            "total",
        ),
        labels=(
            labels["order"],
            labels["families"],
            labels["species_count"],
            labels["train"],
            labels["val"],
            labels["test"],
            labels["total"],
        ),
        output_stem=figures_dir / "order_summary",
        title=labels["order_title"],
        subtitle=labels["order_subtitle"],
        row_color_column="class",
        language=language,
        dpi=dpi,
        figsize=(12.5, 16.0),
        font_size=7.7,
        column_widths=(0.23, 0.10, 0.12, 0.14, 0.12, 0.12, 0.14),
    )

    if detailed_pdf:
        render_species_pdf(
            species,
            figures_dir / "species_by_order.pdf",
            language=language,
            rows_per_page=rows_per_page,
        )


def print_summary(species: pd.DataFrame, output_dir: Path, source: str) -> None:
    print("\nDone")
    print("----")
    print(f"Count source : {source}")
    print(f"Species      : {len(species):,}")
    print(f"Classes      : {species['class'].nunique():,}")
    print(f"Orders       : {species['order'].nunique():,}")
    print(f"Train        : {int(species['train'].sum()):,}")
    print(f"Validation   : {int(species['val'].sum()):,}")
    print(f"Test         : {int(species['test'].sum()):,}")
    print(f"Total        : {int(species['total'].sum()):,}")
    print(f"Results      : {output_dir}")


def main() -> int:
    args = parse_args()
    dataset_root = expand(args.dataset_root)
    output_dir = expand(args.output_dir)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72.")
    if args.rows_per_page < 5:
        raise ValueError("--rows-per-page must be at least 5.")

    categories_path = resolve_categories_json(
        dataset_root,
        args.categories_json,
        args.offline,
    )
    categories = load_categories(categories_path)
    counts, source, warnings, differences = choose_counts(
        dataset_root,
        args.count_source,
        args.skip_validation,
    )
    species = build_species_frame(categories, counts)

    global_summary = summarize(species, ("global_group",))
    class_summary = summarize(species, ("global_group", "kingdom", "class"))
    order_summary = summarize(
        species,
        ("global_group", "kingdom", "class", "order"),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_csv_tables(
        output_dir,
        species,
        global_summary,
        class_summary,
        order_summary,
    )
    write_validation_outputs(
        output_dir,
        source,
        species,
        categories_path,
        warnings,
        differences,
    )
    render_all_figures(
        output_dir,
        species,
        global_summary,
        class_summary,
        order_summary,
        language=args.language,
        dpi=args.dpi,
        rows_per_page=args.rows_per_page,
        detailed_pdf=not args.no_detailed_pdf,
    )
    print_summary(species, output_dir, source)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        message = textwrap.fill(str(exc), width=100)
        print(f"\nERROR: {message}", file=sys.stderr)
        raise SystemExit(1)
