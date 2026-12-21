#!/usr/bin/env python3
r"""
python prepare_inat21_subsets.py \
    --source ~/datasets/inaturalist-21 \
    --output ~/datasets/inat21_subsets_mini \
    --training mini --protocol local-test --val-per-species 10

Protocoles :
  local-test : N images par espèce, prises dans train, deviennent validation ;
               les autres restent train ; le val officiel devient test
  official   : conserver train et val officiels, filtrés ; pas de test étiqueté
Le test public, sans annotations, n'est jamais lu ni copié.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import sys
import tempfile


VERSION = 1
GROUPS = ("Insecta", "Mammalia")
TAXONOMY_FIELDS = ("name", "kingdom", "phylum", "class", "order", "family",
                   "genus", "specific_epithet", "image_dir_name")


def say(message):
    print(message, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def items(path, section):
    import ijson
    with path.open("rb") as handle:
        yield from ijson.items(handle, section + ".item", use_float=True)


def selected_categories(path):
    categories = {}
    for category in items(path, "categories"):
        if category.get("class") in GROUPS:
            cid = category["id"]
            require(cid not in categories, f"ID de catégorie répété dans {path}: {cid}")
            require(all(category.get(k) for k in TAXONOMY_FIELDS),
                    f"Taxonomie incomplète pour la catégorie {cid} dans {path}")
            categories[cid] = category
    for group in GROUPS:
        require(any(c["class"] == group for c in categories.values()),
                f"Aucune catégorie {group} dans {path}")
    return categories


def initialize_db(db):
    db.executescript("""
        PRAGMA cache_size = -16384;
        CREATE TABLE images (
            source_split TEXT NOT NULL,
            image_id INTEGER NOT NULL,
            category_id INTEGER NOT NULL,
            taxon TEXT NOT NULL,
            original_path TEXT NOT NULL UNIQUE,
            token TEXT NOT NULL UNIQUE,
            image_json TEXT NOT NULL,
            annotation_json TEXT NOT NULL,
            nbytes INTEGER NOT NULL,
            selection_key TEXT NOT NULL,
            split TEXT NOT NULL,
            PRIMARY KEY (source_split, image_id)
        );
        CREATE INDEX selection ON images(category_id, source_split, selection_key);
        CREATE INDEX export ON images(taxon, split, category_id, original_path);
    """)


def ingest(db, root, json_path, source_split, destination_split, categories, seed):
    say(f"Lecture des annotations : {json_path}")
    annotations = {}
    for annotation in items(json_path, "annotations"):
        if annotation["category_id"] in categories:
            iid = annotation["image_id"]
            require(iid not in annotations,
                    f"Plusieurs annotations pour l'image {iid} dans {json_path}")
            annotations[iid] = annotation
    require(annotations, f"Aucune annotation sélectionnée dans {json_path}")
    expected = len(annotations)
    say(f"Vérification de {expected:,} images de {source_split}…")
    count, batch, devices = 0, [], set()
    insert = "INSERT INTO images VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    for img in items(json_path, "images"):
        annotation = annotations.pop(img["id"], None)
        if annotation is None:
            continue
        category = categories[annotation["category_id"]]
        relative = PurePosixPath(img["file_name"])
        require(not relative.is_absolute() and ".." not in relative.parts,
                f"Chemin non relatif ou non sûr : {relative}")
        require(len(relative.parts) == 3 and relative.parts[0] == source_split
                and relative.parts[1] == category["image_dir_name"],
                f"Chemin incohérent avec le split ou la catégorie : {relative}")
        source = root / relative
        require(source.is_file(), f"Image absente : {source}")
        info = source.stat()
        require(info.st_size > 0, f"Image vide : {source}")
        devices.add(info.st_dev)
        # Le nom UUID identifie l'image, même si son répertoire change.
        # Sa contrainte UNIQUE détecte aussi un recouvrement train/val connu.
        token = relative.name
        key = hashlib.sha256(f"{seed}:{token}".encode()).hexdigest()
        batch.append((source_split, img["id"], annotation["category_id"],
                      category["class"], str(relative), token,
                      json.dumps(img, ensure_ascii=False),
                      json.dumps(annotation, ensure_ascii=False),
                      info.st_size, key, destination_split))
        count += 1
        if len(batch) >= 5000:
            db.executemany(insert, batch)
            db.commit()
            batch.clear()
        if count % 50000 == 0:
            say(f"  {source_split}: {count:,}/{expected:,}")
    db.executemany(insert, batch)
    db.commit()
    require(not annotations, f"{len(annotations)} annotations sans image dans {json_path}")
    say(f"  {source_split}: {count:,}/{expected:,} fichiers présents")
    return devices


def assign_splits(db, categories, train_key, protocol, n_validation):
    counts = {(cid, src): n for cid, src, n in db.execute(
        "SELECT category_id, source_split, COUNT(*) FROM images GROUP BY 1, 2")}
    for cid in sorted(categories):
        n_train = counts.get((cid, train_key), 0)
        require(n_train > 0 and counts.get((cid, "val"), 0) > 0,
                f"Catégorie {cid} absente des images train ou val")
        if protocol == "local-test":
            require(n_train > n_validation,
                    f"Catégorie {cid}: {n_train} images, insuffisant pour réserver "
                    f"{n_validation} images de validation et conserver du train")
            chosen = db.execute(
                "SELECT image_id FROM images WHERE category_id=? AND source_split=? "
                "ORDER BY selection_key, original_path LIMIT ?",
                (cid, train_key, n_validation)).fetchall()
            db.executemany("UPDATE images SET split='validation' "
                           "WHERE source_split=? AND image_id=?",
                           ((train_key, iid) for (iid,) in chosen))
    db.commit()


def statistics(db, categories, splits):
    report = {}
    for group in GROUPS:
        report[group] = {
            "species": sum(c["class"] == group for c in categories.values()),
            "splits": {},
        }
        for split in splits:
            count, size = db.execute("SELECT COUNT(*), COALESCE(SUM(nbytes), 0) "
                                     "FROM images WHERE taxon=? AND split=?",
                                     (group, split)).fetchone()
            report[group]["splits"][split] = {"images": count, "image_bytes": size}
        total = sum(s["image_bytes"] for s in report[group]["splits"].values())
        summary = ", ".join(f"{s}={v['images']:,}" for s, v in report[group]["splits"].items())
        say(f"{group}: {report[group]['species']} espèces ; {summary} ; "
            f"images={total / 1024**3:.2f} Gio")
    return report


def write_json(path, payload):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def materialize(source, destination, mode):
    if destination.is_symlink():
        raise ValueError(f"Lien symbolique inattendu dans la sortie : {destination}")
    if destination.exists():
        require(destination.is_file(), f"Destination non régulière : {destination}")
        if mode == "hardlink":
            require(os.path.samefile(source, destination),
                    f"Le fichier existant n'est pas le lien attendu : {destination}")
        else:
            require(source.stat().st_size == destination.stat().st_size
                    and sha256(source) == sha256(destination),
                    f"Copie existante différente de la source : {destination}")
        return
    if mode == "hardlink":
        os.link(source, destination)
    else:
        temporary = destination.with_name(destination.name + ".partial")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)


def export_split(db, root, group_root, group, split, categories, licenses, provenance, mode):
    # Tous les splits utilisent le même ordre de classes.
    by_id = {c["id"]: c for c in categories}
    for category in categories:
        (group_root / split / category["image_dir_name"]).mkdir(parents=True, exist_ok=True)
    path = group_root / f"{split}.json"
    temporary = path.with_name(path.name + ".partial")
    where = " FROM images WHERE taxon=? AND split=? ORDER BY category_id, original_path"
    with temporary.open("w", encoding="utf-8") as out:
        out.write('{"info":')
        json.dump(provenance, out, ensure_ascii=False)
        out.write(',"licenses":')
        json.dump(licenses, out, ensure_ascii=False)
        out.write(',"categories":')
        json.dump(categories, out, ensure_ascii=False)
        out.write(',"images":[\n')
        first = True
        for count, (cid, original, raw) in enumerate(db.execute(
                "SELECT category_id, original_path, image_json" + where, (group, split)), 1):
            relative = PurePosixPath(split, by_id[cid]["image_dir_name"],
                                     PurePosixPath(original).name)
            materialize(root / original, group_root / relative, mode)
            img = json.loads(raw)
            img["original_file_name"] = original
            img["file_name"] = str(relative)
            if not first:
                out.write(',\n')
            json.dump(img, out, ensure_ascii=False)
            first = False
            if count % 25000 == 0:
                say(f"  {group}/{split}: {count:,} images préparées")
        out.write('\n],"annotations":[\n')
        first = True
        for cid, raw in db.execute("SELECT category_id, annotation_json" + where, (group, split)):
            annotation = json.loads(raw)
            annotation["class_index"] = by_id[cid]["class_index"]
            if not first:
                out.write(',\n')
            json.dump(annotation, out, ensure_ascii=False)
            first = False
        out.write('\n]}\n')
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training", choices=("mini", "full"), default="mini")
    parser.add_argument("--protocol", choices=("local-test", "official"), required=True)
    parser.add_argument("--val-per-species", type=int, default=10,
                        help="Images de train réservées par espèce pour validation (local-test)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--train-json", type=Path)
    parser.add_argument("--val-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def run(args):
    try:
        import ijson  # noqa: F401
    except ImportError:
        raise ValueError("Dépendance manquante. Exécuter : python -m pip install ijson") from None
    require(args.val_per_species > 0, "--val-per-species doit être strictement positif")
    root = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    require(root.is_dir(), f"Dossier source absent : {root}")
    require(output != root and output not in root.parents,
            "La sortie doit être distincte de la source et ne pas être son parent")
    train_key = "train_mini" if args.training == "mini" else "train"
    json_paths = {
        train_key: (args.train_json or root / f"{train_key}.json").expanduser().resolve(),
        "val": (args.val_json or root / "val.json").expanduser().resolve(),
    }
    require(all(p.is_file() for p in json_paths.values()),
            "JSON absent. Chemins attendus : " + ", ".join(map(str, json_paths.values()))
            + ". Utiliser --train-json et --val-json si nécessaire.")
    for source_split in json_paths:
        source_directory = root / source_split
        require(output != source_directory and source_directory not in output.parents,
                "La sortie ne doit pas être placée dans un dossier d'images source")
    if not args.dry_run:
        require(not output.exists() or args.resume,
                f"La sortie existe déjà : {output}. Pour reprendre, ajouter --resume.")
    say("Lecture de la taxonomie et des empreintes des annotations…")
    categories = selected_categories(json_paths["val"])
    train_categories = selected_categories(json_paths[train_key])
    require(set(categories) == set(train_categories), "Catégories différentes entre train et val")
    for cid, cat in categories.items():
        require(all(cat[k] == train_categories[cid][k] for k in TAXONOMY_FIELDS),
                f"Taxonomie différente entre train et val pour {cid}")
    config = {
        "script_version": VERSION, "source": str(root), "training": args.training,
        "protocol": args.protocol, "val_per_species": args.val_per_species,
        "seed": args.seed, "mode": args.mode, "groups": list(GROUPS),
        "source_annotations": {key: {"path": str(path), "sha256": sha256(path)}
                               for key, path in json_paths.items()},
    }
    state_file = output / "build_config.json"
    if output.exists() and not args.dry_run:
        require(state_file.is_file(), "Sortie sans build_config.json : choisir un autre dossier")
        require(json.loads(state_file.read_text(encoding="utf-8")) == config,
                "Configuration ou annotations modifiées : choisir un nouveau dossier de sortie")
    licenses = {key: list(items(path, "licenses")) for key, path in json_paths.items()}
    splits = ("train", "validation", "test") if args.protocol == "local-test" else ("train", "validation")
    with tempfile.TemporaryDirectory(prefix="inat21_index_") as temporary:
        db = sqlite3.connect(str(Path(temporary) / "index.sqlite"))
        try:
            initialize_db(db)
            devices = ingest(db, root, json_paths[train_key], train_key, "train", categories, args.seed)
            devices |= ingest(db, root, json_paths["val"], "val",
                              "test" if args.protocol == "local-test" else "validation",
                              categories, args.seed)
            assign_splits(db, categories, train_key, args.protocol, args.val_per_species)
            report = statistics(db, categories, splits)
            say("Tailles : octets des images, hors JSON et occupation des blocs sur disque.")
            if args.dry_run:
                say("Simulation terminée. Aucun dossier de sortie créé.")
                return
            ancestor = output
            while not ancestor.exists():
                ancestor = ancestor.parent
            require(args.mode != "hardlink" or devices == {ancestor.stat().st_dev},
                    "Les liens physiques exigent le même système de fichiers. "
                    "Choisir une sortie sur le même disque ou utiliser --mode copy.")
            output.mkdir(parents=True, exist_ok=args.resume)
            write_json(state_file, config)
            (output / "SUCCESS.json").unlink(missing_ok=True)
            for group in GROUPS:
                group_root = output / group
                group_root.mkdir(exist_ok=True)
                group_categories = [dict(categories[cid]) for cid in sorted(categories)
                                    if categories[cid]["class"] == group]
                for index, category in enumerate(group_categories):
                    category["class_index"] = index
                write_json(group_root / "taxonomy.json", group_categories)
                origins = {}
                for split in splits:
                    origin = "val" if (split == "test" or
                                       (args.protocol == "official" and split == "validation")) else train_key
                    origins[split] = origin
                    provenance = {
                        "dataset": "iNaturalist 2021", "group": group, "split": split,
                        "protocol": args.protocol, "original_split": origin,
                        "seed": args.seed, "val_per_species": args.val_per_species,
                        "is_official_competition_test": False,
                        "original_annotation_sha256": config["source_annotations"][origin]["sha256"],
                    }
                    say(f"Création de {group}/{split}…")
                    export_split(db, root, group_root, group, split, group_categories,
                                 licenses[origin], provenance, args.mode)
                write_json(group_root / "dataset_info.json", {
                    **report[group], "protocol": args.protocol, "training": args.training,
                    "seed": args.seed, "val_per_species": args.val_per_species,
                    "split_origins": origins, "image_paths_relative_to": ".",
                    "label_field": "class_index", "category_id_field": "id",
                    "test_note": "test = val officiel réservé pour l'évaluation finale"
                                 if args.protocol == "local-test" else "aucun test étiqueté",
                })
            write_json(output / "SUCCESS.json", {"status": "complete", "datasets": report})
            say(f"Terminé : {output}\nLe fichier SUCCESS.json confirme la fin de la préparation.")
        finally:
            db.close()


def main():
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        say("\nInterrompu. Si la sortie a été créée, relancer la même commande avec --resume.")
        return 130
    except sqlite3.IntegrityError as error:
        print(f"ERREUR : identifiant, chemin ou nom d'image répété ({error}). "
              "Vérifier les annotations et l'absence de recouvrement train/val.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
