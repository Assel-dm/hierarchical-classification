# Tableaux statistiques pour iNaturalist-19-H

Ce petit projet compte les images de `train`, `val` et `test`, relie les
dossiers `nat0000` à `nat1009` aux noms scientifiques officiels, puis crée des
tableaux propres pour un rapport, une présentation ou une annexe.

Le script est conçu pour l’arborescence suivante :

```text
~/datasets/inaturalist-19-h/
├── train/nat0000/...
├── val/nat0000/...
├── test/nat0000/...
└── metadata/
    ├── inaturalist19_isa.txt
    ├── inaturalist19_tree.pkl
    └── splits_inat19/{train,val,test}/natXXXX.txt
```

## Ce que le programme génère

Dans le répertoire de sortie :

```text
inat19_tables/
├── csv/
│   ├── species_counts.csv
│   ├── global_group_summary.csv
│   ├── class_summary.csv
│   └── order_summary.csv
├── figures/
│   ├── global_summary.png
│   ├── global_summary.pdf
│   ├── class_summary.png
│   ├── class_summary.pdf
│   ├── order_summary.png
│   ├── order_summary.pdf
│   └── species_by_order.pdf
├── validation_report.txt
└── count_mismatches.csv          # créé uniquement en cas d’écart
```

- `global_summary` est la vue courte, la plus proche du tableau donné en
  exemple.
- `class_summary` utilise strictement les classes taxonomiques.
- `order_summary` contient les 34 ordres.
- `species_by_order.pdf` est une annexe multipage contenant les 1 010 espèces,
  regroupées par ordre.
- Les CSV gardent toutes les valeurs exactes pour d’autres analyses.

## Pourquoi un fichier taxonomique supplémentaire est nécessaire

`inaturalist19_isa.txt` décrit bien les relations parent-enfant, mais ses noms
sont obfusqués (`node_XXXXXX`). Le script utilise donc le fichier officiel
`categories.json`, publié après la compétition avec les noms non obfusqués.
Il contient :

```text
kingdom → phylum → class → order → family → genus → species
```

Il ne contient pas de rang `superorder`. Pour obtenir une vue globale semblable
à celle des publications iNaturalist, le programme construit un **groupe
d’affichage** : `Plantae` et `Fungi` sont regroupés au niveau du règne, tandis
que les animaux sont regroupés par classe (`Insecta`, `Aves`, `Reptilia`,
`Amphibia`). Cette colonne est pratique visuellement, mais elle ne doit pas être
présentée comme un rang taxonomique strict.

Sources :

- compétition iNaturalist 2019 :
  <https://github.com/visipedia/inat_comp/tree/master/2019>
- protocole et partitions de Making Better Mistakes :
  <https://github.com/fiveai/making-better-mistakes>

## Installation sur le serveur

### 1. Envoyer puis décompresser le projet

Depuis le terminal de la machine locale :

```bash
scp inat19_dataset_tables.zip LOGIN@ADRESSE_IP:~/projects/
```

Puis, après connexion au serveur :

```bash
ssh LOGIN@ADRESSE_IP
cd ~/projects
unzip inat19_dataset_tables.zip
cd inat19_dataset_tables
```

### 2. Créer l’environnement Python

Le GPU n’est pas utilisé pour cette opération : le comptage et les tableaux
s’exécutent très bien sur CPU.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si `python3 -m venv` échoue sur Ubuntu/Debian :

```bash
sudo apt update
sudo apt install python3-venv
```

Si tu n’as pas les droits `sudo`, il faudra demander à l’administrateur ou
utiliser un environnement Conda déjà installé.

## Exécution recommandée

Avec ton arborescence actuelle :

```bash
cd ~/projects/inat19_dataset_tables
source .venv/bin/activate

python inat19_tables.py \
    --dataset-root ~/datasets/inaturalist-19-h \
    --output-dir ~/run/inat19_tables \
    --language en
```

Le script :

1. cherche `metadata/categories.json` dans le dataset puis dans le projet ;
2. utilise la copie officielle déjà fournie avec le projet (ou la télécharge
   si cette copie a été retirée) ;
3. compte les véritables fichiers images ;
4. compare les résultats avec `metadata/splits_inat19` ;
5. crée les CSV, PNG et PDF.

Pour des titres en français :

```bash
python inat19_tables.py \
    --dataset-root ~/datasets/inaturalist-19-h \
    --output-dir ~/run/inat19_tables_fr \
    --language fr
```

Le lanceur fourni fait la même chose avec les chemins par défaut :

```bash
./run_tables.sh
```

Il accepte aussi deux chemins personnalisés :

```bash
./run_tables.sh /chemin/vers/inaturalist-19-h /chemin/vers/resultats
```

## Lancer le calcul dans `tmux`

Même si le calcul reste raisonnablement court, `tmux` évite de le perdre si la
connexion SSH coupe :

```bash
tmux new -s inat19-tables
cd ~/projects/inat19_dataset_tables
source .venv/bin/activate
./run_tables.sh
```

Détacher la session sans arrêter le programme : `Ctrl+B`, puis `D`.

Revenir plus tard :

```bash
tmux attach -t inat19-tables
```

## Vérifications attendues

Avec les partitions officielles de Making Better Mistakes, le rapport devrait
indiquer :

| Partition | Images |
|---|---:|
| Train | 187 385 |
| Validation | 40 121 |
| Test | 40 737 |
| **Total** | **268 243** |

Il devrait également trouver 1 010 espèces, 72 genres, 57 familles, 34 ordres,
9 classes, 4 phylums et 3 règnes.

Attention : `test/` désigne ici la partition étiquetée construite par Making
Better Mistakes à partir des images iNaturalist disponibles, pas le jeu de test
aveugle original de la compétition Kaggle.

Si des images manquent, le programme crée `count_mismatches.csv` avec, pour
chaque classe et partition : nombre de fichiers présents, nombre attendu et
différence.

## Options utiles

Compter uniquement les listes de partition, sans parcourir les images :

```bash
python inat19_tables.py \
    --dataset-root ~/datasets/inaturalist-19-h \
    --output-dir ~/run/inat19_tables \
    --count-source split-lists \
    --skip-validation
```

Utiliser un `categories.json` déjà téléchargé :

```bash
python inat19_tables.py \
    --dataset-root ~/datasets/inaturalist-19-h \
    --categories-json ~/datasets/inaturalist-19-h/metadata/categories.json \
    --offline
```

Ne pas créer la longue annexe PDF :

```bash
python inat19_tables.py \
    --dataset-root ~/datasets/inaturalist-19-h \
    --output-dir ~/run/inat19_tables \
    --no-detailed-pdf
```

Afficher toutes les options :

```bash
python inat19_tables.py --help
```

## Récupérer les résultats sur la machine locale

La commande suivante doit être lancée depuis la machine locale :

```bash
scp -r LOGIN@ADRESSE_IP:~/run/inat19_tables ./inat19_tables
```

Pour une reprise de transfert plus confortable :

```bash
rsync -ahP LOGIN@ADRESSE_IP:~/run/inat19_tables/ ./inat19_tables/
```
