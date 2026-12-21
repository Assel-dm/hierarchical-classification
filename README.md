# Hierarchical classification on iNaturalist

This archive combines ConvNeXt-Tiny experiments on iNaturalist-19-H and the Mini and Full Mammalia and Insecta subsets of iNaturalist 2021. Methods include cross-entropy, HXE, soft labels, Soft Cousin and HAF with its ablations.

The source baseline is Git commit 3695048b3c9f33e9c29f25e6e0a0c417664efd41. The CALMIP and Sureli copies supplied diagnostic fixes, checks and job scripts. The original weights, images, reports and predictions are separate. The Small Collemboles loader remains because main.py imports it. No pilot runs are included.

## December 2026 archive

| Coverage | Count |
|---|---:|
| Campaigns | 17 |
| Best checkpoints | 88 |
| Runs with the required validation files | 84 |
| Additional test evaluations, iNat19-H full v1 only | 11 |
| Runs held for review | 4 |
| Original HTML reports found | 16 |

Open [the offline experiment browser](archive/index.html) locally to filter by dataset, split or method. The index includes [metrics](archive/metrics.csv), [checkpoint hashes](archive/runs.csv), [campaigns](archive/campaigns.csv) and [external archives](archive/assets.csv). CSV files use a semicolon delimiter. The original HAF Insecta Full report was unavailable. A [reconstructed summary](archive/insecta_full_haf.md) records the available evidence.

The asset manifest covers 39 ZIP files. Keep them outside Git. Their paths identify the original categories. The 16 weight archives and 18 result archives are separate from five review archives. The latter can contain ancillary files as well as incomplete runs. A review archive does not necessarily mean a campaign failed. Some original campaign reports may include partial results.

To check the downloaded assets, place the ZIP files in the relative directories shown in [SHA256SUMS](archive/SHA256SUMS). From the root of the asset directory run `sha256sum -c /path/to/this/repository/archive/SHA256SUMS`. Restore all parts of one campaign to the same empty directory. Review archives should be examined separately. The manifest documents local assets and does not imply online availability.

## Installation and verification

Use Python 3.10 or later in a fresh environment. Select compatible PyTorch and torchvision builds for your hardware. The versions recorded per campaign are in experiments/profiles.json. The dependency list does not lock the entire environment.

```bash
# Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
python -m pip install -r requirement.txt

# Inspect the experiment configuration
python config.py

# Run the verification tests
python -m unittest -v test_archive
```

The tests cover all 17 profiles and their 88 recorded run directories, weighted diagnostic aggregation on synthetic CPU batches and Soft Cousin target invariants. They do not download data or test trained weights.

## Data

Set HC_DATASET_ROOT to the prepared subset itself. The default base is WORK if defined, otherwise your home directory.

- For iNaturalist-19-H, use train, val and test class folders and inaturalist19_isa.txt at the root or under metadata. HC_ISA_FILE and HC_CATEGORIES_FILE override metadata locations. The categories file is optional for the main loader.
- For iNaturalist 2021, select the Mammalia or Insecta folder containing dataset_info.json, taxonomy.json, train.json, validation.json, test.json and the referenced images. Use the same group and size as the campaign.
- The preparation folder contains historical utilities. Inspect their help and inputs first. The optional iNat19 table utility may need its own metadata/categories.json from the private preparation archive and its own requirements. The table utility README describes the original distribution.

## Replay a campaign

```bash
export HC_PROFILE=inat21_mammalia_full_soft_cousin_v1
export HC_DATASET_ROOT="$HOME/datasets/inat21_subset_full/Mammalia"
export HC_OUTPUT_ROOT="$HOME/results/hc_replay"
python config.py
```

Check the printed dataset and output paths. Run `python main.py` only when ready to launch all experiments listed for the profile. A pretrained backbone may require network access or an existing model cache. The default profile is inat19h_soft_cousin_v1. HC_DEVICE accepts auto, cpu or cuda. HC_WORKERS overrides the number of loader processes.

Keep replay outputs separate from original results. Training, resume, validation, previews and plots are enabled. Test evaluation and probability export are disabled by default. These switches are reconstruction choices. Change them in config.py if needed. The scripts in calmip/ are site-specific examples. Submit from the project root after creating logs/. The five batch files select example profiles and accept an explicit HC_PROFILE. The older calmip/config_mammalia.py is a historical example only.

## Evidence and limits

experiments/runs.csv records every directory with metadata in the supplied archive. A completion_marker of 1 means complete.json was present. A zero needs inspection of the full backup. A marker does not establish checkpoint integrity. The order follows the archive inventory and may differ from the execution order. All recorded seeds are 42.

The current implementation handles all profiles. The recorded loss_version, model metadata and environment fields document historical runs. They do not automatically restore earlier source revisions or override every constant in the current implementation. In particular, recheck HAF v1 against historical outputs. Validate split counts, taxonomy and evaluation settings before comparing metrics. Never point a replay at a preserved campaign.
