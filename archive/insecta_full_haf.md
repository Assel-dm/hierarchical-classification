# Insecta Full · HAF validation summary

Reconstructed from the archived metrics table. The original HTML report was missing at the expected location. This document does not replace the original figures or provide a new evaluation.

Campaign `inat21_insecta_full_convnext_haf_m0p5_v1` used ConvNeXt-Tiny, seed 42, full fine-tuning and a HAF margin of 0.5. The recorded validation set has 75,780 images.

| Run | Top-1 | Macro F1 | AHD@1 | Evidence |
|---|---:|---:|---:|---|
| haf_seed42/full | 89.23% | 89.24% | 0.2145 | Validation metrics and predictions recorded |
| haf_ce_seed42/full | — | — | — | Checkpoint present. Missing completion marker, validation metrics and predictions |

No paired HAF versus HAF-CE comparison is supported here. No test metrics are present for this campaign in the inventory.
