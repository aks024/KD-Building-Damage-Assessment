# Knowledge Distillation for Multimodal Building Damage Assessment

**Research status: Work in Progress**

This repository contains selected model architectures, knowledge-distillation training pipelines, experiment configurations, and the TerraVision dashboard for a research project on building-level damage assessment using multimodal remote-sensing imagery.

## Research task

The objective is to classify building damage using pre-event and post-event optical and Synthetic Aperture Radar (SAR) imagery.

Four damage categories are considered:

| Label | Damage category |
|---|---|
| 0 | No damage |
| 1 | Minor damage |
| 2 | Major damage |
| 3 | Destroyed |

## Model variants

The project contains three architecture definitions and two knowledge-distillation training variants. M4 reuses the M1 architecture, and M5 reuses the M2 architecture.

| Model | Architecture / role | Description |
|---|---|---|
| M1 | Siamese Swin-Tiny | Optical baseline |
| M2 | Siamese VMamba | SAR baseline |
| M3 | Swin-Large + VMamba-Small | Multimodal teacher |
| M4 | Optical student | M1 student distilled from M3 optical-only logits |
| M5 | SAR student | M2 student trained using reliability-weighted distillation from M3 fused logits (V5 training pipeline) |

## Architecture

![Overall architecture](docs/architecture/OVERALL_ARCHITECTURE.png)

## Repository structure

```text
models/
  m1_optical.py
  m2_sar.py
  m3_multimodal_teacher.py

scripts/
  train_m4_optical_kd.py
  train_m5_sar_kd_v5.py
  kd3_optical_dataset.py
  kd3_dataset_shared.py
  kd3_multimodal_dataset.py

configs/
  m4_optical_kd.json
  m5_sar_kd_v5.json

dashboard/
  backend/
  src/
  public/

docs/
  architecture/
  screenshots/
  third_party/


## TerraVision Dashboard Screenshots

### Dashboard overview
![Dashboard overview](docs/screenshots/01-dashboard-overview.png)

### Model selection
![Model selection](docs/screenshots/02-model-selection.png)

### Geospatial map
![Geospatial map](docs/screenshots/03-geospatial-map.png)

### Building footprints
![Building footprints](docs/screenshots/04-building-footprints.png)

### Damage prediction
![Damage prediction](docs/screenshots/05-damage-prediction.png)

### Model inference
![Model inference](docs/screenshots/06-model-inference.png)

### Dashboard analysis
![Dashboard analysis](docs/screenshots/07-dashboard-analysis.png)

### TerraVision interface
![TerraVision interface](docs/screenshots/08-terravision-interface.png)
