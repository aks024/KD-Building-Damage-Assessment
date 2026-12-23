# Knowledge-Distillation-Based Building Damage Assessment

A multimodal deep learning project for **building-level post-disaster damage assessment** using pre- and post-disaster satellite imagery. The project investigates how optical imagery and Synthetic Aperture Radar (SAR) can be combined through knowledge distillation to support damage classification when one or more modalities are unavailable.

## Project Overview

The system classifies buildings into four damage categories:

| Class | Damage level |
|---|---|
| 0 | No damage |
| 1 | Minor damage |
| 2 | Major damage |
| 3 | Destroyed |

It uses pre- and post-disaster imagery from the xBD dataset and Sentinel-1 SAR data from xBD-S12. The central research objective is to investigate multimodal teacher–student learning and the transfer of damage-related knowledge from a multimodal model to modality-specific students.

## Model Architecture

The project contains five model configurations:

| Model | Architecture | Role |
|---|---|---|
| **M1** | Siamese Swin Transformer-Tiny | Optical-only baseline |
| **M2** | Siamese VMamba | SAR-only baseline |
| **M3** | Swin Transformer-Large + VMamba-Small | Multimodal teacher |
| **M4** | Optical student based on M1 | Knowledge distillation from M3 optical predictions |
| **M5** | SAR student based on M2 | Knowledge distillation from M3 multimodal predictions |

**Knowledge distillation:** M3 acts as the multimodal teacher. M4 and M5 investigate transferring its learned representations and predictions to students that operate with individual modalities.

The M5 experiments include reliability-weighted, class-balanced distillation strategies.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Vision Models | timm, Swin Transformer |
| State-space Models | VMamba |
| Data Processing | NumPy, Pandas, OpenCV |
| Evaluation | Scikit-learn |
| Dashboard Frontend | React, Vite, JavaScript |
| Geospatial Visualization | Leaflet, React Leaflet |
| Backend | FastAPI |
| Development | Git, GitHub, macOS |

## Key Findings

- A multimodal teacher–student framework provides a basis for transferring knowledge from combined optical and SAR inputs to modality-specific models.
- Optical-only students can learn useful damage-related information from the multimodal teacher.
- Validation performance does not necessarily translate to unseen disaster events. This highlights the importance of event-held-out evaluation and robust generalization.
- Class imbalance and differences between disaster events remain significant challenges, particularly for minority damage categories.
- Reliability-weighted and class-balanced distillation are being investigated to improve SAR student learning.

**Evaluation approach:** The experiments use event-based data splits to assess generalization beyond the disaster events observed during training. Metrics include accuracy, macro-F1, damaged-class macro-F1, and per-event evaluation.

## TerraVision Dashboard

TerraVision is the project's interactive geospatial interface for exploring building footprints, selecting model configurations, and visualizing building damage assessment outputs.

### Dashboard Screenshots

| Dashboard overview | Model selection |
|---|---|
| ![Dashboard overview](docs/screenshots/01-dashboard-overview.png) | ![Model selection](docs/screenshots/02-model-selection.png) |

| Geospatial map | Building footprints |
|---|---|
| ![Geospatial map](docs/screenshots/03-geospatial-map.png) | ![Building footprints](docs/screenshots/04-building-footprints.png) |

| Damage prediction | Model inference |
|---|---|
| ![Damage prediction](docs/screenshots/05-damage-prediction.png) | ![Model inference](docs/screenshots/06-model-inference.png) |

| Dashboard analysis | TerraVision interface |
|---|---|
| ![Dashboard analysis](docs/screenshots/07-dashboard-analysis.png) | ![TerraVision interface](docs/screenshots/08-terravision-interface.png) |

## Project Architecture

![Overall architecture](docs/architecture/OVERALL_ARCHITECTURE.png)

## Repository Structure

```text
KD-Building-Damage-Assessment/
├── configs/          # Model and training configurations
├── dashboard/       # React frontend and FastAPI backend
├── docs/             # Architecture, screenshots and documentation
├── models/           # M1, M2 and M3 model definitions
├── scripts/          # Training, evaluation and analysis scripts
├── requirements.txt
└── README.md
```

## Research Status

This repository contains the research implementation, model definitions, training and evaluation scripts, and TerraVision dashboard. Experimental findings are ongoing; reported results should be interpreted in the context of their respective validation and held-out test splits.

Dataset files and trained checkpoints are not included in this repository.

## License

The project source code is provided for research and educational purposes. Refer to the included third-party license documentation for VMamba licensing information.