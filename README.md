# COCASS benchmarking: object detectors for symbols on historical maps

Training, inference and evaluation code used to compare three families of object detectors on the symbols of the 18th-century Cassini map of France (hamlets, parish churches, castles, mills…), using the [COCASS](https://github.com/CRH-EHESS/cocass) datasets, which mix hand-annotated map sheets with synthetic maps:

- **YOLOv10** (Ultralytics),
- **DETR** (Hugging Face Transformers, ResNet-101 backbone),
- **Faster R-CNN** (Detectron2).

The best model, a YOLOv10x, is published as [YOLASS 1.0](https://huggingface.co/crh-ehess/yolass-1.0).

## Results (2024)

Test set: sheet 9 of the Library of Congress edition of the Cassini map, **never seen during training**: 997 crops of 1280 × 1280 px, 21,638 annotated symbols, 17 categories (see the [legend](https://github.com/CRH-EHESS/cocass/blob/main/resources/legend.csv)). Predictions made with SAHI, filtered by confidence, aspect ratio and overlap (`filter_annotations` in `notebooks/utils/data_cleaning.py`), and evaluated with FiftyOne at IoU 0.5 (`notebooks/benchmarking.ipynb`).

| Model | Precision (micro) | Recall (micro) | F1 (micro) | F1 (macro) | mAP@[.5:.95] (FiftyOne) |
|---|---|---|---|---|---|
| YOLOv10x (= YOLASS 1.0) | **0.92** | **0.77** | **0.84** | **0.39** | **0.23** |
| Faster R-CNN R50-FPN (Detectron2) | 0.88 | 0.74 | 0.80 | 0.33 | 0.20 |
| DETR | 0.80 | 0.76 | 0.78 | 0.30 | 0.15 |

Frequent symbols are well detected (YOLO F1: hamlet 0.89, house 0.85, watermill 0.74, parish church 0.74), rare ones are not (abbey, calvary, manor house, gallows, priory: F1 ≤ 0.30). Macro averages and the mAP include categories absent from the test sheet. Per-category reports are in the outputs of `notebooks/benchmarking.ipynb`.

## Repository structure

```
├── notebooks/            the workflow, to run in this order (see notebooks/Pipeline.md)
│   ├── data_processing.ipynb                              COCO → YOLO conversion, augmentation, splits
│   ├── training_yolo.ipynb / training_detr.ipynb / training_detectron2.ipynb
│   ├── *_inferences_with_fiftyone_and_sahi.ipynb          sliced inference and visual inspection
│   ├── yolo_evaluating.ipynb                              evaluation of a YOLO model
│   ├── benchmarking.ipynb                                 comparison of the three models
│   └── utils/            helpers (notebook setup, prediction export, filtering, confusion matrices)
├── datasets/             dataset conversion, augmentation (albumentations) and visualisation
├── models/
│   ├── detr/             DETR wrapper (PyTorch Lightning)
│   └── detectron2/       Detectron2 configurations (3, 15 and 17 classes)
├── tests/                unit tests (python -m pytest tests)
├── data/                 put the datasets here (not versioned)
├── outputs/              trained weights (not versioned)
├── runs/                 training logs (not versioned)
└── docs/                 frozen 2024 environment
```

## Installation

Python ≥ 3.10 and, for training, an NVIDIA GPU (the models were trained with CUDA 12.4).

```bash
git clone https://github.com/CRH-EHESS/cocass-benchmarking.git
cd cocass-benchmarking
python -m venv .venv && source .venv/bin/activate
# 1. PyTorch for your platform: https://pytorch.org/get-started/locally/
# 2. the other dependencies
pip install -r requirements.txt
# 3. Detectron2 (only for Faster R-CNN)
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

`docs/pip-freeze-2024-09.txt` lists the exact environment used in 2024 (Windows, CUDA 12.4).

## Data

The notebooks expect the datasets in `data/`:

```
data/
├── coco_datasets/
│   ├── Cocass/            base dataset: crops of sheets 6, 8, 52, 165 + synthetic maps, train/val splits
│   ├── Cocass_aug/        Cocass + augmented images (training set of the published models)
│   └── tests/Cassini_009_LoC/   test set (sheet 9)
└── yolo_datasets/
    └── Yolass_aug/        Cocass_aug in YOLO format
```

All of them are published with the COCASS datasets on Zenodo (CC BY-NC 4.0, [doi:10.5281/zenodo.25494598](https://doi.org/10.5281/zenodo.25494598)). `Cocass_aug` and `Yolass_aug` are also available in the [YOLASS 1.0 repository](https://huggingface.co/crh-ehess/yolass-1.0/tree/main) on Hugging Face. To build new datasets, see the [COCASS pipeline](https://github.com/CRH-EHESS/cocass/tree/main/pipeline).

Weights of the DETR and Faster R-CNN models are published on Zenodo ([doi:10.5281/zenodo.25494594](https://doi.org/10.5281/zenodo.25494594)); the YOLO model is [YOLASS 1.0](https://huggingface.co/crh-ehess/yolass-1.0) on Hugging Face. Its predictions on 174 sheets of the map are on Zenodo ([doi:10.5281/zenodo.25494568](https://doi.org/10.5281/zenodo.25494568)).

## Usage

Run the notebooks from the `notebooks/` folder, in the order given in [`notebooks/Pipeline.md`](notebooks/Pipeline.md): data processing, training, inference, benchmarking. Paths at the top of each notebook point to `data/`, `outputs/` and `runs/`. Notebook outputs (training logs, plots, reports) from the 2024 runs are kept for reference.

To apply YOLASS to a full map sheet, use sliced inference, as in `notebooks/yolo_inferences_with_fiftyone_and_sahi.ipynb`:

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(model_type="yolov8", model_path="yolass_1-0.pt",
                                           confidence_threshold=0.5, device="cuda:0")
result = get_sliced_prediction("Cassini_009_LoC.jpg", model,
                               slice_height=640, slice_width=640,
                               overlap_height_ratio=0.2, overlap_width_ratio=0.2)
result.to_coco_annotations()
```

`cocogeo` from the [`cocass` package](https://github.com/CRH-EHESS/cocass/tree/main/cocass_python) turns such COCO predictions on a georeferenced sheet into a GIS layer.

## Changes since the 2024 internship

- `build_confusion_matrix` (`notebooks/utils/benchmarking.py`) counted false negatives and false positives in the wrong cells; it is fixed and tested (`tests/test_confusion_matrix.py`). The confusion matrices shown in 2024 were produced by Ultralytics and are not affected.
- Detectron2 configurations and docstrings recovered from the development repository.
- `requirements.txt` lists direct dependencies only; the frozen 2024 environment moved to `docs/`.

## Authors

- Charles Sutty (CRH, EHESS): benchmark, training and evaluation code
- Charlotte Berthier (CRH, EHESS): training data ([COCASS](https://github.com/CRH-EHESS/cocass)), ORCID [0009-0004-2219-1474](https://orcid.org/0009-0004-2219-1474)
- Carmen Brando (CRH, EHESS), ORCID [0000-0001-7098-3522](https://orcid.org/0000-0001-7098-3522)
- Bertrand Duménieu (CRH, EHESS), ORCID [0000-0002-2517-2058](https://orcid.org/0000-0002-2517-2058)

Work carried out in 2024 at the Centre de Recherches Historiques (UMR 8558, EHESS / CNRS) and the EHESS geomatics platform.

## License and citation

Code: MIT ([`LICENSE`](LICENSE)). Note that Ultralytics, used to train and run YOLO models, is distributed under AGPL-3.0, which applies to YOLO models and to software built on it. Datasets: CC BY-NC 4.0.

Cite with [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
