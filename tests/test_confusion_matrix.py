"""Tests de build_confusion_matrix sur un cas construit à la main.

Lancer depuis la racine du dépôt : python -m pytest tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from utils.benchmarking import build_confusion_matrix  # noqa: E402

# Lignes = vérité terrain (hameau, moulin, clocher, fond), colonnes = prédiction.
EXPECTED = np.array([
    [1, 0, 0, 0],  # hameau correctement détecté
    [0, 0, 1, 0],  # moulin prédit comme clocher
    [0, 0, 0, 2],  # deux clochers manqués (faux négatifs)
    [0, 1, 0, 0],  # un moulin prédit sans vérité terrain (faux positif)
])


@pytest.mark.parametrize("first_id", [0, 1])
def test_build_confusion_matrix(tmp_path, first_id):
    c = lambda i: first_id + i  # noqa: E731
    cats = [{"id": c(i), "name": n} for i, n in enumerate(["hameau", "moulin", "clocher"])]
    imgs = [{"id": 1, "file_name": "A.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "B.jpg", "width": 100, "height": 100}]
    gt = {"images": imgs, "categories": cats, "annotations": [
        {"id": 1, "image_id": 1, "category_id": c(0), "bbox": [0, 0, 10, 10]},
        {"id": 2, "image_id": 1, "category_id": c(1), "bbox": [50, 50, 10, 10]},
        {"id": 3, "image_id": 2, "category_id": c(2), "bbox": [0, 0, 10, 10]},
        {"id": 4, "image_id": 1, "category_id": c(2), "bbox": [80, 0, 10, 10]},
    ]}
    pred = {"images": imgs, "categories": cats, "annotations": [
        {"id": 1, "image_id": 1, "category_id": c(0), "bbox": [0, 0, 10, 10], "score": .9},
        {"id": 2, "image_id": 1, "category_id": c(2), "bbox": [50, 50, 10, 10], "score": .9},
        {"id": 3, "image_id": 1, "category_id": c(1), "bbox": [30, 80, 10, 10], "score": .9},
    ]}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "pred.json").write_text(json.dumps(pred))

    matrix, categories = build_confusion_matrix(str(tmp_path / "gt.json"), str(tmp_path / "pred.json"))

    np.testing.assert_array_equal(matrix, EXPECTED)
    assert list(categories.values())[-1] == "background"
