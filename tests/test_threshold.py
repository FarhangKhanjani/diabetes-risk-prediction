import numpy as np

from src.threshold import metrics_at, pick_threshold


def test_pick_threshold_is_highest_that_meets_recall_target():
    # 4 diabetic patients (1) with scores 0.9, 0.7, 0.4, 0.2
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.4, 0.2, 0.8, 0.3, 0.1, 0.05])

    # recall >= 0.75 needs 3 of 4 caught -> cut at 0.4 (not lower)
    assert pick_threshold(y, p, recall_target=0.75) == 0.4
    # recall 1.0 needs all 4 -> cut at 0.2
    assert pick_threshold(y, p, recall_target=1.0) == 0.2


def test_metrics_at_counts():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.4, 0.2, 0.8, 0.3, 0.1, 0.05])
    m = metrics_at(y, p, 0.4)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (3, 1, 1, 3)
    assert m["recall"] == 0.75 and m["precision"] == 0.75 and m["specificity"] == 0.75
