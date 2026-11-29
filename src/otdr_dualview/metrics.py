"""Metrics with explicit historical OSCR ordering for manuscript replay."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def closed_metrics(y, prediction, classes=None):
    y, prediction = np.asarray(y), np.asarray(prediction)
    matrix = np.bincount(y * 6 + prediction, minlength=36).reshape(6, 6)
    diag = matrix.diagonal()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * diag, denominator, out=np.zeros(6), where=denominator != 0)
    counts = matrix.sum(1)
    recall = np.divide(diag, counts, out=np.zeros(6), where=counts != 0)
    use = np.arange(6) if classes is None else classes
    return {"accuracy": float(diag.sum() / matrix.sum()), "macro_f1": float(f1[use].mean()),
            "balanced_accuracy": float(recall[use].mean())}


def open_metrics(y, class_scores, memory_class_scores, unknown_class):
    known = np.array([c for c in range(6) if c != unknown_class])
    binary = y == unknown_class
    if not binary.any() or binary.all():
        raise ValueError("Open-set metrics require both known and unknown queries.")
    prediction = known[class_scores[:, known].argmin(1)]
    score = memory_class_scores[:, known].min(1)
    fpr, tpr, _ = roc_curve(binary, score)
    thresholds = np.concatenate(([-np.inf], np.unique(score), [np.inf]))
    unknown_sorted = np.sort(score[binary])
    correct_sorted = np.sort(score[(~binary) & (prediction == y)])
    false_accept = np.searchsorted(unknown_sorted, thresholds, side="right") / binary.sum()
    correct_accept = np.searchsorted(correct_sorted, thresholds, side="right") / (~binary).sum()
    # Historical default argsort tie ordering is retained, with a monotone diagnostic.
    order = np.argsort(false_accept)
    return {"auroc": float(roc_auc_score(binary, score)),
            "aupr": float(average_precision_score(binary, score)),
            "fpr95": float(fpr[np.flatnonzero(tpr >= .95)[0]]),
            "oscr": float(np.trapezoid(correct_accept[order], false_accept[order])),
            "oscr_threshold_order": float(np.trapezoid(correct_accept, false_accept)),
            "known_macro_f1": closed_metrics(y[~binary], prediction[~binary], known)["macro_f1"]}
