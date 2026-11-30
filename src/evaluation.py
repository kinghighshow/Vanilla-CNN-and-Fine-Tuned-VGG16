import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


class ModelEvaluator:
    CLASS_NAMES = ("cat", "dog")

    def __init__(self, y_true, file_paths, threshold=0.5):
        self.y_true = np.asarray(y_true).astype(int)
        self.file_paths = list(file_paths)
        self.threshold = threshold
        self.probs = {}

    def add(self, name, model, dataset):
        self.probs[name] = model.predict(dataset, verbose=0).ravel()
        return self.probs[name]

    def predictions(self, name):
        return (self.probs[name] >= self.threshold).astype(int)

    def metrics_table(self):
        rows = []
        for name, p in self.probs.items():
            y_pred = self.predictions(name)
            rows.append({
                "model": name,
                "accuracy": accuracy_score(self.y_true, y_pred),
                "precision": precision_score(self.y_true, y_pred),
                "recall": recall_score(self.y_true, y_pred),
                "f1": f1_score(self.y_true, y_pred),
                "average_precision": average_precision_score(self.y_true, p),
                "roc_auc": roc_auc_score(self.y_true, p),
                "errors": int((y_pred != self.y_true).sum()),
            })
        return pd.DataFrame(rows).set_index("model")

    def per_class_report(self):
        rows = []
        for name in self.probs:
            y_pred = self.predictions(name)
            p, r, f = (fn(self.y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
                       for fn in (precision_score, recall_score, f1_score))
            for i, label in enumerate(self.CLASS_NAMES):
                rows.append({"model": name, "class": label, "precision": p[i], "recall": r[i],
                             "f1": f[i], "support": int((self.y_true == i).sum())})
        return pd.DataFrame(rows)

    def confusion(self, name):
        return confusion_matrix(self.y_true, self.predictions(name))

    def pr_curve(self, name):
        precision, recall, thresholds = precision_recall_curve(self.y_true, self.probs[name])
        return pd.DataFrame({"precision": precision[:-1], "recall": recall[:-1], "threshold": thresholds})

    def prediction_frame(self):
        frame = pd.DataFrame({"path": self.file_paths, "true": self.y_true})
        frame["true_label"] = frame["true"].map(dict(enumerate(self.CLASS_NAMES)))
        for name, p in self.probs.items():
            frame[f"{name} p(dog)"] = p
            frame[f"{name} correct"] = self.predictions(name) == self.y_true
        return frame

    def failures(self, name, top_n=12):
        frame = self.prediction_frame()
        wrong = frame[~frame[f"{name} correct"]].copy()
        p = wrong[f"{name} p(dog)"]
        wrong["confidence_in_wrong_answer"] = np.where(wrong["true"] == 1, 1 - p, p)
        return wrong.sort_values("confidence_in_wrong_answer", ascending=False).head(top_n)

    def agreement_table(self, a, b):
        frame = self.prediction_frame()
        ca, cb = frame[f"{a} correct"], frame[f"{b} correct"]
        return pd.Series({
            "both correct": int((ca & cb).sum()),
            f"only {a} correct": int((ca & ~cb).sum()),
            f"only {b} correct": int((~ca & cb).sum()),
            "both wrong": int((~ca & ~cb).sum()),
        }, name="images")
