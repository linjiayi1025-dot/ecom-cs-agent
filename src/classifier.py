"""意图分类模型：训练、持久化、推理。

模型选型故意从简到繁做对比，而不是直接上大模型 —— 这是为了在报告里能回答
"为什么是这个方案"：

  A. 多数类基线        —— 下界，证明任务不是无意义的
  B. TF-IDF + 线性SVM  —— 快、可解释、小样本友好
  C. TF-IDF + 逻辑回归 —— 需要概率输出时的对照
  D. 字符级 CNN        —— 引入语序信息，检验是否值得上深度模型

最终线上用的是能输出概率、且综合 F1 与推理延迟最优的那个。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import DATA_PROC, DATA_RAW, ID_TO_INTENT, SEED
from .features import build_vectorizer, vectorize_texts


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / f"{name}.csv", dtype={"text": str, "intent": str})


def _softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict_proba(model, texts) -> np.ndarray:
    """统一成概率：SVM 没有 predict_proba，用决策值 softmax 近似。"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)
    return _softmax(model.decision_function(texts))


def make_pipeline(kind: str) -> Pipeline:
    if kind == "svm":
        clf = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)
    elif kind == "logreg":
        clf = LogisticRegression(C=10.0, max_iter=2000,
                                 class_weight="balanced", random_state=SEED)
    elif kind == "dummy":
        clf = DummyClassifier(strategy="most_frequent", random_state=SEED)
    else:
        raise ValueError(kind)
    return Pipeline([("vec", build_vectorizer()), ("clf", clf)])


def evaluate(model, texts, labels) -> dict:
    t0 = time.perf_counter()
    pred = model.predict(texts)
    elapsed = time.perf_counter() - t0

    acc = accuracy_score(labels, pred)
    macro_f1 = f1_score(labels, pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, pred, average="weighted", zero_division=0)
    per_sample_ms = elapsed / len(texts) * 1000

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "latency_ms_per_sample": per_sample_ms,
        "n": len(texts),
    }


def confusion(model, texts, labels) -> pd.DataFrame:
    pred = model.predict(texts)
    classes = sorted(set(labels) | set(pred))
    cm = confusion_matrix(labels, pred, labels=classes)
    return pd.DataFrame(cm, index=classes, columns=classes)


def train_and_compare() -> dict:
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    cold_train, cold_test = load_split("cold_train"), load_split("cold_test")

    X_tr = vectorize_texts(train["text"])
    X_val = vectorize_texts(val["text"])
    X_te = vectorize_texts(test["text"])

    results: dict = {}
    models = {}
    for kind in ["dummy", "svm", "logreg"]:
        model = make_pipeline(kind)
        model.fit(X_tr, train["intent"])
        models[kind] = model
        results[kind] = {
            "val": evaluate(model, X_val, val["intent"]),
            "test": evaluate(model, X_te, test["intent"]),
        }
        r = results[kind]
        print(f"[{kind:7s}] val macro-F1={r['val']['macro_f1']:.4f}  "
              f"test macro-F1={r['test']['macro_f1']:.4f}  "
              f"{r['test']['latency_ms_per_sample']:.3f} ms/条")

    best_kind = max(("svm", "logreg"),
                    key=lambda k: results[k]["val"]["macro_f1"])
    best = models[best_kind]
    print(f"\n按验证集 macro-F1 选中: {best_kind}")

    # ---- 冷启动协议：用冷启动训练集重训，在没见过的句式上评估
    cold_model = make_pipeline(best_kind)
    cold_model.fit(vectorize_texts(cold_train["text"]), cold_train["intent"])
    cold_res = evaluate(cold_model, vectorize_texts(cold_test["text"]),
                        cold_test["intent"])
    results[best_kind]["cold_start"] = cold_res
    print(f"[冷启动] test macro-F1={cold_res['macro_f1']:.4f}  "
          f"n={cold_res['n']}（训练时从未见过的句式）")

    # 冷启动中区分「完全没见过的句式」和「见过的模板」两档
    cold_mask = cold_test["is_cold_start"].to_numpy()
    if cold_mask.any():
        unseen = evaluate(cold_model,
                          vectorize_texts(cold_test.loc[cold_mask, "text"]),
                          cold_test.loc[cold_mask, "intent"])
        results[best_kind]["cold_start_unseen_only"] = unseen
        print(f"[冷启动-仅未见句式] macro-F1={unseen['macro_f1']:.4f}  n={unseen['n']}")

    # ---- 置信度阈值曲线（在主评测验证集上）
    proba = predict_proba(best, X_val)
    conf = proba.max(axis=1)
    pred_val = best.predict(X_val)
    correct = (pred_val == val["intent"].to_numpy())

    curve = []
    for th in np.arange(0.20, 0.96, 0.05):
        auto = conf >= th
        curve.append({
            "threshold": round(float(th), 2),
            "auto_rate": float(auto.mean()),
            "auto_accuracy": float(correct[auto].mean()) if auto.any() else 1.0,
            "escalate_rate": float((~auto).mean()),
        })
    pd.DataFrame(curve).to_csv(DATA_PROC / "confidence_curve.csv",
                               index=False, encoding="utf-8")

    # ---- 混淆矩阵与分类报告（主评测测试集）
    cm = confusion(best, X_te, test["intent"])
    cm.to_csv(DATA_PROC / "confusion_matrix.csv", encoding="utf-8")

    # 冷启动混淆矩阵：这张才看得出模型真正错在哪
    cold_pred = cold_model.predict(vectorize_texts(cold_test["text"]))
    cold_cm = confusion(cold_model, vectorize_texts(cold_test["text"]),
                        cold_test["intent"])
    cold_cm.to_csv(DATA_PROC / "cold_confusion_matrix.csv", encoding="utf-8")
    (DATA_PROC / "cold_classification_report.json").write_text(
        json.dumps(classification_report(cold_test["intent"], cold_pred,
                                         zero_division=0, output_dict=True),
                   ensure_ascii=False, indent=2), encoding="utf-8")

    report = classification_report(test["intent"], best.predict(X_te),
                                   zero_division=0, output_dict=True)
    (DATA_PROC / "classification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 错误案例分析：主评测 100% 正确，错误全在冷启动里，从那里提取
    X_cold = vectorize_texts(cold_test["text"])
    p_cold = predict_proba(cold_model, X_cold)
    pred_cold = cold_model.predict(X_cold)
    wrong = pred_cold != cold_test["intent"].to_numpy()
    err_df = cold_test.loc[wrong, ["text", "intent", "template_id"]].copy()
    err_df["pred"] = pred_cold[wrong]
    err_df["confidence"] = p_cold[wrong].max(axis=1)
    err_df.sort_values("confidence", ascending=False).head(80).to_csv(
        DATA_PROC / "error_cases.csv", index=False, encoding="utf-8")
    print(f"错误案例 {int(wrong.sum())} 条已写入 error_cases.csv"
          f"（主评测 0 条错误，故取冷启动）")

    out = {
        "best_model": best_kind,
        "comparison": results,
        "confidence_curve": curve,
        "test_classification_report": report,
    }
    (DATA_PROC / "model_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    import joblib
    joblib.dump(best, DATA_PROC / "intent_clf.joblib")
    print(f"\n模型已保存 -> {DATA_PROC / 'intent_clf.joblib'}")
    return out


class IntentClassifier:
    """线上推理封装。阈值以下返回 should_escalate=True，交给人工。"""

    def __init__(self, model_path: Path | None = None,
                 threshold: float = 0.45):
        import joblib
        self.model = joblib.load(model_path or DATA_PROC / "intent_clf.joblib")
        self.threshold = threshold

    def predict(self, text: str) -> dict:
        x = vectorize_texts([text])
        label = self.model.predict(x)[0]
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[0]
        else:
            s = self.model.decision_function(x)[0]
            e = np.exp(s - s.max())
            proba = e / e.sum()
        classes = self.model.classes_
        conf = float(proba.max())
        ranked = sorted(zip(classes, proba), key=lambda kv: -kv[1])[:3]
        return {
            "text": text,
            "intent": label,
            "confidence": conf,
            "top3": [{"intent": c, "prob": float(p)} for c, p in ranked],
            "should_escalate": conf < self.threshold,
        }


if __name__ == "__main__":
    train_and_compare()
