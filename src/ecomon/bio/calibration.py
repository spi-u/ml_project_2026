import numpy as np
import pandas as pd

EPS = 1e-4
# не ниже порога birdnet по умолчанию: на почти разделимых данных порог уходит ниже шума записи
MIN_THRESHOLD = 0.1
MAX_THRESHOLD = 0.99


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype="float64")))


def fit_logistic(x, y, ridge=1.0, iters=100):
    # метод ньютона для p(correct | score) = sigmoid(a + b * logit(score)).
    # небольшой штраф на наклон, иначе на разделимых данных b уходит в бесконечность
    x = logit(x)
    y = np.asarray(y, dtype="float64")
    X = np.column_stack([np.ones(len(x)), x])
    penalty = np.diag([0.0, ridge])
    w = np.zeros(2)
    for _ in range(iters):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) + penalty @ w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + penalty + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def threshold_for(a, b, target):
    # уверенность, начиная с которой модель права с вероятностью target
    if b <= 0:
        return None
    t = float(sigmoid((logit(target) - a) / b))
    return min(max(t, MIN_THRESHOLD), MAX_THRESHOLD)


def precision_recall(scores, y, threshold):
    pred = np.asarray(scores) >= threshold
    y = np.asarray(y, dtype=bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return precision, recall, tp, fp, fn


def folds(y, k, seed):
    # стратифицированное разбиение, чтобы в каждой части были и свои, и чужие клипы
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for cls in (True, False):
        idx = np.flatnonzero(np.asarray(y) == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def cross_validate(scores, y, target, k=5, seed=0):
    scores, y = np.asarray(scores), np.asarray(y, dtype=bool)
    fold = folds(y, k, seed)
    tp = fp = fn = 0
    for f in range(k):
        train, test = fold != f, fold == f
        a, b = fit_logistic(scores[train], y[train])
        t = threshold_for(a, b, target)
        if t is None:
            fn += int(y[test].sum())
            continue
        _, _, tp_f, fp_f, fn_f = precision_recall(scores[test], y[test], t)
        tp, fp, fn = tp + tp_f, fp + fp_f, fn + fn_f
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return precision, recall


def calibrate(clips, codes, target):
    rows = []
    for code in codes:
        scores = clips["score_" + code].to_numpy()
        y = (clips["truth"] == code).to_numpy()
        a, b = fit_logistic(scores, y)
        t = threshold_for(a, b, target)
        p_in, r_in, *_ = precision_recall(scores, y, t) if t is not None else (np.nan, np.nan)
        p_cv, r_cv = cross_validate(scores, y, target)
        rows.append(
            {
                "code": code,
                "positives": int(y.sum()),
                "negatives": int((~y).sum()),
                "a": round(a, 3),
                "b": round(b, 3),
                "threshold": None if t is None else round(t, 3),
                "precision": round(p_in, 3),
                "recall": round(r_in, 3),
                "precision_cv": round(p_cv, 3),
                "recall_cv": round(r_cv, 3),
            }
        )
    return pd.DataFrame(rows)
