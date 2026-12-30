"""A separate model of P(packet is inadequately supported). P and V are never inputs."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .labels import unusable
from .policy import POLICIES, needed_fields

FEATURES = ["recognition_disagreement", "ambiguous_candidates", "role_uncertainty",
            "unresolved_critical", "unresolved_other", "layout_novelty", "low_confidence"]


def features(case, o):
    p = POLICIES[case["policy_id"]]
    obs, first, need = o["retried"], o["first"], needed_fields(p)
    bad = [f for f in need if unusable(obs.get(f), p)]
    confs = [obs[f]["conf"] for f in need if obs.get(f) and obs[f]["conf"] is not None]
    return [sum(obs[f]["raw"] != first[f]["raw"] for f in need),
            sum(bool(obs[f]["candidates"]) for f in need),
            sum(1 - obs[f].get("sim", 1) for f in need),
            sum(f in p["critical"] for f in bad), sum(f not in p["critical"] for f in bad),
            sum(f not in o["where"] for f in need if f != "merchant") / len(need),
            1 - min(confs, default=0) / 100]


def upper_bound(errors, n, level=.95):
    """One-sided exact binomial bound; valid only for independent packets."""
    from scipy.stats import beta
    return 1.0 if errors >= n else float(beta.ppf(level, errors + 1, n - errors))


def cheapest(q, blocked=False, prepare=100.0, review=4.0):
    """Toy costs from the guide. A gate blocker always overrides the model."""
    if blocked or prepare * q >= review:
        return "REVIEW"
    return "PREPARE"


def reliability(q, y, bins=5):
    out = []
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (q >= lo) & ((q < lo + 1 / bins) | (lo + 1 / bins >= 1))
        if m.any():
            out.append([float(q[m].mean()), float(y[m].mean()), int(m.sum())])
    return out


def fit(cases, ocr_res):
    def data(split):
        rows = [(features(c, ocr_res[c["case_id"]]), not g["supported"], g["order"])
                for c, g in cases if g["split"] == split]
        return np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], int), [r[2] for r in rows]
    X, y, groups = data("train")
    model = make_pipeline(StandardScaler(), LogisticRegression())
    oof = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    model.fit(X, y)
    logit = lambda q: np.log(q.clip(1e-6, 1 - 1e-6) / (1 - q.clip(1e-6, 1 - 1e-6))).reshape(-1, 1)
    Xc, yc, _ = data("calibration")
    platt = LogisticRegression().fit(logit(model.predict_proba(Xc)[:, 1]), yc)
    res = {"features": FEATURES, "coef": dict(zip(FEATURES, map(float, model[-1].coef_[0]))),
           "brier_train_oof": float(brier_score_loss(y, oof))}
    for s in ("validation", "test"):
        Xs, ys, _ = data(s)
        raw = model.predict_proba(Xs)[:, 1]
        q = platt.predict_proba(logit(raw))[:, 1]
        res[s] = {"brier_raw": float(brier_score_loss(ys, raw)), "brier_recalibrated": float(brier_score_loss(ys, q)),
                  "brier_base_rate": float(brier_score_loss(ys, np.full(len(ys), y.mean()))),
                  "reliability": reliability(q, ys)}
    return res
