"""Model factories with the shared protocol (AGENTS 4.1).

make_fit_predict(model, seed, params, cat_idx) -> fit_predict(Xtr, ytr, Xva, yva, others)
returns (pred_va, [pred_other, ...], {"best_iter", "gain"}).

Every boosted model is trained on a stratified 90% inner split of the training fold and
early-stopped (logloss, patience 200) on the remaining 10%; the outer validation fold is used only
for scoring. Random Forest has no early stopping and is fit on the whole training fold.
CatBoost needs Python <= 3.14 (no wheel for 3.15): run it with `.venv-cb/bin/python`.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

INNER_FRAC = 0.10
PATIENCE = 200

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_jobs=10, verbose=-1, deterministic=True, force_row_wise=True)
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", eta=0.05, max_depth=6,
                  min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8, nthread=10, verbosity=0)
CAT_PARAMS = dict(loss_function="Logloss", learning_rate=0.05, depth=6, l2_leaf_reg=3.0, thread_count=10,
                  od_type="Iter", od_wait=PATIENCE, use_best_model=True, verbose=False, allow_writing_files=False)
RF_PARAMS = dict(n_estimators=500, max_features=0.3, min_samples_leaf=50, n_jobs=10)
LOGREG_PARAMS = dict(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=1000)
DEFAULTS = {"lgbm": LGB_PARAMS, "xgb": XGB_PARAMS, "cat": CAT_PARAMS, "rf": RF_PARAMS, "logreg": LOGREG_PARAMS}


def resolved(model: str, params: dict | None) -> dict:
    return {**DEFAULTS[model], **(params or {})}


def lr_of(model: str, p: dict) -> float | None:
    return p.get("learning_rate", p.get("eta"))


def _inner(ytr, seed):
    return train_test_split(np.arange(len(ytr)), test_size=INNER_FRAC, stratify=ytr, random_state=seed)


def _signed_log1p(X: np.ndarray) -> np.ndarray:
    """Map ±inf to NaN and apply sign(x) * log1p(|x|) for scale-robust linear modeling."""
    x = np.asarray(X, dtype=np.float64)
    x = np.where(np.isinf(x), np.nan, x)
    return np.sign(x) * np.log1p(np.abs(x))


def make_fit_predict(model: str, seed: int, params: dict | None = None, cat_idx: list[int] | None = None):
    p = resolved(model, params)

    if model == "lgbm":
        import lightgbm as lgb
        p = {**p, "seed": seed}

        def fp(Xtr, ytr, Xva, yva, others):
            itr, ies = _inner(ytr, seed)
            m = lgb.train(p, lgb.Dataset(Xtr[itr], ytr[itr]), num_boost_round=20000,
                          valid_sets=[lgb.Dataset(Xtr[ies], ytr[ies])],
                          callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
            it = m.best_iteration
            return m.predict(Xva, num_iteration=it), [m.predict(o, num_iteration=it) for o in others], \
                {"best_iter": it, "gain": m.feature_importance("gain")}
        return fp

    if model == "xgb":
        import xgboost as xgb
        p = {**p, "seed": seed}

        def fp(Xtr, ytr, Xva, yva, others):
            itr, ies = _inner(ytr, seed)
            dtr = xgb.DMatrix(Xtr[itr], ytr[itr], missing=np.nan)
            des = xgb.DMatrix(Xtr[ies], ytr[ies], missing=np.nan)
            m = xgb.train(p, dtr, num_boost_round=20000, evals=[(des, "es")], early_stopping_rounds=PATIENCE,
                          verbose_eval=False)
            rng = (0, m.best_iteration + 1)
            sc = m.get_score(importance_type="total_gain")
            gain = np.array([sc.get(f"f{j}", 0.0) for j in range(Xtr.shape[1])])
            pr = lambda X: m.predict(xgb.DMatrix(X, missing=np.nan), iteration_range=rng)
            return pr(Xva), [pr(o) for o in others], {"best_iter": m.best_iteration + 1, "gain": gain}
        return fp

    if model == "cat":
        from catboost import CatBoostClassifier, Pool
        p = {**p, "random_seed": seed}
        cat_idx = cat_idx or []

        def pool(X, y=None):
            if not cat_idx:
                return Pool(X, y)
            import pandas as pd
            df = pd.DataFrame(X)
            for j in cat_idx:
                df[j] = df[j].fillna(-1).astype(np.int64)
            return Pool(df, y, cat_features=cat_idx)

        def fp(Xtr, ytr, Xva, yva, others):
            itr, ies = _inner(ytr, seed)
            m = CatBoostClassifier(iterations=20000, **p)
            m.fit(pool(Xtr[itr], ytr[itr]), eval_set=pool(Xtr[ies], ytr[ies]))
            pr = lambda X: m.predict_proba(pool(X))[:, 1]
            return pr(Xva), [pr(o) for o in others], \
                {"best_iter": int(m.get_best_iteration()) + 1, "gain": np.asarray(m.get_feature_importance())}
        return fp

    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier

        def fp(Xtr, ytr, Xva, yva, others):
            m = RandomForestClassifier(random_state=seed, **p).fit(Xtr, ytr)
            return m.predict_proba(Xva)[:, 1], [m.predict_proba(o)[:, 1] for o in others], \
                {"best_iter": p["n_estimators"], "gain": m.feature_importances_}
        return fp

    if model == "logreg":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        lp = dict(p)
        if "penalty" in lp:
            pen = lp.pop("penalty")
            if pen == "l1":
                lp["l1_ratio"] = 1.0
            elif pen == "l2":
                lp["l1_ratio"] = 0.0
            elif pen == "elasticnet":
                pass
            elif pen is None:
                lp["C"] = np.inf
                lp["l1_ratio"] = 0.0
            else:
                raise ValueError(f"Unsupported penalty: {pen}")
        l1_ratio = lp.get("l1_ratio", 0.0)
        if lp.get("solver", "lbfgs") == "lbfgs":
            if l1_ratio == 1.0:
                lp["solver"] = "liblinear"
            elif 0.0 < l1_ratio < 1.0:
                lp["solver"] = "saga"

        def fp(Xtr, ytr, Xva, yva, others):
            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            scl = StandardScaler()
            Ztr = scl.fit_transform(imp.fit_transform(_signed_log1p(Xtr)))
            Zva = scl.transform(imp.transform(_signed_log1p(Xva)))
            Zoth = [scl.transform(imp.transform(_signed_log1p(o))) for o in others]
            m = LogisticRegression(random_state=seed, **lp).fit(Ztr, ytr)
            coef = np.asarray(m.coef_[0], dtype=np.float64)
            gain = np.abs(coef)
            if gain.sum() == 0:
                gain = np.ones_like(coef)
            return m.predict_proba(Zva)[:, 1], [m.predict_proba(Z)[:, 1] for Z in Zoth], \
                {"best_iter": int(np.max(m.n_iter_)), "gain": gain, "coef": coef.tolist()}
        return fp

    raise ValueError(model)
