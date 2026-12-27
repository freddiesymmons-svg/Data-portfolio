"""Energy-uplift estimators for a 'test' turbine against unchanged 'reference' turbines.

Core idea (counterfactual): learn, from the period BEFORE the upgrade, how the
test turbine's power relates to what its untouched neighbours are doing. After
the upgrade, use that relationship to predict what the test turbine WOULD have
produced without the upgrade. Uplift = actual energy / predicted energy - 1.

Why not just compare the test turbine's power curve before and after, using
its own nacelle anemometer?  Because the anemometer sits behind the rotor: an
aerodynamic upgrade changes the airflow it measures, so the x-axis of the
power curve moves too. `naive_own_anemometer` implements that flawed method so
the size of the error can be shown.

Estimators
  ml_counterfactual    LightGBM: test power ~ reference powers & wind speeds,
                       farm wind direction, air density, turbulence, time of day
  binned_side_by_side  classic method: bins of reference wind speed x direction,
                       compares mean test power pre vs post (no ML)
  naive_own_anemometer power curve on the test turbine's own anemometer (biased)
All three report a 'long-term weighted' (AEP-like) uplift: post-period results
are re-weighted to the long-term distribution of reference wind speed, so a
windier or calmer post period does not distort the answer.

Uncertainty: moving-block bootstrap with 7-day blocks (wind data are strongly
autocorrelated), re-fitting the model on every resample.
"""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

LGB = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
           feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
           num_threads=8, seed=11)
N_TREES = 400
WS_BINS = np.arange(0, 26, 1.0)


class Panel:
    """Wide (time x turbine) arrays for fast slicing."""

    def __init__(self, long: pd.DataFrame):
        self.ts = np.sort(long["ts"].unique())
        self.idx = pd.DatetimeIndex(self.ts)
        piv = lambda v: long.pivot(index="ts", columns="turbine", values=v).reindex(self.idx)
        self.power, self.ws, self.normal = piv("power"), piv("ws"), piv("normal").fillna(False).astype(bool)
        self.normal_ref = piv("normal_ref").fillna(False).astype(bool)
        self.ws_sd, self.temp = piv("ws_sd"), piv("temp")
        farm = long.drop_duplicates("ts").set_index("ts").reindex(self.idx)
        self.farm_dir = farm["farm_dir"]
        rho = farm["era_p"] * 100 / (287.05 * (farm["era_temp"] + 273.15))
        self.rho = rho
        self.era_ws = farm["era_ws"]


def frame(P: Panel, test: str, refs: list[str], when: np.ndarray, extra_ok=None) -> pd.DataFrame:
    """Rows where test and all refs are in normal operation within a time mask."""
    ok = when & P.normal[test].values & P.normal_ref[refs].all(axis=1).values & P.farm_dir.notna().values
    if extra_ok is not None:
        ok &= extra_ok
    i = np.where(ok)[0]
    d = pd.DataFrame(index=P.idx[i])
    d["y"] = P.power[test].values[i]
    d["y_ws"] = P.ws[test].values[i]
    for r in refs:
        d[f"p_{r}"] = P.power[r].values[i]
        d[f"w_{r}"] = P.ws[r].values[i]
    d["ref_ws"] = P.ws[refs].values[i].mean(axis=1)
    d["ref_p"] = P.power[refs].values[i].mean(axis=1)
    d["ti"] = (P.ws_sd[refs].values[i] / np.maximum(P.ws[refs].values[i], 1)).mean(axis=1)
    a = np.deg2rad(P.farm_dir.values[i])
    d["dir"] = P.farm_dir.values[i]
    d["dir_s"], d["dir_c"] = np.sin(a), np.cos(a)
    d["rho"] = P.rho.values[i]
    d["era_ws"] = P.era_ws.values[i]
    h = P.idx[i].hour + P.idx[i].minute / 60
    d["hod_s"], d["hod_c"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    return d.dropna()


def features(d: pd.DataFrame, use_ref_ws=True, use_era=False) -> list[str]:
    f = [c for c in d.columns if c.startswith("p_")]
    if use_ref_ws:
        f += [c for c in d.columns if c.startswith("w_")]
    f += ["ti", "dir_s", "dir_c", "rho", "hod_s", "hod_c"]
    return f + (["era_ws"] if use_era else [])


def lt_weights(ref_ws_longterm: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(ref_ws_longterm, bins=WS_BINS)
    return h / h.sum()


def _lt_ratio(y, yhat, ws, w_lt):
    """Long-term weighted energy ratio: per wind-speed bin means, weighted by long-term frequency."""
    b = np.digitize(ws, WS_BINS) - 1
    num = den = 0.0
    for k in range(len(WS_BINS) - 1):
        m = b == k
        if m.sum() >= 10:
            num += w_lt[k] * y[m].mean()
            den += w_lt[k] * yhat[m].mean()
    return num / den - 1


def _fit(pre, feats):
    m = lgb.train(LGB, lgb.Dataset(pre[feats], pre["y"]), num_boost_round=N_TREES)
    return m


def week_blocks(index: pd.DatetimeIndex) -> np.ndarray:
    return ((index - pd.Timestamp("2016-01-04")).days // 7).values


def resample_blocks(d: pd.DataFrame, rng) -> pd.DataFrame:
    wk = week_blocks(d.index)
    u = np.unique(wk)
    pick = rng.choice(u, size=len(u), replace=True)
    groups = {k: np.where(wk == k)[0] for k in u}
    ix = np.concatenate([groups[k] for k in pick])
    return d.iloc[ix]


@dataclass
class Result:
    uplift: float            # raw energy ratio - 1, post period conditions
    uplift_lt: float         # long-term weighted
    lo: float = np.nan       # 90% CI on uplift_lt (5th pct)
    hi: float = np.nan       # 95th pct
    n_pre: int = 0
    n_post: int = 0
    pre_cv_bias: float = np.nan   # out-of-fold bias within the pre period (should be ~0)


def ml_counterfactual(pre, post, w_lt, n_boot=0, use_ref_ws=True, seed=0, cv=True, use_era=False) -> Result:
    feats = features(pre, use_ref_ws, use_era)
    m = _fit(pre, feats)
    yhat = m.predict(post[feats])
    res = Result(uplift=post["y"].sum() / yhat.sum() - 1,
                 uplift_lt=_lt_ratio(post["y"].values, yhat, post["ref_ws"].values, w_lt),
                 n_pre=len(pre), n_post=len(post))
    if cv:   # 4-fold blocked CV inside the pre period: a correct model shows ~0 'uplift' here
        wk = week_blocks(pre.index) // 8 % 4
        ratios = []
        for k in range(4):
            mk = _fit(pre[wk != k], feats)
            ratios.append(pre.loc[wk == k, "y"].sum() / mk.predict(pre.loc[wk == k, feats]).sum() - 1)
        res.pre_cv_bias = float(np.mean(ratios))
    if n_boot:
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n_boot):
            pb, qb = resample_blocks(pre, rng), resample_blocks(post, rng)
            mb = _fit(pb, feats)
            bs.append(_lt_ratio(qb["y"].values, mb.predict(qb[feats]), qb["ref_ws"].values, w_lt))
        res.lo, res.hi = np.percentile(bs, [5, 95])
    return res


def binned_side_by_side(pre, post, w_lt, ws_col="ref_ws", n_dir=12, min_n=10) -> float:
    """Classic bins of (wind speed x direction sector); LT-weighted over wind speed."""
    def cell_means(d):
        b = np.digitize(d[ws_col], WS_BINS) - 1
        s = (d["dir"] // (360 / n_dir)).astype(int)
        g = d.assign(b=b, s=s).groupby(["b", "s"])["y"].agg(["mean", "count"])
        return g[g["count"] >= min_n]["mean"]
    a, b = cell_means(pre), cell_means(post)
    j = a.index.intersection(b.index)
    # weight within each ws bin by the post-period direction frequency, then LT over ws
    post_b = np.digitize(post[ws_col], WS_BINS) - 1
    post_s = (post["dir"] // (360 / n_dir)).astype(int)
    cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([post_b, post_s])).groupby(level=[0, 1]).sum()
    num = den = 0.0
    for k in range(len(WS_BINS) - 1):
        cells = [c for c in j if c[0] == k]
        if not cells:
            continue
        w = cnt.reindex(cells).fillna(0).values
        if w.sum() == 0:
            continue
        num += w_lt[k] * np.average(b.loc[cells].values, weights=w)
        den += w_lt[k] * np.average(a.loc[cells].values, weights=w)
    return num / den - 1


def naive_own_anemometer(pre, post, w_lt) -> float:
    """Power curve on the test turbine's OWN anemometer, before vs after (biased for rotor upgrades)."""
    return binned_side_by_side(pre, post, w_lt, ws_col="y_ws", n_dir=1)
