import numpy as np
import pandas as pd

from .data import LOCKDOWN_START, season

MODELS = ["persistence", "seasonal_avg", "gbm"]


def eligible(df, models=MODELS):
    """origins where the target was observed and every compared forecast exists"""
    ok = df.y.notna()
    for m in models:
        ok &= df[m].notna()
    return ok


def scores(df, models=MODELS):
    out = {"n": len(df)}
    for m in models:
        e = df[m] - df.y
        out[f"mae_{m}"] = e.abs().mean()
        out[f"rmse_{m}"] = np.sqrt((e ** 2).mean())
    if "gbm" in models and "persistence" in models:
        out["skill_mae_gbm_vs_pers"] = 1 - out["mae_gbm"] / out["mae_persistence"]
    return pd.Series(out)


def add_slices(df):
    df = df.copy()
    df["season"] = season(df.target_date)
    df["lockdown"] = np.where(df.target_date >= LOCKDOWN_START, "2020-03-25 on", "before")
    return df


def summary(df, by, models=MODELS):
    return df.groupby(by).apply(lambda g: scores(g, models)).reset_index()


def target_coverage(test):
    """share of test origins with an observed target, and with all forecasts too"""
    t = test.groupby("City").agg(origins=("origin", "size"), target_observed=("y", "count"))
    t["eligible"] = test.groupby("City")["eligible"].sum()
    t["target_coverage"] = (t.target_observed / t.origins).round(3)
    return t.reset_index()
