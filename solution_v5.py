import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

# ── Chargement ────────────────────────────────────────────────────────────────
x_train = pd.read_csv("x_train_final (1).csv", index_col=0)
y_train = pd.read_csv("y_train_final_j5KGWWK (1).csv", index_col=0)
x_test  = pd.read_csv("x_test_final (1).csv",  index_col=0)

if "Unnamed: 0" in x_train.columns:
    x_train = x_train.drop(columns=["Unnamed: 0"])

y = y_train["p0q0"].values.astype(np.float32)
y = np.clip(y, -20, 15)

# ── Feature engineering ────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"]       = df["date"].dt.month
    df["week"]        = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(np.int8)
    df["day_of_year"] = df["date"].dt.dayofyear

    p_cols = ["p2q0", "p3q0", "p4q0"]
    df["mean_prev_trains"] = df[p_cols].mean(axis=1)
    df["std_prev_trains"]  = df[p_cols].std(axis=1)
    df["min_prev_trains"]  = df[p_cols].min(axis=1)
    df["max_prev_trains"]  = df[p_cols].max(axis=1)
    df["trend_trains"]     = df["p2q0"] - df["p4q0"]

    q_cols = ["p0q2", "p0q3", "p0q4"]
    df["mean_prev_stops"] = df[q_cols].mean(axis=1)
    df["std_prev_stops"]  = df[q_cols].std(axis=1)
    df["min_prev_stops"]  = df[q_cols].min(axis=1)
    df["max_prev_stops"]  = df[q_cols].max(axis=1)
    df["trend_stops"]     = df["p0q2"] - df["p0q4"]

    all_lag_cols = p_cols + q_cols
    df["global_mean"]       = df[all_lag_cols].mean(axis=1)
    df["global_std"]        = df[all_lag_cols].std(axis=1)
    df["trend_interaction"] = df["trend_trains"] * df["trend_stops"]
    df["diff_train_32"]     = df["p3q0"] - df["p2q0"]
    df["diff_train_43"]     = df["p4q0"] - df["p3q0"]
    df["diff_stop_32"]      = df["p0q3"] - df["p0q2"]
    df["diff_stop_43"]      = df["p0q4"] - df["p0q3"]

    df = df.drop(columns=["date", "train"])
    return df


x_train_fe = add_features(x_train)
x_test_fe  = add_features(x_test)

# ── Target encoding OOF ───────────────────────────────────────────────────────
def target_encode_oof(df_fe, keys_train, y_arr, group_cols, kf):
    new_cols = [f"{'_'.join(group_cols)}_{s}" for s in ("mean_y", "std_y", "median_y")]
    agg_fns = {"mean_y": "mean", "std_y": "std", "median_y": "median"}
    global_tmp = keys_train.copy()
    global_tmp["_y"] = y_arr
    global_agg = global_tmp.groupby(group_cols)["_y"].agg(**agg_fns).reset_index()
    global_agg.columns = group_cols + new_cols
    for col in new_cols:
        df_fe[col] = np.nan
    for _, (tr_idx, val_idx) in enumerate(kf.split(df_fe)):
        fold_tmp = keys_train.iloc[tr_idx].copy()
        fold_tmp["_y"] = y_arr[tr_idx]
        fold_agg = fold_tmp.groupby(group_cols)["_y"].agg(**agg_fns).reset_index()
        fold_agg.columns = group_cols + new_cols
        merged = keys_train.iloc[val_idx].merge(fold_agg, on=group_cols, how="left")
        for col in new_cols:
            df_fe.loc[df_fe.index[val_idx], col] = merged[col].values
    for col in new_cols:
        mask = df_fe[col].isna()
        if mask.any():
            if len(group_cols) == 1:
                fb = global_agg.set_index(group_cols)[col]
                df_fe.loc[mask, col] = df_fe.loc[mask, group_cols[0]].map(fb)
            else:
                filled = keys_train.loc[df_fe.index[mask]].merge(
                    global_agg, on=group_cols, how="left"
                )[col].values
                df_fe.loc[mask, col] = filled
    return global_agg, new_cols


kf_enc = KFold(n_splits=5, shuffle=True, random_state=0)

keys_g = x_train[["gare"]].copy()
g_agg, _ = target_encode_oof(x_train_fe, keys_g, y, ["gare"], kf_enc)

keys_gd = pd.DataFrame({"gare": x_train["gare"], "day_of_week": x_train_fe["day_of_week"]})
gd_agg, _ = target_encode_oof(x_train_fe, keys_gd, y, ["gare", "day_of_week"], kf_enc)

x_test_fe = x_test_fe.merge(g_agg, on="gare", how="left")
x_test_fe = x_test_fe.merge(gd_agg, on=["gare", "day_of_week"], how="left")

x_train_fe["gare"] = x_train_fe["gare"].astype("category")
x_test_fe["gare"]  = x_test_fe["gare"].astype("category")

print(f"Features finales : {x_train_fe.shape[1]} colonnes", flush=True)

# ── Ensemble : 5 folds x 4 seeds = 20 modeles avec NOUVEAUX seeds ────────────
N_FOLDS = 5
SEEDS   = [11, 222, 3333, 44444]   # <<< differents de v1/v3/v4 (42, 123, 456, 789)

lgb_params = {
    "objective":         "regression_l1",
    "metric":            "mae",
    "n_estimators":      4000,
    "learning_rate":     0.05,
    "num_leaves":        127,
    "max_depth":         -1,
    "min_child_samples": 30,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "n_jobs":            -1,
    "verbose":           -1,
}

oof_preds  = np.zeros(len(x_train_fe))
test_preds = np.zeros(len(x_test_fe))
n_models   = 0

for seed in SEEDS:
    print(f"\n====== SEED {seed} ======", flush=True)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(x_train_fe)):
        Xt, yt = x_train_fe.iloc[tr_idx], y[tr_idx]
        Xv, yv = x_train_fe.iloc[val_idx], y[val_idx]
        m = lgb.LGBMRegressor(**{**lgb_params, "random_state": seed})
        m.fit(Xt, yt, eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(100, verbose=False),
                         lgb.log_evaluation(0)])
        pred_v = m.predict(Xv)
        if seed == SEEDS[0]:
            oof_preds[val_idx] = pred_v
        test_preds += m.predict(x_test_fe)
        n_models += 1
        mae = mean_absolute_error(yv, pred_v)
        print(f"  Fold {fold+1}/{N_FOLDS} | iter={m.best_iteration_:4d} MAE={mae:.4f}",
              flush=True)

test_preds /= n_models
oof_mae = mean_absolute_error(y, oof_preds)
print(f"\n{'='*55}", flush=True)
print(f"OOF MAE LightGBM : {oof_mae:.4f}  ({n_models} modeles)", flush=True)
print(f"{'='*55}\n", flush=True)

# ── Soumission ────────────────────────────────────────────────────────────────
test_pred_int = np.round(test_preds).astype(float)
sub = pd.DataFrame({"p0q0": test_pred_int}, index=x_test_fe.index)
sub.index.name = "Unnamed: 0"
sub.to_csv("submission_v5.csv")

print(f"Soumission sauvegardee : submission_v5.csv ({len(sub)} lignes)", flush=True)
print(sub["p0q0"].value_counts().sort_index(), flush=True)
