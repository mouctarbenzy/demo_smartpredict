
from pathlib import Path
import pandas as pd

from smartpredict.simulate import simulate_fleet
from smartpredict.features import build_features
from smartpredict.labeling import make_multi_labels
from smartpredict.model import train_predict, persistent_alert
from smartpredict.plots import plot_timeline, plot_risk

def main():
    Path("data").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    drift_scenarios = {
        7: {"start_day":27.0, "failure_day":28.0, "slope_c_per_h":1.0},
        3: {"start_day":19.5,"failure_day":20.0,"slope_c_per_h":0.7},
    }

    df    = simulate_fleet(n_transformers=10, days=30, step_minutes=10,
                           drift_scenarios=drift_scenarios, seed=42)
    feats = build_features(df, step_minutes=10)
    df_lbl = make_multi_labels(df, drift_scenarios, step_minutes=10, horizon_h=48)
    feats  = feats.merge(df_lbl[["ts","tx_id","y48","failure_time"]], on=["ts","tx_id"], how="left")

    model, feats_scored, auc, report = train_predict(feats, label_col="y48")
    print(f"[IA] ROC AUC = {auc:.3f}")
    from pprint import pprint; pprint(report)

    p_thr, win, need = 0.55, 6, 3
    feats_scored["alert_raw"] = feats_scored["risk"] >= p_thr
    feats_scored["alert"] = False
    for tx, g in feats_scored.groupby("tx_id"):
        m = feats_scored["tx_id"]==tx
        feats_scored.loc[m, "alert"] = persistent_alert(g["alert_raw"], window=win, at_least=need).values

    results=[]
    for tx in drift_scenarios.keys():
        g = feats_scored[feats_scored["tx_id"]==tx].sort_values("ts")
        ts_fail = pd.to_datetime(g["failure_time"].dropna().iloc[0]) if g["failure_time"].notna().any() else pd.NaT
        before  = g[g["ts"] < ts_fail]
        first_alert = before[before["alert"]]["ts"].min() if not before[before["alert"]].empty else pd.NaT
        lead_h = (ts_fail - first_alert).total_seconds()/3600.0 if pd.notna(first_alert) else 0.0
        results.append({"tx_id": tx, "failure_time": ts_fail, "lead_h": lead_h})
    print("\\n[LEAD TIMES PAR TRANSFO EN PANNE]")
    print(pd.DataFrame(results).sort_values("tx_id").to_string(index=False))

    feats_scored = feats_scored.merge(
        df[["ts","tx_id","T_amb","T_wdg"]],
        on=["ts","tx_id"],
        how="left",
        validate="m:1",
        suffixes=("", "_src")
    )
    for col in ["T_amb", "T_wdg"]:
        if f"{col}_src" in feats_scored.columns:
            if col in feats_scored.columns:
                feats_scored[col] = feats_scored[col].fillna(feats_scored[f"{col}_src"])
            else:
                feats_scored[col] = feats_scored[f"{col}_src"]
            feats_scored.drop(columns=[f"{col}_src"], inplace=True)

    export_cols = [
        "ts","tx_id","T_amb","T_wdg",
        "dT_dt","dT_elev","dT_elev_ema12","resid",
        "load_ema","thermal_margin",
        "risk","alert","y48","failure_time"
    ]
    feats_scored[export_cols].to_csv("data/features_for_powerbi.csv", index=False)
    df.to_csv("data/simulation.csv", index=False)
    print("\\n[OK] CSV: data/simulation.csv, data/features_for_powerbi.csv")

    for tx in drift_scenarios.keys():
        g_pred = feats_scored[feats_scored["tx_id"]==tx].sort_values("ts")
        ts_fail = pd.to_datetime(g_pred["failure_time"].dropna().iloc[0])
        before = g_pred[g_pred["ts"]<ts_fail]
        first_alert = before[before["alert"]]["ts"].min() if not before[before]["alert"]].empty else pd.NaT
        lead_h = (ts_fail - first_alert).total_seconds()/3600.0 if pd.notna(first_alert) else 0.0
        plot_timeline(g_pred, ts_fail, lead_h, f"outputs/timeline_ml_tx{tx}.png")
        plot_risk(g_pred, p_thr, f"outputs/risk_ml_tx{tx}.png", title_suffix=f"— TX{tx}")

    print("[OK] PNG: outputs/timeline_ml_tx*.png, outputs/risk_ml_tx*.png")

if __name__ == "__main__":
    main()
