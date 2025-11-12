
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def plot_timeline(g_pred, ts_fail, lead_h, outpath):
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(g_pred["ts"], g_pred["T_wdg"], label="T_wdg (°C)")
    ax.plot(g_pred["ts"], g_pred["T_amb"], label="T_amb (°C)")
    ax.axvspan(ts_fail - pd.Timedelta(hours=48), ts_fail, alpha=0.2, label="Fenêtre 48 h")
    if lead_h and lead_h>0:
        first_alert_ts = ts_fail - pd.Timedelta(hours=lead_h)
        ax.axvline(first_alert_ts, linestyle="--", label=f"Alerte IA (~{lead_h:.1f} h)")
    ax.set_title("SmartPredict — Timeline")
    ax.set_xlabel("Temps"); ax.set_ylabel("Température (°C)"); ax.legend()
    fig.autofmt_xdate(); fig.savefig(outpath, dpi=150, bbox_inches="tight")

def plot_risk(g_pred, p_thr, outpath, title_suffix=""):
    fig2, ax2 = plt.subplots(figsize=(10,3))
    ax2.plot(g_pred["ts"], g_pred["risk"], label="Risque IA")
    ax2.axhline(p_thr, linestyle="--", label=f"Seuil {p_thr:.2f}")
    ax2.set_title(f"Probabilité de panne (48 h) {title_suffix}".strip())
    ax2.legend(); fig2.autofmt_xdate(); fig2.savefig(outpath, dpi=150, bbox_inches="tight")
