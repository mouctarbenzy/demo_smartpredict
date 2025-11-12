
import pandas as pd

def build_features(df, step_minutes=10):
    """Compute physical indicators used by the ML model."""
    df = df.sort_values(["tx_id","ts"]).copy()
    def ema(x, span): return x.ewm(span=span, adjust=False).mean()
    out = []
    for tx, g in df.groupby("tx_id", sort=False):
        g = g.copy()
        factor = 60.0/step_minutes
        g["dT_dt"]         = g["T_wdg"].diff()*factor
        g["dT_elev"]       = g["T_wdg"] - g["T_amb"]
        g["dT_elev_ema12"] = ema(g["dT_elev"], span=12)
        g["resid"]         = g["dT_elev"] - ema(g["dT_elev"], span=48)
        g["load_ema"]      = ema(g["load"], span=12)
        g["thermal_margin"]= 115.0 - g["T_wdg"]
        out.append(g)
    feats = pd.concat(out, axis=0)
    return feats
