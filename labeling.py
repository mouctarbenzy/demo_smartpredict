
import pandas as pd

def make_multi_labels(df, drift_scenarios, step_minutes=10, horizon_h=48):
    """Create y48 label per transformer: 1 if failure within next 'horizon_h' hours."""
    steps_per_day=(24*60)//step_minutes
    df = df.copy()
    df["failure_time"] = pd.NaT
    df["y48"] = 0
    all_ts = df["ts"].sort_values().unique()
    for tx, sc in drift_scenarios.items():
        fail_idx  = min(int(sc["failure_day"]*steps_per_day), len(all_ts)-1)
        ts_fail   = pd.to_datetime(all_ts[fail_idx])
        m_tx = df["tx_id"]==tx
        df.loc[m_tx, "failure_time"] = ts_fail
        df.loc[m_tx & (df["ts"]>=ts_fail-pd.Timedelta(hours=horizon_h)) & (df["ts"]<ts_fail), "y48"] = 1
    return df
