
import numpy as np
import pandas as pd

def simulate_fleet(n_transformers=10, days=30, step_minutes=10,
                   drift_scenarios=None, seed=42):
    """Simule un parc de transformateurs.

    Returns a DataFrame with columns: ts, tx_id, T_amb, load, T_wdg
    """
    rng = np.random.default_rng(seed)
    steps_per_day = (24*60)//step_minutes
    n_steps = steps_per_day*days
    ts = pd.date_range("2025-01-01", periods=n_steps, freq=f"{step_minutes}min")
    drift_scenarios = drift_scenarios or {}
    rows = []
    for tx in range(1, n_transformers+1):
        T_amb = 35 + 4*np.sin(2*np.pi*np.arange(n_steps)/steps_per_day) + rng.normal(0,0.5,n_steps)
        load  = 30 + 50*np.maximum(0, np.sin(2*np.pi*(np.arange(n_steps)-0.25*steps_per_day)/steps_per_day)) + rng.normal(0,4,n_steps)
        load  = np.clip(load, 10, 100)
        tgt   = T_amb + 40 + 25*(load/100.0)**1.2
        alpha = 0.9
        T_wdg = np.empty(n_steps); T_wdg[0] = tgt[0]
        for i in range(1,n_steps):
            T_wdg[i] = alpha*T_wdg[i-1] + (1-alpha)*tgt[i]
        if tx in drift_scenarios:
            sc     = drift_scenarios[tx]
            start  = int(sc["start_day"]*steps_per_day)
            fail   = int(sc["failure_day"]*steps_per_day)
            slope  = sc["slope_c_per_h"]*(step_minutes/60.0)
            start  = max(0, min(start, n_steps-1))
            fail   = max(start+1, min(fail, n_steps-1))
            span   = fail - start
            drift_curve = np.arange(span)*slope
            T_wdg[start:fail] += drift_curve
            last_inc = drift_curve[-1] if span>0 else 0.0
            if fail < n_steps:
                T_wdg[fail:] += last_inc
        for i in range(n_steps):
            rows.append([ts[i], tx, T_amb[i], load[i], T_wdg[i]])
    df = pd.DataFrame(rows, columns=["ts","tx_id","T_amb","load","T_wdg"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df
