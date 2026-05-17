import pandas as pd
import numpy as np
df = pd.read_csv('outputs_stage2/features_stage2.csv')

def _normalise(s: pd.Series) -> pd.Series:
    mn = s.min()
    mx = s.max()
    return (s - mn) / (mx - mn + 1e-12)

def _robust_normalise(s: pd.Series) -> pd.Series:
    mn = s.min()
    mx = s.quantile(0.95)
    return ((s - mn) / (mx - mn + 1e-12)).clip(0, 1)

def _rank_normalise(s: pd.Series) -> pd.Series:
    # 0 to 1 based on rank
    return (s.rank() - 1) / (len(s) - 1)

def compute_pass_rate(norm_func):
    norm_thermal_stress = norm_func(df['thermal_stress_index'])
    norm_mod = norm_func(df['modulus_mismatch'])
    norm_corr_interact = norm_func(df['corrosion_coating_interaction'])
    norm_galv = norm_func(df['galvanic_risk'])
    oxide = df['oxide_risk']
    
    failure_score = (
        0.40 * norm_thermal_stress
        + 0.25 * norm_mod
        + 0.15 * norm_corr_interact
        + 0.10 * norm_galv
        + 0.10 * oxide
    )
    stage2_score = 1.0 - failure_score
    passes = (stage2_score >= 0.65).sum()
    return passes / len(df)

print(f"Standard min-max pass rate: {compute_pass_rate(_normalise)*100:.1f}%")
print(f"Robust (95th) pass rate:    {compute_pass_rate(_robust_normalise)*100:.1f}%")
print(f"Rank pass rate:             {compute_pass_rate(_rank_normalise)*100:.1f}%")
