import pandas as pd
import numpy as np
import pickle

# ── LOAD MODEL ────────────────────────────────────────────────────
with open('f1_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('f1_features.csv')

# ── NOTE: PU STRENGTH ONLY FOR 2026 ──────────────────────────────
team_2026_strength = {
    'Mercedes':         0.92,
    'McLaren':          0.90,
    'Williams':         0.70,
    'Alpine':           0.65,
    'Ferrari':          0.85,
    'Haas F1 Team':     0.58,
    'Cadillac':         0.45,
    'Aston Martin':     0.75,
    'Red Bull Racing':  0.72,
    'Racing Bulls':     0.55,
    'Audi':             0.60,
}

# ── MIAMI HISTORICAL PERFORMANCE PER DRIVER (2023-2025) ──────────
miami_history = df[df['RaceName'] == 'Miami Grand Prix'].copy()
miami_avg = miami_history.groupby('Abbreviation').agg(
    MiamiAvgFinish=('Position', 'mean'),
    MiamiAvgGrid=('GridPosition', 'mean'),
    MiamiRaces=('Position', 'count')
).reset_index()

# ── DRIVER FORM FROM 2025 FULL SEASON (most recent baseline) ─────
season_2025 = df[df['Season'] == 2025]
driver_form_2025 = season_2025.groupby('Abbreviation').agg(
    AvgFinishLast3=('Position', 'mean'),
    AvgGridLast3=('GridPosition', 'mean'),
    WinRate=('WinThisRace', 'mean'),
    CumPoints=('Points', 'sum'),
    TeamName=('TeamName', 'last'),
).reset_index()

# ── 2026 GRID ─────────────────────────────────────────────────────
# We'll use a realistic projected grid based on 2026 early season form
# UPDATE GridPosition once actual quali happens
# Based on Mercedes dominance in early 2026 (Russell pole in Australia)
grid_2026 = pd.DataFrame({
    'Abbreviation': ['RUS', 'ANT', 'NOR', 'PIA', 'HAM', 'LEC', 'VER', 'ALB', 'SAI', 'ALO',
                     'LAW', 'LIN', 'OCO', 'HUL', 'STR', 'BEA', 'GAS', 'COL', 'BOT', 'PER'],
    'TeamName':     ['Mercedes', 'Mercedes', 'McLaren', 'McLaren', 'Ferrari', 'Ferrari',
                     'Red Bull Racing', 'Williams', 'Williams', 'Aston Martin',
                     'Racing Bulls', 'Racing Bulls', 'Haas F1 Team', 'Audi', 'Aston Martin',
                     'Haas F1 Team', 'Alpine', 'Alpine', 'Cadillac', 'Cadillac'],
    'GridPosition': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                     11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
})

# ── MERGE DRIVER FORM ─────────────────────────────────────────────
predict_df = grid_2026.merge(
    driver_form_2025[['Abbreviation', 'AvgFinishLast3', 'AvgGridLast3', 'WinRate', 'CumPoints']],
    on='Abbreviation', how='left'
)

# Merge Miami history
predict_df = predict_df.merge(
    miami_avg[['Abbreviation', 'MiamiAvgFinish']],
    on='Abbreviation', how='left'
)

# New drivers with no history get neutral values
predict_df['MiamiAvgFinish'] = predict_df['MiamiAvgFinish'].fillna(12.0)
predict_df['AvgFinishLast3'] = predict_df['AvgFinishLast3'].fillna(12.0)
predict_df['AvgGridLast3'] = predict_df['AvgGridLast3'].fillna(12.0)
predict_df['WinRate'] = predict_df['WinRate'].fillna(0.0)
predict_df['CumPoints'] = predict_df['CumPoints'].fillna(0.0)

# ── INJECT 2026 PU STRENGTH (only for 2026) ───────────────────────
predict_df['PUStrength'] = predict_df['TeamName'].map(team_2026_strength)

# Adjust AvgFinishLast3 using PU strength
# Better PU = we scale expected finish position up (lower number = better)
# This injects reg-change impact into what the model sees
predict_df['AvgFinishLast3'] = predict_df['AvgFinishLast3'] * (1 - predict_df['PUStrength'] * 0.3)
predict_df['TeamAvgFinishLast3'] = predict_df['AvgFinishLast3']

predict_df['GridDelta'] = 0
predict_df['SeasonWeight'] = 1.0

# ── FEATURES MUST MATCH TRAINING ─────────────────────────────────
FEATURES = [
    'GridPosition',
    'GridDelta',
    'AvgFinishLast3',
    'AvgGridLast3',
    'WinRate',
    'CumPoints',
    'TeamAvgFinishLast3',
    'SeasonWeight',
]

X_pred = predict_df[FEATURES].fillna(12.0)

# ── PREDICT ───────────────────────────────────────────────────────
predict_df['PodiumProbability'] = model.predict_proba(X_pred)[:, 1]
predict_df['PredictedTop3'] = model.predict(X_pred)

# ── FINAL OUTPUT ──────────────────────────────────────────────────
result = predict_df[[
    'Abbreviation', 'TeamName', 'GridPosition',
    'PUStrength', 'PodiumProbability', 'PredictedTop3'
]].sort_values('PodiumProbability', ascending=False)

print("=" * 60)
print("       MIAMI 2026 GRAND PRIX — PODIUM PREDICTION")
print("=" * 60)
print(result.to_string(index=False))
print("\n")
print(f"🏆 Predicted Winner:  {result.iloc[0]['Abbreviation']} ({result.iloc[0]['TeamName']})")
print(f"🥈 Predicted P2:      {result.iloc[1]['Abbreviation']} ({result.iloc[1]['TeamName']})")
print(f"🥉 Predicted P3:      {result.iloc[2]['Abbreviation']} ({result.iloc[2]['TeamName']})")
print("\n⚠️  Note: Grid based on projected 2026 form.")
print("   Update GridPosition values once quali results drop for max accuracy.")