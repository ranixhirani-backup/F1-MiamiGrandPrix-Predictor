import pandas as pd
import numpy as np
import pickle

# ── LOAD MODEL AND DATA ───────────────────────────────────────────
with open('f1_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('f1_features.csv')

# ── PULL MIAMI HISTORICAL PERFORMANCE PER DRIVER ─────────────────
# We have Miami 2023 and 2024 in our dataset
miami_history = df[df['RaceName'] == 'Miami Grand Prix'].copy()

miami_avg = miami_history.groupby('Abbreviation').agg(
    MiamiAvgFinish=('Position', 'mean'),
    MiamiAvgGrid=('GridPosition', 'mean'),
    MiamiRaces=('Position', 'count')
).reset_index()

print("--- MIAMI HISTORICAL PERFORMANCE ---")
print(miami_avg.sort_values('MiamiAvgFinish').to_string())

# ── BUILD ROUND 6 (MIAMI 2025) PREDICTION INPUT ──────────────────
# Use each driver's form going INTO Miami (Rounds 1-5 of 2025)
pre_miami_2025 = df[(df['Season'] == 2025) & (df['Round'] <= 5)]

driver_form = pre_miami_2025.groupby('Abbreviation').agg(
    AvgFinishLast3=('Position', 'mean'),
    AvgGridLast3=('GridPosition', 'mean'),
    WinRate=('WinThisRace', 'mean'),
    CumPoints=('Points', 'sum'),
    TeamName=('TeamName', 'last'),
    TeamAvgFinishLast3=('Position', 'mean'),
).reset_index()

# ── ACTUAL MIAMI 2025 GRID (from our CSV) ─────────────────────────
miami_2025_actual = df[(df['Season'] == 2025) & (df['Round'] == 6)][
    ['Abbreviation', 'GridPosition', 'Position', 'TeamName']
].copy()

print("\n--- ACTUAL MIAMI 2025 GRID + RESULT ---")
print(miami_2025_actual.sort_values('GridPosition').to_string())

# ── MERGE EVERYTHING ──────────────────────────────────────────────
predict_df = miami_2025_actual.merge(driver_form[['Abbreviation', 'AvgFinishLast3', 'AvgGridLast3', 'WinRate', 'CumPoints']], on='Abbreviation', how='left')
predict_df = predict_df.merge(miami_avg[['Abbreviation', 'MiamiAvgFinish']], on='Abbreviation', how='left')

# Drivers with no Miami history (rookies) get neutral value
predict_df['MiamiAvgFinish'] = predict_df['MiamiAvgFinish'].fillna(12.0)
predict_df['GridDelta'] = 0  # unknown before race
predict_df['SeasonWeight'] = 1.0  # 2025 = full weight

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

# Fill any missing values
predict_df['TeamAvgFinishLast3'] = predict_df['AvgFinishLast3']
X_pred = predict_df[FEATURES].fillna(12.0)

# ── PREDICT ───────────────────────────────────────────────────────
predict_df['PodiumProbability'] = model.predict_proba(X_pred)[:, 1]
predict_df['PredictedTop3'] = model.predict(X_pred)

# ── RESULTS ───────────────────────────────────────────────────────
print("\n--- MIAMI 2025 PREDICTION vs ACTUAL ---")
result = predict_df[['Abbreviation', 'TeamName', 'GridPosition', 'PodiumProbability', 'PredictedTop3', 'Position']].copy()
result = result.sort_values('PodiumProbability', ascending=False)
result['ActualTop3'] = (result['Position'] <= 3).astype(int)

print(result.to_string())

# ── ACCURACY CHECK ────────────────────────────────────────────────
correct = (result['PredictedTop3'] == result['ActualTop3']).sum()
total = len(result)
print(f"\n✓ Prediction accuracy: {correct}/{total} drivers correctly classified ({correct/total:.0%})")
print(f"\nTop 3 predicted by model: {list(result[result['PredictedTop3']==1]['Abbreviation'])}")
print(f"Actual Top 3:             {list(result[result['ActualTop3']==1]['Abbreviation'])}")