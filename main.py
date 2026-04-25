import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv('f1_features.csv')

# ── FEATURES we feed the model ────────────────────────────────────
FEATURES = [
    'GridPosition',
    'GridDelta',        # historical avg delta for this driver
    'AvgFinishLast3',
    'AvgGridLast3',
    'WinRate',
    'CumPoints',
    'TeamAvgFinishLast3',
    'SeasonWeight',
]

TARGET = 'Top3'  # 1 = podium, 0 = no podium

X = df[FEATURES]
y = df[TARGET]

# ── SPLIT: train on 2023+2024, test on 2025 ───────────────────────
train_mask = df['Season'].isin([2023, 2024])
test_mask  = df['Season'] == 2025

X_train, y_train = X[train_mask], y[train_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

print(f"Training rows: {len(X_train)}")
print(f"Testing rows:  {len(X_test)}")

# ── TRAIN ─────────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42
)
model.fit(X_train, y_train)

# ── EVALUATE ──────────────────────────────────────────────────────
y_pred = model.predict(X_test)

print(f"\n--- MODEL PERFORMANCE ON 2025 DATA ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(f"\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['No Podium', 'Podium']))

# ── FEATURE IMPORTANCE ────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=FEATURES)
print(f"\n--- WHAT THE MODEL CARES ABOUT MOST ---")
print(importances.sort_values(ascending=False).to_string())

# ── SAVE MODEL ────────────────────────────────────────────────────
import pickle
with open('f1_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("\n✓ Model saved to f1_model.pkl")