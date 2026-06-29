# 🏎️ Formula 1 Race Outcome Prediction System

A machine learning project that predicts the probability of Formula 1 drivers finishing on the podium using historical race performance, qualifying position, driver form, and team-level statistics.

## Overview

This project trains a Random Forest classifier on historical Formula 1 race data and estimates podium probabilities for upcoming races. The prediction pipeline combines driver performance trends with projected qualifying positions to simulate future race outcomes.

## Features

- Historical race data preprocessing
- Driver performance feature engineering
- Team performance aggregation
- Podium probability prediction
- Random Forest classification model
- Feature importance analysis
- Prediction workflow for future races

## Dataset

The model uses historical Formula 1 race data containing information such as:

- Driver
- Team
- Grid Position
- Finishing Position
- Championship Points
- Win Rate
- Previous Race Performance
- Team Average Performance

Training data consists of the 2023 and 2024 seasons, while the 2025 season is used for evaluation.

## Machine Learning Pipeline

1. Load historical race dataset
2. Generate engineered performance features
3. Split training and testing seasons
4. Train Random Forest classifier
5. Evaluate model performance
6. Save trained model
7. Predict podium probabilities for future races

## Features Used

- Grid Position
- Grid Delta
- Average Finish (Recent Races)
- Average Grid Position
- Win Rate
- Cumulative Points
- Team Average Finish
- Season Weight

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Pickle

## Project Structure

```
.
├── train_model.py
├── predict_race.py
├── f1_features.csv
├── f1_model.pkl
├── requirements.txt
└── README.md
```

## Example Output

```
MIAMI 2026 GRAND PRIX — PODIUM PREDICTION

Driver   Team        Podium Probability
---------------------------------------
RUS      Mercedes          91%
NOR      McLaren           84%
LEC      Ferrari           79%
...
```

## Future Improvements

- Add weather conditions as model features
- Incorporate tyre strategy simulations
- Predict full race finishing order
- Build an interactive Streamlit dashboard
- Deploy as a web application

## Disclaimer

This project is intended for educational and analytical purposes. Race predictions are based on historical data and engineered features and should not be interpreted as guaranteed outcomes.
