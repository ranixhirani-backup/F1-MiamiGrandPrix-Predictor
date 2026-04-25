import fastf1
import pandas as pd

fastf1.Cache.enable_cache('cache')

all_results = []

# 2023 - 22 rounds, 2024 - 24 rounds, 2025 - 6 rounds so far
seasons = {
    2023: 22,
    2024: 24,
    2025: 6
}

for season, total_rounds in seasons.items():
    print(f"\n📅 Loading {season} season ({total_rounds} rounds)...")
    
    for round_num in range(1, total_rounds + 1):
        try:
            session = fastf1.get_session(season, round_num, 'R')
            session.load(messages=False)
            
            results = session.results[['DriverNumber', 'Abbreviation', 'TeamName', 'GridPosition', 'Position', 'Points']].copy()
            results['Round'] = round_num
            results['Season'] = season
            results['RaceName'] = session.event['EventName']
            
            all_results.append(results)
            print(f"  ✓ Round {round_num}: {session.event['EventName']}")

        except Exception as e:
            print(f"  ✗ Round {round_num} failed: {e}")

# Combine everything
df = pd.concat(all_results, ignore_index=True)

print(f"\n--- FULL DATASET ---")
print(f"Total rows: {len(df)}")
print(f"Seasons: {df['Season'].unique()}")
print(f"Total races: {df.groupby('Season')['Round'].nunique().to_dict()}")

df.to_csv('f1_all_seasons.csv', index=False)
print("\n✓ Saved to f1_all_seasons.csv")