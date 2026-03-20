"""Find all trending days in the dataset and check V13 training coverage."""
import sys, os
import pandas as pd
import numpy as np
from glob import glob
import joblib

DATA_DIR = (
    '/Users/souravsmacbook/Desktop/python_projects/fin/'
    'algo_trading/daily_data/all_intraday_data'
)

# Load V13 to check training dates
v13 = joblib.load(
    '/Users/souravsmacbook/Desktop/python_projects/fin/'
    'nifty-signal-model/models/v13_model.pkl'
)
train_dates = set(v13.get('train_dates', []))
test_dates = set(v13.get('test_dates', []))

files = sorted(glob(os.path.join(DATA_DIR, '*_nifty_iv_data.csv')))

days = []
for fpath in files:
    fname = os.path.basename(fpath)
    date_str = fname.split('_')[0]
    try:
        df = pd.read_csv(fpath, usecols=['underlying_price', 'Timestamp'])
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.sort_values('Timestamp')
        # Get 1-min spot series
        spot = df.groupby(df['Timestamp'].dt.floor('T'))['underlying_price'].last()
        if len(spot) < 50:
            continue
        open_price = spot.iloc[0]
        close_price = spot.iloc[-1]
        high = spot.max()
        low = spot.min()
        day_range = high - low
        move = close_price - open_price
        move_pct = move / open_price * 100

        in_train = date_str in train_dates
        in_test = date_str in test_dates

        days.append({
            'date': date_str,
            'open': open_price,
            'close': close_price,
            'high': high,
            'low': low,
            'range': day_range,
            'move': move,
            'move_pct': move_pct,
            'abs_move': abs(move),
            'in_v13_train': in_train,
            'in_v13_test': in_test,
        })
    except Exception as e:
        pass

result = pd.DataFrame(days).sort_values('abs_move', ascending=False)

print(f"Total days: {len(result)}")
print(f"V13 training: {result['in_v13_train'].sum()} days")
print(f"V13 test: {result['in_v13_test'].sum()} days")
print(f"NOT in V13 at all: {(~result['in_v13_train'] & ~result['in_v13_test']).sum()} days")

# Show trending days (abs move > 100 pts)
trend_threshold = 100
trending = result[result['abs_move'] > trend_threshold].copy()

print(f"\n{'='*90}")
print(f"  TRENDING DAYS (abs move > {trend_threshold} pts): {len(trending)} days")
print(f"{'='*90}")
print(f"  {'Date':<12s} {'Move':>8s} {'Move%':>7s} {'Range':>7s} "
      f"{'Open':>8s} {'Close':>8s} {'In Train':>10s}")
print(f"  {'-'*12} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*10}")

for _, row in trending.iterrows():
    status = 'TRAIN' if row['in_v13_train'] else ('TEST' if row['in_v13_test'] else 'UNSEEN')
    direction = 'UP' if row['move'] > 0 else 'DOWN'
    print(f"  {row['date']:<12s} {row['move']:>+8.0f} {row['move_pct']:>+6.2f}% "
          f"{row['range']:>7.0f} {row['open']:>8.0f} {row['close']:>8.0f} "
          f"{status:>10s}  {direction}")

# Count by bucket
print(f"\n  Trending days in V13 TRAIN: "
      f"{trending['in_v13_train'].sum()} / {len(trending)}")
print(f"  Trending days UNSEEN by V13: "
      f"{(~trending['in_v13_train'] & ~trending['in_v13_test']).sum()} / {len(trending)}")

# Also show: on trending down days, what should V13 have learned?
print(f"\n{'='*90}")
print(f"  ANALYSIS: Down-trend days (move < -100 pts)")
print(f"{'='*90}")
down_trend = trending[trending['move'] < -100]
for _, row in down_trend.iterrows():
    status = 'TRAIN' if row['in_v13_train'] else ('TEST' if row['in_v13_test'] else 'UNSEEN')
    print(f"\n  {row['date']} — fell {row['move']:+.0f} pts ({row['move_pct']:+.2f}%)")
    print(f"    Range: {row['range']:.0f} pts  |  V13 status: {status}")
    print(f"    Correct V13 signal: BEARISH (sell calls)")
    if status == 'UNSEEN':
        print(f"    >>> V13 never saw this pattern in training!")

print(f"\n{'='*90}")
print(f"  ANALYSIS: Up-trend days (move > +100 pts)")
print(f"{'='*90}")
up_trend = trending[trending['move'] > 100]
for _, row in up_trend.iterrows():
    status = 'TRAIN' if row['in_v13_train'] else ('TEST' if row['in_v13_test'] else 'UNSEEN')
    print(f"\n  {row['date']} — rose {row['move']:+.0f} pts ({row['move_pct']:+.2f}%)")
    print(f"    Range: {row['range']:.0f} pts  |  V13 status: {status}")
    print(f"    Correct V13 signal: BULLISH (sell puts)")
    if status == 'UNSEEN':
        print(f"    >>> V13 never saw this pattern in training!")
