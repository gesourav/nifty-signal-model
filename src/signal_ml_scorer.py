"""
ML scoring layer for s60 cross signals.
Goal: predict whether a given s60 cross will produce a genuine >= 80pt sustained move
in the cross direction (same criterion as MISSED_BULL / MISSED_BEAR / TP scoring).

Uses XGBoost trained on all cross-time features. Walk-forward validation.
Complements the rule-based system — can be used to:
  1. Re-score fired signals (rank high-confidence vs low-confidence)
  2. Optionally recover some MISSED signals by relaxing rules when ML confidence is high
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/self_eval_crosses.csv"
OUT_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

# ── feature prep ──────────────────────────────────────────────────────────────
CROSS_MAP = {'↑20': 0, '↑80': 1, '↓80': 2, '↓20': 3}

def build_features(df):
    df = df.copy()
    df['ts'] = pd.to_datetime(df['ts'])
    df['hour_min'] = df['ts'].dt.hour * 60 + df['ts'].dt.minute
    df['cross_enc'] = df['cross'].map(CROSS_MAP)
    df['is_bull_cross'] = df['cross'].isin(['↑20','↑80']).astype(int)

    # Target: fwd60 >= 80pts in cross direction AND fwd30 >= 40pts (genuine sustained move)
    bull = df['cross'].isin(['↑20','↑80'])
    bear = df['cross'].isin(['↓80','↓20'])
    target = (
        (bull & (df['fwd60'] >= 80) & (df['fwd30'] >= 40)) |
        (bear & (df['fwd60'] <= -80) & (df['fwd30'] <= -40))
    ).astype(int)
    df['target'] = target

    # Signed features (direction-adjusted)
    sign = np.where(df['is_bull_cross'] == 1, 1, -1)
    df['fwd60_signed'] = df['fwd60'] * sign
    df['iv_sl_signed']  = df['iv_sl'] * sign * -1   # for bull: negative slope is bullish
    df['iv_sk_signed']  = df['iv_sk'] * sign * -1   # for bull: negative skew is unusual
    df['ce_av_signed']  = np.where(bull, df['ce_av'], 1 - df['ce_av'])   # for bull: high ce_av good
    df['pe_av_signed']  = np.where(bull, 1 - df['pe_av'], df['pe_av'])   # for bull: low pe_av good
    df['gex_signed']    = df['gex'] * sign

    feature_cols = [
        'iv_sl', 'iv_sk', 's40', 's60',
        'ce_av', 'pe_av', 'gex',
        'strd_s', 'dte', 'eod_s60', 'eod_s40', 'eod_skew',
        'pos_pct', 'neg_pct', 'hour_min', 'cross_enc',
        'iv_sl_signed', 'ce_av_signed', 'pe_av_signed', 'gex_signed',
    ]
    # Clip extreme GEX values
    df['gex'] = df['gex'].clip(-1e8, 1e8)
    df['gex_signed'] = df['gex_signed'].clip(-1e8, 1e8)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0)

    return df, feature_cols


def walk_forward_eval(df, feature_cols, n_train_days=40):
    dates = sorted(df['date'].unique())
    if len(dates) <= n_train_days:
        print(f"Not enough days for walk-forward (have {len(dates)}, need > {n_train_days})")
        return None

    train_dates = dates[:n_train_days]
    test_dates  = dates[n_train_days:]

    train = df[df['date'].isin(train_dates)]
    test  = df[df['date'].isin(test_dates)]

    X_train = train[feature_cols].values
    y_train = train['target'].values
    X_test  = test[feature_cols].values
    y_test  = test['target'].values

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        min_child_weight=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred  = (proba >= 0.3).astype(int)

    return model, test, proba, y_test, feature_cols


def threshold_sweep(y_test, proba):
    print(f"\nThreshold sweep (test set):")
    print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'Fired':>8} {'TP':>6} {'FP':>6}")
    for thr in [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
        pred = (proba >= thr).astype(int)
        tp = ((pred == 1) & (y_test == 1)).sum()
        fp = ((pred == 1) & (y_test == 0)).sum()
        fn = ((pred == 0) & (y_test == 1)).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        print(f"{thr:>10.2f} {prec:>10.1%} {rec:>10.1%} {pred.sum():>8} {tp:>6} {fp:>6}")


def run():
    df_raw = pd.read_csv(DATA_PATH)
    df_raw['date'] = df_raw['date'].astype(str)

    df, feature_cols = build_features(df_raw)

    print(f"Dataset: {len(df)} crosses, {df['target'].sum()} positive (genuine moves)")
    print(f"Positive rate: {df['target'].mean():.1%}")
    print(f"Dates: {df['date'].nunique()} days")

    result = walk_forward_eval(df, feature_cols, n_train_days=40)
    if result is None:
        return

    model, test_df, proba, y_test, feature_cols = result
    test_df = test_df.copy()
    test_df['ml_proba'] = proba

    print(f"\nWalk-forward: train on first 40 days, test on last {test_df['date'].nunique()} days")
    print(f"Test set: {len(test_df)} crosses, {y_test.sum()} positive")

    threshold_sweep(y_test, proba)

    # AUC
    if len(np.unique(y_test)) > 1:
        auc = roc_auc_score(y_test, proba)
        print(f"\nROC-AUC: {auc:.3f}")

    # Feature importance
    fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\nTop feature importances:")
    for f, v in fi.head(12).items():
        print(f"  {f:<25} {v:.4f}")

    # Rule-based performance on test set (for comparison)
    rule_fired = test_df[test_df['action'].str.startswith('FIRE')]
    rule_tp = (rule_fired['outcome'] == 'TP').sum()
    rule_fp = (rule_fired['outcome'] == 'FP').sum()
    print(f"\nRule-based on test set: fired={len(rule_fired)}, TP={rule_tp}, FP={rule_fp}, "
          f"precision={rule_tp/(rule_tp+rule_fp+1e-9):.1%}")

    # ML on top of rule-based: only score fired signals
    fired_test = test_df[test_df['action'].str.startswith('FIRE')].copy()
    if len(fired_test) > 0:
        print(f"\nML re-scoring of rule-fired signals (test set):")
        print(f"{'Date':>10} {'Time':>6} {'Cross':>5} {'Action':>20} {'ML_p':>6} {'fwd60':>7} {'outcome':>12}")
        for _, row in fired_test.sort_values('ml_proba', ascending=False).iterrows():
            ts_str = str(row['ts']).split(' ')[1][:5] if ' ' in str(row['ts']) else str(row['ts'])[:5]
            print(f"  {row['date']:>10} {ts_str:>6} {row['cross']:>5} {row['action']:>20} "
                  f"{row['ml_proba']:>6.2f} {row['fwd60']:>+7.0f} {row['outcome']:>12}")

    # ML recovery: what MISSED signals would fire at 0.35+ threshold?
    missed_test = test_df[test_df['outcome'].isin(['MISSED_BULL','MISSED_BEAR'])].copy()
    ml_recover = missed_test[missed_test['ml_proba'] >= 0.35]
    print(f"\nMISSED signals with ML proba >= 0.35 (potential recovery):")
    if len(ml_recover) > 0:
        print(f"{'Date':>10} {'Time':>6} {'Cross':>5} {'ML_p':>6} {'fwd60':>7} {'reason'}")
        for _, row in ml_recover.sort_values('ml_proba', ascending=False).iterrows():
            ts_str = str(row['ts']).split(' ')[1][:5] if ' ' in str(row['ts']) else str(row['ts'])[:5]
            print(f"  {row['date']:>10} {ts_str:>6} {row['cross']:>5} {row['ml_proba']:>6.2f} "
                  f"{row['fwd60']:>+7.0f}  {row['reason']}")
    else:
        print("  None at this threshold.")

    # Save ML scores
    out_path = os.path.join(OUT_DIR, 'self_eval_crosses_ml.csv')
    df_save = test_df[['date','ts','cross','action','outcome','fwd60','ml_proba']].copy()
    df_save.to_csv(out_path, index=False)
    print(f"\nML scores saved to research/outputs/self_eval_crosses_ml.csv")

    return model, fi


if __name__ == '__main__':
    run()
