import numpy as np
import pandas as pd
import math
from pathlib import Path
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# Path definitions
BASE_DIR = Path("/home/mariocko/Escritorio/MachineLearning_Assignment/Machine_Learing_Assignment")
TRAIN_PATH = BASE_DIR / "train-test.csv"
VAL_PATH = BASE_DIR / "validation.csv"
DECEMBER_INPUT_PATH = BASE_DIR / "december-chart-inputs.csv"
VAL_OUTPUT_PATH = BASE_DIR / "validation_predictions.csv"

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8  # radius of Earth in miles
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def preprocess_and_impute(df_train, df_val):
    train_df = df_train.copy()
    val_df = df_val.copy()

    # Impute weight by equipment median
    weight_medians = train_df.groupby('equipment')['weight'].median()
    train_df['weight'] = train_df['weight'].fillna(train_df['equipment'].map(weight_medians))
    val_df['weight'] = val_df['weight'].fillna(val_df['equipment'].map(weight_medians))

    # Impute market_index by date median then global median
    daily_market_train = train_df.groupby('date')['market_index'].median()
    global_market_train = train_df['market_index'].median()

    train_df['market_index'] = train_df['market_index'].fillna(train_df['date'].map(daily_market_train)).fillna(global_market_train)
    val_df['market_index'] = val_df['market_index'].fillna(val_df['date'].map(daily_market_train)).fillna(global_market_train)

    return train_df, val_df

def feature_engineering(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # 1. Spatial Features
    hav_dist = haversine(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
    df['haversine_dist'] = hav_dist
    df['circuity_ratio'] = df['distance'] / (hav_dist + 1.0)
    df['mid_lat'] = (df['pickup_lat'] + df['delivery_lat']) / 2.0
    df['mid_lon'] = (df['pickup_lon'] + df['delivery_lon']) / 2.0
    df['delta_lat'] = df['delivery_lat'] - df['pickup_lat']
    df['delta_lon'] = df['delivery_lon'] - df['pickup_lon']

    # 2. Temporal Features
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Cyclical day of year
    df['sin_day'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['cos_day'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    # Peak season / Holidays proximity
    df['is_peak_season'] = (df['month'] >= 11).astype(int)
    
    # 3. Load & Market Features
    df['weight_per_mile'] = df['weight'] / (df['distance'] + 1.0)
    df['market_dist_interaction'] = df['market_index'] * df['distance']
    df['signal_market_ratio'] = df['quote_signal'] / (df['market_index'] + 1e-4)
    df['signal_dist_interaction'] = df['quote_signal'] * df['distance']
    
    # One-hot encode equipment
    df = pd.get_dummies(df, columns=['equipment'], drop_first=False)
    
    return df

def get_feature_columns(df):
    drop_cols = ['load_id', 'pickup', 'delivery', 'date', 'posted_rate', 'target_rpm', 'target_log_rpm']
    return [col for col in df.columns if col not in drop_cols]

def calculate_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def main():
    print("1. Loading raw data...")
    raw_train = pd.read_csv(TRAIN_PATH)
    raw_val = pd.read_csv(VAL_PATH)
    raw_december = pd.read_csv(DECEMBER_INPUT_PATH)

    print("2. Preprocessing & imputing missing values...")
    train_clean, val_clean = preprocess_and_impute(raw_train, raw_val)

    print("3. Feature engineering...")
    train_fe = feature_engineering(train_clean)
    val_fe = feature_engineering(val_clean)

    # Target calculation: log(RPM)
    train_fe['target_rpm'] = train_fe['posted_rate'] / train_fe['distance']
    train_fe['target_log_rpm'] = np.log(train_fe['target_rpm'])

    feature_cols = get_feature_columns(train_fe)
    print(f"Features engineered ({len(feature_cols)} features): {feature_cols}")

    # Ensure validation df has all dummy columns
    for col in feature_cols:
        if col not in val_fe.columns:
            val_fe[col] = 0

    # 4. Out-of-Time Temporal Validation Setup
    print("\n4. Performing Out-Of-Time (OOT) Local Validation (Train: Jan-Aug, Val: Sep-Oct)...")
    train_fe['date'] = pd.to_datetime(train_fe['date'])
    split_date = pd.to_datetime("2025-09-01")

    oot_train = train_fe[train_fe['date'] < split_date]
    oot_val = train_fe[train_fe['date'] >= split_date]

    X_train_oot, y_train_oot = oot_train[feature_cols], oot_train['target_log_rpm']
    X_val_oot, y_val_oot = oot_val[feature_cols], oot_val['target_log_rpm']

    # Train OOT models
    print("Training OOT LightGBM...")
    lgb_oot = LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=31, random_state=42, n_jobs=4, verbose=-1)
    lgb_oot.fit(X_train_oot, y_train_oot)
    
    print("Training OOT XGBoost...")
    xgb_oot = XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=6, random_state=42, n_jobs=4)
    xgb_oot.fit(X_train_oot, y_train_oot)
    
    print("Training OOT CatBoost...")
    cat_oot = CatBoostRegressor(n_estimators=400, learning_rate=0.04, depth=6, random_seed=42, thread_count=4, verbose=0)
    cat_oot.fit(X_train_oot, y_train_oot)

    pred_lgb_oot = lgb_oot.predict(X_val_oot)
    pred_xgb_oot = xgb_oot.predict(X_val_oot)
    pred_cat_oot = cat_oot.predict(X_val_oot)

    pred_ens_log_rpm_oot = 0.40 * pred_lgb_oot + 0.30 * pred_xgb_oot + 0.30 * pred_cat_oot
    
    # Recover posted_rate
    pred_posted_rate_oot = oot_val['distance'].values * np.exp(pred_ens_log_rpm_oot)
    true_posted_rate_oot = oot_val['posted_rate'].values

    rmse = root_mean_squared_error(true_posted_rate_oot, pred_posted_rate_oot)
    mae = mean_absolute_error(true_posted_rate_oot, pred_posted_rate_oot)
    mape = calculate_mape(true_posted_rate_oot, pred_posted_rate_oot)
    r2 = r2_score(true_posted_rate_oot, pred_posted_rate_oot)

    print("--- OOT Validation Results ---")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE:  ${mae:.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R^2:  {r2:.4f}")

    # 5. Retrain on Full Dataset (Jan-Oct 2025)
    print("\n5. Retraining Ensemble on Full Development Dataset (Jan-Oct 2025)...")
    X_full = train_fe[feature_cols]
    y_full = train_fe['target_log_rpm']

    print("Training Full LightGBM...")
    lgb_full = LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=31, random_state=42, n_jobs=4, verbose=-1)
    lgb_full.fit(X_full, y_full)
    
    print("Training Full XGBoost...")
    xgb_full = XGBRegressor(n_estimators=500, learning_rate=0.04, max_depth=6, random_state=42, n_jobs=4)
    xgb_full.fit(X_full, y_full)
    
    print("Training Full CatBoost...")
    cat_full = CatBoostRegressor(n_estimators=500, learning_rate=0.04, depth=6, random_seed=42, thread_count=4, verbose=0)
    cat_full.fit(X_full, y_full)

    # 6. Predict on validation.csv
    print("\n6. Predicting on validation.csv...")
    X_val = val_fe[feature_cols]

    p_lgb = lgb_full.predict(X_val)
    p_xgb = xgb_full.predict(X_val)
    p_cat = cat_full.predict(X_val)

    val_log_rpm_pred = 0.40 * p_lgb + 0.30 * p_xgb + 0.30 * p_cat
    val_rate_pred = val_fe['distance'].values * np.exp(val_log_rpm_pred)

    val_predictions_df = pd.DataFrame({
        'load_id': val_fe['load_id'],
        'predicted_rate': np.round(val_rate_pred, 2)
    })

    val_predictions_df.to_csv(VAL_OUTPUT_PATH, index=False)
    print(f"Saved {len(val_predictions_df)} predictions to {VAL_OUTPUT_PATH}")

    # 7. Complete december-chart-inputs.csv
    print("\n7. Preparing and predicting December chart inputs...")
    dec_df = raw_december.copy()
    
    # Known Lexington & Fort Wayne coordinates
    LEX_LAT, LEX_LON = 36.99152, -84.99876
    FW_LAT, FW_LON = 41.31561, -85.36206

    dec_df['pickup_lat'] = LEX_LAT
    dec_df['pickup_lon'] = LEX_LON
    dec_df['delivery_lat'] = FW_LAT
    dec_df['delivery_lon'] = FW_LON

    # Extract market_index and quote_signal daily averages from validation.csv
    val_daily_signals = val_clean.groupby('date')[['market_index', 'quote_signal']].mean().reset_index()
    dec_df = dec_df.drop(columns=['market_index', 'quote_signal'], errors='ignore')
    dec_df = dec_df.merge(val_daily_signals, on='date', how='left')

    dec_fe = feature_engineering(dec_df)
    for col in feature_cols:
        if col not in dec_fe.columns:
            dec_fe[col] = 0

    X_dec = dec_fe[feature_cols]

    dec_p_lgb = lgb_full.predict(X_dec)
    dec_p_xgb = xgb_full.predict(X_dec)
    dec_p_cat = cat_full.predict(X_dec)

    dec_log_rpm_pred = 0.40 * dec_p_lgb + 0.30 * dec_p_xgb + 0.30 * dec_p_cat
    dec_rate_pred = dec_fe['distance'].values * np.exp(dec_log_rpm_pred)

    raw_december['predicted_rate'] = np.round(dec_rate_pred, 2)
    raw_december.to_csv(DECEMBER_INPUT_PATH, index=False)
    print(f"Saved 31 December predictions to {DECEMBER_INPUT_PATH}")

    print("\nPipeline finished successfully!")

if __name__ == '__main__':
    main()
