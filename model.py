import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# ─── 1. Generate Synthetic Training Data ──────────────────────────────────────

def generate_data(n=1000, seed=42):
    np.random.seed(seed)

    area        = np.random.randint(500, 4500, n)
    bedrooms    = np.random.randint(1, 7, n)
    bathrooms   = np.round(np.random.uniform(1, 4, n) * 2) / 2
    year_built  = np.random.randint(1960, 2023, n)
    year_remod  = np.array([np.random.randint(yb, 2024) for yb in year_built])
    quality     = np.random.randint(1, 11, n)
    condition   = np.random.randint(1, 11, n)
    location    = np.random.randint(1, 5, n)   # 1=Rural, 2=Suburban, 3=Urban, 4=Premium
    garage      = np.random.randint(0, 4, n)
    basement    = np.random.randint(0, 2001, n)
    fireplaces  = np.random.randint(0, 3, n)
    pool        = np.random.choice([0, 1], n, p=[0.9, 0.1])

    df = pd.DataFrame({
        'area': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'year_built': year_built,
        'year_remod': year_remod,
        'quality': quality,
        'condition': condition,
        'location': location,
        'garage': garage,
        'basement': basement,
        'fireplaces': fireplaces,
        'pool': pool,
    })

    return df


# ─── 2. Feature Engineering ───────────────────────────────────────────────────

def engineer_features(df):
    df = df.copy()
    df['house_age']    = 2024 - df['year_built']
    df['is_remodeled'] = (df['year_remod'] > df['year_built']).astype(int)
    df['total_sf']     = df['area'] + df['basement']
    df['bed_bath_ratio'] = df['bedrooms'] / df['bathrooms'].clip(lower=0.5)
    df['qual_cond']    = df['quality'] * df['condition']
    return df


# ─── 3. Compute Target Price (₹ in actual rupees) ────────────────────────────

def compute_price(df):
    noise = np.random.normal(0, 80000, len(df))
    price = (
        2_000_000
        + df['total_sf']     * 2800
        + df['location']     * 1_800_000
        + df['quality']      * 900_000
        + df['condition']    * 300_000
        + df['garage']       * 450_000
        + df['fireplaces']   * 280_000
        + df['pool']         * 1_200_000
        - df['house_age']    * 18_000
        + df['is_remodeled'] * 400_000
        + noise
    ).clip(lower=500_000)
    return price


# ─── 4. Train Model ───────────────────────────────────────────────────────────

def train(save=True):
    print("Generating data...")
    df = generate_data(1000)
    df = engineer_features(df)
    df['price'] = compute_price(df)

    feature_cols = [
        'area', 'bedrooms', 'bathrooms', 'quality', 'condition',
        'location', 'garage', 'basement', 'fireplaces', 'pool',
        'house_age', 'is_remodeled', 'total_sf', 'bed_bath_ratio', 'qual_cond'
    ]

    X = df[feature_cols]
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print("Training Gradient Boosting model...")
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        random_state=42
    )
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    metrics = {
        'r2':   round(r2_score(y_test, y_pred), 4),
        'mae':  round(mean_absolute_error(y_test, y_pred), 2),
        'rmse': round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
    }

    print(f"R²   : {metrics['r2']}")
    print(f"MAE  : ₹{metrics['mae']:,.0f}")
    print(f"RMSE : ₹{metrics['rmse']:,.0f}")

    if save:
        joblib.dump(model,  'house_price_model.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        joblib.dump(feature_cols, 'feature_cols.pkl')
        print("Saved: house_price_model.pkl, scaler.pkl, feature_cols.pkl")

    return model, scaler, feature_cols, metrics


# ─── 5. Predict Single House ──────────────────────────────────────────────────

def predict_price(inputs: dict, model=None, scaler=None, feature_cols=None):
    """
    inputs: dict with keys matching raw feature names
    Returns predicted price in ₹
    """
    if model is None:
        model       = joblib.load('house_price_model.pkl')
        scaler      = joblib.load('scaler.pkl')
        feature_cols = joblib.load('feature_cols.pkl')

    df = pd.DataFrame([inputs])
    df = engineer_features(df)
    X  = df[feature_cols]
    X_sc = scaler.transform(X)
    price = model.predict(X_sc)[0]
    return max(500_000, price)


# ─── 6. Feature Importance ────────────────────────────────────────────────────

def get_feature_importance(model=None, feature_cols=None):
    if model is None:
        model        = joblib.load('house_price_model.pkl')
        feature_cols = joblib.load('feature_cols.pkl')
    importance = model.feature_importances_
    return dict(zip(feature_cols, importance))


# ─── Run standalone ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    train(save=True)
