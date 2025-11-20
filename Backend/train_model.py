import pandas as pd
import numpy as np
import joblib
import argparse

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.decomposition import PCA

# MODELS
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor


def preprocess_and_train(csv_path, out_model_path):

    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    df = df.drop(columns=[c for c in ['index'] if c in df.columns], errors='ignore')

    # Create departure_hour if missing
    mapping = {
        'Early_Morning': (4,6),
        'Morning': (7,11),
        'Afternoon': (12,16),
        'Evening': (17,20),
        'Night': (21,23)
    }
    if 'departure_hour' not in df.columns:
        def rand_hour(cat):
            if pd.isna(cat) or cat not in mapping:
                return np.random.randint(7,20)
            r = mapping[cat]
            return np.random.randint(r[0], r[1]+1)
        df['departure_hour'] = df['departure_time'].apply(rand_hour)

    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
    df['days_left'] = pd.to_numeric(df['days_left'], errors='coerce')

    df = df.dropna(subset=['price','duration','days_left'])

    # Features and target
    X = df.drop(columns=['price','flight'], errors='ignore')
    y = df['price']

    numeric_features = ['duration','days_left','departure_hour']
    categorical_features = [
        'airline','source_city','destination_city',
        'stops','class','departure_time','arrival_time'
    ]

    numeric_transformer = Pipeline([
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ('ohe', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    # ---------------- PCA -------------------
    pca = PCA(n_components=20, svd_solver='auto')

    # ---------------- MODELS ----------------
    models = {
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "SVR": SVR(kernel='rbf', C=100, gamma='scale'),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=8,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42
        ),
        "CatBoost": CatBoostRegressor(
            iterations=300,
            depth=8,
            learning_rate=0.1,
            random_state=42,
            verbose=0
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scores = []

    print("\nTraining models...\n")

    best_model = None
    best_rmse = float("inf")

    for name, model_reg in models.items():
        print(f"Training {name}...")

        model = Pipeline([
            ('preprocess', preprocessor),
            ('pca', pca),
            ('reg', model_reg)
        ])

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)


        scores.append((name, rmse, mae, r2))

        print(f"{name} -> RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_name = name

    print("\nModel Comparison:")
    print("-------------------------------------------------------------")
    print("Model        |   RMSE     |   MAE      |   R2")
    print("-------------------------------------------------------------")
    for row in scores:
        print(f"{row[0]:12s} | {row[1]:9.2f} | {row[2]:9.2f} | {row[3]:.4f}")

    print("-------------------------------------------------------------")
    print(f"\nBEST MODEL = {best_name} (RMSE = {best_rmse:.2f})")

    joblib.dump(best_model, out_model_path)
    print(f"Saved best model as {out_model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='../dataset/airlines_flights_data.csv')
    parser.add_argument('--out', type=str, default='model.joblib')
    args = parser.parse_args()
    preprocess_and_train(args.data, args.out)
