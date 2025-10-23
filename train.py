import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
import joblib

from xgboost import XGBRegressor

df = pd.read_csv("sir_network_dataset_with_hyperparams_parallel.csv")

target = "total_infected"
features = [
    "avg_degree",
    "clustering_coefficient",
    "avg_shortest_path",
    "diameter",
    "beta",
    "gamma",
    "network_type",
]

X = df[features]
y = df[target]

categorical = ["network_type"]
numerical = [col for col in features if col not in categorical]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, random_state=42, verbosity=0),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
}

for name, reg in models.items():
    print(f"\nTraining and evaluating model: {name}")
    model = make_pipeline(preprocessor, reg)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"{name} => MSE: {mse:.4f}, R²: {r2:.4f}")
    joblib.dump(model, f"{name.lower()}_infected_model.pkl")
    print(f"Model saved to '{name.lower()}_infected_model.pkl'")
