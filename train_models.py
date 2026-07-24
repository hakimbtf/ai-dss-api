import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest

# Ensure models directory exists
models_dir = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(models_dir, exist_ok=True)

def train_ai_dss_emissions_model():
    """
    Trains a Random Forest Regressor simulating industrial Aluminium production data:
    Features: [Production_Volume_ktons, Alumina_Purity_pct, Renewable_Energy_pct]
    Targets: [GHG_Emissions_tCO2e_per_tAl, Energy_Consumption_MWh_per_tAl]
    """
    print("Training AI-DSS GHG Emissions & Energy Model...")
    np.random.seed(42)
    n_samples = 1000

    # Generate synthetic industrial data based on physical parameters
    prod_volume = np.random.uniform(100, 1500, n_samples)
    alumina_grade = np.random.uniform(90.0, 99.9, n_samples)
    renewable_pct = np.random.uniform(0, 100, n_samples)

    X = np.column_stack((prod_volume, alumina_grade, renewable_pct))

    # GHG emissions formula with noise
    y_emissions = 14.5 - (renewable_pct * 0.11) - ((alumina_grade - 90.0) * 0.15) + np.random.normal(0, 0.2, n_samples)
    y_emissions = np.clip(y_emissions, 1.8, 15.0)

    # Energy consumption formula with noise
    y_energy = 15.2 - ((alumina_grade - 90.0) * 0.18) - (renewable_pct * 0.015) + np.random.normal(0, 0.1, n_samples)
    y_energy = np.clip(y_energy, 12.8, 16.5)

    y = np.column_stack((y_emissions, y_energy))

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    model_path = os.path.join(models_dir, "ai_dss_emissions_model.joblib")
    joblib.dump(model, model_path)
    print(f"Saved AI-DSS model to {model_path}")

def train_hps_fraud_model():
    """
    Trains an Isolation Forest model for financial transaction anomaly scoring:
    Features: [Amount_USD, Risk_Score, Latency_ms, Hour_of_Day]
    """
    print("Training HPS Financial Fraud Anomaly Model...")
    np.random.seed(42)
    n_samples = 2000

    # Generate normal transaction data
    normal_amounts = np.random.exponential(scale=120, size=int(n_samples * 0.95))
    normal_risk = np.random.uniform(0.01, 0.2, size=int(n_samples * 0.95))
    normal_latency = np.random.normal(12, 3, size=int(n_samples * 0.95))
    normal_hour = np.random.randint(0, 24, size=int(n_samples * 0.95))

    X_normal = np.column_stack((normal_amounts, normal_risk, normal_latency, normal_hour))

    # Generate anomaly/fraud transaction data
    fraud_amounts = np.random.uniform(2500, 15000, size=int(n_samples * 0.05))
    fraud_risk = np.random.uniform(0.75, 0.99, size=int(n_samples * 0.05))
    fraud_latency = np.random.normal(180, 50, size=int(n_samples * 0.05))
    fraud_hour = np.random.choice([2, 3, 4], size=int(n_samples * 0.05))

    X_fraud = np.column_stack((fraud_amounts, fraud_risk, fraud_latency, fraud_hour))

    X = np.vstack((X_normal, X_fraud))

    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X)

    model_path = os.path.join(models_dir, "hps_fraud_model.joblib")
    joblib.dump(model, model_path)
    print(f"Saved HPS Fraud model to {model_path}")

if __name__ == "__main__":
    train_ai_dss_emissions_model()
    train_hps_fraud_model()
    print("All models successfully trained and serialized!")
