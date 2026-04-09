import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

class RangePredictor:
    """
    ML model trained on real EV specs from 103 electric vehicles.
    Predicts remaining range in km based on battery, speed,
    temperature, AC usage, and vehicle characteristics.
    """

    # Default EV profile (Nissan Leaf-like — common affordable EV)
    DEFAULT_EFFICIENCY  = 206   # Wh/km
    DEFAULT_TOP_SPEED   = 150   # km/h
    DEFAULT_ACCEL       = 7.9   # seconds 0-100
    DEFAULT_HAS_RAPID   = 0

    # Supported EV profiles from the real dataset
    EV_PROFILES = {
        "tesla_model3":    {"efficiency": 161, "top_speed": 233, "accel": 4.6,  "rapid": 1},
        "nissan_leaf":     {"efficiency": 206, "top_speed": 150, "accel": 7.9,  "rapid": 0},
        "vw_id3":          {"efficiency": 167, "top_speed": 160, "accel": 10.0, "rapid": 1},
        "bmw_ix3":         {"efficiency": 206, "top_speed": 180, "accel": 6.8,  "rapid": 1},
        "hyundai_kona":    {"efficiency": 180, "top_speed": 167, "accel": 7.6,  "rapid": 1},
        "renault_zoe":     {"efficiency": 168, "top_speed": 135, "accel": 11.4, "rapid": 0},
        "kia_ev6":         {"efficiency": 177, "top_speed": 185, "accel": 5.1,  "rapid": 1},
        "audi_q4":         {"efficiency": 193, "top_speed": 180, "accel": 6.3,  "rapid": 1},

        
        
    }

    def __init__(self, ev_type="nissan_leaf"):
        self.model       = GradientBoostingRegressor(
            n_estimators  = 300,
            learning_rate = 0.05,
            max_depth     = 5,
            random_state  = 42
        )
        self.scaler      = StandardScaler()
        self.trained     = False
        self.ev_type     = ev_type
        self.ev_profile  = self.EV_PROFILES.get(ev_type, self.EV_PROFILES["nissan_leaf"])
        self.feature_cols = [
            'battery_pct', 'speed_kmh', 'temperature_c', 'ac_on',
            'passengers', 'efficiency_whkm', 'has_rapid_charge',
            'top_speed_kmh', 'accel_sec'
        ]

    def _generate_training_data(self, ev_specs_df):
        """
        Generate physics-based trip data from real EV specifications.
        Each real EV gets 50 simulated trip scenarios.
        """
        rows = []
        np.random.seed(42)

        for _, ev in ev_specs_df.iterrows():
            base_range  = ev['Range_Km']
            efficiency  = ev['Efficiency_WhKm']
            top_speed   = ev['TopSpeed_KmH']
            accel       = ev['AccelSec']
            has_rapid   = 1 if ev['RapidCharge'] == 'Yes' else 0
            is_awd      = 1 if ev['PowerTrain'] == 'AWD' else 0

            for _ in range(50):
                battery_pct   = np.random.uniform(10, 100)
                speed_kmh     = np.random.uniform(30, min(top_speed * 0.85, 130))
                temperature_c = np.random.uniform(10, 42)
                ac_on         = np.random.randint(0, 2)
                passengers    = np.random.randint(1, 5)

                # Physics-based range calculation using real EV specs
                speed_factor  = 1 - abs(speed_kmh - 70) / 250
                temp_factor   = (0.83 if temperature_c > 35
                                 else 0.78 if temperature_c < 10
                                 else 1.0)
                ac_factor     = 0.91 if ac_on else 1.0
                pass_factor   = 1 - (passengers - 1) * 0.012
                awd_factor    = 0.96 if is_awd else 1.0

                real_range = (base_range * (battery_pct / 100) *
                              speed_factor * temp_factor *
                              ac_factor * pass_factor * awd_factor)
                real_range = max(0, real_range + np.random.normal(0, 4))

                rows.append({
                    'battery_pct':      battery_pct,
                    'speed_kmh':        speed_kmh,
                    'temperature_c':    temperature_c,
                    'ac_on':            ac_on,
                    'passengers':       passengers,
                    'efficiency_whkm':  efficiency,
                    'has_rapid_charge': has_rapid,
                    'top_speed_kmh':    top_speed,
                    'accel_sec':        accel,
                    'range_km':         real_range,
                })

        return pd.DataFrame(rows)

    def train(self, csv_path=None):
        """
        Train on real EV dataset (ElectricCarData_Clean.csv).
        Falls back to synthetic data if CSV not found.
        """
        if csv_path and os.path.exists(csv_path):
            print(f"Loading real EV dataset from {csv_path}...")
            df = pd.read_csv(csv_path)
            df['FastCharge_KmH'] = pd.to_numeric(
                df['FastCharge_KmH'], errors='coerce'
            )
            df['FastCharge_KmH'].fillna(
                df['FastCharge_KmH'].median(), inplace=True
            )
            print(f"Loaded {len(df)} real EV models from dataset")
        else:
            print("CSV not found — using synthetic data fallback")
            df = self._make_synthetic_ev_specs()

        # Generate trip scenarios
        print("Generating trip scenarios from EV specs...")
        data = self._generate_training_data(df)
        print(f"Generated {len(data)} training samples from {len(df)} EVs")

        X = data[self.feature_cols].values
        y = data['range_km'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        print("Training model...")
        self.model.fit(X_train_s, y_train)
        self.trained = True

        # Evaluate
        test_pred = self.model.predict(X_test_s)
        mae = mean_absolute_error(y_test, test_pred)
        r2  = r2_score(y_test, test_pred)
        print(f"Test MAE: {mae:.2f} km  |  R²: {r2:.4f}")

        # Save model
        self._save()
        return mae

    def _make_synthetic_ev_specs(self):
        """Minimal fallback if CSV is missing."""
        return pd.DataFrame([
            {"Range_Km": 338, "Efficiency_WhKm": 189, "TopSpeed_KmH": 175,
             "AccelSec": 7.4, "RapidCharge": "Yes", "PowerTrain": "FWD",
             "FastCharge_KmH": 400},
        ] * 50)

    def _save(self):
        model_path = os.path.join(os.path.dirname(__file__), 'range_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model':    self.model,
                'scaler':   self.scaler,
                'features': self.feature_cols,
                'note':     'trained_on_real_ev_dataset_103_models',
            }, f)
        print(f"Model saved → {model_path}")

    def load(self):
        model_path = os.path.join(os.path.dirname(__file__), 'range_model.pkl')
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
            self.model    = data['model']
            self.scaler   = data['scaler']
            self.trained  = True
            print(f"Range model loaded — {data.get('note', 'ok')}")
            return True
        return False

    def predict(self, battery_pct, speed_kmh=60, temperature_c=32,
                ac_on=True, road_type=2, passengers=1, ev_type=None):
        """
        Predict remaining range in km.

        Parameters:
            battery_pct   : current battery percentage (0-100)
            speed_kmh     : current speed in km/h
            temperature_c : outside temperature in Celsius
            ac_on         : whether AC is running (True/False)
            road_type     : 0=city, 1=highway, 2=mixed (legacy param)
            passengers    : number of passengers including driver
            ev_type       : optional EV profile key (e.g. 'tesla_model3')
        """
        if not self.trained:
            # Simple fallback formula
            return round(battery_pct * 3.5, 1)

        # Get EV profile
        profile = self.EV_PROFILES.get(
            ev_type or self.ev_type,
            self.EV_PROFILES["nissan_leaf"]
        )

        features = np.array([[
            battery_pct,
            speed_kmh,
            temperature_c,
            int(ac_on),
            passengers,
            profile["efficiency"],
            profile["rapid"],
            profile["top_speed"],
            profile["accel"],
        ]])

        features_scaled = self.scaler.transform(features)
        prediction      = float(self.model.predict(features_scaled)[0])
        return round(max(0.0, prediction), 1)

    def predict_all_ev_types(self, battery_pct, speed_kmh=60,
                              temperature_c=32, ac_on=True):
        """Compare predicted range across all supported EV types."""
        results = {}
        for ev_key in self.EV_PROFILES:
            results[ev_key] = self.predict(
                battery_pct   = battery_pct,
                speed_kmh     = speed_kmh,
                temperature_c = temperature_c,
                ac_on         = ac_on,
                ev_type       = ev_key
            )
        return dict(sorted(results.items(), key=lambda x: -x[1]))


# ── Run directly to train ──
if __name__ == "__main__":
    import sys

    predictor = RangePredictor()

    # Look for CSV in ml folder or passed as argument
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), 'ElectricCarData_Clean.csv'
    )

    predictor.train(csv_path=csv_path)

    print("\n--- Test Predictions ---")
    print(f"Tesla Model 3 — 80% battery, 60kmh, 32°C, AC on:")
    print(f"  {predictor.predict(80, 60, 32, True, ev_type='tesla_model3')} km")

    print(f"Nissan Leaf — 50% battery, 80kmh, 25°C, AC off:")
    print(f"  {predictor.predict(50, 80, 25, False, ev_type='nissan_leaf')} km")

    print(f"VW ID.3 — 20% battery, 40kmh, 38°C, AC on:")
    print(f"  {predictor.predict(20, 40, 38, True, ev_type='vw_id3')} km")

    print("\n--- Range comparison across all EV types at 70% battery ---")
    results = predictor.predict_all_ev_types(70, 60, 32, True)
    for ev, km in results.items():
        print(f"  {ev:<20} {km} km")