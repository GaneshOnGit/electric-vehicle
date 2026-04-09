import numpy as np
import pickle
import os
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

class DemandForecaster:
    def __init__(self):
        self.model   = RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=42
        )
        self.scaler  = StandardScaler()
        self.trained = False

    def generate_training_data(self, n_samples=3000):
        np.random.seed(42)

        # Features
        hour          = np.random.randint(0, 24, n_samples)
        day_of_week   = np.random.randint(0, 7, n_samples)   # 0=Monday
        is_weekend    = (day_of_week >= 5).astype(int)
        month         = np.random.randint(1, 13, n_samples)
        temperature   = np.random.uniform(20, 42, n_samples)
        is_holiday    = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
        station_type  = np.random.randint(0, 3, n_samples)   # 0=mall, 1=highway, 2=residential
        total_ports   = np.random.choice([2, 4, 6, 8], n_samples)

        # Realistic occupancy patterns
        # Morning rush (8-10am)
        morning_rush = np.where((hour >= 8) & (hour <= 10), 0.75, 0)
        # Lunch rush (12-2pm)
        lunch_rush   = np.where((hour >= 12) & (hour <= 14), 0.60, 0)
        # Evening rush (5-8pm)
        evening_rush = np.where((hour >= 17) & (hour <= 20), 0.85, 0)
        # Night (10pm-6am) very low
        night_low    = np.where((hour >= 22) | (hour <= 6), 0.10, 0)
        # Weekend boost
        weekend_boost = np.where(is_weekend == 1, 0.15, 0)
        # Holiday boost
        holiday_boost = np.where(is_holiday == 1, 0.20, 0)
        # Hot weather boost (people drive with AC → drain battery faster)
        temp_boost    = np.where(temperature > 35, 0.10, 0)

        # Base occupancy
        base = 0.35
        occupancy = (base + morning_rush + lunch_rush +
                     evening_rush + night_low +
                     weekend_boost + holiday_boost + temp_boost)

        # Clip and add noise
        occupancy = np.clip(
            occupancy + np.random.normal(0, 0.08, n_samples),
            0.0, 1.0
        )

        # Busy ports = occupancy × total ports
        busy_ports = np.round(occupancy * total_ports).astype(int)
        busy_ports = np.clip(busy_ports, 0, total_ports)

        X = np.column_stack([
            hour, day_of_week, is_weekend, month,
            temperature, is_holiday, station_type, total_ports
        ])
        y_occupancy  = occupancy
        y_busy_ports = busy_ports

        return X, y_occupancy, y_busy_ports

    def train(self):
        print("Generating demand training data...")
        X, y_occ, y_busy = self.generate_training_data(3000)

        X_scaled = self.scaler.fit_transform(X)

        print("Training demand forecasting model...")
        self.model.fit(X_scaled, y_occ)
        self.trained = True

        # Save to disk
        model_path = os.path.join(os.path.dirname(__file__), 'demand_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model':  self.model,
                'scaler': self.scaler
            }, f)

        print("Demand model trained and saved!")
        predictions = self.model.predict(X_scaled)
        mae = np.mean(np.abs(predictions - y_occ))
        print(f"Training MAE: {mae:.4f} occupancy rate")
        return mae

    def load(self):
        model_path = os.path.join(os.path.dirname(__file__), 'demand_model.pkl')
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                data         = pickle.load(f)
                self.model   = data['model']
                self.scaler  = data['scaler']
                self.trained = True
            print("Demand model loaded!")
            return True
        return False

    def predict(self, station_type=0, total_ports=4,
                hour=None, day_of_week=None,
                month=None, temperature=32.0, is_holiday=0):

        # Use current time if not provided
        now = datetime.now()
        if hour        is None: hour        = now.hour
        if day_of_week is None: day_of_week = now.weekday()
        if month       is None: month       = now.month

        is_weekend = int(day_of_week >= 5)

        features = np.array([[
            hour, day_of_week, is_weekend, month,
            temperature, is_holiday, station_type, total_ports
        ]])

        if not self.trained:
            # Fallback estimate based on time of day
            if 8 <= hour <= 10 or 17 <= hour <= 20:
                occupancy = 0.75
            elif 22 <= hour or hour <= 6:
                occupancy = 0.10
            else:
                occupancy = 0.40
        else:
            features_scaled = self.scaler.transform(features)
            occupancy       = float(self.model.predict(features_scaled)[0])
            occupancy       = max(0.0, min(1.0, occupancy))

        busy_ports  = round(occupancy * total_ports)
        free_ports  = total_ports - busy_ports
        wait_mins   = max(0, (busy_ports - free_ports) * 20) if free_ports == 0 else 0

        # Status label
        if occupancy < 0.3:
            status = "quiet"
            color  = "green"
        elif occupancy < 0.6:
            status = "moderate"
            color  = "yellow"
        elif occupancy < 0.85:
            status = "busy"
            color  = "orange"
        else:
            status = "full"
            color  = "red"

        return {
            "occupancy_pct": round(occupancy * 100, 1),
            "busy_ports":    busy_ports,
            "free_ports":    free_ports,
            "total_ports":   total_ports,
            "wait_minutes":  wait_mins,
            "status":        status,
            "color":         color,
            "hour":          hour,
            "is_peak_hour":  bool(8 <= hour <= 10 or 17 <= hour <= 20),
        }

    def predict_next_hours(self, hours=6, station_type=0,
                           total_ports=4, temperature=32.0):
        now      = datetime.now()
        forecast = []

        for i in range(hours):
            future_hour = (now.hour + i) % 24
            day         = (now.weekday() + (now.hour + i) // 24) % 7
            pred        = self.predict(
                station_type = station_type,
                total_ports  = total_ports,
                hour         = future_hour,
                day_of_week  = day,
                temperature  = temperature
            )
            forecast.append({
                "hour":         f"{future_hour:02d}:00",
                "occupancy_pct": pred["occupancy_pct"],
                "status":        pred["status"],
                "free_ports":    pred["free_ports"],
                "wait_minutes":  pred["wait_minutes"],
            })

        return forecast


# Train when run directly
if __name__ == "__main__":
    forecaster = DemandForecaster()
    forecaster.train()

    print("\n--- Current Hour Prediction ---")
    pred = forecaster.predict(station_type=0, total_ports=4, temperature=32)
    print(f"Occupancy:   {pred['occupancy_pct']}%")
    print(f"Free ports:  {pred['free_ports']} / {pred['total_ports']}")
    print(f"Wait time:   {pred['wait_minutes']} mins")
    print(f"Status:      {pred['status']}")

    print("\n--- Next 6 Hours Forecast ---")
    forecast = forecaster.predict_next_hours(hours=6, total_ports=4)
    for f in forecast:
        bar = "█" * int(f['occupancy_pct'] / 10)
        print(f"{f['hour']}  {bar:<10} {f['occupancy_pct']}%  "
              f"({f['status']}) free: {f['free_ports']}")