import random
import time
import math

class EVSimulator:
    def __init__(self):
        self.battery_pct   = 80.0
        self.lat           = 13.0827   # Chennai starting point
        self.lng           = 80.2707
        self.speed_kmh     = 40.0
        self.temp_celsius  = 32.0
        self.ac_on         = True
        self.trip_km       = 0.0

    def tick(self):
        # Simulate battery drain based on real factors
        base_drain = (self.speed_kmh / 100) * 0.4
        ac_drain   = 0.06 if self.ac_on else 0.0
        temp_drain = 0.03 if self.temp_celsius > 30 else 0.0
        total_drain = base_drain + ac_drain + temp_drain

        self.battery_pct = max(0.0, self.battery_pct - total_drain)

        # Simulate movement (small random GPS shift)
        self.lat += random.uniform(-0.001, 0.001)
        self.lng += random.uniform(-0.001, 0.001)

        # Track distance travelled
        self.trip_km += self.speed_kmh * (2 / 3600)

        return self.get_state()

    def get_state(self):
        estimated_range = self.battery_pct * 3.5  # rough km estimate
        return {
            "battery_pct":        round(self.battery_pct, 2),
            "latitude":           round(self.lat, 6),
            "longitude":          round(self.lng, 6),
            "speed_kmh":          self.speed_kmh,
            "temperature_c":      self.temp_celsius,
            "ac_on":              self.ac_on,
            "estimated_range_km": round(estimated_range, 1),
            "trip_km":            round(self.trip_km, 2),
            "alert":              self.battery_pct < 30
        }


# Run this file directly to see the simulator in action
if __name__ == "__main__":
    sim = EVSimulator()
    print("EV Simulator started. Press Ctrl+C to stop.\n")
    try:
        while True:
            state = sim.tick()
            print(f"Battery: {state['battery_pct']}% | "
                  f"Range: {state['estimated_range_km']} km | "
                  f"Location: ({state['latitude']}, {state['longitude']}) | "
                  f"Alert: {state['alert']}")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nSimulator stopped.")