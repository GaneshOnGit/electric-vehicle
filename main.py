from datetime import datetime
from ml.queue_manager import QueueManager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import requests
import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ev_simulator import EVSimulator
from ml.range_predictor import RangePredictor
from ml.demand_forecaster import DemandForecaster
app = FastAPI(title="EV Charging API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
sim       = EVSimulator()
predictor = RangePredictor()
forecaster = DemandForecaster()
queue_manager = QueueManager()
# Load ML model on startup
@app.on_event("startup")
def startup_event():
    loaded = predictor.load()
    if not loaded:
        print("No saved model found — training now...")
        predictor.train()
    print("ML model ready!")
    loaded_demand = forecaster.load()
    if not loaded_demand:
        print("Training demand model...")
        forecaster.train()
    print("Demand forecaster ready!")
    
OPEN_CHARGE_MAP_KEY = "your_actual_key_here"  # keep your real key

# ── Route 1: Get current EV state with ML range prediction ──
@app.get("/ev/status")
def get_ev_status(ev_type: str = "nissan_leaf"):
    state = sim.get_state()

    ml_range = predictor.predict(
        battery_pct   = state["battery_pct"],
        speed_kmh     = state["speed_kmh"],
        temperature_c = state["temperature_c"],
        ac_on         = state["ac_on"],
        ev_type       = ev_type
    )
    state["ml_range_km"]      = ml_range
    state["range_difference"] = round(ml_range - state["estimated_range_km"], 1)
    state["ev_type"]          = ev_type
    return state

# ── Route 2: Tick the simulator one step ──
@app.post("/ev/tick")
def tick_ev(ev_type: str = "nissan_leaf"):
    state = sim.tick()

    ml_range = predictor.predict(
        battery_pct   = state["battery_pct"],
        speed_kmh     = state["speed_kmh"],
        temperature_c = state["temperature_c"],
        ac_on         = state["ac_on"],
        ev_type       = ev_type
    )
    state["ml_range_km"] = ml_range
    state["ev_type"]     = ev_type
    return state

# ── Route 3: Reset the simulator ──
@app.post("/ev/reset")
def reset_ev():
    global sim
    sim = EVSimulator()
    return {"message": "Simulator reset", "state": sim.get_state()}

# ── Route 4: Get nearby charging stations ──
@app.get("/stations")
def get_stations(lat: float = 13.0827, lng: float = 80.2707, radius: int = 10):
    try:
        overpass_url  = "https://overpass-api.de/api/interpreter"
        radius_meters = radius * 1000

        query = f"""
        [out:json][timeout:25];
        (
          node["amenity"="charging_station"](around:{radius_meters},{lat},{lng});
          way["amenity"="charging_station"](around:{radius_meters},{lat},{lng});
        );
        out body;
        >;
        out skel qt;
        """

        response = requests.post(overpass_url, data=query, timeout=30)
        data     = response.json()
        elements = data.get("elements", [])

        result = []
        for i, el in enumerate(elements[:10]):
            el_lat = el.get("lat", lat)
            el_lng = el.get("lon", lng)
            tags   = el.get("tags", {})

            # Haversine distance
            dlat  = math.radians(el_lat - lat)
            dlng  = math.radians(el_lng - lng)
            a     = (math.sin(dlat/2)**2 +
                     math.cos(math.radians(lat)) *
                     math.cos(math.radians(el_lat)) *
                     math.sin(dlng/2)**2)
            dist_km = round(6371 * 2 * math.asin(math.sqrt(a)), 2)

            result.append({
                "id":          el.get("id", i),
                "name":        tags.get("name", f"Charging Station {i+1}"),
                "lat":         el_lat,
                "lng":         el_lng,
                "distance_km": dist_km,
                "address":     tags.get("addr:street", "Not available"),
                "power_kw":    float(tags.get("capacity:kw", 22)),
                "is_free":     tags.get("fee", "yes") == "no",
                "operator":    tags.get("operator", "Unknown"),
            })

        result.sort(key=lambda x: x["distance_km"])
        return {"count": len(result), "stations": result}

    except Exception as e:
        return {"error": str(e), "stations": []}

# ── Route 5: Smart recommendation using ML ──
@app.get("/recommend")
def recommend_station():
    state    = sim.get_state()
    lat, lng = state["latitude"], state["longitude"]
    battery  = state["battery_pct"]

    # Use ML range prediction
    ml_range = predictor.predict(
        battery_pct   = battery,
        speed_kmh     = state["speed_kmh"],
        temperature_c = state["temperature_c"],
        ac_on         = state["ac_on"]
    )

    stations_data = get_stations(lat, lng, radius=20)
    stations      = stations_data.get("stations", [])

    if not stations:
        return {
            "message":         "No stations found nearby",
            "ml_range_km":     ml_range,
            "recommendations": []
        }

    scored = []
    for s in stations:
        dist  = s.get("distance_km", 999)
        power = s.get("power_kw") or 1

        # Only include stations reachable within ML-predicted range
        if dist > ml_range * 0.85:
            continue

        # Scoring formula
        distance_score = (1 / (dist + 0.1)) * 10
        power_score    = (power / 50) * 5
        urgency_bonus  = 5 if battery < 30 else 0  # boost nearest when low battery
        score          = round(distance_score + power_score + urgency_bonus, 3)

        scored.append({
            **s,
            "score":         score,
            "reachable":     True,
            "charge_time_h": round(100 / (power or 22), 1),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    return {
        "ev_state":        state,
        "ml_range_km":     ml_range,
        "battery_alert":   battery < 30,
        "recommendations": scored[:3],
        "total_found":     len(scored),
    }

# ── Route 6: ML prediction only ──
@app.get("/predict/range")
def predict_range(
    battery_pct:   float = 80,
    speed_kmh:     float = 60,
    temperature_c: float = 32,
    ac_on:         bool  = True,
    road_type:     int   = 2,
    passengers:    int   = 1
):
    predicted = predictor.predict(
        battery_pct, speed_kmh, temperature_c,
        ac_on, road_type, passengers
    )
    return {
        "inputs": {
            "battery_pct":   battery_pct,
            "speed_kmh":     speed_kmh,
            "temperature_c": temperature_c,
            "ac_on":         ac_on,
            "road_type":     road_type,
            "passengers":    passengers,
        },
        "predicted_range_km": predicted,
        "simple_range_km":    round(battery_pct * 3.5, 1),
        "ml_improvement_km":  round(predicted - battery_pct * 3.5, 1),
    }
# ── Route 8: Demand forecast for a specific station ──
@app.get("/stations/{station_id}/demand")
def get_station_demand(station_id: int, total_ports: int = 4,
                       station_type: int = 0):
    prediction = forecaster.predict(
        station_type = station_type,
        total_ports  = total_ports,
        temperature  = sim.get_state()["temperature_c"]
    )
    forecast = forecaster.predict_next_hours(
        hours        = 6,
        station_type = station_type,
        total_ports  = total_ports,
        temperature  = sim.get_state()["temperature_c"]
    )
    return {
        "station_id":       station_id,
        "current_demand":   prediction,
        "next_6h_forecast": forecast,
    }

# ── Route 9: Recommend with demand awareness ──
@app.get("/recommend/smart")
def smart_recommend():
    state    = sim.get_state()
    lat, lng = state["latitude"], state["longitude"]
    battery  = state["battery_pct"]

    ml_range      = predictor.predict(
        battery_pct   = battery,
        speed_kmh     = state["speed_kmh"],
        temperature_c = state["temperature_c"],
        ac_on         = state["ac_on"]
    )

    stations_data = get_stations(lat, lng, radius=20)
    stations      = stations_data.get("stations", [])

    if not stations:
        return {"message": "No stations found", "recommendations": []}

    scored = []
    for s in stations:
        dist  = s.get("distance_km", 999)
        power = s.get("power_kw") or 22

        if dist > ml_range * 0.85:
            continue

        # Get demand prediction for this station
        demand = forecaster.predict(
            total_ports  = 4,
            temperature  = state["temperature_c"]
        )

        # Smart scoring: distance + power + availability
        distance_score     = (1 / (dist + 0.1)) * 10
        power_score        = (power / 50) * 5
        availability_score = (demand["free_ports"] / 4) * 4
        urgency_bonus      = 5 if battery < 30 else 0
        score = round(
            distance_score + power_score +
            availability_score + urgency_bonus, 3
        )

        scored.append({
            **s,
            "score":          score,
            "demand":         demand,
            "charge_time_h":  round(100 / power, 1),
            "reachable":      True,
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    return {
        "ev_state":        state,
        "ml_range_km":     ml_range,
        "battery_alert":   battery < 30,
        "recommendations": scored[:3],
        "total_found":     len(scored),
    }
@app.get("/predict/compare")
def compare_ev_types(
    battery_pct:   float = 80,
    speed_kmh:     float = 60,
    temperature_c: float = 32,
    ac_on:         bool  = True
):
    results = predictor.predict_all_ev_types(
        battery_pct, speed_kmh, temperature_c, ac_on
    )
    return {
        "inputs":       {"battery_pct": battery_pct, "speed_kmh": speed_kmh,
                         "temperature_c": temperature_c, "ac_on": ac_on},
        "range_by_ev":  results,
        "best_ev":      max(results, key=results.get),
        "worst_ev":     min(results, key=results.get),
    }
# ── Route: Get station queue status ──
@app.get("/queue/{station_id}")
def get_queue(station_id: int, total_ports: int = 4, power_kw: float = 22):
    status = queue_manager.get_station_status(
        station_id, total_ports, power_kw
    )
    return status

# ── Route: Join a station queue ──
@app.post("/queue/{station_id}/join")
def join_queue(station_id: int, vehicle_id: str = "vehicle_1",
               battery_pct: float = 20, power_kw: float = 22,
               total_ports: int = 4):
    return queue_manager.join_queue(
        station_id, vehicle_id, battery_pct, power_kw, total_ports
    )

# ── Route: Check your queue position ──
@app.get("/queue/{station_id}/position")
def queue_position(station_id: int, vehicle_id: str = "vehicle_1",
                   power_kw: float = 22):
    return queue_manager.get_queue_status(
        station_id, vehicle_id, power_kw
    )

# ── Route: Leave the queue ──
@app.post("/queue/{station_id}/leave")
def leave_queue(station_id: int, vehicle_id: str = "vehicle_1"):
    return queue_manager.leave_queue(station_id, vehicle_id)

# ── Route: All queues overview ──
@app.get("/queues/overview")
def queues_overview():
    station_ids = list(range(1, 6))
    return {
        "queues":    queue_manager.get_all_queues(station_ids),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }

# ── Route 7: Health check ──
@app.get("/")
def root():
    return {
        "status":    "EV Charging API is running",
        "ml_ready":  predictor.trained,
        "version":   "2.0"
    }