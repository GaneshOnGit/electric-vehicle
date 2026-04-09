import time
from datetime import datetime, timedelta
import random

class QueueManager:
    """
    Dynamic queue system for EV charging stations.
    Tracks real-time queue position and exact wait time per vehicle.
    """

    def __init__(self):
        # station_id → list of queued vehicles
        self.queues = {}
        # station_id → list of actively charging vehicles
        self.charging = {}
        # vehicle_id → their queue entry details
        self.vehicle_registry = {}

    def _init_station(self, station_id, total_ports=4):
        """Initialize a station if not already tracked."""
        sid = str(station_id)
        if sid not in self.queues:
            self.queues[sid]   = []
            self.charging[sid] = []
            # Simulate some vehicles already charging
            for i in range(random.randint(0, total_ports - 1)):
                self.charging[sid].append({
                    "vehicle_id":    f"existing_{i}",
                    "started_at":    time.time() - random.randint(300, 2400),
                    "charge_time_s": random.randint(1800, 5400),  # 30-90 mins
                    "power_kw":      50 if i % 2 == 0 else 22,
                })

    def get_station_status(self, station_id, total_ports=4, power_kw=22):
        """Get full real-time status of a station."""
        self._init_station(station_id, total_ports)
        sid = str(station_id)

        now = time.time()

        # Remove finished chargers
        self.charging[sid] = [
            v for v in self.charging[sid]
            if now < v["started_at"] + v["charge_time_s"]
        ]

        active_count = len(self.charging[sid])
        free_ports   = max(0, total_ports - active_count)
        queue_length = len(self.queues[sid])

        # Calculate when each port becomes free
        port_free_times = []
        for v in self.charging[sid]:
            remaining = (v["started_at"] + v["charge_time_s"]) - now
            port_free_times.append(max(0, remaining))

        # Fill remaining free ports with 0 wait
        while len(port_free_times) < total_ports:
            port_free_times.append(0)

        port_free_times.sort()

        # Average charge time per session (based on power)
        avg_charge_mins = round(3600 / power_kw * 20, 0)  # ~20kWh charge

        return {
            "station_id":      station_id,
            "total_ports":     total_ports,
            "active_charging": active_count,
            "free_ports":      free_ports,
            "queue_length":    queue_length,
            "port_free_times": [round(t/60, 1) for t in port_free_times],
            "avg_charge_mins": avg_charge_mins,
        }

    def join_queue(self, station_id, vehicle_id,
                   battery_pct=20, power_kw=22, total_ports=4):
        """
        Add a vehicle to the station queue.
        Returns their position and exact estimated wait time.
        """
        self._init_station(station_id, total_ports)
        sid = str(station_id)
        now = time.time()

        # Check if already in queue
        for v in self.queues[sid]:
            if v["vehicle_id"] == vehicle_id:
                return self._queue_position_info(sid, vehicle_id, power_kw)

        status = self.get_station_status(station_id, total_ports, power_kw)

        # If free port available → go straight to charging
        if status["free_ports"] > 0:
            self.charging[sid].append({
                "vehicle_id":    vehicle_id,
                "started_at":    now,
                "charge_time_s": self._estimate_charge_time(battery_pct, power_kw),
                "power_kw":      power_kw,
            })
            self.vehicle_registry[vehicle_id] = {
                "station_id": station_id,
                "status":     "charging",
                "joined_at":  now,
            }
            return {
                "vehicle_id":        vehicle_id,
                "status":            "charging",
                "queue_position":    0,
                "wait_minutes":      0,
                "message":           "Port available — start charging now!",
                "estimated_done_at": self._format_time(
                    now + self._estimate_charge_time(battery_pct, power_kw)
                ),
            }

        # No free port → join queue
        queue_position = len(self.queues[sid]) + 1
        port_times     = sorted(status["port_free_times"])

        # Calculate exact wait time based on queue position
        avg_charge  = status["avg_charge_mins"]
        slot_index  = (queue_position - 1) % total_ports
        cycles      = (queue_position - 1) // total_ports

        # Wait = time until a port is free + previous queue cycles
        base_wait   = port_times[min(slot_index, len(port_times)-1)]
        extra_wait  = cycles * avg_charge
        total_wait  = round(base_wait + extra_wait, 1)

        entry = {
            "vehicle_id":     vehicle_id,
            "battery_pct":    battery_pct,
            "joined_at":      now,
            "queue_position": queue_position,
            "wait_minutes":   total_wait,
            "power_kw":       power_kw,
        }
        self.queues[sid].append(entry)
        self.vehicle_registry[vehicle_id] = {
            "station_id": station_id,
            "status":     "queued",
            "joined_at":  now,
        }

        return {
            "vehicle_id":     vehicle_id,
            "status":         "queued",
            "queue_position": queue_position,
            "wait_minutes":   total_wait,
            "ahead_of_you":   queue_position - 1,
            "message":        f"You are #{queue_position} in queue",
            "estimated_start_charging": self._format_time(
                now + total_wait * 60
            ),
            "estimated_done_at": self._format_time(
                now + (total_wait + avg_charge) * 60
            ),
        }

    def get_queue_status(self, station_id, vehicle_id, power_kw=22):
        """Get current queue position and updated wait time for a vehicle."""
        sid = str(station_id)
        if sid not in self.queues:
            return {"message": "Station not found"}

        return self._queue_position_info(sid, vehicle_id, power_kw)

    def leave_queue(self, station_id, vehicle_id):
        """Remove a vehicle from the queue."""
        sid = str(station_id)
        if sid not in self.queues:
            return {"message": "Station not found"}

        before = len(self.queues[sid])
        self.queues[sid] = [
            v for v in self.queues[sid]
            if v["vehicle_id"] != vehicle_id
        ]
        after = len(self.queues[sid])

        # Recalculate positions for remaining vehicles
        for i, v in enumerate(self.queues[sid]):
            v["queue_position"] = i + 1

        if vehicle_id in self.vehicle_registry:
            del self.vehicle_registry[vehicle_id]

        return {
            "message":       "Left queue successfully",
            "removed":       before != after,
            "queue_length":  len(self.queues[sid]),
        }

    def get_all_queues(self, station_ids, total_ports=4, power_kw=22):
        """Get queue status for multiple stations at once."""
        result = {}
        for sid in station_ids:
            status = self.get_station_status(sid, total_ports, power_kw)
            result[str(sid)] = {
                "free_ports":    status["free_ports"],
                "queue_length":  status["queue_length"],
                "active":        status["active_charging"],
                "next_free_min": min(status["port_free_times"]),
                "congestion":    self._congestion_label(
                    status["active_charging"],
                    status["queue_length"],
                    total_ports
                ),
            }
        return result

    def _queue_position_info(self, sid, vehicle_id, power_kw):
        """Return updated position info for a vehicle already in queue."""
        now = time.time()
        for i, v in enumerate(self.queues[sid]):
            if v["vehicle_id"] == vehicle_id:
                elapsed    = (now - v["joined_at"]) / 60
                updated_wait = max(0, round(v["wait_minutes"] - elapsed, 1))
                return {
                    "vehicle_id":     vehicle_id,
                    "status":         "queued",
                    "queue_position": i + 1,
                    "wait_minutes":   updated_wait,
                    "ahead_of_you":   i,
                    "message":        f"You are #{i+1} in queue",
                    "estimated_start_charging": self._format_time(
                        now + updated_wait * 60
                    ),
                }
        return {"vehicle_id": vehicle_id, "status": "not_in_queue"}

    def _estimate_charge_time(self, battery_pct, power_kw):
        """Estimate seconds needed to charge from current % to 80%."""
        target_kwh   = max(0, (80 - battery_pct) / 100 * 40)  # 40kWh battery
        charge_hours = target_kwh / max(power_kw, 1)
        return int(charge_hours * 3600)

    def _format_time(self, timestamp):
        """Format a Unix timestamp as HH:MM."""
        return datetime.fromtimestamp(timestamp).strftime("%H:%M")

    def _congestion_label(self, active, queue, total_ports):
        ratio = (active + queue) / max(total_ports, 1)
        if ratio < 0.3:  return "free"
        if ratio < 0.6:  return "moderate"
        if ratio < 0.9:  return "busy"
        return "full"