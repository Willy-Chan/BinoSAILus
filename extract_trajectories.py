#!/usr/bin/env python3
import os
import json
import math
import argparse
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Default Bahamas bounds (same as in POMDP.py)
BAHAMAS_BOUNDS = {"min_lon": -79.5, "max_lon": -75.5, "min_lat": 23.0, "max_lat": 27.0}


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    R = 6371.0
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    s = math.sin(dlat/2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2) ** 2
    return R * (2 * math.atan2(math.sqrt(s), math.sqrt(1 - s)))


def in_bounds(lat: float, lon: float, bounds: Dict[str, float]) -> bool:
    return (
        bounds["min_lat"] <= lat <= bounds["max_lat"]
        and bounds["min_lon"] <= lon <= bounds["max_lon"]
    )


def count_top_mmsi(csv_path: str, bounds: Dict[str, float], top_n: int = 5, vessel_type: int = None) -> List[int]:
    """
    Count top MMSI by number of records within bounds.
    If vessel_type is specified (e.g., 36 for sailing vessels), filter by that type.
    """
    counts: Dict[int, int] = {}
    usecols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "VesselType"]
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000):
        # Filter bounds early
        m = (
            (chunk["LAT"] >= bounds["min_lat"])
            & (chunk["LAT"] <= bounds["max_lat"])
            & (chunk["LON"] >= bounds["min_lon"])
            & (chunk["LON"] <= bounds["max_lon"])
        )
        # Filter by vessel type if specified
        if vessel_type is not None:
            m = m & (chunk["VesselType"] == vessel_type)
        sub = chunk.loc[m, ["MMSI"]]
        vc = sub["MMSI"].value_counts()
        for mmsi, cnt in vc.items():
            counts[int(mmsi)] = counts.get(int(mmsi), 0) + int(cnt)
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [m for m, _ in top]


def load_rows_for_mmsi(
    csv_path: str, target_mmsi: List[int], bounds: Dict[str, float], max_timesteps: int = None
) -> Dict[int, List[dict]]:
    """
    Load rows for target MMSI within bounds.
    If max_timesteps is specified, limit each ship's trajectory to that many points.
    """
    data: Dict[int, List[dict]] = {m: [] for m in target_mmsi}
    usecols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading"]
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000):
        # Filter to MMSI set and bounds
        m = (
            chunk["MMSI"].isin(target_mmsi)
            & (chunk["LAT"] >= bounds["min_lat"])
            & (chunk["LAT"] <= bounds["max_lat"])
            & (chunk["LON"] >= bounds["min_lon"])
            & (chunk["LON"] <= bounds["max_lon"])
        )
        sub = chunk.loc[m].copy()
        # Basic cleanup: drop invalid Heading=511 if present (keep for COG)
        # We rely on COG for direction; SOG for speed.
        # Parse time
        sub["BaseDateTime"] = pd.to_datetime(sub["BaseDateTime"], errors="coerce", utc=True)
        sub = sub.dropna(subset=["BaseDateTime", "LAT", "LON"])
        sub = sub.sort_values(["MMSI", "BaseDateTime"])
        for _, row in sub.iterrows():
            mmsi = int(row["MMSI"])
            # Limit timesteps per ship if specified
            if max_timesteps is not None and len(data[mmsi]) >= max_timesteps:
                continue
            rec = {
                "time": row["BaseDateTime"].isoformat(),
                "lat": float(row["LAT"]),
                "lon": float(row["LON"]),
                "sog_knots": float(row["SOG"]) if not pd.isna(row["SOG"]) else 0.0,
                "cog_deg": float(row["COG"]) if not pd.isna(row["COG"]) else 0.0,
            }
            data[mmsi].append(rec)
    return data


def calculate_velocity(sog_knots: float, cog_deg: float) -> Tuple[float, float]:
    """Convert SOG (knots) and COG (degrees) to velocity components in m/s."""
    if sog_knots <= 0:
        return (0.0, 0.0)
    # Convert knots to m/s: 1 knot = 0.514444 m/s
    speed_ms = sog_knots * 0.514444
    # Convert COG from nautical (0°=N, 90°=E) to math convention (0°=E, 90°=N)
    cog_rad = math.radians((90 - cog_deg + 360) % 360)
    vx = speed_ms * math.cos(cog_rad)
    vy = speed_ms * math.sin(cog_rad)
    return (vx, vy)


def estimate_wind_direction(rows: List[dict]) -> float:
    """
    Estimate wind direction from ship movement patterns.
    For now, use a simple heuristic: average COG direction, or default to 90° (East).
    In production, you'd fetch from weather API.
    """
    if not rows:
        return 90.0  # Default: East wind
    
    # Simple heuristic: use average COG as proxy for wind direction
    # (ships often sail with wind, so COG might correlate with wind)
    valid_cogs = [r["cog_deg"] for r in rows if r.get("cog_deg", 0) > 0 and r.get("sog_knots", 0) > 1.0]
    if valid_cogs:
        # Average direction (handle circular mean)
        sin_sum = sum(math.sin(math.radians(cog)) for cog in valid_cogs)
        cos_sum = sum(math.cos(math.radians(cog)) for cog in valid_cogs)
        avg_rad = math.atan2(sin_sum / len(valid_cogs), cos_sum / len(valid_cogs))
        return math.degrees(avg_rad) % 360
    return 90.0  # Default: East wind


def estimate_wind_speed(rows: List[dict]) -> float:
    """
    Estimate wind speed. For now, use a simple heuristic based on ship speed.
    In production, fetch from weather API.
    """
    if not rows:
        return 10.0  # Default: 10 knots
    
    # Simple heuristic: wind speed roughly correlates with ship speed
    # (faster ships might indicate stronger winds)
    valid_speeds = [r["sog_knots"] for r in rows if r.get("sog_knots", 0) > 0]
    if valid_speeds:
        avg_speed = sum(valid_speeds) / len(valid_speeds)
        # Rough estimate: wind speed ~1.5x ship speed for sailboats
        # But this is just a placeholder - real data needed
        return max(5.0, min(20.0, avg_speed * 1.5))
    return 10.0  # Default: 10 knots


def segment_trajectory(rows: List[dict], max_destinations: int = 10, max_points_per_segment: int = 10) -> List[dict]:
    """
    Split a sorted list of rows into segments by time gap or distance jump.
    Returns up to max_destinations segments, each with start/destination and points.
    Now includes SOG, COG, velocity, and wind data.
    """
    if not rows:
        return []
    # Parameters
    max_gap_minutes = 30
    min_points_per_segment = 10
    max_segments = max_destinations

    segments: List[List[dict]] = []
    current: List[dict] = []

    def time_gap_minutes(t1: str, t2: str) -> float:
        a = datetime.fromisoformat(t1.replace("Z", "+00:00"))
        b = datetime.fromisoformat(t2.replace("Z", "+00:00"))
        return abs((b - a).total_seconds()) / 60.0

    for rec in rows:
        if not current:
            current.append(rec)
            continue
        last = current[-1]
        gap = time_gap_minutes(last["time"], rec["time"])
        dist = haversine_km((last["lat"], last["lon"]), (rec["lat"], rec["lon"]))
        if gap > max_gap_minutes or dist > 50.0:  # big temporal or spatial jump -> new segment
            if len(current) >= min_points_per_segment:
                segments.append(current)
            current = [rec]
        else:
            current.append(rec)
    if len(current) >= min_points_per_segment:
        segments.append(current)

    # Build output limited to max_segments
    out: List[dict] = []
    for seg in segments[:max_segments]:
        start = seg[0]
        dest = seg[-1]
        
        # Estimate wind for this segment (could be improved with weather API)
        wind_dir = estimate_wind_direction(seg)
        wind_speed = estimate_wind_speed(seg)
        
        # Process points with velocity and wind (decimate if needed)
        processed_points = []
        # Decimate to max_points_per_segment if segment is too long
        step = max(1, len(seg) // max_points_per_segment) if max_points_per_segment > 0 else 1
        decimated_seg = seg[::step] if step > 1 else seg
        
        for r in decimated_seg:
            vx, vy = calculate_velocity(r["sog_knots"], r["cog_deg"])
            processed_points.append({
                "lat": r["lat"],
                "lon": r["lon"],
                "time": r["time"],
                "sog_knots": r["sog_knots"],
                "cog_deg": r["cog_deg"],
                "velocity_x_ms": vx,
                "velocity_y_ms": vy,
                "wind_direction_deg": wind_dir,
                "wind_speed_knots": wind_speed,
            })
        
        out.append({
            "start": {
                "lat": start["lat"],
                "lon": start["lon"],
                "time": start["time"],
                "sog_knots": start["sog_knots"],
                "cog_deg": start["cog_deg"],
            },
            "destination": {
                "lat": dest["lat"],
                "lon": dest["lon"],
                "time": dest["time"],
                "sog_knots": dest["sog_knots"],
                "cog_deg": dest["cog_deg"],
            },
            "num_points": len(seg),
            "wind_direction_deg": wind_dir,
            "wind_speed_knots": wind_speed,
            "points": processed_points,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description="Extract sample ship trajectories from AIS CSV.")
    parser.add_argument("--input", required=True, help="Path to AIS CSV file")
    parser.add_argument("--output", required=True, help="Path to output JSON")
    parser.add_argument("--top_ships", type=int, default=50, help="Number of ships to include")
    parser.add_argument("--max_timesteps", type=int, default=500, help="Max timesteps per ship")
    parser.add_argument("--max_dests", type=int, default=10, help="Max destination segments per ship")
    parser.add_argument("--max_points_per_segment", type=int, default=10, help="Max points per segment (decimation)")
    parser.add_argument("--vessel_type", type=int, default=36, help="VesselType code to filter (36=sailing vessel, None=all)")
    parser.add_argument("--min_lat", type=float, default=BAHAMAS_BOUNDS["min_lat"])
    parser.add_argument("--max_lat", type=float, default=BAHAMAS_BOUNDS["max_lat"])
    parser.add_argument("--min_lon", type=float, default=BAHAMAS_BOUNDS["min_lon"])
    parser.add_argument("--max_lon", type=float, default=BAHAMAS_BOUNDS["max_lon"])
    args = parser.parse_args()

    bounds = {"min_lat": args.min_lat, "max_lat": args.max_lat, "min_lon": args.min_lon, "max_lon": args.max_lon}
    csv_path = args.input
    output_path = args.output

    vessel_type_str = f" (VesselType={args.vessel_type})" if args.vessel_type is not None else ""
    print(f"Scanning '{csv_path}' for top {args.top_ships} MMSI within bounds {bounds}{vessel_type_str}...")
    top_mmsi = count_top_mmsi(csv_path, bounds, top_n=args.top_ships, vessel_type=args.vessel_type)
    print(f"Found {len(top_mmsi)} ships. Top MMSI: {top_mmsi[:10]}..." if len(top_mmsi) > 10 else f"Top MMSI: {top_mmsi}")

    print(f"Loading rows for selected MMSI (max {args.max_timesteps} timesteps per ship)...")
    rows_by_mmsi = load_rows_for_mmsi(csv_path, top_mmsi, bounds, max_timesteps=args.max_timesteps)

    print("Segmenting trajectories...")
    results = []
    for mmsi, rows in rows_by_mmsi.items():
        if not rows:
            continue
        rows_sorted = sorted(rows, key=lambda r: r["time"])
        segments = segment_trajectory(rows_sorted, max_destinations=args.max_dests, 
                                     max_points_per_segment=args.max_points_per_segment)
        if segments:  # Only include ships with valid segments
            results.append({"mmsi": mmsi, "segments": segments})
            total_points = sum(len(seg["points"]) for seg in segments)
            print(f"MMSI {mmsi}: {len(segments)} segments, {total_points} total points")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"bounds": bounds, "ships": results}, f, indent=2)
    print(f"Wrote {len(results)} ships to {output_path}")


if __name__ == "__main__":
    main() 


# TODO: wind is calculated from COG right now: placeholder for Proof of concept in training. In reality you want to pull in a  historical weather API.