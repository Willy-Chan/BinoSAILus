#!/usr/bin/env python3
"""
Variant of extract_trajectories.py that augments AIS trajectories with
historical wind from the Open-Meteo API via WeatherClient.
"""
import os
import json
import math
import argparse
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from weather_client import WeatherClient

BAHAMAS_BOUNDS = {"min_lon": -79.5, "max_lon": -75.5, "min_lat": 23.0, "max_lat": 27.0}


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
	R = 6371.0
	lat1, lon1 = map(math.radians, a)
	lat2, lon2 = map(math.radians, b)
	dlat = lat2 - lat1
	dlon = lon2 - lon1
	s = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
	return R * (2 * math.atan2(math.sqrt(s), math.sqrt(1 - s)))


def in_bounds(lat: float, lon: float, bounds: Dict[str, float]) -> bool:
	return (
		bounds["min_lat"] <= lat <= bounds["max_lat"]
		and bounds["min_lon"] <= lon <= bounds["max_lon"]
	)


def count_top_mmsi(csv_path: str, bounds: Dict[str, float], top_n: int = 5) -> List[int]:
	counts: Dict[int, int] = {}
	usecols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading"]
	for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000):
		m = (
			(chunk["LAT"] >= bounds["min_lat"])
			& (chunk["LAT"] <= bounds["max_lat"])
			& (chunk["LON"] >= bounds["min_lon"])
			& (chunk["LON"] <= bounds["max_lon"])
		)
		sub = chunk.loc[m, ["MMSI"]]
		vc = sub["MMSI"].value_counts()
		for mmsi, cnt in vc.items():
			counts[int(mmsi)] = counts.get(int(mmsi), 0) + int(cnt)
	top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
	return [m for m, _ in top]


def load_rows_for_mmsi(
	csv_path: str, target_mmsi: List[int], bounds: Dict[str, float]
) -> Dict[int, List[dict]]:
	data: Dict[int, List[dict]] = {m: [] for m in target_mmsi}
	usecols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading"]
	for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000):
		m = (
			chunk["MMSI"].isin(target_mmsi)
			& (chunk["LAT"] >= bounds["min_lat"])
			& (chunk["LAT"] <= bounds["max_lat"])
			& (chunk["LON"] >= bounds["min_lon"])
			& (chunk["LON"] <= bounds["max_lon"])
		)
		sub = chunk.loc[m].copy()
		sub["BaseDateTime"] = pd.to_datetime(sub["BaseDateTime"], errors="coerce", utc=True)
		sub = sub.dropna(subset=["BaseDateTime", "LAT", "LON"])
		sub = sub.sort_values(["MMSI", "BaseDateTime"])
		for _, row in sub.iterrows():
			rec = {
				"time": row["BaseDateTime"].isoformat(),
				"lat": float(row["LAT"]),
				"lon": float(row["LON"]),
				"sog_knots": float(row["SOG"]) if not pd.isna(row["SOG"]) else 0.0,
				"cog_deg": float(row["COG"]) if not pd.isna(row["COG"]) else 0.0,
			}
			data[int(row["MMSI"])].append(rec)
	return data


def calculate_velocity(sog_knots: float, cog_deg: float) -> Tuple[float, float]:
	if sog_knots <= 0:
		return (0.0, 0.0)
	speed_ms = sog_knots * 0.514444
	cog_rad = math.radians((90 - cog_deg + 360) % 360)
	vx = speed_ms * math.cos(cog_rad)
	vy = speed_ms * math.sin(cog_rad)
	return (vx, vy)


def time_gap_minutes(t1: str, t2: str) -> float:
	a = datetime.fromisoformat(t1.replace("Z", "+00:00"))
	b = datetime.fromisoformat(t2.replace("Z", "+00:00"))
	return abs((b - a).total_seconds()) / 60.0


def fetch_segment_wind(
	weather_client: WeatherClient,
	segment_rows: List[dict],
) -> pd.DataFrame:
	times = pd.to_datetime([row["time"] for row in segment_rows], utc=True)
	start_time = times.min().floor("h")
	end_time = times.max().ceil("h")
	avg_lat = float(np.mean([row["lat"] for row in segment_rows]))
	avg_lon = float(np.mean([row["lon"] for row in segment_rows]))
	df = weather_client.get_wind_data(
		avg_lat,
		avg_lon,
		start_time.date().isoformat(),
		end_time.date().isoformat(),
	)
	return df


def nearest_wind(wind_df: pd.DataFrame, timestamp: pd.Timestamp) -> Tuple[float, float]:
	if wind_df.empty:
		return (10.0, 90.0)
	time_deltas_seconds = np.abs((wind_df.index - timestamp) / np.timedelta64(1, "s"))
	idx = int(time_deltas_seconds.argmin())
	record = wind_df.iloc[idx]
	speed_knots = float(record["wind_speed_10m"]) * 0.539957  # km/h to knots
	direction = float(record["wind_direction_10m"])
	return (speed_knots, direction)


def segment_trajectory_with_weather(
	rows: List[dict],
	weather_client: WeatherClient,
	max_destinations: int = 10,
	max_points_per_segment: int = 10,
) -> List[dict]:
	if not rows:
		return []
	max_gap_minutes = 30
	min_points_per_segment = 10
	max_segments = max_destinations

	segments: List[List[dict]] = []
	current: List[dict] = []

	for rec in rows:
		if not current:
			current.append(rec)
			continue
		last = current[-1]
		gap = time_gap_minutes(last["time"], rec["time"])
		dist = haversine_km((last["lat"], last["lon"]), (rec["lat"], rec["lon"]))
		if gap > max_gap_minutes or dist > 50.0:
			if len(current) >= min_points_per_segment:
				segments.append(current)
			current = [rec]
		else:
			current.append(rec)
	if len(current) >= min_points_per_segment:
		segments.append(current)

	out: List[dict] = []
	for seg in segments[:max_segments]:
		start = seg[0]
		dest = seg[-1]
		try:
			segment_wind = fetch_segment_wind(weather_client, seg)
		except Exception as err:
			print(f"⚠️  Weather fetch failed ({err}), using defaults for segment")
			segment_wind = pd.DataFrame()

		processed_points = []
		step = max(1, len(seg) // max_points_per_segment) if max_points_per_segment > 0 else 1
		decimated_seg = seg[::step] if step > 1 else seg

		for r in decimated_seg:
			vx, vy = calculate_velocity(r["sog_knots"], r["cog_deg"])
			timestamp = pd.to_datetime(r["time"], utc=True)
			wind_speed, wind_dir = nearest_wind(segment_wind, timestamp)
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

		wind_speed_seg, wind_dir_seg = nearest_wind(segment_wind, pd.to_datetime(dest["time"], utc=True))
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
			"wind_direction_deg": wind_dir_seg,
			"wind_speed_knots": wind_speed_seg,
			"points": processed_points,
		})
	return out


def main():
	parser = argparse.ArgumentParser(description="Extract ship trajectories with historical wind from Open-Meteo.")
	parser.add_argument("--input", required=True, help="Path to AIS CSV file")
	parser.add_argument("--output", required=True, help="Path to output JSON")
	parser.add_argument("--top_ships", type=int, default=5, help="Number of ships to include")
	parser.add_argument("--max_dests", type=int, default=10, help="Max destination segments per ship")
	parser.add_argument("--max_points_per_segment", type=int, default=10, help="Max points per segment (decimation)")
	parser.add_argument("--min_lat", type=float, default=BAHAMAS_BOUNDS["min_lat"])
	parser.add_argument("--max_lat", type=float, default=BAHAMAS_BOUNDS["max_lat"])
	parser.add_argument("--min_lon", type=float, default=BAHAMAS_BOUNDS["min_lon"])
	parser.add_argument("--max_lon", type=float, default=BAHAMAS_BOUNDS["max_lon"])
	args = parser.parse_args()

	bounds = {"min_lat": args.min_lat, "max_lat": args.max_lat, "min_lon": args.min_lon, "max_lon": args.max_lon}
	csv_path = args.input
	output_path = args.output

	print(f"Scanning '{csv_path}' for top {args.top_ships} MMSI within bounds {bounds}...")
	top_mmsi = count_top_mmsi(csv_path, bounds, top_n=args.top_ships)
	print(f"Top MMSI: {top_mmsi}")

	print("Loading rows for selected MMSI...")
	rows_by_mmsi = load_rows_for_mmsi(csv_path, top_mmsi, bounds)

	print("Fetching weather-enhanced trajectory segments...")
	weather_client = WeatherClient()
	results = []
	for mmsi, rows in rows_by_mmsi.items():
		rows_sorted = sorted(rows, key=lambda r: r["time"])
		segments = segment_trajectory_with_weather(
			rows_sorted,
			weather_client,
			max_destinations=args.max_dests,
			max_points_per_segment=args.max_points_per_segment,
		)
		results.append({"mmsi": mmsi, "segments": segments})
		print(f"MMSI {mmsi}: {len(segments)} segments")

	out_dir = os.path.dirname(output_path)
	if out_dir:
		os.makedirs(out_dir, exist_ok=True)
	with open(output_path, "w") as f:
		json.dump({"bounds": bounds, "ships": results}, f, indent=2)
	print(f"Wrote {output_path}")


if __name__ == "__main__":
	main()

