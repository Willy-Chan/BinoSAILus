#!/usr/bin/env python3
"""
DQN fine-tuning using historical wind from Open-Meteo via WeatherClient.
Keeps the original stochastic-wind version intact.
"""
import os
import random
import math
from datetime import timedelta
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import xarray as xr

from weather_client import WeatherClient

# Environment constants
GRID_RESOLUTION = 0.01
VELOCITY_RESOLUTION = 0.5
EARTH_RADIUS_KM = 6371.0
SAIL_SPEED_KNOTS = 10.0
BAHAMAS_BOUNDS = {"min_lon": -79.5, "max_lon": -75.5, "min_lat": 23.0, "max_lat": 27.0}

# GEBCO loading
GEBCO_FILE = r"C:\Users\olinw\Downloads\gebco_2024\GEBCO_2024.nc"
GEBCO_DATASET = None

try:
	GEBCO_DATASET = xr.open_dataset(GEBCO_FILE)
except FileNotFoundError:
	print(f"⚠️  GEBCO Load Error: File not found at {GEBCO_FILE}")
except Exception as e:
	print(f"⚠️  GEBCO Load Error: {e}")
	GEBCO_DATASET = None


def load_gebco_data(dataset, bounds):
	if dataset is None:
		return None
	try:
		ds = dataset
		elev_var_name = next((var for var in ['elevation', 'band1', 'z'] if var in ds.variables), None)
		if elev_var_name is None:
			raise ValueError("No elevation variable found.")
		return ds.sel(
			lon=slice(bounds['min_lon'], bounds['max_lon']),
			lat=slice(bounds['min_lat'], bounds['max_lat'])
		).rename({elev_var_name: 'elevation'})
	except Exception as e:
		print(f"⚠️  GEBCO Load Error: {e}")
		return None


gebco_data = load_gebco_data(GEBCO_DATASET, BAHAMAS_BOUNDS)


def haversine_distance(pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
	lat1, lon1 = pos1
	lat2, lon2 = pos2
	dlat = math.radians(lat2 - lat1)
	dlon = math.radians(lon2 - lon1)
	a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
	return EARTH_RADIUS_KM * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def is_on_land(position: Tuple[float, float]) -> bool:
	if gebco_data is None:
		return False
	lat, lon = position
	try:
		return gebco_data.elevation.sel(lon=lon, lat=lat, method='nearest').item() > -20.0
	except (KeyError, ValueError):
		return True


def angle_to_unit(deg: float):
	r = math.radians(deg % 360.0)
	return math.sin(r), math.cos(r)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
	phi1, phi2 = math.radians(lat1), math.radians(lat2)
	dlon = math.radians(lon2 - lon1)
	x = math.sin(dlon) * math.cos(phi2)
	y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
	brng = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
	return brng


def nearest_wind(df: pd.DataFrame, timestamp: pd.Timestamp) -> Tuple[float, float]:
	if df.empty:
		return (10.0, 90.0)
	deltas = np.abs(df.index - timestamp)
	idx = deltas.argmin()
	row = df.iloc[idx]
	return (float(row["wind_speed_knots"]), float(row["wind_direction_10m"]))


class SailingEnv:
	def __init__(self, start, destination, weather_df: pd.DataFrame, time_step_seconds: int = 60):
		self.start = start
		self.destination = destination
		self.weather_df = weather_df
		self.time_step = timedelta(seconds=time_step_seconds)
		self.arrival_radius_km = 0.5
		self.K_ALIGNMENT = 50.0

		if self.weather_df.empty:
			print("⚠️  Weather data is empty; defaulting to constant wind.")
		self.weather_df = self.weather_df.sort_index()

		min_pt = (BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["min_lon"])
		max_pt = (BAHAMAS_BOUNDS["max_lat"], BAHAMAS_BOUNDS["max_lon"])
		self.max_dist_km = haversine_distance(min_pt, max_pt)

		self.reset()

	def _choose_random_weather_time(self) -> pd.Timestamp:
		if self.weather_df.empty:
			return pd.Timestamp.utcnow().tz_localize("UTC")
		times = self.weather_df.index
		# leave a buffer of 200 steps (~200 minutes) so we don't run off the end
		max_offset = max(0, len(times) - 200)
		idx = random.randint(0, max_offset) if max_offset > 0 else 0
		return times[idx]

	def _update_wind_from_time(self):
		if self.weather_df.empty:
			self.wind_speed_knots = 10.0
			self.wind_direction = 90.0
			return
		speed, direction = nearest_wind(self.weather_df, self.current_time)
		self.wind_speed_knots = speed
		self.wind_direction = direction

	def reset(self):
		self.position = self.start
		self.velocity = (0.0, 0.0)
		self.current_time = self._choose_random_weather_time()
		self.step_count = 0
		self._update_wind_from_time()
		return self._get_state()

	def _get_state(self):
		lat, lon = self.position
		vx, vy = self.velocity
		dest_lat, dest_lon = self.destination
		wind_dir = self.wind_direction

		speed_mps = math.sqrt(vx ** 2 + vy ** 2)
		sog_knots = speed_mps * 1.94384

		if speed_mps > 0.1:
			course_rad_math = math.atan2(vy, vx)
			cog = (90 - math.degrees(course_rad_math) + 360) % 360
		else:
			cog = 0.0

		dist_km = haversine_distance((lat, lon), (dest_lat, dest_lon))
		dist_norm = min(1.0, dist_km / self.max_dist_km)
		brg = bearing_deg(lat, lon, dest_lat, dest_lon)

		wind_sin, wind_cos = angle_to_unit(wind_dir)
		brg_sin, brg_cos = angle_to_unit(brg)
		cog_sin, cog_cos = angle_to_unit(cog)

		lat_norm = (lat - BAHAMAS_BOUNDS["min_lat"]) / (BAHAMAS_BOUNDS["max_lat"] - BAHAMAS_BOUNDS["min_lat"])
		lon_norm = (lon - BAHAMAS_BOUNDS["min_lon"]) / (BAHAMAS_BOUNDS["max_lon"] - BAHAMAS_BOUNDS["min_lon"])
		dlat_norm = (dest_lat - BAHAMAS_BOUNDS["min_lat"]) / (BAHAMAS_BOUNDS["max_lat"] - BAHAMAS_BOUNDS["min_lat"])
		dlon_norm = (dest_lon - BAHAMAS_BOUNDS["min_lon"]) / (BAHAMAS_BOUNDS["max_lon"] - BAHAMAS_BOUNDS["min_lon"])

		wind_spd = self.wind_speed_knots

		return np.array([
			lat_norm, lon_norm, dlat_norm, dlon_norm,
			sog_knots / 30.0, vx / 10.0, vy / 10.0, dist_norm,
			brg_sin, brg_cos, cog_sin, cog_cos,
			wind_sin, wind_cos, wind_spd / 30.0,
		], dtype=np.float32)

	def step(self, action_idx, num_actions=16):
		bin_width = 360.0 / num_actions
		heading = action_idx * bin_width

		boat_heading_math_rad = math.radians((90 - heading + 360) % 360)
		relative_wind_angle = abs(heading - self.wind_direction) % 360
		if relative_wind_angle > 180:
			relative_wind_angle = 360 - relative_wind_angle

		if relative_wind_angle <= 45:
			speed_mult = 0.0
		elif relative_wind_angle <= 80:
			speed_mult = 0.7
		elif relative_wind_angle <= 160:
			speed_mult = 1.0
		else:
			speed_mult = 0.6

		effective_knots = max(2.0, min(SAIL_SPEED_KNOTS * 1.2, self.wind_speed_knots * 0.8))
		target_speed_mps = (effective_knots * speed_mult) * 0.514444
		target_vx = target_speed_mps * math.cos(boat_heading_math_rad)
		target_vy = target_speed_mps * math.sin(boat_heading_math_rad)

		new_vx = (0.3 * self.velocity[0]) + (0.7 * target_vx) + random.gauss(0, 0.2)
		new_vy = (0.3 * self.velocity[1]) + (0.7 * target_vy) + random.gauss(0, 0.2)

		meters_per_deg_lat = 111132.954
		meters_per_deg_lon = 111320 * math.cos(math.radians(self.position[0]))
		new_lat = self.position[0] + (new_vy * self.time_step.total_seconds()) / meters_per_deg_lat
		new_lon = self.position[1] + (new_vx * self.time_step.total_seconds()) / meters_per_deg_lon

		if is_on_land((new_lat, new_lon)):
			reward = -1000
			done = True
			return self._get_state(), reward, done

		new_lat = max(BAHAMAS_BOUNDS["min_lat"], min(BAHAMAS_BOUNDS["max_lat"], new_lat))
		new_lon = max(BAHAMAS_BOUNDS["min_lon"], min(BAHAMAS_BOUNDS["max_lon"], new_lon))

		old_position = self.position
		old_dist = haversine_distance(old_position, self.destination)

		self.position = (new_lat, new_lon)
		self.velocity = (new_vx, new_vy)
		self.current_time += self.time_step
		self._update_wind_from_time()
		self.step_count += 1

		new_dist = haversine_distance(self.position, self.destination)

		if new_dist < self.arrival_radius_km:
			reward = 1000
			done = True
			return self._get_state(), reward, done

		distance_reduction = old_dist - new_dist
		progress_reward = distance_reduction * 100

		velocity_vector = np.array(self.velocity)
		speed_mps = np.linalg.norm(velocity_vector)

		if speed_mps < 0.1:
			alignment_reward = 0
		else:
			delta_lon = self.destination[1] - self.position[1]
			delta_lat = self.destination[0] - self.position[0]
			destination_vector = np.array([delta_lat, delta_lon])

			velocity_unit = velocity_vector / speed_mps
			dest_unit = destination_vector / np.linalg.norm(destination_vector)

			cosine_similarity = np.dot(velocity_unit, dest_unit)
			alignment_reward = self.K_ALIGNMENT * cosine_similarity

		failed_move_penalty = -10 if old_position == self.position else 0
		time_penalty = -1

		reward = progress_reward + alignment_reward + time_penalty + failed_move_penalty

		done = self.step_count >= 200

		return self._get_state(), reward, done


class MLPPolicy(nn.Module):
	def __init__(self, input_dim: int, num_actions: int):
		super().__init__()
		hidden = 256
		self.net = nn.Sequential(
			nn.Linear(input_dim, hidden),
			nn.LayerNorm(hidden),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(hidden, hidden),
			nn.LayerNorm(hidden),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(hidden, hidden),
			nn.GELU(),
			nn.Linear(hidden, num_actions),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


class ReplayBuffer:
	def __init__(self, capacity=50000):
		self.buffer = deque(maxlen=capacity)

	def push(self, state, action, reward, next_state, done):
		self.buffer.append((state, action, reward, next_state, done))

	def sample(self, batch_size):
		batch = random.sample(self.buffer, batch_size)
		states, actions, rewards, next_states, dones = zip(*batch)
		return (np.array(states), np.array(actions), np.array(rewards),
				np.array(next_states), np.array(dones))

	def __len__(self):
		return len(self.buffer)


def prepare_weather_data(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
	client = WeatherClient()
	df = client.get_wind_data(lat, lon, start_date, end_date)
	if df.empty:
		return df
	df = df.copy()
	df["wind_speed_knots"] = df["wind_speed_10m"] * 0.539957  # km/h -> knots
	return df


def train_dqn(
	num_episodes=100,
	batch_size=64,
	gamma=0.99,
	lr=1e-4,
	epsilon_start=0.3,
	epsilon_end=0.05,
	epsilon_decay=0.995,
	target_update_freq=10,
	pretrained_path="models/action_headings.pt",
	save_path="models/action_headings_finetuned_weather.pt",
	weather_lat=25.5,
	weather_lon=-77.0,
	weather_start="2023-01-01",
	weather_end="2023-12-31",
):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Device: {device}")

	print("Fetching historical weather data...")
	weather_df = prepare_weather_data(weather_lat, weather_lon, weather_start, weather_end)
	if weather_df.empty:
		print("⚠️  Weather data download failed; proceeding with empty frame (defaults will be used).")

	print(f"Loading pretrained model from {pretrained_path}...")
	checkpoint = torch.load(pretrained_path, map_location=device)
	num_actions = checkpoint["num_actions"]
	input_dim = checkpoint["input_dim"]

	q_network = MLPPolicy(input_dim, num_actions).to(device)
	q_network.load_state_dict(checkpoint["model"])

	target_network = MLPPolicy(input_dim, num_actions).to(device)
	target_network.load_state_dict(q_network.state_dict())
	target_network.eval()

	optimizer = optim.AdamW(q_network.parameters(), lr=lr, weight_decay=1e-5)
	replay_buffer = ReplayBuffer(capacity=50000)

	epsilon = epsilon_start
	best_avg_reward = -float("inf")

	print(f"\n🚀 Starting weather-aware DQN fine-tuning for {num_episodes} episodes...")
	print(f"   Weather source: ({weather_lat}, {weather_lon}) {weather_start} → {weather_end}")

	for episode in range(num_episodes):
		start = None
		while start is None:
			candidate = (
				random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
				random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
			)
			if not is_on_land(candidate):
				start = candidate

		destination = None
		while destination is None:
			candidate = (
				random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
				random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
			)
			if not is_on_land(candidate) and haversine_distance(start, candidate) > 50:
				destination = candidate

		env = SailingEnv(start, destination, weather_df)
		state = env.reset()

		episode_reward = 0
		episode_steps = 0

		for _ in range(200):
			if random.random() < epsilon:
				action = random.randint(0, num_actions - 1)
			else:
				with torch.no_grad():
					state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
					q_values = q_network(state_tensor)
					action = q_values.argmax(dim=1).item()

			next_state, reward, done = env.step(action, num_actions)
			episode_reward += reward
			episode_steps += 1

			replay_buffer.push(state, action, reward, next_state, done)
			state = next_state

			if len(replay_buffer) >= batch_size:
				states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

				states_t = torch.FloatTensor(states).to(device)
				actions_t = torch.LongTensor(actions).to(device)
				rewards_t = torch.FloatTensor(rewards).to(device)
				next_states_t = torch.FloatTensor(next_states).to(device)
				dones_t = torch.FloatTensor(dones).to(device)

				q_values = q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

				with torch.no_grad():
					next_q_values = target_network(next_states_t).max(dim=1)[0]
					target_q = rewards_t + gamma * next_q_values * (1 - dones_t)

				loss = nn.MSELoss()(q_values, target_q)
				optimizer.zero_grad()
				loss.backward()
				torch.nn.utils.clip_grad_norm_(q_network.parameters(), 1.0)
				optimizer.step()

			if done:
				break

		if episode % target_update_freq == 0:
			target_network.load_state_dict(q_network.state_dict())

		epsilon = max(epsilon_end, epsilon * epsilon_decay)

		if episode % 5 == 0 or episode == num_episodes - 1:
			print(f"Episode {episode:3d} | Steps: {episode_steps:3d} | Reward: {episode_reward:7.1f} | "
				  f"Epsilon: {epsilon:.3f} | Buffer: {len(replay_buffer)}")

		if episode >= 10:
			avg_reward = episode_reward
			if avg_reward > best_avg_reward:
				best_avg_reward = avg_reward
				os.makedirs(os.path.dirname(save_path), exist_ok=True)
				torch.save({
					"model": q_network.state_dict(),
					"input_dim": input_dim,
					"num_actions": num_actions,
				}, save_path)
				if episode % 10 == 0:
					print(f"   💾 Saved best model (avg reward: {avg_reward:.1f})")

	torch.save({
		"model": q_network.state_dict(),
		"input_dim": input_dim,
		"num_actions": num_actions,
	}, save_path)
	print(f"\n✅ Weather-aware fine-tuning complete! Saved to {save_path}")


if __name__ == "__main__":
	train_dqn(
		num_episodes=200,
		batch_size=64,
		gamma=0.99,
		lr=1e-4,
		epsilon_start=0.3,
		epsilon_end=0.05,
		pretrained_path="models/action_headings.pt",
		save_path="models/action_headings_finetuned_weather.pt",
		weather_lat=25.5,
		weather_lon=-77.0,
		weather_start="2023-01-01",
		weather_end="2023-12-31",
	)

