import os
import random
import math
import time
import glob
import re
from datetime import timedelta

import pandas as pd
import numpy as np
import cv2
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import contextily as ctx
import torch
import torch.nn as nn
from pomdp_py import *
from IPython.display import clear_output

from weather_client import WeatherClient

# --- Constants and bounds ---
GRID_RESOLUTION = 0.01
VELOCITY_RESOLUTION = 0.5
EARTH_RADIUS_KM = 6371.0
SAIL_SPEED_KNOTS = 10.0
BAHAMAS_BOUNDS = {"min_lon": -79.5, "max_lon": -75.5, "min_lat": 23.0, "max_lat": 27.0}

# --- GEBCO bathymetry load ---
# GEBCO bathymetry load
GEBCO_FILE = r"C:\Users\olinw\Downloads\gebco_2024\GEBCO_2024.nc"
GEBCO_DATASET = None

try:
	GEBCO_DATASET = xr.open_dataset(GEBCO_FILE)
except FileNotFoundError:
	print(f"❌ GEBCO Load Error: File not found at {GEBCO_FILE}")
except Exception as e:
	print(f"❌ GEBCO Load Error: {e}")
	GEBCO_DATASET = None


def load_gebco_data(dataset, bounds):
	if dataset is None:
		return None
	try:
		elev_var_name = next((var for var in ['elevation', 'band1', 'z'] if var in dataset.variables), None)
		if elev_var_name is None:
			raise ValueError("No elevation variable found.")
		return dataset.sel(
			lon=slice(bounds['min_lon'], bounds['max_lon']),
			lat=slice(bounds['min_lat'], bounds['max_lat'])
		).rename({elev_var_name: 'elevation'})
	except Exception as e:
		print(f"❌ GEBCO Load Error: {e}")
		return None


gebco_data = load_gebco_data(GEBCO_DATASET, BAHAMAS_BOUNDS)


# --- Helper utilities ---
def haversine_distance(pos1, pos2):
	lat1, lon1 = pos1
	lat2, lon2 = pos2
	dlat = math.radians(lat2 - lat1)
	dlon = math.radians(lon2 - lon1)
	a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
	return EARTH_RADIUS_KM * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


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


def is_on_land(position):
	if gebco_data is None:
		return False
	lat, lon = position
	try:
		return gebco_data.elevation.sel(lon=lon, lat=lat, method='nearest').item() > -20.0
	except (KeyError, ValueError):
		return True


def prepare_weather_dataframe(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
	client = WeatherClient()
	df = client.get_wind_data(lat, lon, start, end)
	if df.empty:
		return df
	df = df.copy()
	df["wind_speed_knots"] = df["wind_speed_10m"] * 0.539957  # km/h -> knots
	return df


class WeatherTimeline:
	def __init__(self, weather_df: pd.DataFrame, time_step_seconds: int = 60):
		self.df = weather_df.sort_index()
		self.time_step = timedelta(seconds=time_step_seconds)
		if self.df.empty:
			now = pd.Timestamp.utcnow().tz_localize("UTC")
			self.df = pd.DataFrame(
				{"wind_speed_knots": [10.0], "wind_direction_10m": [90.0]},
				index=[now]
			)
			print("⚠️  WeatherTimeline received empty data; using constant 10 kn / 90° wind.")

	def random_start_time(self) -> pd.Timestamp:
		times = self.df.index
		max_offset = max(0, len(times) - 300)
		idx = random.randint(0, max_offset) if max_offset > 0 else 0
		return times[idx]

	def wind_for_time(self, timestamp: pd.Timestamp):
		deltas = np.abs(self.df.index - timestamp)
		idx = deltas.argmin()
		row = self.df.iloc[idx]
		return float(row["wind_direction_10m"]), float(row["wind_speed_knots"])


class SailboatState(State):
	def __init__(self, position, velocity, wind_direction, wind_speed_knots, timestamp):
		self.position = position
		self.velocity = velocity
		self.wind_direction = wind_direction
		self.wind_speed_knots = wind_speed_knots
		self.timestamp = timestamp

	def __hash__(self):
		return hash((
			int(self.position[0] / GRID_RESOLUTION),
			int(self.position[1] / GRID_RESOLUTION),
			int(self.velocity[0] / VELOCITY_RESOLUTION),
			int(self.velocity[1] / VELOCITY_RESOLUTION),
			int(self.wind_direction / 15),
			int(self.wind_speed_knots)
		))

	def __eq__(self, other):
		return isinstance(other, SailboatState) and hash(self) == hash(other)

	def __str__(self):
		return f"SailboatState(pos={self.position}, wind={self.wind_direction:.1f}°, {self.wind_speed_knots:.1f} kn)"


class SailboatAction(Action):
	def __init__(self, heading):
		self.heading = int(heading)

	def __hash__(self):
		return hash(self.heading)

	def __eq__(self, other):
		return isinstance(other, SailboatAction) and self.heading == other.heading

	def __str__(self):
		return f"Action(heading={self.heading}°)"


ACTION_ANGLES = np.arange(0, 360, 22.5)
ALL_ACTIONS = [SailboatAction(angle) for angle in ACTION_ANGLES]


class PositionObservation(Observation):
	def __init__(self, position):
		self.position = tuple(position)

	def __hash__(self):
		return hash(self.position)

	def __eq__(self, other):
		return isinstance(other, PositionObservation) and self.position == other.position

	def __str__(self):
		return f"Obs(pos={self.position})"


class SailboatTransitionModel(TransitionModel):
	def __init__(self, weather_timeline: WeatherTimeline):
		self.weather_timeline = weather_timeline

	def sample(self, state: SailboatState, action: SailboatAction):
		boat_heading_nautical = action.heading
		boat_heading_math_rad = math.radians((90 - boat_heading_nautical + 360) % 360)

		relative_wind_angle = abs(boat_heading_nautical - state.wind_direction) % 360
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

		effective_knots = max(2.0, min(SAIL_SPEED_KNOTS * 1.2, state.wind_speed_knots * 0.8))
		target_speed_mps = (effective_knots * speed_mult) * 0.514444
		target_vx = target_speed_mps * math.cos(boat_heading_math_rad)
		target_vy = target_speed_mps * math.sin(boat_heading_math_rad)

		new_vx = (0.3 * state.velocity[0]) + (0.7 * target_vx) + random.gauss(0, 0.2)
		new_vy = (0.3 * state.velocity[1]) + (0.7 * target_vy) + random.gauss(0, 0.2)

		meters_per_deg_lat = 111132.954
		meters_per_deg_lon = 111320 * math.cos(math.radians(state.position[0]))
		new_lat = state.position[0] + (new_vy * self.weather_timeline.time_step.total_seconds()) / meters_per_deg_lat
		new_lon = state.position[1] + (new_vx * self.weather_timeline.time_step.total_seconds()) / meters_per_deg_lon

		if is_on_land((new_lat, new_lon)):
			return SailboatState(state.position, state.velocity, state.wind_direction, state.wind_speed_knots, state.timestamp)

		new_lat = max(BAHAMAS_BOUNDS["min_lat"], min(BAHAMAS_BOUNDS["max_lat"], new_lat))
		new_lon = max(BAHAMAS_BOUNDS["min_lon"], min(BAHAMAS_BOUNDS["max_lon"], new_lon))

		new_timestamp = state.timestamp + self.weather_timeline.time_step
		new_wind_dir, new_wind_speed = self.weather_timeline.wind_for_time(new_timestamp)

		return SailboatState(
			(new_lat, new_lon),
			(new_vx, new_vy),
			new_wind_dir,
			new_wind_speed,
			new_timestamp,
		)


class SailboatObservationModel(ObservationModel):
	def sample(self, next_state, action):
		return PositionObservation((
			next_state.position[0] + random.gauss(0, 0.001),
			next_state.position[1] + random.gauss(0, 0.001),
		))

	def probability(self, observation, next_state, action):
		dist_km = haversine_distance(observation.position, next_state.position)
		sigma_km = 0.2
		return math.exp(-0.5 * (dist_km / sigma_km) ** 2) + 1e-9


class SailboatRewardModel(RewardModel):
	def __init__(self, destination):
		self.destination = destination
		self.arrival_radius_km = 0.5
		self.K_ALIGNMENT = 50.0

	def sample(self, state, action, next_state):
		if is_on_land(next_state.position):
			return -1000

		old_position = state.position
		old_dist = haversine_distance(old_position, self.destination)
		new_dist = haversine_distance(next_state.position, self.destination)

		if new_dist < self.arrival_radius_km:
			return 1000

		distance_reduction = old_dist - new_dist
		progress_reward = distance_reduction * 100

		velocity_vector = np.array(next_state.velocity)
		speed_mps = np.linalg.norm(velocity_vector)

		if speed_mps < 0.1:
			alignment_reward = 0
		else:
			delta_lon = self.destination[1] - next_state.position[1]
			delta_lat = self.destination[0] - next_state.position[0]
			destination_vector = np.array([delta_lat, delta_lon])

			velocity_unit = velocity_vector / speed_mps
			dest_unit = destination_vector / np.linalg.norm(destination_vector)

			cosine_similarity = np.dot(velocity_unit, dest_unit)
			alignment_reward = self.K_ALIGNMENT * cosine_similarity

		failed_move_penalty = -10 if old_position == next_state.position else 0
		time_penalty = -1

		return progress_reward + alignment_reward + time_penalty + failed_move_penalty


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


class NeuralSailboatPolicy(RolloutPolicy):
	def __init__(self, destination, model_path="models/action_headings.pt", bounds=None):
		self.destination = destination
		self.bounds = bounds or BAHAMAS_BOUNDS
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

		checkpoint = torch.load(model_path, map_location=self.device)
		self.num_actions = checkpoint["num_actions"]
		input_dim = checkpoint["input_dim"]

		self.model = MLPPolicy(input_dim, self.num_actions).to(self.device)
		self.model.load_state_dict(checkpoint["model"])
		self.model.eval()

		min_pt = (self.bounds["min_lat"], self.bounds["min_lon"])
		max_pt = (self.bounds["max_lat"], self.bounds["max_lon"])
		self.max_dist_km = max(1e-6, haversine_distance(min_pt, max_pt))

		self.action_angles = np.arange(0, 360, 360.0 / self.num_actions)

	def _extract_features(self, state: SailboatState):
		lat, lon = state.position
		vx, vy = state.velocity
		dest_lat, dest_lon = self.destination
		wind_dir = state.wind_direction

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

		lat_norm = (lat - self.bounds["min_lat"]) / max(1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"]))
		lon_norm = (lon - self.bounds["min_lon"]) / max(1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"]))
		dlat_norm = (dest_lat - self.bounds["min_lat"]) / max(1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"]))
		dlon_norm = (dest_lon - self.bounds["min_lon"]) / max(1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"]))

		wind_spd = state.wind_speed_knots

		return np.array([
			lat_norm, lon_norm,
			dlat_norm, dlon_norm,
			sog_knots / 30.0,
			vx / 10.0, vy / 10.0,
			dist_norm,
			brg_sin, brg_cos,
			cog_sin, cog_cos,
			wind_sin, wind_cos,
			wind_spd / 30.0,
		], dtype=np.float32)

	def get_best_action(self, state):
		feat = self._extract_features(state)
		x = torch.from_numpy(feat).unsqueeze(0).to(self.device)

		with torch.no_grad():
			logits = self.model(x)
			action_idx = logits.argmax(dim=1).item()

		heading = self.action_angles[action_idx]
		return SailboatAction(heading)

	def sample(self, state):
		return self.get_best_action(state)

	def rollout(self, state, history=None):
		return self.get_best_action(state)

	def get_all_actions(self, state=None, history=None):
		return ALL_ACTIONS


class HeuristicSailboatPolicy(RolloutPolicy):
	def __init__(self, destination):
		self.destination = destination

	def get_best_action(self, state):
		delta_lon = self.destination[1] - state.position[1]
		delta_lat = self.destination[0] - state.position[0]
		target_rad_math = math.atan2(delta_lat, delta_lon * math.cos(math.radians(state.position[0])))
		target_deg_nautical = (90 - math.degrees(target_rad_math) + 360) % 360
		return min(ALL_ACTIONS, key=lambda action: abs(((action.heading - target_deg_nautical + 180) % 360) - 180))

	def sample(self, state):
		return self.get_best_action(state)

	def rollout(self, state, history=None):
		return self.get_best_action(state)

	def get_all_actions(self, state=None, history=None):
		return ALL_ACTIONS


class BufferManager:
	def __init__(self, gebco_data, buffer_km):
		if gebco_data is None:
			self.buffered_mask = None
			return

		land_mask_bool = gebco_data.elevation > -10.0
		self.land_mask_uint8 = land_mask_bool.values.astype(np.uint8)
		self.lats = gebco_data.lat.values
		self.lons = gebco_data.lon.values

		lat_resolution_deg = abs(self.lats[1] - self.lats[0])
		km_per_deg_lat = 111.32
		pixels_per_km = 1 / (lat_resolution_deg * km_per_deg_lat)
		buffer_pixels = int(buffer_km * pixels_per_km)
		kernel_size = buffer_pixels * 2 + 1

		print(f"Creating a {buffer_km}km land buffer ({kernel_size}x{kernel_size} pixel kernel)...")
		kernel = np.ones((kernel_size, kernel_size), np.uint8)
		self.buffered_mask = cv2.dilate(self.land_mask_uint8, kernel, iterations=1)
		print("Buffer created.")

	def get_pixel_coords(self, position):
		lat, lon = position
		row = np.abs(self.lats - lat).argmin()
		col = np.abs(self.lons - lon).argmin()
		return row, col

	def is_in_buffer(self, position):
		if self.buffered_mask is None:
			return False
		try:
			row, col = self.get_pixel_coords(position)
			return self.buffered_mask[row, col] == 1
		except IndexError:
			return True

	def create_visualization_mask(self, path, radius_km):
		if self.buffered_mask is None or not path:
			return None

		path_proximity_mask = np.zeros_like(self.buffered_mask, dtype=np.uint8)
		lat_resolution_deg = abs(self.lats[1] - self.lats[0])
		radius_pixels = int(radius_km / (lat_resolution_deg * 111.32))

		for point in path:
			row, col = self.get_pixel_coords(point)
			cv2.circle(path_proximity_mask, (col, row), radius_pixels, 1, -1)

		return self.buffered_mask * path_proximity_mask


def visualize_grid(true_state, path_history, wind_history=None, weather_timeline=None, step_num=0, action="",
				   start=(0, 0), final_destination=(0, 0), mission_waypoints=None, current_waypoint=(0, 0),
				   belief=None, save_path=None, buffer_manager=None, buffer_viz_mask=None, display_plot=True):
	if display_plot:
		clear_output(wait=True)
	fig = plt.figure(figsize=(12, 12), facecolor='black')
	ax = fig.add_subplot(111)
	ax.set_xlim(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"])
	ax.set_ylim(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"])
	ax.set_facecolor('none')
	ax.set_xlabel("Longitude [degrees_east]", color='white')
	ax.set_ylabel("Latitude [degrees_north]", color='white')
	for spine in ax.spines.values():
		spine.set_edgecolor('white')
	ax.tick_params(axis='x', colors='white', top=True, labeltop=True, bottom=True, labelbottom=True)
	ax.tick_params(axis='y', colors='white', left=True, labelleft=True, right=True, labelright=True)
	try:
		ctx.add_basemap(ax, crs="epsg:4326", source=ctx.providers.Esri.WorldImagery, zoom=9, zorder=0)
	except Exception:
		ax.set_facecolor("#aaddff")
	ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='white', alpha=0.2, zorder=1)
	if gebco_data is not None:
		land_mask = gebco_data.elevation > -10.0
		land_mask.plot.contour(ax=ax, levels=[0.5], colors='saddlebrown', linewidths=1.2, zorder=5, add_colorbar=False)
	if buffer_viz_mask is not None and buffer_manager is not None:
		ax.contourf(buffer_manager.lons, buffer_manager.lats, buffer_viz_mask,
					levels=[0.5, 1.5], colors=['red'], alpha=0.3, zorder=4)
	if mission_waypoints:
		full_mission_path = [start] + mission_waypoints
		path_lats, path_lons = zip(*full_mission_path)
		ax.plot(path_lons, path_lats, 'm--', linewidth=2.0, alpha=0.8, label='Mission Path', zorder=8)
		ax.scatter([p[1] for p in mission_waypoints], [p[0] for p in mission_waypoints],
				   s=30, c='magenta', zorder=9, label='Future Waypoints')

	ax.plot(start[1], start[0], 'go', markersize=12, label='Start', markeredgecolor='white', zorder=12)
	ax.plot(final_destination[1], final_destination[0], 'ro', markersize=12, label='Final Destination', markeredgecolor='white', zorder=12)
	ax.plot(current_waypoint[1], current_waypoint[0], 'yo', markersize=10, label='Current Waypoint', markeredgecolor='black', zorder=13)

	if belief:
		ax.scatter([p.position[1] for p in belief.particles], [p.position[0] for p in belief.particles],
				   s=10, c='pink', alpha=0.25, zorder=6)
	if len(path_history) > 1:
		path_lat, path_lon = zip(*path_history)
		ax.plot(path_lon, path_lat, '-', color='orange', linewidth=3, label='Sailed Path', zorder=10)
	boat_lat, boat_lon = true_state.position
	ax.plot(boat_lon, boat_lat, 'o', markersize=10, color='deepskyblue', markeredgecolor='white', label='Sailboat', zorder=14)
	dest_lat, dest_lon = current_waypoint
	ax.plot([boat_lon, dest_lon], [boat_lat, dest_lat], color='white', linestyle='--', linewidth=1.5, alpha=0.7, zorder=9)
	dist_to_dest = haversine_distance(true_state.position, current_waypoint) * 0.539957

	vx, vy = true_state.velocity
	speed_mps = math.sqrt(vx ** 2 + vy ** 2)
	speed_knots = speed_mps * 1.94384
	actual_course_nautical = 0
	if speed_mps > 0.1:
		course_rad_math = math.atan2(vy, vx)
		course_deg_math = math.degrees(course_rad_math)
		actual_course_nautical = (90 - course_deg_math + 360) % 360
		cone = patches.Wedge(center=(boat_lon, boat_lat), r=0.1,
							 theta1=course_deg_math - 17.5, theta2=course_deg_math + 17.5,
							 color='deepskyblue', alpha=0.5, zorder=11)
		ax.add_patch(cone)

	def find_closest_cardinal(wind_deg):
		return min({"N": 0, "E": 90, "S": 180, "W": 270}.items(),
				   key=lambda item: abs((item[1] - wind_deg + 180) % 360 - 180))[0]

	WIND_ARROWS = {"N": "↑", "E": "→", "S": "↓", "W": "←"}
	wind_name = find_closest_cardinal(true_state.wind_direction)
	wind_arrow = WIND_ARROWS.get(wind_name, "")
	panel_bg = dict(boxstyle="round,pad=0.4", fc="black", ec='none', alpha=0.6)
	ax.text(0.98, 0.98, f"Wind: {wind_name} ({true_state.wind_direction:.0f}°) {wind_arrow}\n"
						f"Speed: {true_state.wind_speed_knots:.1f} kn",
			transform=ax.transAxes, color='white', fontsize=11, ha='right', va='top', bbox=panel_bg, zorder=20)

	if wind_history and len(wind_history) > 1:
		ax_wind = ax.inset_axes([0.78, 0.90, 0.2, 0.05])
		relative_history = [((w - wind_history[0] + 180) % 360) - 180 for w in wind_history][-50:]
		ax_wind.axhline(y=0, color='gray', linestyle='--', linewidth=1)
		ax_wind.plot(relative_history, color='white', linewidth=1.5)
		ax_wind.set_facecolor((0, 0, 0, 0.6))
		ax_wind.set_ylim(-25, 25)
		ax_wind.set_xlim(0, max(1, len(relative_history) - 1))
		ax_wind.set_yticks([])
		ax_wind.set_xticks([])
		for spine in ax_wind.spines.values():
			spine.set_visible(False)

	info_text = f"COG: {actual_course_nautical:.1f}°\nSOG: {speed_knots:.1f} kn\nDistance to Waypoint: {dist_to_dest:.2f} nmi"
	ax.text(0.98, 0.02, info_text, transform=ax.transAxes, color='white', fontsize=10, ha='right', va='bottom', bbox=panel_bg, zorder=20)

	try:
		action_str = f"Action Heading: {re.search(r'(\\d+)', str(action)).group()}°"
	except AttributeError:
		action_str = "Action Heading: N/A"
	lat_str = f"Lat: {true_state.position[0]:.4f}° N"
	lon_str = f"Lon: {abs(true_state.position[1]):.4f}° W"
	status_text = f"{action_str}\n{lat_str}\n{lon_str}"
	ax.text(0.98, 0.895, status_text, transform=ax.transAxes, color='white', fontsize=10, ha='right', va='top', bbox=panel_bg, zorder=20)

	ax.set_title(f"Step: {step_num} | Action: {action}\n", color='white')
	leg = ax.legend(loc='upper left', facecolor='black', edgecolor='none', framealpha=0.6)
	for text in leg.get_texts():
		text.set_color('white')
	if save_path:
		plt.savefig(save_path, facecolor='black')
	if display_plot:
		plt.show()
	else:
		plt.close(fig)


class SailboatProblem(POMDP):
	def __init__(self, init_belief, start, destination, weather_timeline, use_neural_policy=True,
				 model_path="models/action_headings.pt"):
		reward_model = SailboatRewardModel(destination)

		if use_neural_policy and os.path.exists(model_path):
			print(f"✅ Loading neural network policy from {model_path}")
			policy_model = NeuralSailboatPolicy(destination, model_path=model_path)
		else:
			if use_neural_policy:
				print(f"⚠️  Model file not found at {model_path}, falling back to heuristic policy")
			policy_model = HeuristicSailboatPolicy(destination)

		start_time = weather_timeline.random_start_time()
		start_wind_dir, start_wind_speed = weather_timeline.wind_for_time(start_time)

		init_true_state = SailboatState(start, (0.0, 0.0), start_wind_dir, start_wind_speed, start_time)
		transition_model = SailboatTransitionModel(weather_timeline)
		agent = Agent(init_belief, policy_model, transition_model, SailboatObservationModel(), reward_model)
		env = Environment(init_true_state, agent.transition_model, agent.reward_model)
		super().__init__(agent, env, name="SailboatWeatherProblem")


def run_one_simulation(visualize=True, model_path="models/action_headings.pt", max_steps=100,
					   weather_lat=25.5, weather_lon=-77.0, weather_start="2023-01-01", weather_end="2023-12-31"):
	FRAMES_DIR = os.path.join(os.getcwd(), "simulation_frames_weather")
	DRIVE_OUTPUT_DIR = os.path.join(os.getcwd(), "simulation_results")
	os.makedirs(FRAMES_DIR, exist_ok=True)
	os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
	for f in glob.glob(os.path.join(FRAMES_DIR, '*.png')):
		os.remove(f)

	print("📡 Fetching weather data for simulation...")
	weather_df = prepare_weather_dataframe(weather_lat, weather_lon, weather_start, weather_end)
	timeline = WeatherTimeline(weather_df)

	if gebco_data is None:
		print("Cannot create land buffer because GEBCO data failed to load.")
		return
	buffer_manager = BufferManager(gebco_data, buffer_km=1.5)

	start = None
	while True:
		start_candidate = (
			random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
			random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
		)
		if not buffer_manager.is_in_buffer(start_candidate):
			start = start_candidate
			break

	final_destination = None
	while True:
		dest_candidate = (
			random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
			random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
		)
		if not buffer_manager.is_in_buffer(dest_candidate) and haversine_distance(start, dest_candidate) > 150:
			final_destination = dest_candidate
			break

	mission_waypoints = [final_destination]
	simple_path = [start] + mission_waypoints
	buffer_viz_mask = buffer_manager.create_visualization_mask(simple_path, radius_km=10.0)
	waypoint_index = 0
	current_waypoint = mission_waypoints[waypoint_index]
	print(f"New Simulation: Start: {start}, Waypoints: {len(mission_waypoints)}, Final Dest: {final_destination}")

	start_time = timeline.random_start_time()
	start_wind_dir, start_wind_speed = timeline.wind_for_time(start_time)
	initial_particles = [
		SailboatState(
			(random.gauss(start[0], 0.001), random.gauss(start[1], 0.001)),
			(0.0, 0.0),
			start_wind_dir + random.gauss(0, 5),
			max(1.0, start_wind_speed + random.gauss(0, 1)),
			start_time + i * timeline.time_step
		)
		for i in range(200)
	]
	problem = SailboatProblem(Particles(initial_particles), start, current_waypoint, timeline, model_path=model_path)

	path_history = [problem.env.state.position]
	total_reward = 0
	wind_history = [problem.env.state.wind_direction]

	print("🚀 Using DIRECT neural network policy (weather-aware)")
	print(f"   Max steps: {max_steps}")

	for i in range(max_steps):
		if haversine_distance(problem.env.state.position, current_waypoint) < 5.0:
			waypoint_index += 1
			if waypoint_index >= len(mission_waypoints):
				print(f"🎉 Final Destination Reached in {i + 1} steps! Total Reward: {total_reward:.2f} 🎉")
				break
			current_waypoint = mission_waypoints[waypoint_index]
			print(f"✅ Waypoint reached! New target: {current_waypoint}")
			problem.agent.reward_model.destination = current_waypoint
			problem.agent.policy_model.destination = current_waypoint

		action = problem.agent.policy_model.get_best_action(problem.env.state)

		if i % 10 == 0:
			dist_km = haversine_distance(problem.env.state.position, current_waypoint)
			print(f"Step {i}: Neural net chose heading {action.heading}° | Distance to waypoint: {dist_km:.1f} km")

		reward = problem.env.state_transition(action, execute=True)
		total_reward += reward
		new_true_state = problem.env.state
		wind_history.append(new_true_state.wind_direction)

		real_observation = problem.agent.observation_model.sample(new_true_state, action)
		old_particles = problem.agent.belief.particles
		predicted_particles = [problem.agent.transition_model.sample(p, action) for p in old_particles]
		weights = [problem.agent.observation_model.probability(real_observation, p, action) for p in predicted_particles]
		if sum(weights) == 0:
			weights = [1.0] * len(weights)
		new_particles = random.choices(predicted_particles, weights=weights, k=len(old_particles))
		problem.agent.set_belief(Particles(new_particles), prior=True)
		path_history.append(new_true_state.position)

		if visualize:
			frame_save_path = os.path.join(FRAMES_DIR, f"frame_{i:04d}.png")
			visualize_grid(
				new_true_state,
				path_history,
				wind_history=wind_history,
				weather_timeline=timeline,
				step_num=i + 1,
				action=str(action),
				start=start,
				final_destination=final_destination,
				mission_waypoints=mission_waypoints,
				current_waypoint=current_waypoint,
				belief=problem.agent.belief,
				buffer_manager=buffer_manager,
				buffer_viz_mask=buffer_viz_mask,
				save_path=frame_save_path,
				display_plot=False,
			)
	else:
		print(f"Simulation ended after {max_steps} steps. Destination not reached. Total Reward: {total_reward:.2f}")

	if visualize:
		frame_files = sorted(glob.glob(os.path.join(FRAMES_DIR, '*.png')),
							 key=lambda f: int(re.search(r'(\d+)', f).group()))
		if frame_files:
			frame = cv2.imread(frame_files[0])
			height, width, _ = frame.shape
			video_output_path = os.path.join(DRIVE_OUTPUT_DIR, 'simulation_video_weather.mp4')
			video = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
			for frame_file in frame_files:
				video.write(cv2.imread(frame_file))
			video.release()
			print(f"\n📹 Simulation video saved to '{video_output_path}' 📹")
			for frame_file in frame_files:
				try:
					os.remove(frame_file)
				except Exception:
					pass


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Run sailboat simulation with neural network policy and real weather data.")
	parser.add_argument("--model", type=str, default="models/action_headings.pt",
						help="Path to model checkpoint (default: models/action_headings.pt)")
	parser.add_argument("--max_steps", type=int, default=100,
						help="Maximum simulation steps (default: 100)")
	parser.add_argument("--weather_lat", type=float, default=25.5, help="Latitude for weather fetch")
	parser.add_argument("--weather_lon", type=float, default=-77.0, help="Longitude for weather fetch")
	parser.add_argument("--weather_start", type=str, default="2023-01-01", help="Start date for weather data (YYYY-MM-DD)")
	parser.add_argument("--weather_end", type=str, default="2023-12-31", help="End date for weather data (YYYY-MM-DD)")
	args = parser.parse_args()

	if gebco_data is None:
		print("\nCannot start simulation because GEBCO data failed to load.")
	else:
		print("=" * 54 + "\nSTARTING WEATHER-AWARE SIMULATION\n" + "=" * 54)
		print(f"Using model: {args.model}")
		run_one_simulation(
			visualize=True,
			model_path=args.model,
			max_steps=args.max_steps,
			weather_lat=args.weather_lat,
			weather_lon=args.weather_lon,
			weather_start=args.weather_start,
			weather_end=args.weather_end,
		)

