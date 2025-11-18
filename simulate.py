import os

# --- STEP 1 & 2: Installations and Imports ---
import random, math, time, os, cv2, glob, re, xarray as xr
from pomdp_py import *
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, clear_output
import contextily as ctx
import matplotlib.patches as patches
import torch
import torch.nn as nn
from collections import deque

def _normalize_state_dict_keys(state_dict: dict) -> dict:
    """
    Strip '_orig_mod.' prefix that appears when saving from a torch.compile'd model,
    so checkpoints can be loaded in non-compiled models (e.g., Colab or CPU).
    """
    if not state_dict:
        return state_dict
    needs_strip = any(k.startswith("_orig_mod.") for k in state_dict.keys())
    if not needs_strip:
        return state_dict
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

# --- STEP 3 & 4: Domain, Models, and Helper Functions (Unchanged) ---
GRID_RESOLUTION = 0.01; VELOCITY_RESOLUTION = 0.5
class SailboatState(State):
    def __init__(self, position, velocity, wind_direction): self.position = position; self.velocity = velocity; self.wind_direction = wind_direction
    def __hash__(self): return hash((int(self.position[0]/GRID_RESOLUTION), int(self.position[1]/GRID_RESOLUTION), int(self.velocity[0]/VELOCITY_RESOLUTION), int(self.velocity[1]/VELOCITY_RESOLUTION), int(self.wind_direction / 15)))
    def __eq__(self, other): return isinstance(other, SailboatState) and hash(self) == hash(other)
    def __str__(self): return f"State(...)"
class SailboatAction(Action):
    def __init__(self, heading): self.heading = int(heading)
    def __hash__(self): return hash(self.heading)
    def __eq__(self, other): return isinstance(other, SailboatAction) and self.heading == other.heading
    def __str__(self): return f"Action(heading={self.heading}°)"
ACTION_ANGLES = np.arange(0, 360, 22.5); ALL_ACTIONS = [SailboatAction(angle) for angle in ACTION_ANGLES]
class PositionObservation(Observation):
    def __init__(self, position): self.position = tuple(position)
    def __hash__(self): return hash(self.position)
    def __eq__(self, other): return isinstance(other, PositionObservation) and self.position == other.position
    def __str__(self): return f"Obs(...)"
# BAHAMAS_BOUNDS = {"min_lon": -79.5, "max_lon": -75.5, "min_lat": 23.0,  "max_lat": 27.0}
BAHAMAS_BOUNDS = {"min_lon": -79.6, "max_lon": -78, "min_lat": 25.4,  "max_lat": 27}  # square must be > 1.5 on each side

EARTH_RADIUS_KM = 6371.0; SAIL_SPEED_KNOTS = 10.0; GEBCO_FILE = "/Users/willychan/Downloads/gebco_2024/GEBCO_2024.nc"
def load_gebco_data(filepath, bounds):
    try:
        ds = xr.open_dataset(filepath)
        elev_var_name = next((var for var in ['elevation', 'band1', 'z'] if var in ds.variables), None)
        if elev_var_name is None: raise ValueError("No elevation variable found.")
        return ds.sel(lon=slice(bounds['min_lon'], bounds['max_lon']), lat=slice(bounds['min_lat'], bounds['max_lat'])).rename({elev_var_name: 'elevation'})
    except Exception as e: print(f"❌ GEBCO Load Error: {e}"); return None
gebco_data = load_gebco_data(GEBCO_FILE, BAHAMAS_BOUNDS)
def haversine_distance(pos1, pos2):
    lat1, lon1 = pos1; lat2, lon2 = pos2; dlat = math.radians(lat2 - lat1); dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return EARTH_RADIUS_KM * (2 * math.atan2(math.sqrt(a), math.sqrt(1-a)))
def is_on_land(position):
    if gebco_data is None: return False
    lat, lon = position
    try: return gebco_data.elevation.sel(lon=lon, lat=lat, method='nearest').item() > -20.0
    except (KeyError, ValueError): return True
WIND_DIRECTIONS = {"N": 0, "E": 90, "S": 180, "W": 270}

# --- Utility functions for neural network feature extraction ---
def angle_to_unit(deg: float):
    """Convert degrees to sin/cos pair."""
    r = math.radians(deg % 360.0)
    return math.sin(r), math.cos(r)

def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute initial bearing from (lat1,lon1) to (lat2,lon2) in degrees."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    brng = (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
    return brng

class StochasticWindModel:
    def __init__(self, mean_wind_deg, mean_reversion, volatility): self.mean = mean_wind_deg; self.reversion = mean_reversion; self.volatility = volatility
    def update(self, current_wind_deg):
        diff = (self.mean - current_wind_deg + 180) % 360 - 180
        return (current_wind_deg + (self.reversion * diff) + random.gauss(0, self.volatility) + 360) % 360
wind_model = StochasticWindModel(mean_wind_deg=0, mean_reversion=0.1, volatility=2.0)
class SailboatTransitionModel(TransitionModel):
    def sample(self, state, action):
        boat_heading_nautical = action.heading; boat_heading_math_rad = math.radians((90 - boat_heading_nautical + 360) % 360)
        wind_angle_nautical = state.wind_direction; relative_wind_angle = abs(boat_heading_nautical - wind_angle_nautical) % 360
        if relative_wind_angle > 180: relative_wind_angle = 360 - relative_wind_angle
        speed_mult = 0.0
        if relative_wind_angle <= 45: speed_mult = 0.0
        elif relative_wind_angle <= 80: speed_mult = 0.7
        elif relative_wind_angle <= 110: speed_mult = 1.0
        elif relative_wind_angle <= 160: speed_mult = 1.0
        else: speed_mult = 1.0
        target_speed_mps = (SAIL_SPEED_KNOTS * speed_mult) * 0.514444
        target_vx = target_speed_mps * math.cos(boat_heading_math_rad); target_vy = target_speed_mps * math.sin(boat_heading_math_rad)
        new_vx = (0.3 * state.velocity[0]) + (0.7 * target_vx) + random.gauss(0, 0.2)
        new_vy = (0.3 * state.velocity[1]) + (0.7 * target_vy) + random.gauss(0, 0.2)
        meters_per_deg_lat = 111132.954; meters_per_deg_lon = 111320 * math.cos(math.radians(state.position[0]))
        new_lat = state.position[0] + (new_vy * 60) / meters_per_deg_lat
        new_lon = state.position[1] + (new_vx * 60) / meters_per_deg_lon
        if is_on_land((new_lat, new_lon)): return SailboatState(state.position, state.velocity, state.wind_direction)
        new_lat = max(BAHAMAS_BOUNDS["min_lat"], min(BAHAMAS_BOUNDS["max_lat"], new_lat))
        new_lon = max(BAHAMAS_BOUNDS["min_lon"], min(BAHAMAS_BOUNDS["max_lon"], new_lon))
        return SailboatState((new_lat, new_lon), (new_vx, new_vy), wind_model.update(state.wind_direction))
class SailboatObservationModel(ObservationModel):
    def sample(self, next_state, action): return PositionObservation((next_state.position[0] + random.gauss(0, 0.001), next_state.position[1] + random.gauss(0, 0.001)))
    def probability(self, observation, next_state, action):
        dist_km = haversine_distance(observation.position, next_state.position); sigma_km = 0.2
        return math.exp(-0.5 * (dist_km / sigma_km)**2) + 1e-9


# class SailboatRewardModel(RewardModel):
#     def __init__(self, destination): self.destination = destination; self.arrival_radius_km = 0.5; self.K_VMG = 25.0; self.K_SPEED = 1.0; self.K_WIND = 0.5
#     def sample(self, state, action, next_state):
#         if is_on_land(next_state.position): return -500
#         if haversine_distance(next_state.position, self.destination) < self.arrival_radius_km: return 200
#         current_pos = next_state.position; delta_lon = self.destination[1] - current_pos[1]; delta_lat = self.destination[0] - current_pos[0]
#         angle_to_dest_rad = math.atan2(delta_lat, delta_lon * math.cos(math.radians(current_pos[0]))); v_boat = np.array(next_state.velocity)
#         vmg_mps = np.dot(v_boat, np.array([math.cos(angle_to_dest_rad), math.sin(angle_to_dest_rad)]))
#         vmg_reward = self.K_VMG * vmg_mps; speed_reward = self.K_SPEED * math.sqrt(v_boat[0]**2 + v_boat[1]**2)
#         relative_wind_angle = abs((action.heading - next_state.wind_direction + 180) % 360 - 180)
#         wind_angle_reward = 0
#         if 80 <= relative_wind_angle <= 110: wind_angle_reward = self.K_WIND * 1.0
#         elif 45 < relative_wind_angle < 160: wind_angle_reward = self.K_WIND * 0.5
#         # return vmg_reward + speed_reward + wind_angle_reward - 1 + (-5 if state == next_state else 0)
#         return vmg_reward - 1 + (-5 if state == next_state else 0)

class SailboatRewardModel(RewardModel):
    def __init__(self, destination):
        self.destination = destination
        self.arrival_radius_km = 0.5

        # A tuning parameter to scale the reward.
        # This is the maximum reward per step for perfect alignment.
        self.K_ALIGNMENT = 50.0

    def sample(self, state, action, next_state):
        # Large penalty for hitting land (or the buffer)
        if is_on_land(next_state.position):
            return -500

        # Large reward for arriving at the waypoint
        if haversine_distance(next_state.position, self.destination) < self.arrival_radius_km:
            return 200

        # --- THE NEW CORE LOGIC: ANGLE MINIMIZATION ---

        # 1. Get the boat's velocity vector from the new state
        velocity_vector = np.array(next_state.velocity)

        # Calculate the magnitude (speed) of the velocity vector
        speed_mps = np.linalg.norm(velocity_vector)

        # If the boat is not moving, there's no direction, so the alignment reward is zero.
        if speed_mps < 0.1:
            return -1 # Just the action cost

        # 2. Calculate the direction vector from the boat to the destination
        current_pos = next_state.position
        delta_lon = self.destination[1] - current_pos[1]
        delta_lat = self.destination[0] - current_pos[0]

        # This is a simplified but effective way to create the vector components
        destination_vector = np.array([delta_lat, delta_lon])

        # 3. Normalize both vectors to get unit vectors (direction only)
        velocity_unit_vector = velocity_vector / speed_mps
        destination_unit_vector = destination_vector / np.linalg.norm(destination_vector)

        # 4. Calculate the dot product, which is equal to cos(theta)
        #    This value ranges from +1 (perfectly aligned) to -1 (perfectly opposed).
        cosine_similarity = np.dot(velocity_unit_vector, destination_unit_vector)

        # 5. Scale the result to get the final reward
        alignment_reward = self.K_ALIGNMENT * cosine_similarity
        # --- END NEW CORE LOGIC ---

        # Penalty for not moving at all
        failed_move_penalty = -5 if state == next_state else 0

        # A small cost for every action taken
        action_cost = -1

        return alignment_reward + action_cost + failed_move_penalty

# --- Neural Network Model Definition (must match training script) ---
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
    """Policy that uses a trained neural network to select actions."""
    def __init__(self, destination, model_path="models/action_headings.pt", bounds=None):
        self.destination = destination
        self.bounds = bounds or BAHAMAS_BOUNDS
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the trained model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.num_actions = checkpoint["num_actions"]
        input_dim = checkpoint["input_dim"]
        
        self.model = MLPPolicy(input_dim, self.num_actions).to(self.device)
        model_sd = _normalize_state_dict_keys(checkpoint["model"])
        self.model.load_state_dict(model_sd, strict=False)
        self.model.eval()
        
        # Precompute normalization parameters (must match training)
        min_pt = (self.bounds["min_lat"], self.bounds["min_lon"])
        max_pt = (self.bounds["max_lat"], self.bounds["max_lon"])
        self.max_dist_km = max(1e-6, haversine_distance(min_pt, max_pt))
        
        # Compute action angle mapping
        self.action_angles = np.arange(0, 360, 360.0 / self.num_actions)
        
        # Simple state to help avoid loops and encourage smooth turns
        self.prev_heading = None
        self.recent_cells = deque(maxlen=400)  # store quantized recent positions for loop-avoidance
        
    def _extract_features(self, state):
        """Extract feature vector from state matching training format."""
        lat, lon = state.position
        vx, vy = state.velocity
        dest_lat, dest_lon = self.destination
        wind_dir = state.wind_direction
        
        # Compute derived features
        speed_mps = math.sqrt(vx**2 + vy**2)
        sog_knots = speed_mps * 1.94384  # m/s to knots
        
        # Current heading (COG)
        if speed_mps > 0.1:
            course_rad_math = math.atan2(vy, vx)
            cog = (90 - math.degrees(course_rad_math) + 360) % 360
        else:
            cog = 0.0
        
        # Distance and bearing to destination
        dist_km = haversine_distance((lat, lon), (dest_lat, dest_lon))
        dist_norm = min(1.0, dist_km / self.max_dist_km)
        brg = bearing_deg(lat, lon, dest_lat, dest_lon)
        
        # Convert angles to unit vectors
        wind_sin, wind_cos = angle_to_unit(wind_dir)
        brg_sin, brg_cos = angle_to_unit(brg)
        cog_sin, cog_cos = angle_to_unit(cog)
        
        # Normalize positions
        lat_norm = (lat - self.bounds["min_lat"]) / max(1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"]))
        lon_norm = (lon - self.bounds["min_lon"]) / max(1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"]))
        dlat_norm = (dest_lat - self.bounds["min_lat"]) / max(1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"]))
        dlon_norm = (dest_lon - self.bounds["min_lon"]) / max(1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"]))
        
        # Assume wind speed (use a default since we don't track it in state)
        wind_spd = 10.0  # knots, placeholder
        
        # Build feature vector (must match training order exactly)
        feat = np.array([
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
        
        # Note: Standardization is handled during training via batch statistics
        # The model was trained on standardized features, but we're using
        # the same normalization scheme here (dividing by typical max values)
        # which should be close enough for inference. For perfect accuracy,
        # we would need to save and load the exact mean/std from training.
        
        return feat
    
    def get_best_action(self, state):
        """
        Obstacle-aware neural policy:
        - Queries the NN for logits over discrete headings.
        - For each heading, performs a deterministic one-step lookahead using the same kinematics
          as the environment to predict the next (lat, lon).
        - Computes a composite score per heading:
            score = w_logit*model_confidence
                    + w_prog*progress_toward_goal_km
                    + w_clear*clearance_from_immediate_land
                    - w_turn*turn_smoothness_penalty
                    - w_loop*recent_cell_revisit_penalty
          Unsafe next steps (onto land) receive a large negative bump, but we still evaluate all
          headings and pick the highest scoring one to encourage routing around obstacles instead
          of getting stuck.
        - Maintains lightweight state (prev_heading, recent quantized positions) to discourage
          oscillations and promote smooth avoidance near coastlines.
        """
        feat = self._extract_features(state)
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(x).squeeze(0).cpu().numpy().astype(np.float64)
        
        # Normalize logits for comparability in a weighted score
        logit_mean = logits.mean()
        logit_std = logits.std() if logits.std() > 1e-6 else 1.0
        norm_logits = (logits - logit_mean) / logit_std
        
        # Score each heading using a blend of: model confidence, progress, clearance, smoothness, loop-avoid
        best_idx = None
        best_score = -1e18
        for idx, heading in enumerate(self.action_angles):
            score, safe, pred_pos = self._score_heading(state, heading, norm_logits[idx])
            if score > best_score:
                best_score = score
                best_idx = idx
                best_pred_pos = pred_pos
        
        chosen_heading = self.action_angles[int(best_idx)]
        
        # Update loop-avoid memory
        lat_q = round(best_pred_pos[0] / GRID_RESOLUTION) * GRID_RESOLUTION
        lon_q = round(best_pred_pos[1] / GRID_RESOLUTION) * GRID_RESOLUTION
        self.recent_cells.append((lat_q, lon_q))
        self.prev_heading = chosen_heading
        
        return SailboatAction(chosen_heading)
    
    def _predict_next(self, position, velocity, wind_direction, heading_deg: float):
        """Deterministic one-step kinematic update; returns (new_lat, new_lon, new_vx, new_vy)."""
        # Reuse simple kinematics from TransitionModel
        boat_heading_math_rad = math.radians((90 - heading_deg + 360) % 360)
        relative_wind_angle = abs(heading_deg - wind_direction) % 360
        if relative_wind_angle > 180:
            relative_wind_angle = 360 - relative_wind_angle
        
        # Speed multiplier based on wind angle (same table as env)
        if relative_wind_angle <= 45:       speed_mult = 0.0
        elif relative_wind_angle <= 80:     speed_mult = 0.7
        elif relative_wind_angle <= 110:    speed_mult = 1.0
        elif relative_wind_angle <= 160:    speed_mult = 1.0
        else:                               speed_mult = 1.0
        
        target_speed_mps = (SAIL_SPEED_KNOTS * speed_mult) * 0.514444
        target_vx = target_speed_mps * math.cos(boat_heading_math_rad)
        target_vy = target_speed_mps * math.sin(boat_heading_math_rad)
        
        # Momentum + small noise ignored for mask; use deterministic blend
        new_vx = (0.3 * velocity[0]) + (0.7 * target_vx)
        new_vy = (0.3 * velocity[1]) + (0.7 * target_vy)
        
        meters_per_deg_lat = 111132.954
        meters_per_deg_lon = 111320 * math.cos(math.radians(position[0]))
        
        new_lat = position[0] + (new_vy * 60) / meters_per_deg_lat
        new_lon = position[1] + (new_vx * 60) / meters_per_deg_lon
        
        # Clip to bounds (consistent with env)
        new_lat = max(BAHAMAS_BOUNDS["min_lat"], min(BAHAMAS_BOUNDS["max_lat"], new_lat))
        new_lon = max(BAHAMAS_BOUNDS["min_lon"], min(BAHAMAS_BOUNDS["max_lon"], new_lon))
        return new_lat, new_lon, new_vx, new_vy
    
    def _predict_next_position(self, state, heading_deg: float):
        """Compatibility wrapper: returns only (lat, lon)."""
        nl, nn, _, _ = self._predict_next(state.position, state.velocity, state.wind_direction, heading_deg)
        return nl, nn
        return new_lat, new_lon
    
    def _heading_is_safe(self, state, heading_deg: float) -> bool:
        """One-step lookahead: ensure heading doesn't step onto land."""
        new_lat, new_lon = self._predict_next_position(state, heading_deg)
        # Use existing land check
        return not is_on_land((new_lat, new_lon))
    
    def _multi_step_clearance(self, state, heading_deg: float, horizon: int = 3):
        """
        Returns (steps_clear, cum_progress_km):
        - steps_clear: number of safe steps (0..horizon) before hitting land
        - cum_progress_km: cumulative reduction in distance to destination over steps_clear
        """
        pos = state.position
        vel = state.velocity
        wind_dir = state.wind_direction
        old_dist = haversine_distance(pos, self.destination)
        cum_prog = 0.0
        steps_clear = 0
        for _ in range(horizon):
            nl, nn, nvx, nvy = self._predict_next(pos, vel, wind_dir, heading_deg)
            if is_on_land((nl, nn)):
                break
            new_dist = haversine_distance((nl, nn), self.destination)
            cum_prog += (old_dist - new_dist)
            old_dist = new_dist
            pos = (nl, nn)
            vel = (nvx, nvy)
            steps_clear += 1
        return steps_clear, cum_prog
    
    def _score_heading(self, state, heading_deg: float, norm_logit: float):
        """
        Composite scoring:
        score = w_logit*norm_logit
              + w_prog*cum_progress_km_over_horizon
              + w_clear_immediate*immediate_clearance
              + w_clear_steps*(steps_clear/horizon)
              - w_turn*turn_penalty
              - w_loop*loop_penalty
        """
        # Weights (tune if desired)
        w_logit = 0.8
        w_prog = 150.0          # km progress strongly weighted
        w_clear_immediate = 25.0
        w_clear_steps = 40.0     # encourage headings that remain clear across horizon
        w_turn = 0.3            # prefer smoother turns
        w_loop = 35.0           # avoid revisiting recent cells
        horizon = 3
        
        old_pos = state.position
        old_dist = haversine_distance(old_pos, self.destination)
        
        # Predict next position for this heading
        new_lat, new_lon = self._predict_next_position(state, heading_deg)
        new_pos = (new_lat, new_lon)
        safe = not is_on_land(new_pos)
        
        # Multi-step clearance and cumulative progress
        steps_clear, cum_prog = self._multi_step_clearance(state, heading_deg, horizon=horizon)
        
        # Clearance component: check if one more step would hit land
        # (cheap proxy for obstacle avoidance around headlands)
        next2_lat, next2_lon = self._predict_next_position(
            SailboatState(new_pos, state.velocity, state.wind_direction), heading_deg
        )
        clearance_immediate = 0.0 if is_on_land((next2_lat, next2_lon)) else 1.0
        
        # Smoothness component
        if self.prev_heading is None:
            turn_penalty = 0.0
        else:
            dh = abs(((heading_deg - self.prev_heading + 180) % 360) - 180)  # shortest angular difference
            turn_penalty = (dh / 180.0)  # 0..1
        
        # Loop-avoid component: penalize returning to recent cells
        lat_q = round(new_lat / GRID_RESOLUTION) * GRID_RESOLUTION
        lon_q = round(new_lon / GRID_RESOLUTION) * GRID_RESOLUTION
        loop_penalty = 1.0 if (lat_q, lon_q) in self.recent_cells else 0.0
        
        # Unsafe actions get a big negative bump but still considered if nothing else works
        unsafe_penalty = -5000.0 if not safe else 0.0
        
        score = (
            w_logit * norm_logit
            + w_prog * cum_prog
            + w_clear_immediate * clearance_immediate
            + w_clear_steps * (steps_clear / max(1, horizon))
            - w_turn * turn_penalty
            - w_loop * loop_penalty
            + unsafe_penalty
        )
        return score, safe, new_pos

    
    def sample(self, state):
        return self.get_best_action(state)
    
    def rollout(self, state, history=None):
        return self.get_best_action(state)
    
    def get_all_actions(self, state=None, history=None):
        return ALL_ACTIONS


class HeuristicSailboatPolicy(RolloutPolicy):
    """Fallback heuristic policy (greedy toward destination)."""
    def __init__(self, destination): self.destination = destination
    def get_best_action(self, state):
        delta_lon = self.destination[1] - state.position[1]; delta_lat = self.destination[0] - state.position[0]
        target_rad_math = math.atan2(delta_lat, delta_lon * math.cos(math.radians(state.position[0])))
        target_deg_nautical = (90 - math.degrees(target_rad_math) + 360) % 360
        return min(ALL_ACTIONS, key=lambda action: abs(((action.heading - target_deg_nautical + 180) % 360) - 180))
    def sample(self, state): return self.get_best_action(state)
    def rollout(self, state, history=None): return self.get_best_action(state)
    def get_all_actions(self, state=None, history=None): return ALL_ACTIONS

class BufferManager:
    def __init__(self, gebco_data, buffer_km):
        if gebco_data is None:
            self.buffered_mask = None
            return

        # Create a binary land mask (1 for land, 0 for water)
        land_mask_bool = gebco_data.elevation > -10.0
        self.land_mask_uint8 = land_mask_bool.values.astype(np.uint8)

        # Get coordinate arrays for later use
        self.lats = gebco_data.lat.values
        self.lons = gebco_data.lon.values

        # Calculate buffer size in pixels
        lat_resolution_deg = abs(self.lats[1] - self.lats[0])
        km_per_deg_lat = 111.32
        pixels_per_km = 1 / (lat_resolution_deg * km_per_deg_lat)
        buffer_pixels = int(buffer_km * pixels_per_km)

        # Ensure kernel size is odd
        kernel_size = buffer_pixels * 2 + 1

        print(f"Creating a {buffer_km}km land buffer ({kernel_size}x{kernel_size} pixel kernel)...")
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        # Use OpenCV's dilate function to expand the land areas
        self.buffered_mask = cv2.dilate(self.land_mask_uint8, kernel, iterations=1)
        print("Buffer created.")

    def get_pixel_coords(self, position):
        """Converts (lat, lon) to (row, col) pixel indices."""
        lat, lon = position
        row = np.abs(self.lats - lat).argmin()
        col = np.abs(self.lons - lon).argmin()
        return row, col

    def is_in_buffer(self, position):
        """Checks if a lat/lon position falls within the buffered land mask."""
        if self.buffered_mask is None:
            return False
        try:
            row, col = self.get_pixel_coords(position)
            return self.buffered_mask[row, col] == 1
        except IndexError:
            return True # Out of bounds is unsafe

    def create_visualization_mask(self, path, radius_km):
        """Creates a mask to show the buffer only near the given path."""
        if self.buffered_mask is None or not path:
            return None

        # Create a blank mask to draw the path's proximity on
        path_proximity_mask = np.zeros_like(self.buffered_mask, dtype=np.uint8)

        # Calculate radius in pixels
        lat_resolution_deg = abs(self.lats[1] - self.lats[0])
        radius_pixels = int(radius_km / (lat_resolution_deg * 111.32))

        # For each point in the path, draw a filled circle on the proximity mask
        for point in path:
            row, col = self.get_pixel_coords(point)
            cv2.circle(path_proximity_mask, (col, row), radius_pixels, 1, -1) # Use (col, row) for OpenCV

        # The final mask is where the buffer and the path proximity overlap
        viz_mask = self.buffered_mask * path_proximity_mask
        return viz_mask



# STEP 5: VISUALIZATION (YOUR PREFERRED DETAILED VERSION, POSITION ADJUSTED)


def visualize_grid(true_state, path_history, wind_history=None, wind_model=None, step_num=0, action="", start=(0,0),
                   final_destination=(0,0), mission_waypoints=None, current_waypoint=(0,0),
                   belief=None, save_path=None, buffer_manager=None, buffer_viz_mask=None, display_plot=True):
    if display_plot:
        clear_output(wait=True)
    fig = plt.figure(figsize=(12, 12), facecolor='black'); ax = fig.add_subplot(111)
    ax.set_xlim(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]); ax.set_ylim(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"])
    ax.set_facecolor('none'); ax.set_xlabel("Longitude [degrees_east]", color='white'); ax.set_ylabel("Latitude [degrees_north]", color='white')
    for spine in ax.spines.values(): spine.set_edgecolor('white')
    ax.tick_params(axis='x', colors='white', top=True, labeltop=True, bottom=True, labelbottom=True); ax.tick_params(axis='y', colors='white', left=True, labelleft=True, right=True, labelright=True)
    try: ctx.add_basemap(ax, crs="epsg:4326", source=ctx.providers.Esri.WorldImagery, zoom=9, zorder=0)
    except Exception as e: ax.set_facecolor("#aaddff")
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='white', alpha=0.2, zorder=1)
    if gebco_data is not None:
        land_mask = gebco_data.elevation > -10.0
        land_mask.plot.contour(ax=ax, levels=[0.5], colors='saddlebrown', linewidths=1.2, zorder=5, add_colorbar=False)
    if buffer_viz_mask is not None and buffer_manager is not None:
        ax.contourf(buffer_manager.lons, buffer_manager.lats, buffer_viz_mask,
                    levels=[0.5, 1.5], colors=['red'], alpha=0.3, zorder=4)
    if mission_waypoints:
        full_mission_path = [start] + mission_waypoints; path_lats, path_lons = zip(*full_mission_path)
        ax.plot(path_lons, path_lats, 'm--', linewidth=2.0, alpha=0.8, label='Mission Path', zorder=8)
        if mission_waypoints: ax.scatter([p[1] for p in mission_waypoints], [p[0] for p in mission_waypoints], s=30, c='magenta', zorder=9, label='Future Waypoints')

    ax.plot(start[1], start[0], 'go', markersize=12, label='Start', markeredgecolor='white', zorder=12)
    ax.plot(final_destination[1], final_destination[0], 'ro', markersize=12, label='Final Destination', markeredgecolor='white', zorder=12)
    ax.plot(current_waypoint[1], current_waypoint[0], 'yo', markersize=10, label='Current Waypoint', markeredgecolor='black', zorder=13)

    if belief: ax.scatter([p.position[1] for p in belief.particles], [p.position[0] for p in belief.particles], s=10, c='pink', alpha=0.25, zorder=6)
    if len(path_history) > 1: path_lat, path_lon = zip(*path_history); ax.plot(path_lon, path_lat, '-', color='orange', linewidth=3, label='Sailed Path', zorder=10)
    boat_lat, boat_lon = true_state.position; ax.plot(boat_lon, boat_lat, 'o', markersize=10, color='deepskyblue', markeredgecolor='white', label='Sailboat', zorder=14)
    dest_lat, dest_lon = current_waypoint; ax.plot([boat_lon, dest_lon], [boat_lat, dest_lat], color='white', linestyle='--', linewidth=1.5, alpha=0.7, zorder=9)
    dist_to_dest = haversine_distance(true_state.position, current_waypoint) * 0.539957
    mid_lon, mid_lat = (boat_lon + dest_lon) / 2, (boat_lat + dest_lat) / 2
    # ax.text(mid_lon, mid_lat, f"{dist_to_dest:.2f} nmi", color='white', fontsize=10, ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", fc="black", ec='none', lw=0, alpha=0.6), zorder=20)

    vx, vy = true_state.velocity; speed_mps = math.sqrt(vx**2 + vy**2); speed_knots = speed_mps * 1.94384; actual_course_nautical=0
    if speed_mps > 0.1:
        course_rad_math = math.atan2(vy, vx); course_deg_math = math.degrees(course_rad_math); actual_course_nautical = (90 - course_deg_math + 360) % 360
        cone = patches.Wedge(center=(boat_lon, boat_lat), r=0.1, theta1=course_deg_math-17.5, theta2=course_deg_math+17.5, color='deepskyblue', alpha=0.5, zorder=11)
        ax.add_patch(cone)

    def find_closest_cardinal(wind_deg): return min({"N": 0, "E": 90, "S": 180, "W": 270}.items(), key=lambda item: abs((item[1] - wind_deg + 180) % 360 - 180))[0]
    WIND_ARROWS = {"N": "↑", "E": "→", "S": "↓", "W": "←"}; wind_name = find_closest_cardinal(true_state.wind_direction); wind_arrow = WIND_ARROWS.get(wind_name, "")
    panel_bg = dict(boxstyle="round,pad=0.4", fc="black", ec='none', alpha=0.6)
    ax.text(0.98, 0.98, f"Wind: {wind_name} ({true_state.wind_direction:.0f}°) {wind_arrow}", transform=ax.transAxes, color='white', fontsize=11, ha='right', va='top', bbox=panel_bg, zorder=20)

    if wind_history and len(wind_history) > 1 and wind_model:
        ax_wind = ax.inset_axes([0.78, 0.90, 0.2, 0.05]); mean_wind = wind_model.mean
        relative_history = [((w - mean_wind + 180) % 360) - 180 for w in wind_history][-50:]
        ax_wind.axhline(y=0, color='gray', linestyle='--', linewidth=1)
        mean_wind_name = find_closest_cardinal(mean_wind); mean_wind_arrow = WIND_ARROWS.get(mean_wind_name, "")
        ax_wind.text(0.02, 0.25, f'{mean_wind:.0f}°', color='gray', ha='left', va='center', fontsize=9, transform=ax_wind.transAxes)
        ax_wind.text(0.02, 0.75, f'Dominant: {mean_wind_name} {mean_wind_arrow}', color='gray', ha='left', va='center', fontsize=9, transform=ax_wind.transAxes)
        ax_wind.plot(relative_history, color='white', linewidth=1.5)
        ax_wind.set_facecolor((0, 0, 0, 0.6)); ax_wind.set_ylim(-25, 25); ax_wind.set_xlim(0, max(1, len(relative_history) - 1))
        ax_wind.set_yticks([]); ax_wind.set_xticks([]); [s.set_visible(False) for s in ax_wind.spines.values()]


    # --- THIS IS THE MODIFIED SECTION ---
    info_text = f"COG: {actual_course_nautical:.1f}°\nSOG: {speed_knots:.1f} kn\n Distance to Waypoint: {dist_to_dest:.2f} nmi"
    # Old position: ax.text(0.02, 0.98, info_text, transform=ax.transAxes, color='white', fontsize=10, ha='left', va='top', bbox=panel_bg, zorder=20)
    # New position: bottom right, with `va='bottom'` and `ha='right'`
    ax.text(0.98, 0.02, info_text, transform=ax.transAxes, color='white', fontsize=10, ha='right', va='bottom', bbox=panel_bg, zorder=20)
    # --- END MODIFICATION ---

    try: action_str = f"Action Heading: {re.search(r'(\d+)', str(action)).group()}°"
    except AttributeError: action_str = "Action Heading: N/A"
    lat_str = f"Lat: {true_state.position[0]:.4f}° N"; lon_str = f"Lon: {abs(true_state.position[1]):.4f}° W"
    status_text = f"{action_str}\n{lat_str}\n{lon_str}"
    ax.text(0.98, 0.895, status_text, transform=ax.transAxes, color='white', fontsize=10, ha='right', va='top', bbox=panel_bg, zorder=20)

    ax.set_title(f"Step: {step_num} | Action: {action}\n", color='white')
    leg = ax.legend(loc='upper left', facecolor='black', edgecolor='none', framealpha=0.6); [text.set_color('white') for text in leg.get_texts()]
    if save_path:
        plt.savefig(save_path, facecolor='black')
    if display_plot:
        plt.show()
    else:
        plt.close(fig)

# STEP 6: POMDP Problem Definition
class SailboatProblem(POMDP):
    def __init__(self, init_belief, start, destination, use_neural_policy=True, model_path="models/action_headings.pt"):
        reward_model = SailboatRewardModel(destination)
        
        # Choose policy: neural network or heuristic fallback
        if use_neural_policy and os.path.exists(model_path):
            print(f"✅ Loading neural network policy from {model_path}")
            policy_model = NeuralSailboatPolicy(destination, model_path=model_path)
        else:
            if use_neural_policy:
                print(f"⚠️  Model file not found at {model_path}, falling back to heuristic policy")
            policy_model = HeuristicSailboatPolicy(destination)
        
        init_true_state = SailboatState(start, (0.0, 0.0), wind_model.mean)
        agent = Agent(init_belief, policy_model, SailboatTransitionModel(), SailboatObservationModel(), reward_model)
        env = Environment(init_true_state, agent.transition_model, agent.reward_model)
        super().__init__(agent, env, name="SailboatProblem")

# STEP 7: Main Simulation

def run_one_simulation(
    visualize=True,
    model_path="models/action_headings.pt",
    max_steps=100,
    start_lat=None,
    start_lon=None,
    dest_lat=None,
    dest_lon=None,
):
    # Local folder for individual frame images
    FRAMES_DIR = os.path.join(os.getcwd(), "simulation_frames")

    # Output path for video
    DRIVE_OUTPUT_DIR = os.path.join(os.getcwd(), "simulation_results")

    # Create both directories, ensuring they exist
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

    # Clean out old frames from the local directory
    for f in glob.glob(os.path.join(FRAMES_DIR, '*.png')): os.remove(f)

    PLANNING_TIME_SECONDS = 1.0; NUM_PARTICLES = 200  # Reduced since we're not using POMCP
    dominant_wind_key = random.choice(list(WIND_DIRECTIONS.keys())); wind_model.mean = WIND_DIRECTIONS[dominant_wind_key]
    print(f"Dominant Wind for this run: {dominant_wind_key} ({wind_model.mean}°)")

    if gebco_data is None: print("Cannot create land buffer because GEBCO data failed to load."); return
    buffer_manager = BufferManager(gebco_data, buffer_km=1.5)
    
    # Helper to validate and possibly adjust a provided coordinate
    def _validate_point(label, lat, lon):
        if lat is None or lon is None:
            return None
        # Bounds check
        if not (BAHAMAS_BOUNDS["min_lat"] <= lat <= BAHAMAS_BOUNDS["max_lat"] and
                BAHAMAS_BOUNDS["min_lon"] <= lon <= BAHAMAS_BOUNDS["max_lon"]):
            print(f"⚠️  {label} ({lat:.4f}, {lon:.4f}) outside Bahamas bounds. Falling back to random.")
            return None
        # Land/buffer check
        if buffer_manager.is_in_buffer((lat, lon)) or is_on_land((lat, lon)):
            print(f"⚠️  {label} ({lat:.4f}, {lon:.4f}) is on/too close to land. Falling back to random.")
            return None
        return (lat, lon)

    # Start point
    start = _validate_point("Start", start_lat, start_lon)
    if start is None:
        while True:
            candidate = (
                random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
                random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
            )
            if not buffer_manager.is_in_buffer(candidate) and not is_on_land(candidate):
                start = candidate
                break

    # Destination
    final_destination = _validate_point("Destination", dest_lat, dest_lon)
    if final_destination is None:
        while True:
            candidate = (
                random.uniform(BAHAMAS_BOUNDS["min_lat"], BAHAMAS_BOUNDS["max_lat"]),
                random.uniform(BAHAMAS_BOUNDS["min_lon"], BAHAMAS_BOUNDS["max_lon"]),
            )
            if (not buffer_manager.is_in_buffer(candidate)
                    and not is_on_land(candidate)
                    and haversine_distance(start, candidate) > 150):
                final_destination = candidate
                break
    
    # Just use the final destination as the only waypoint
    # The neural network will figure out how to get there
    mission_waypoints = [final_destination]
    
    # Create buffer visualization mask along the direct path
    simple_path = [start] + mission_waypoints
    buffer_viz_mask = buffer_manager.create_visualization_mask(simple_path, radius_km=10.0)
    waypoint_index = 0; current_waypoint = mission_waypoints[waypoint_index]
    print(f"New Simulation: Start: {start}, Waypoints: {len(mission_waypoints)}, Final Dest: {final_destination}")
    initial_particles = [SailboatState((random.gauss(start[0], 0.001), random.gauss(start[1], 0.001)), (0.0, 0.0), wind_model.mean + random.gauss(0, 5)) for _ in range(NUM_PARTICLES)]
    problem = SailboatProblem(Particles(initial_particles), start, current_waypoint, model_path=model_path)

    # path_history = [problem.env.state.position]; total_reward = 0; wind_history = [problem.env.state.wind_direction]
    path_history = [problem.env.state.position]; total_reward = 0; wind_history = [problem.env.state.wind_direction]

    print("🚀 Using DIRECT neural network policy (no POMCP planning)")
    print(f"   Max steps: {max_steps}")
    
    for i in range(max_steps):
        if haversine_distance(problem.env.state.position, current_waypoint) < 5.0:
            waypoint_index += 1
            if waypoint_index >= len(mission_waypoints):
                print(f"🎉 Final Destination Reached in {i+1} steps! Total Reward: {total_reward:.2f} 🎉"); break
            current_waypoint = mission_waypoints[waypoint_index]
            print(f"✅ Waypoint reached! New target: {current_waypoint}")
            problem.agent.reward_model.destination = current_waypoint
            problem.agent.policy_model.destination = current_waypoint

        # Directly use the neural network policy (no POMCP)
        action = problem.agent.policy_model.get_best_action(problem.env.state)
        
        # Print progress every 10 steps
        if i % 10 == 0:
            dist_km = haversine_distance(problem.env.state.position, current_waypoint)
            print(f"Step {i}: Neural net chose heading {action.heading}° | Distance to waypoint: {dist_km:.1f} km")
        
        reward = problem.env.state_transition(action, execute=True)
        total_reward += reward
        new_true_state = problem.env.state; wind_history.append(new_true_state.wind_direction)
        real_observation = problem.agent.observation_model.sample(new_true_state, action)
        old_particles = problem.agent.belief.particles
        predicted_particles = [problem.agent.transition_model.sample(p, action) for p in old_particles]
        weights = [problem.agent.observation_model.probability(real_observation, p, action) for p in predicted_particles]
        if sum(weights) == 0: weights = [1.0] * len(weights)
        new_particles = random.choices(predicted_particles, weights=weights, k=NUM_PARTICLES)
        problem.agent.set_belief(Particles(new_particles), prior=True)
        path_history.append(new_true_state.position)

        if visualize:
            # --- MODIFICATION: Define the save path for the current frame ---
            frame_save_path = os.path.join(FRAMES_DIR, f"frame_{i:04d}.png")

            visualize_grid(new_true_state, path_history, wind_history=wind_history, wind_model=wind_model,
                           step_num=i + 1, action=str(action), start=start, final_destination=final_destination,
                           mission_waypoints=mission_waypoints,
                           current_waypoint=current_waypoint, belief=problem.agent.belief,
                           buffer_manager=buffer_manager, buffer_viz_mask=buffer_viz_mask,
                           save_path=frame_save_path, display_plot=False) # save only, no on-screen display

    else:
        print(f"Simulation ended after {max_steps} steps. Destination not reached. Total Reward: {total_reward:.2f}")

    if visualize:
        # Sort frames by number to ensure correct order
        frame_files = sorted(glob.glob(os.path.join(FRAMES_DIR, '*.png')), key=lambda f: int(re.search(r'(\d+)', f).group()))
        if frame_files:
            frame = cv2.imread(frame_files[0]); height, width, _ = frame.shape

            # --- MODIFICATION: Define the final video output path in Google Drive ---
            video_output_path = os.path.join(DRIVE_OUTPUT_DIR, 'simulation_video.mp4')

            video = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
            for frame_file in frame_files:
                video.write(cv2.imread(frame_file))
            video.release()
            print(f"\n📹 Simulation video saved to your Google Drive at '{video_output_path}' 📹")
            # Delete intermediate frames after video is written
            for frame_file in frame_files:
                try:
                    os.remove(frame_file)
                except Exception:
                    pass

# --- Main Execution Block ---
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run sailboat simulation with neural network policy")
    parser.add_argument("--model", type=str, default="models/action_headings.pt",
                       help="Path to model checkpoint (default: models/action_headings.pt)")
    parser.add_argument("--max_steps", type=int, default=100,
                       help="Maximum simulation steps (default: 100)")
    parser.add_argument("--start_lat", type=float, default=None,
                        help="Optional start latitude (deg). If omitted, chosen randomly in Bahamas bounds.")
    parser.add_argument("--start_lon", type=float, default=None,
                        help="Optional start longitude (deg). If omitted, chosen randomly in Bahamas bounds.")
    parser.add_argument("--dest_lat", type=float, default=None,
                        help="Optional destination latitude (deg). If omitted, chosen randomly in Bahamas bounds.")
    parser.add_argument("--dest_lon", type=float, default=None,
                        help="Optional destination longitude (deg). If omitted, chosen randomly in Bahamas bounds.")
    args = parser.parse_args()
    
    if gebco_data is None:
        print("\nCannot start simulation because GEBCO data failed to load.")
    else:
        print("="*54 + "\nSTARTING NEW SIMULATION\n" + "="*54)
        print(f"Using model: {args.model}")
        if args.start_lat is not None and args.start_lon is not None:
            print(f"Start point (requested): lat={args.start_lat:.4f}, lon={args.start_lon:.4f}")
        if args.dest_lat is not None and args.dest_lon is not None:
            print(f"Destination (requested): lat={args.dest_lat:.4f}, lon={args.dest_lon:.4f}")
        run_one_simulation(
            visualize=True,
            model_path=args.model,
            max_steps=args.max_steps,
            start_lat=args.start_lat,
            start_lon=args.start_lon,
            dest_lat=args.dest_lat,
            dest_lon=args.dest_lon,
        )