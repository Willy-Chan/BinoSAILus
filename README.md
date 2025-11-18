# BinoSAILus - Autonomous Sailboat Navigation with RL  

This repo contains our group's final project for Stanford CS 238: Decision Making Under Uncertainty. Our project implements an **autonomous sailboat controller** that learns from:
- **Historical AIS vessel tracks** (supervised imitation learning) [AIS Dataset Used](https://hub.marinecadastre.gov/pages/vesseltraffic?fbclid=IwZXh0bgNhZW0CMTAAYnJpZBExSHJWcUx1N2pUcU14ckxacnNydGMGYXBwX2lkEDIyMjAzOTE3ODgyMDA4OTIAAR77uLLUDV7yZ7naKB5S9wt8tHzZt6KEi-NID_fJcyJM_qJeISsrMObm_LHiEg_aem_ru-NLK8lbqtTBHe_pLA4wA)
- **A physics-based sailing environment** with bathymetry (GEBCO 2024, publically available online)
- **Deep Q-Learning fine‑tuning** using a custom reward for progress and safety

The end result is a neural policy that takes the current state (position, velocity, wind, destination) and outputs a **discrete heading** (0°, 22.5°, …, 337.5°). We also investigate other models (TODO: Olin and Ina).

---

## Training Pipeline

### Step 1 – Supervised Pretraining

1. **Extract trajectories from AIS**  
   - Input: Large AIS CSV (e.g. `DATA/AIS_2024_01_01.csv`)  
   - Output: Cleaned trajectories with lat/lon/SOG/COG/velocity/wind estimates.  
   - Script: `extract_trajectories.py`

2. **Train a goal-conditioned action classifier (behavior cloning)**  
   - Input: `DATA/trajectories_sample.json` (or a larger trajectories JSON)  
   - Model input:  
     - Normalized position `(lat, lon)`  
     - Destination `(dest_lat, dest_lon)`  
     - Velocity `(vx, vy)`  
     - Distance & bearing to destination  
     - Wind direction (and a proxy wind speed)  
   - Model output: logits / Q-values for 16 discrete headings.  
   - Loss: cross-entropy vs. discretized AIS COG (course over ground).  
   - Script: `train_actions_from_json.py`  
   - Output model: `models/action_headings.pt`

### Step 2 - RL Fine-Tuning (DQN)

3. **Fine-tune with Deep Q-Learning**  
   - Environment state:  
     - Boat position `(lat, lon)`  
     - Velocity `(vx, vy)`  
     - Wind direction  
     - Destination location  
   - Actions: 16 discrete headings (0°, 22.5°, …, 337.5°)  
   - Reward (per step):  
     - **+1000** on arrival (within 0.5 km)  
     - **−1000** on land collision  
     - **+100 × Δdistance_to_goal_km** (progress toward goal)  
     - **+50 × cos(angle)** (alignment of velocity with goal direction)  
     - **−1** time penalty, **−10** if stuck (no movement)  
   - Algorithm: DQN with experience replay and target network.  
   - Script: `finetune_dqn.py`  
   - Output model: `models/action_headings_finetuned.pt`

### Phase 3 – Simulation & Visualization

4. **Neural policy simulation (with obstacle-aware scoring)**  
   - Script: `simulate.py`  
   - Uses `GEBCO_2024.nc` to get bathymetry and land mask.  
   - Starts at a point in Bahamas water and chooses a distant water destination.  
   - At each step, the **neural policy**:  
     - Computes NN logits over headings.  
     - For each heading, performs short-horizon rollouts (up to a few steps) using the same kinematics as the environment.  
     - Scores each heading with a composite cost:  
       - **Model confidence**  
       - **Cumulative progress toward goal**  
       - **Land clearance** (multi-step)  
       - **Smoothness** (prefers smaller heading changes)  
       - **Loop-avoidance** (penalizes revisiting recent grid cells)  
       - **Huge penalty for land**  
     - Picks the best-scoring heading and executes it in the true environment.  
   - Outputs:
     - PNG frames: `simulation_frames/` (deleted after video is created)  
     - Video: `simulation_results/simulation_video.mp4`

5. **(Optional) Model-based MPC baseline**  
   - A separate script (e.g., `simulate_mpc.py`) implements a **random-shooting MPC**:  
     - Samples many random heading sequences.  
     - Rolls them forward with the deterministic dynamics and reward.  
     - Chooses the first action of the best sequence.  
   - This provides a **non-learned, model-based baseline** for comparison against the neural policy.

---

## How to Run (Essential Commands)

Assuming you’re in the project root (`sailbot/`) and using the provided virtual env `sail/`:

```bash
source sail/bin/activate
```

### 1. Extract AIS trajectories (Bahamas region)

```bash
python extract_trajectories.py \
  --input DATA/AIS_2024_01_01.csv \
  --output DATA/trajectories_sample.json \
  --top_ships 5 \
  --max_dests 10 \
  --max_points_per_segment 10
```

### 2. Train the baseline neural policy (behavior cloning)

```bash
python train_actions_from_json.py \
  --json DATA/trajectories_sample.json \
  --num_actions 16 \
  --epochs 20
```

Outputs: `models/action_headings.pt`

### 3. Fine-tune with DQN RL

```bash
python finetune_dqn.py
```

By default this:
- Loads `models/action_headings.pt`  
- Runs DQN for ~200 episodes  
- Saves `models/action_headings_finetuned.pt`  
- Optionally runs a simulation at the end (depending on script settings)

### 4. Run simulation with neural policy

```bash
# With original (imitation-only) model:
python simulate.py --model models/action_headings.pt --max_steps 150

# With fine-tuned RL model:
python simulate.py --model models/action_headings_finetuned.pt --max_steps 150
```

To fix a **specific start and destination**, pass coordinates (in degrees):

```bash
python simulate.py \
  --model models/action_headings_finetuned.pt \
  --max_steps 150 \
  --start_lat 24.5 --start_lon -78.0 \
  --dest_lat 26.0 --dest_lon -76.5
```

- If any of `start_lat`, `start_lon`, `dest_lat`, `dest_lon` are omitted or invalid (out-of-bounds / on land), the code **falls back to random** valid water points within `BAHAMAS_BOUNDS`.

---

## Results

You can see demo videos of our trained policy here:

- **Neural policy (fine‑tuned DQN)**  
  - Generated by:  
    ```bash
    python simulate.py --model models/action_headings_finetuned.pt --max_steps 150
    ```  
  - Local path: `simulation_results/obstacle_avoid.mp4`

---

## Conceptual Summary

- **Input (state)**  
  - Latitude / longitude (normalized within Bahamas region)  
  - Velocity vector `(vx, vy)` in m/s  
  - Wind direction (and proxy magnitude)  
  - Destination location (absolute and relative)  
  - Distance and bearing to destination  

- **Output (action)**  
  - One of 16 discrete headings (0°, 22.5°, …, 337.5°)

- **Learning flow**  
  1. **Behavior cloning** from AIS to get a reasonable prior policy in this region.  
  2. **DQN fine-tuning** in a simulated environment with full access to the reward.  
  3. **Obstacle-aware online scoring** on top of the network at inference time to aggressively avoid land and carve around coastlines.
