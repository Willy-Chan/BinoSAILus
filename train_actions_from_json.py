#!/usr/bin/env python3
"""
Train a goal-conditioned action classifier on trajectories_sample.json.
Inputs: all numeric fields per point + destination info per segment.
Output: logits (aka Q-values) for N discrete headings (default 16; set --num_actions).
Loss: cross-entropy vs. discretized true heading (from cog_deg).
"""
import os
import math
import json
import argparse
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split


# ---------------------------
# Utilities
# ---------------------------

def angle_to_unit(deg: float) -> Tuple[float, float]:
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


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    R = 6371.0
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    s = math.sin(dlat/2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2) ** 2
    return R * (2 * math.atan2(math.sqrt(s), math.sqrt(1 - s)))


def discretize_angle(deg: float, num_actions: int) -> int:
    """Bin degrees into num_actions equal bins across [0,360)."""
    bin_width = 360.0 / float(num_actions)
    idx = int((deg % 360.0) // bin_width)
    return min(max(idx, 0), num_actions - 1)


# ---------------------------
# Dataset
# ---------------------------

class TrajJSONDataset(Dataset):
    def __init__(self, json_path: str, num_actions: int = 16, bounds: Dict[str, float] = None):
        with open(json_path, "r") as f:
            data = json.load(f)
        self.bounds = bounds or data.get("bounds", None)
        self.num_actions = num_actions
        samples: List[Tuple[np.ndarray, int]] = []

        # Precompute max distance for normalization (diagonal of bounds)
        if self.bounds:
            min_pt = (self.bounds["min_lat"], self.bounds["min_lon"])
            max_pt = (self.bounds["max_lat"], self.bounds["max_lon"])
            self.max_dist_km = max(1e-6, haversine_km(min_pt, max_pt))
        else:
            self.max_dist_km = 1000.0

        # Collect samples
        for ship in data.get("ships", []):
            for seg in ship.get("segments", []):
                dest_lat = seg["destination"]["lat"]
                dest_lon = seg["destination"]["lon"]
                wind_dir = seg.get("wind_direction_deg", 0.0)
                wind_spd = seg.get("wind_speed_knots", 0.0)
                wind_sin, wind_cos = angle_to_unit(wind_dir)
                for p in seg.get("points", []):
                    # Required fields
                    lat = float(p["lat"])
                    lon = float(p["lon"])
                    sog = float(p.get("sog_knots", 0.0))
                    cog = float(p.get("cog_deg", 0.0))
                    vx = float(p.get("velocity_x_ms", 0.0))
                    vy = float(p.get("velocity_y_ms", 0.0))

                    # Bearings/distances to destination
                    dist_km = haversine_km((lat, lon), (dest_lat, dest_lon))
                    dist_norm = min(1.0, dist_km / self.max_dist_km)
                    brg = bearing_deg(lat, lon, dest_lat, dest_lon)
                    brg_sin, brg_cos = angle_to_unit(brg)
                    cog_sin, cog_cos = angle_to_unit(cog)

                    # Normalize positions within bounds if available
                    if self.bounds:
                        lat_norm = (lat - self.bounds["min_lat"]) / max(
                            1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"])
                        )
                        lon_norm = (lon - self.bounds["min_lon"]) / max(
                            1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"])
                        )
                        dlat_norm = (dest_lat - self.bounds["min_lat"]) / max(
                            1e-6, (self.bounds["max_lat"] - self.bounds["min_lat"])
                        )
                        dlon_norm = (dest_lon - self.bounds["min_lon"]) / max(
                            1e-6, (self.bounds["max_lon"] - self.bounds["min_lon"])
                        )
                    else:
                        lat_norm, lon_norm = lat, lon
                        dlat_norm, dlon_norm = dest_lat, dest_lon

                    # Feature vector
                    # Feel free to expand/reduce; this is a decent starting set
                    feat = np.array([
                        lat_norm, lon_norm,
                        dlat_norm, dlon_norm,
                        sog / 30.0,                  # scale typical speeds (~0-30 kn)
                        vx / 10.0, vy / 10.0,        # scale velocities (m/s)
                        dist_norm,
                        brg_sin, brg_cos,
                        cog_sin, cog_cos,
                        wind_sin, wind_cos,
                        wind_spd / 30.0,             # scale wind (kn)
                    ], dtype=np.float32)

                    label = discretize_angle(cog, self.num_actions)  # imitate course as action
                    samples.append((feat, label))

        if not samples:
            raise RuntimeError("No samples found in JSON.")

        self.features = np.stack([s[0] for s in samples], axis=0)
        self.labels = np.array([s[1] for s in samples], dtype=np.int64)

        # Standardize non-angular continuous features (skip unit-circle features)
        # Indices: 0:lat,1:lon,2:dlat,3:dlon,4:sog,5:vx,6:vy,7:dist,8:brg_sin,9:brg_cos,10:cog_sin,11:cog_cos,12:wind_sin,13:wind_cos,14:wind_spd
        cont_idx = [0, 1, 2, 3, 4, 5, 6, 7, 14]
        self.mean = self.features[:, cont_idx].mean(axis=0)
        self.std = self.features[:, cont_idx].std(axis=0) + 1e-6
        self.features[:, cont_idx] = (self.features[:, cont_idx] - self.mean) / self.std

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.features[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ---------------------------
# Model
# ---------------------------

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


# ---------------------------
# Training
# ---------------------------

def train_one_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    ce = nn.CrossEntropyLoss()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(xb)
                loss = ce(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(xb)
            loss = ce(logits, yb)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


def eval_one_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = ce(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
    avg_loss = total_loss / len(loader.dataset)
    acc = total_correct / len(loader.dataset)
    return avg_loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default="DATA/trajectories_sample.json")
    ap.add_argument("--num_actions", type=int, default=16, help="Number of discrete headings")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_split", type=float, default=0.1)
    ap.add_argument("--save", type=str, default="models/action_headings.pt")
    ap.add_argument("--no_amp", action="store_true", help="Disable mixed precision")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.save), exist_ok=True)

    # Load dataset
    ds = TrajJSONDataset(args.json, num_actions=args.num_actions)
    input_dim = ds[0][0].numel()

    # Split
    val_size = max(1, int(len(ds) * args.val_split))
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Model
    model = MLPPolicy(input_dim=input_dim, num_actions=args.num_actions).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and (not args.no_amp)))

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler)
        val_loss, val_acc = eval_one_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model": model.state_dict(),
                "input_dim": input_dim,
                "num_actions": args.num_actions,
            }, args.save)
            print(f"Saved best to {args.save}")

    print("Done.")


if __name__ == "__main__":
    main()


