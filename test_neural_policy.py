#!/usr/bin/env python3
"""
Quick test to verify the neural policy loads and can make predictions.
"""
import sys
import os

# Check if model exists
model_path = "models/action_headings.pt"
if not os.path.exists(model_path):
    print(f"❌ Model file not found at {model_path}")
    print("Please train the model first using:")
    print("  python train_actions_from_json.py --json DATA/trajectories_sample.json")
    sys.exit(1)

print(f"✅ Found model at {model_path}")

# Import simulate to test the policy
print("Loading simulate.py and neural policy...")
from simulate import NeuralSailboatPolicy, SailboatState

# Create a test policy
test_destination = (25.0, -77.0)  # Somewhere in Bahamas
policy = NeuralSailboatPolicy(test_destination, model_path=model_path)

print(f"✅ Neural policy loaded successfully")
print(f"   - Device: {policy.device}")
print(f"   - Number of actions: {policy.num_actions}")
print(f"   - Action angles: {policy.action_angles}")

# Create a test state
test_state = SailboatState(
    position=(24.0, -78.0),  # Start position
    velocity=(2.0, 3.0),     # Some velocity in m/s
    wind_direction=45.0      # NE wind
)

print("\nTesting action selection...")
print(f"State: position={test_state.position}, velocity={test_state.velocity}, wind={test_state.wind_direction}°")
print(f"Destination: {test_destination}")

# Get an action
action = policy.get_best_action(test_state)
print(f"✅ Predicted action: {action}")
print(f"   Heading: {action.heading}°")

print("\n✅ All tests passed! The neural policy is ready to use.")
print("Run the simulation with: python simulate.py")

