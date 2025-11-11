#!/bin/bash
# Full pipeline: Train RL model and run simulation

set -e  # Exit on error

echo "=========================================="
echo "SAILBOT RL TRAINING PIPELINE"
echo "=========================================="
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source sail/bin/activate

echo ""
echo "=========================================="
echo "STEP 1: Fine-tuning with DQN RL"
echo "=========================================="
python finetune_dqn.py


python simulate.py --model models/action_headings_finetuned.pt --max_steps 100

echo ""
echo "=========================================="
echo "Pipeline complete!"
echo "=========================================="
echo ""
echo "Video saved to: simulation_results/simulation_video.mp4"
echo ""
echo "To run simulation again with fine-tuned model:"
echo "  python simulate.py --model models/action_headings_finetuned.pt --max_steps 150"
echo ""

