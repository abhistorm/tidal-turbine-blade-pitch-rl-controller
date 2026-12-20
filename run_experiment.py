#!/usr/bin/env python3
"""Train the RL pitch controller, evaluate vs baselines, make plots.

Usage: python run_experiment.py [--episodes 600] [--skip-ablations]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from tidal_pitch_rl.cli import main

if __name__ == "__main__":
    main()
