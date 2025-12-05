Neural Population Poisson Spike Simulator

This project simulates the activity of a population of neurons using Poisson spike trains and provides simple analysis and visualization tools.

Features

- Configurable number of neurons, simulation time, and firing-rate range.
- Generates binary spike trains at millisecond resolution.
- Computes:
  - Population firing rate over time (Hz).
  - Inter-spike interval (ISI) distribution.
- Generates:
  - Spike raster plot (neurons vs. time).
  - Population firing-rate plot.
  - ISI histogram.

Technologies

- Python 3
- NumPy
- Matplotlib

How to run

1. Install dependencies:

   pip install -r requirements.txt

2. Run the simulator from the src directory:

   python main.py

Figures are saved in the figures directory one level up from src.
