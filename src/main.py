import os
import argparse

import matplotlib.pyplot as plt

from simulate import simulate_poisson_spikes
from analysis import compute_population_rate, compute_isi_distribution
from plotting import (
    plot_spike_raster,
    plot_population_rate,
    plot_isi_histogram,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Neural population Poisson spike simulator"
    )
    parser.add_argument("--n_neurons", type=int, default=80,
                        help="Number of neurons to simulate")
    parser.add_argument("--sim_time_ms", type=float, default=1000.0,
                        help="Total simulation time in ms")
    parser.add_argument("--dt_ms", type=float, default=1.0,
                        help="Time step in ms")
    parser.add_argument("--min_rate_hz", type=float, default=5.0,
                        help="Minimum firing rate (Hz)")
    parser.add_argument("--max_rate_hz", type=float, default=25.0,
                        help="Maximum firing rate (Hz)")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed")
    parser.add_argument("--output_dir", type=str, default="../figures",
                        help="Directory to save figures")

    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Run simulation
    time_ms, spikes, firing_rates_hz = simulate_poisson_spikes(
        n_neurons=args.n_neurons,
        sim_time_ms=args.sim_time_ms,
        dt_ms=args.dt_ms,
        min_rate_hz=args.min_rate_hz,
        max_rate_hz=args.max_rate_hz,
        random_seed=args.seed,
    )

    print(f"Simulated {args.n_neurons} neurons for {args.sim_time_ms} ms.")
    print("Example firing rates (Hz) [first 10]:")
    print(firing_rates_hz[:10].round(2))

    # 2. Analysis
    rate_hz = compute_population_rate(spikes, dt_ms=args.dt_ms)
    isi_ms = compute_isi_distribution(time_ms, spikes)

    # 3. Plot
    os.makedirs(args.output_dir, exist_ok=True)

    # Raster
    raster_fig, _ = plot_spike_raster(time_ms, spikes)
    raster_path = os.path.join(args.output_dir, "spike_raster.png")
    raster_fig.savefig(raster_path, dpi=300)
    print(f"Saved raster plot to {raster_path}")

    # Population rate
    rate_fig, _ = plot_population_rate(time_ms, rate_hz)
    rate_path = os.path.join(args.output_dir, "population_rate.png")
    rate_fig.savefig(rate_path, dpi=300)
    print(f"Saved population rate plot to {rate_path}")

    # ISI histogram
    isi_fig, _ = plot_isi_histogram(isi_ms, bins=30)
    isi_path = os.path.join(args.output_dir, "isi_hist.png")
    isi_fig.savefig(isi_path, dpi=300)
    print(f"Saved ISI histogram to {isi_path}")

    plt.show()


if __name__ == "__main__":
    main()
