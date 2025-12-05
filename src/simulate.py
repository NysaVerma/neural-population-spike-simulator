import numpy as np


def generate_firing_rates(n_neurons, min_rate_hz, max_rate_hz, random_seed=None):
    """
    Assign each neuron a firing rate (Hz) drawn from a uniform range.
    """
    rng = np.random.default_rng(random_seed)
    firing_rates_hz = rng.uniform(min_rate_hz, max_rate_hz, size=n_neurons)
    return firing_rates_hz


def simulate_poisson_spikes(
    n_neurons=80,
    sim_time_ms=1000,
    dt_ms=1.0,
    min_rate_hz=5.0,
    max_rate_hz=25.0,
    random_seed=123,
):
    """
    Simulate Poisson spike trains for a population of neurons.

    Returns:
        time_ms: (n_steps,) array of time points
        spikes: (n_neurons, n_steps) binary array (1 = spike, 0 = no spike)
        firing_rates_hz: (n_neurons,) array of neuron firing rates
    """
    # Time axis setup
    n_steps = int(sim_time_ms / dt_ms)
    time_ms = np.arange(0, sim_time_ms, dt_ms)

    # Get firing rates
    firing_rates_hz = generate_firing_rates(
        n_neurons, min_rate_hz, max_rate_hz, random_seed=random_seed
    )

    # Convert to probability of spiking each time step
    dt_s = dt_ms / 1000.0
    # shape: (n_neurons, 1) so it can broadcast over time steps
    p_spike = firing_rates_hz[:, None] * dt_s

    rng = np.random.default_rng(random_seed)
    random_vals = rng.random(size=(n_neurons, n_steps))

    spikes = (random_vals < p_spike).astype(int)

    return time_ms, spikes, firing_rates_hz
