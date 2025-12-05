import numpy as np


def compute_population_rate(spikes, dt_ms=1.0):
    """
    Compute population firing rate over time.

    spikes: (n_neurons, n_steps) array
    dt_ms: bin width in ms

    Returns:
        rate_hz: (n_steps,) array of population firing rate (Hz)
    """
    n_neurons, _ = spikes.shape
    spikes_per_step = spikes.sum(axis=0)  # total spikes in each time bin
    dt_s = dt_ms / 1000.0
    rate_hz = (spikes_per_step / n_neurons) / dt_s
    return rate_hz


def compute_isi_distribution(time_ms, spikes):
    """
    Compute a pooled inter-spike interval (ISI) distribution across all neurons.

    Returns:
        isi_ms: 1D array of inter-spike intervals in ms.
    """
    n_neurons, _ = spikes.shape
    all_isi = []

    for neuron_idx in range(n_neurons):
        spike_times = time_ms[spikes[neuron_idx] == 1]
        if len(spike_times) > 1:
            isi = np.diff(spike_times)
            all_isi.append(isi)

    if not all_isi:
        return np.array([])

    isi_ms = np.concatenate(all_isi)
    return isi_ms
