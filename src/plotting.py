import matplotlib.pyplot as plt


def plot_spike_raster(time_ms, spikes, ax=None):
    """
    Make a spike raster plot.

    time_ms: (n_steps,) array
    spikes: (n_neurons, n_steps) array (1 = spike)
    """
    n_neurons, _ = spikes.shape

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    for neuron_idx in range(n_neurons):
        spike_times = time_ms[spikes[neuron_idx] == 1]
        ax.vlines(
            spike_times,
            neuron_idx + 0.5,
            neuron_idx + 1.5,
            linewidth=0.4,
        )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")
    ax.set_title("Poisson Spike Raster")
    ax.set_ylim(0.5, n_neurons + 0.5)

    plt.tight_layout()
    return fig, ax


def plot_population_rate(time_ms, rate_hz, ax=None):
    """
    Plot population firing rate over time.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3))
    else:
        fig = ax.figure

    ax.plot(time_ms, rate_hz)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Rate (Hz)")
    ax.set_title("Population Firing Rate")

    plt.tight_layout()
    return fig, ax


def plot_isi_histogram(isi_ms, ax=None, bins=30):
    """
    Plot a histogram of inter-spike intervals (ISI) in ms.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    else:
        fig = ax.figure

    if isi_ms.size == 0:
        ax.text(
            0.5,
            0.5,
            "No ISIs (too few spikes)",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        ax.hist(isi_ms, bins=bins, edgecolor="black")
        ax.set_xlabel("ISI (ms)")
        ax.set_ylabel("Count")
        ax.set_title("Inter-Spike Interval Distribution")

    plt.tight_layout()
    return fig, ax
