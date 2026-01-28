import matplotlib.pyplot as plt
import numpy as np
import scienceplots
plt.style.use(['science', 'high-vis', 'no-latex'])


# Data from the user
straggler_percents = np.array([5, 10, 15, 20, 25, 30])
mcmf_times = np.array([2.0934, 3.0081, 3.4512, 3.8264, 4.6439, 5.6291])

# Constants based on the previous context
M = 40
K = 40
delta = 10  # from previous prompts
# Average time per chunk (from the provided statistics ~0.92s)
avg_chunk_time = 0.9213

# Calculate Redundancy
# At t_MCMF, an active worker has completed t_MCMF / avg_chunk_time chunks (capped at delta)
active_workers = M * (1 - straggler_percents / 100.0)
chunks_per_worker = np.minimum(delta, mcmf_times / avg_chunk_time)
total_tasks_completed = active_workers * chunks_per_worker
redundancy = total_tasks_completed / K

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(straggler_percents, redundancy, 'o-', color='teal', linewidth=2.5, markersize=8, label='MCMF Redundancy')

# Styling
#plt.title('Redundant Computation vs. Straggler Percentage (MCMF)', fontsize=14)
plt.xlabel('Straggler Percentage (%)', fontsize=18)
plt.ylabel('Redundancy Ratio (Total Tasks / $K$)', fontsize=18)
#plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(straggler_percents, fontsize=20)

# Annotate points
for i, txt in enumerate(redundancy):
    plt.annotate(f"{txt:.2f}x", (straggler_percents[i], redundancy[i]), 
                 textcoords="offset points", xytext=(0,10), ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('redundancy_vs_stragglers.png')

print("Redundancy values calculated:")
for p, r in zip(straggler_percents, redundancy):
    print(f"{p}% Stragglers -> {r:.4f}x Redundancy")
