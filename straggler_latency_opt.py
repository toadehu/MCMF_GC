import numpy as np
import matplotlib.pyplot as plt
import scienceplots


def simulate_passive_explosion(M, K, delta, l, num_trials=100):
    # Parameters
    gamma = (M * delta) // K
    t_avg = 1.0        # Normal worker time per chunk
    t_straggler = 50.0 # Straggler is 50x slower
    
    # 1. Cyclic Assignment
    chunk_to_workers = [[] for _ in range(K)]
    worker_chunk_order = []
    for i in range(M):
        # Worker i handles delta chunks
        chunks = [(i + j) % K for j in range(delta)]
        worker_chunk_order.append({c: pos + 1 for pos, c in enumerate(chunks)})
        for c in chunks:
            chunk_to_workers[c].append(i)

    s_range = np.arange(0, int(M * 0.45), 2)
    avg_times = []
    max_times = [] # To show the "Worst Case" variance

    for s in s_range:
        trial_latencies = []
        for _ in range(num_trials):
            # Randomly pick s stragglers
            stragglers = set(np.random.choice(M, s, replace=False))
            
            chunk_ready_times = []
            for c in range(K):
                # For each chunk, find the times all assigned workers finish it
                finish_times = []
                for w in chunk_to_workers[c]:
                    pos = worker_chunk_order[w][c]
                    # Latency depends on if worker is a straggler
                    base_time = t_straggler if w in stragglers else t_avg
                    finish_times.append(pos * base_time)
                
                # Passive requires the l-th worker to finish
                finish_times.sort()
                chunk_ready_times.append(finish_times[l-1])
            
            # The system is only as fast as its slowest chunk
            trial_latencies.append(max(chunk_ready_times))
            
        avg_times.append(np.mean(trial_latencies))
        max_times.append(np.max(trial_latencies))

    return s_range, avg_times, max_times, gamma - l

# Run Simulation
M, K, delta, l = 200, 200, 8, 3
s_range, avg_t, max_t, threshold = simulate_passive_explosion(M, K, delta, l)

plt.style.use(['science', 'high-vis', 'no-latex'])

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(s_range, avg_t, 'r-o', label='Passive Recovery Time', linewidth=2)
plt.fill_between(s_range, avg_t, max_t, color='red', alpha=0.1, label='Worst-case Variance')

# Visual Cues
plt.axvline(x=threshold, color='black', linestyle='--', alpha=0.7)
plt.text(threshold+0.5, 10, f'Fault Tolerance Limit ($s={threshold}$)', rotation=90, verticalalignment='bottom', fontsize=16)

# Log scale is essential to show the "explosion"
#plt.yscale('log')
#plt.title('Latency Explosion in Passive Schemes', fontsize=14)
plt.xlabel('Number of Stragglers ($s$)', fontsize=18)
#plt.xticks()
plt.ylabel('Recovery Latency [Log Scale]', fontsize=18)
#plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend(fontsize=18)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.grid(False)

#plt.tight_layout()
plt.show()
