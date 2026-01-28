import numpy as np
import matplotlib.pyplot as plt
from scipy.special import comb
import random

def simulate_success_rate(M, K, delta, l, num_trials=500):
    gamma = (M * delta) // K
    
    # Generate Cyclic Assignment: Worker i has chunks (i+j) % K for j in range(delta)
    assignment = []
    for i in range(M):
        worker_chunks = set((i + j) % K for j in range(delta))
        assignment.append(worker_chunks)
        
    stragglers_range = np.arange(0, M, 2)
    mcmf_success_rates = []
    static_success_rates = []
    
    # Pre-calculate static groups for fragments
    # For each chunk, we divide the workers who have it into l groups.
    # Each group is responsible for one fragment.
    chunk_to_workers = [[] for _ in range(K)]
    for i, worker_chunks in enumerate(assignment):
        for chunk_idx in worker_chunks:
            chunk_to_workers[chunk_idx].append(i)
            
    # Each chunk has gamma workers. Divide them into l groups of size gamma/l.
    static_groups = {}
    for c in range(K):
        workers = chunk_to_workers[c]
        random.shuffle(workers)
        # Partition workers into l groups
        groups = np.array_split(workers, l)
        static_groups[c] = groups

    for s in stragglers_range:
        mcmf_hits = 0
        static_hits = 0
        
        for _ in range(num_trials):
            # Randomly pick s stragglers
            stragglers = set(random.sample(range(M), s))
            survivors = set(range(M)) - stragglers
            
            # Check MCMF Success: Every chunk has >= l survivors
            mcmf_success = True
            for c in range(K):
                count = sum(1 for worker in chunk_to_workers[c] if worker in survivors)
                if count < l:
                    mcmf_success = False
                    break
            if mcmf_success:
                mcmf_hits += 1
                
            # Check Static Success: Every fragment of every chunk has >= 1 survivor
            static_success = True
            for c in range(K):
                for group in static_groups[c]:
                    # Check if at least one survivor in this group
                    if not any(worker in survivors for worker in group):
                        static_success = False
                        break
                if not static_success:
                    break
            if static_success:
                static_hits += 1
                
        mcmf_success_rates.append(mcmf_hits / num_trials)
        static_success_rates.append(static_hits / num_trials)
        
    return stragglers_range, mcmf_success_rates, static_success_rates

# Parameters
M = 200
K = 200
delta = 8
l = 3
gamma = (M * delta) // K # 10

s_range, mcmf_res, static_res = simulate_success_rate(M, K, delta, l)

import scienceplots
plt.style.use(['science', 'high-vis', 'no-latex'])

plt.figure(figsize=(10, 6))

plt.plot(s_range, mcmf_res, 'o-', label=f'MCMF-based GC (l={l})', linewidth=2)
plt.plot(s_range, static_res, 's--', label=f'Static GC (l={l})', linewidth=2)

# Theoretical guarantee line s = gamma - l
plt.axvline(x=gamma - l, color='red', linestyle=':', label=f'Guaranteed Limit (s={gamma-l})')

plt.xscale('log')

#plt.title(f'Success Rate vs. Stragglers (M={M}, K={K}, $\delta$={delta})')
plt.xlabel('Number of Stragglers ($s$)', fontsize=18)
plt.ylabel('Probability of Full Gradient Recovery', fontsize=18)
#plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend(fontsize=18)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.ylim(-0.05, 1.05)
plt.savefig('success_rate_vs_stragglers_log.png')

print(f"Graph generated. Parameters: M={M}, K={K}, delta={delta}, l={l}, gamma={gamma}")
