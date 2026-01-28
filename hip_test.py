import subprocess
import sys
import ctypes
import os
import time
import tempfile
import numpy as np
import networkx as nx
import uuid
from networkx.algorithms import bipartite
import copy
from hip import hip, hiprtc
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# --- 1. Gradient Coding (GC) Logic ---

def generate_R(m, l):
    R = np.random.standard_normal(size=(m, l)).reshape((m,l))
    return R

def generate_random_regular_expander(n, d, max_tries=1000):
      try:
        random_regular_expander_graph = nx.random_regular_expander_graph(n, d, max_tries=1000)
        print("Successfully find the graph. Returning adjacency matrix")
        return nx.to_numpy_array(random_regular_expander_graph).astype(int)
      except nx.NetworkXError:
        print("NetworkXError. Returning None")
        return None

def Assignment_Matrix_To_Bipartite_Graph(A):
    num_rows, num_cols = A.shape

    zeros = np.zeros((num_rows,num_rows), dtype = int)
    adjacency_matrix = np.block([[zeros, A], [A.T, zeros]]).astype(int)
    return nx.Graph(adjacency_matrix)

def Matching_To_Permutation_Matrix(M, x):
    P = np.zeros((x,x), dtype = int)
    for i, (u, v) in enumerate(M.items()):
        if u < x:
            P[u,v - x] = 1
    return P    

def ChunkOrdering(A):
    num_rows, num_cols = A.shape
    try:
        if not num_rows == num_cols:
            raise ValueError()
    except ValueError:
        print("A is not a squre matrix. Returning None")
        return None


    row_sum = A.sum(axis=1)
    col_sum = A.sum(axis=0)
    try:
        if not ( (row_sum == row_sum[0]).all() and (col_sum == row_sum[0]).all()):
            raise ValueError()
    except ValueError:
        print("Rows and columns do not have equal sum. Returning None")
        return None
    delta = row_sum[0]

    S = copy.copy(A)
    ordering_matrix = np.zeros((num_rows,num_rows), dtype = int)
    for i in range(delta):
        # Convert current matrix S into Bipartite graph G_S
        G_S = Assignment_Matrix_To_Bipartite_Graph(S)
        x, y = S.shape
        u = [n for n in G_S.nodes if n < x]
        # Solve max bipartite matching and convert into a permuattion matrix
        M = bipartite.maximum_matching(G_S, top_nodes=u)
        P = Matching_To_Permutation_Matrix(M, num_rows)

        # Add contribution of P into the ordering matrix and update S
        ordering_matrix = ordering_matrix + (i + 1) * P
        S = S - P

    return ordering_matrix

def generate_cyclic_assignment(M, K, l):
    """M workers, K chunks, each worker gets l chunks."""
    A = np.zeros((M, K), dtype=int)
    # Each chunk k is assigned to 'l' workers in a cyclic fashion
    # Or each worker i gets 'l' consecutive chunks
    for i in range(M):
        for j in range(l):
            # Mapping logic to ensure all K chunks are covered
            idx = (i + j) % K
            A[i, idx] = 1
    return A

def get_optimal_ordering(A):
    M, K = A.shape
    S = copy.deepcopy(A)
    O = np.zeros((M, K), dtype=int)
    # Identify which order chunks should be computed to minimize latency
    for i in range(int(A.sum(axis=1).max())):
        B = nx.Graph()
        for r in range(M):
            for c in range(K):
                if S[r, c] == 1: B.add_edge(r, M + c)
        m = bipartite.maximum_matching(B, top_nodes=range(M))
        P = np.zeros((M, K), dtype=int)
        for u, v in m.items():
            if u < M: P[u, v-M] = 1
        O += (i + 1) * P
        S -= P
    O[O == 0] = 999
    return O

def optimized_least_sqaure(R, B, l):
    #print(R)
    m, n = B.shape
    all_one = np.ones(int(m/l))
    I_l = np.eye(l)
    b = np.kron(all_one, I_l)
    errors = np.zeros((l,m))

    for i in range(m):
        b_ith_col = b[:,i]
        BT_ith_col = B.T[:,i]
        mask_BT_ith_col = BT_ith_col != 0
        R_i = copy.copy(R).T
        R_i = R_i[:, mask_BT_ith_col]
        _, num_var = R_i.shape
        if num_var == 0:
            errors[:,i] = (b_ith_col)
            continue

 
        var_x = np.linalg.pinv(R_i) @ b_ith_col
        errors[:,i] = (R_i @ var_x - b_ith_col)



    return (0, np.linalg.norm(errors))

def original_GC_selection(A, T, chunk_times):
    # A is likely a worker-to-chunk assignment matrix
    # If this is for a single sequence of chunks:
    K = len(chunk_times)
    
    # Calculate cumulative completion times
    cumulative_times = np.cumsum(chunk_times)
    
    # Check which chunks finish within T
    index = np.where(cumulative_times <= T, 1, 0)
    
    return index.reshape(1, K)

def GC_selection_no_ordering(O, T, l, speed):
    B = np.where((O == 0) | (speed * O > T), 0, 1)
    B = np.repeat(B, l, axis=0)
    return B


def run_optimal_error(delays, M, K, l, t, A, O_opt, R, B_opt = None):
    # Initialize A_completed matrix with zeros
    # A_completed = np.zeros((M, K), dtype=int)

    # for i in range(M):
    #     # 1. Calculate the capacity of the worker at time t
    #     chunks_done = int(np.floor(t / delays[i]))

    #     # 2. Identify which chunks were assigned to this worker in the original A
    #     assigned_indices = np.where(A[i] > 0)[0]

    #     # 3. Mark as completed ONLY those chunks whose 'Order' rank 
    #     # is within the worker's capacity for time t.
    #     for j in assigned_indices:
    #         if O_opt[i, j] <= chunks_done and O_opt[i, j] > 0:
    #             A_completed[i, j] = 1

    # # Check if all chunks are covered
    # covered = set()
    # for i in range(M):
    #     finished_indices = np.where(A_completed[i] == 1)[0]
    #     covered.update(finished_indices)

    if B_opt is None:
        B_opt = GC_selection_no_ordering(O_opt, t, l, delays)

    _, error = optimized_least_sqaure(R, B_opt, l)
    return error

def run_original_error(chunk_times, M, K, l, t, A, R):
    # Initialize A_completed matrix with zeros
    A_completed = np.zeros((M, K), dtype=int)

    for i in range(M):
        assigned_chunks = np.where(A[i] == 1)[0]
        cumulative_times = np.cumsum(chunk_times[assigned_chunks])
        chunks_done = np.sum(cumulative_times <= t)
        A_completed[i, assigned_chunks[:chunks_done]] = 1

    # Check if enough workers have completed their work
    # Condition: At least (M - l + 1) workers must have finished at least 'l' chunks
    if np.sum(np.sum(A_completed, axis=1) >= l) >= (M - l + 1):
        
        # This function must return a matrix of shape (M, K) to match optimized_least_sqaure's expectations
        index = original_GC_selection(A, t, chunk_times)
        
        # VALIDATION: optimized_least_sqaure uses m, n = B.shape
        # If index is (1, K), it only sees 1 worker. 
        # If index is empty, m=0, causing the IndexError.
        if index is None or index.size == 0 or np.sum(index) == 0:
            return float('inf')

        # NOTE: If optimized_least_sqaure expects the full worker matrix B (M x K),
        # but original_GC_selection only returns a (1 x K) row, 
        # you may need to ensure 'index' matches the dimensions expected for 'B'.
        
        try:
            _, error = optimized_least_sqaure(A, index, l)
            return error
        except IndexError:
            return float('inf')
    else:
        return float('inf')


def check_mcmf_recovery(A_comp, K, worker_delays):
    G = nx.DiGraph()
    source, sink = "S", "T"
    M = A_comp.shape[0]
    G.add_node(source)
    G.add_node(sink)

    # Assign capacities based on worker delays (faster workers get higher capacity)
    for i in range(M):
        worker_node = f"W{i}"
        cap = int(A_comp[i].sum())
        if cap > 0:
            # Weight capacity by inverse delay (faster workers contribute more)
            weight = 1.0 / (worker_delays[i] + 1e-6)  # Avoid division by zero
            G.add_edge(source, worker_node, capacity=int(weight * cap))
            for j in np.where(A_comp[i] == 1)[0]:
                G.add_edge(worker_node, f"C{j}", capacity=1)

    for j in range(K):
        chunk_node = f"C{j}"
        if G.has_node(chunk_node):
            G.add_edge(chunk_node, sink, capacity=1)

    if not G.has_node(sink) or len(list(G.predecessors(sink))) == 0:
        return False

    flow_val, _ = nx.maximum_flow(G, source, sink)
    return flow_val == K

def max_flow_min_cost_selection(A_completed, l, O, delta=None):
    # REMOVE: l = l * 3  <-- This was likely causing the mismatch
    M, N = A_completed.shape
    
    if delta is None:
        delta = A_completed.sum(axis=1).max()
        
    G = nx.DiGraph()
    source = "SO"
    sink = "SI"
    
    for i in range(M):
        G.add_edge(source, f"W{i}", capacity=8, weight=0)

    for j in range(N):
        # The chunk needs exactly l distinct workers
        G.add_edge(f"D{j}", sink, capacity=l, weight=0)

    for i in range(M):
        for j in range(N):
            if A_completed[i, j] == 1:
                # CRITICAL: Capacity must be 1 to force l DISTINCT workers per chunk
                G.add_edge(f"W{i}", f"D{j}", capacity=l, weight=-10)
                # if l > 1:
                #     G.add_edge(f"W{i}", f"D{j}", capacity=l-1, weight=0)

    try:
        # Use min_cost_max_flow to ensure we get exactly l flow if possible
        flowDict = nx.max_flow_min_cost(G, source, sink)
        
        # Check if we actually satisfied the requirement (Total flow should be N * l)
        # If max flow < N*l, it means it's physically impossible to recover yet
    except nx.NetworkXUnfeasible:
        return None 

    F = np.zeros((M, N), dtype=int)
    total_flow = 0
    for j in range(N):
        flow = flowDict.get(f"D{j}").get("SI", 0)
        total_flow += flow
        for i in range(M):
            if (flow <= 0):
                break
            if G.has_edge(f"W{i}", f"D{j}") or O[i,j] != 0:
                F[i, j] = 1
                flow = flow - 1
    # for i in range(M):
    #     for j in range(N):
    #         flow_val = flowDict.get(f"W{i}", {}).get(f"D{j}", 0)
    #         F[i, j] = flow_val
    # print(f"total flow is {total_flow}")
    return F
    
def run_mcmf_times(chunk_times, M, K, l, t, A):
    delta = A.sum(axis=1)[0]
    R = generate_R(M, l)
    Order = ChunkOrdering(A)
    A_completed = np.zeros((M, K))

    for i in range(M):
        # Get the indices of chunks assigned to worker i
        assigned_chunks = np.where(A[i] == 1)[0]

        # Get the order in which chunks are completed by worker i
        worker_order = Order[i]

        # Calculate the cumulative time to complete each chunk
        cumulative_times = np.cumsum(chunk_times[assigned_chunks])

        # Determine how many chunks have been completed by time t
        chunks_done = np.sum(cumulative_times <= t)

        # Mark the completed chunks in A_completed
        A_completed[i, assigned_chunks[:chunks_done]] = 1

    F_mcmf = max_flow_min_cost_selection(A_completed, l, delta=delta)

    B_mcmf = np.zeros((K * l, M), dtype=int)

    for j in range(K):
        start_row = j * l
        current_worker_row = 0

        workers_for_chunk_j = np.where(F_mcmf[:, j] > 0)[0]
        
        # Iterate through workers to fill the l slots for chunk j
        for i_worker in workers_for_chunk_j:
            
            for k in range(l):
                row_index = start_row + k
                B_mcmf[row_index, i_worker] = 1

    _, v_mcmf = optimized_least_sqaure(R, B_mcmf, l)

    return v_mcmf


def run_mcmf(delays, M, K, l, t, A, A_completed = None):
    delta = A.sum(axis=1)[0]
    R = generate_R(M, l)
    Order = ChunkOrdering(A)

    if A_completed is None:
        A_completed = np.zeros((M, K))

        for i in range(M):
            # 1. Calculate the capacity of the worker at time t
            chunks_done = int(np.floor(t / delays[i]))

            # 2. Identify which chunks were assigned to this worker in the original A
            assigned_indices = np.where(A[i] > 0)[0]

            # 3. Mark as completed ONLY those chunks whose 'Order' rank 
            # is within the worker's capacity for time t.
            for j in assigned_indices:
                if Order[i, j] <= chunks_done and Order[i, j] > 0:
                    A_completed[i, j] = 1

    F_mcmf = max_flow_min_cost_selection(A_completed, l, Order, delta=delta)

    B_mcmf = np.zeros((K * l, M), dtype=int)

    for j in range(K):
        start_row = j * l
        current_worker_row = 0

        workers_for_chunk_j = np.where(F_mcmf[:, j] > 0)[0]
        
        # Iterate through workers to fill the l slots for chunk j
        for i_worker in workers_for_chunk_j:
            
            for k in range(l):
                row_index = start_row + k
                B_mcmf[row_index, i_worker] = 1

    _, v_mcmf = optimized_least_sqaure(R, B_mcmf, l)

    # if (np.sum(F_mcmf) == K * l):
    #     # print(f"MCMF works for time {t} loss is {v_mcmf}")
    #     return 1e-10
    # else:
    #     print(f"MCMF does not work for time {t}, flow is {np.sum(F_mcmf)} instead of {K * l} and loss is {v_mcmf}")
        #print(f"Order[0] is {Order[0]}")

    return v_mcmf

# --- 2. Simulation Trainer ---

class GCSimulator:
    def __init__(self, M, K, l):
        self.M = M
        self.K = K
        self.l = l
        self.A = generate_random_regular_expander(M, 8)
        self.O_opt = get_optimal_ordering(self.A)
        self.time_orig = 0
        self.time_opt = 0
        self.time_mcmf = 0

    def get_recovery_times(self, delays, chunk_times):
        t = 0.0
        res = {'Original': float('inf'), 'Opt': float('inf'), 'MCMF': float('inf')}
        found = {'Original': False, 'Opt': False, 'MCMF': False}

        R_original = generate_R(self.M, self.l)
        R_optimal = generate_R(self.M, self.l)

        st = 0.0
        dr = 6767.0

        while st < dr:
            mij = (st + dr) / 2.0
            if (run_mcmf(delays, self.M, self.K, self.l, mij, self.A) <= 1e-7):
                res['MCMF'] = mij
                dr = mij - 0.01
            else:
                st = mij + 0.01

        st, dr = 0.0, 6767.0
        while dr - st > 0.01:
            mij = (st + dr) / 2.0
            error = run_original_error(chunk_times, self.M, self.K, self.l, mij, self.A, R_original)
            if error < 1e-7:
                res['Original'] = mij
                dr = mij
            else:
                st = mij

        # Binary search for Opt
        st, dr = 0.0, 676767.0
        while dr - st > 0.01:
            mij = (st + dr) / 2.0
            error = run_optimal_error(delays, self.M, self.K, self.l, mij, self.A, self.O_opt, R_optimal)
            if error < 1e-7:
                res['Opt'] = mij
                dr = mij
            else:
                st = mij
            

        self.time_orig += res['Original']
        self.time_opt += res['Opt']
        self.time_mcmf += res['MCMF']
        return res

# --- 3. HIP Utilities & Data ---

def check(result):
    if isinstance(result, tuple):
        if result[0] != 0: raise RuntimeError(f"HIP Error: {result[0]}")
        return result[1:] if len(result) > 1 else None
    elif result != 0: raise RuntimeError(f"HIP Error: {result}")
    return result

def get_data():
    print("Fetching MNIST dataset...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X, y = mnist["data"].astype(np.float32), mnist["target"].astype(np.int32)
    X = StandardScaler().fit_transform(X)
    y_onehot = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1)).astype(np.float32)
    return train_test_split(X, y_onehot, test_size=0.2, random_state=42)

# --- 4. Configuration & Kernel ---

M_WORKERS = 200
K_CHUNKS = 200
L_REDUNDANCY = 3 # Each chunk is stored on multiple workers

X_train, X_test, y_train, y_test = get_data()
check(hip.hipInit(0))
n_samples, n_features = X_train.shape
n_classes = 10

# Note: The kernel remains similar but logic splits by K_CHUNKS now
kernel_source = r'''
#include <hip/hip_runtime.h>

extern "C" __global__ void train_kernel(
    const float* X, const float* Y, const float* W, 
    float* out_grads, int* done_flags, int n_samples, int n_feat, int n_class, int k_chunks) 
{
    int chunk_id = blockIdx.x; 
    int samples_per_chunk = n_samples / k_chunks;
    int start_row = chunk_id * samples_per_chunk;
    
    // ADJUST THIS FOR LOAD: 1000 is very heavy
    const int ROTATION_LOAD = 6; 

    for (int i = 0; i < samples_per_chunk; i++) {
        int row = start_row + i;
        if (row >= n_samples) break;
        
        float scores[10];
        float max_val = -1e30f;

        for (int c = 0; c < n_class; c++) {
            float sum = 0.0f;
            for (int f = 0; f < n_feat; f++) {
                float val = X[row * n_feat + f];
                float w = W[f * n_class + c];
                
                // HEAVY WORKLOAD: Pseudo-rotation loop
                // This forces the CU to do constant multiplication and 
                // dependency-chained additions.
                float x_rot = w;
                float y_rot = val;
                for(int r = 0; r < ROTATION_LOAD; r++) {
                    float temp_x = x_rot;
                    x_rot = x_rot * 0.999f - y_rot * 0.001f;
                    y_rot = temp_x * 0.001f + y_rot * 0.999f;
                    // Add a tiny non-linearity to prevent compiler optimization
                    if (x_rot > 100.0f) x_rot *= 0.1f;
                }
                
                sum += x_rot;
            }
            scores[c] = sum;
            if (sum > max_val) max_val = sum;
        }

        // Simple Softmax approximation (no expf)
        float denom = 0.00001f;
        for (int c = 0; c < n_class; c++) {
            float diff = scores[c] - max_val;
            // Taylor expansion approximation of exp(x) = 1 + x + x^2/2
            float approx_exp = 1.0f + diff + (diff * diff * 0.5f);
            if (approx_exp < 0.01f) approx_exp = 0.01f;
            scores[c] = approx_exp;
            denom += approx_exp;
        }

        for (int c = 0; c < n_class; c++) {
            float prob = scores[c] / denom;
            float error = prob - Y[row * n_class + c];
            for (int f = 0; f < n_feat; f++) {
                atomicAdd(&out_grads[chunk_id * n_feat * n_class + f * n_class + c], 
                          error * X[row * n_feat + f]);
            }
        }
    }
    done_flags[chunk_id] = 1;
}
'''

build_dir = os.path.expanduser("~/.cache/hip_kernels")
os.makedirs(build_dir, exist_ok=True)

cu_file = tempfile.NamedTemporaryFile(suffix=".cu", delete=False)
cu_file.write(kernel_source.encode())
cu_file.close()

hsaco_file = os.path.join(build_dir, f"train_kernel_{uuid.uuid4().hex}.hsaco")

cmd = [
    "hipcc",
    "-O3",
    "--offload-arch=gfx1030",
    "--genco",                
    cu_file.name,
    "-o",
    hsaco_file,
]

try:
    subprocess.check_output(cmd, stderr=subprocess.STDOUT)
except subprocess.CalledProcessError as e:
    print("--- HIPCC COMPILATION FAILED ---")
    print(e.output.decode())
    sys.exit(1)

count = ctypes.c_int()
count = hip.hipGetDeviceCount()
print("device count:", count)

props = hip.hipDeviceProp_t()
check(hip.hipGetDeviceProperties(props, 0))
print("device 0:", props.name.decode(), props.gcnArchName.decode())

check(hip.hipGetDeviceProperties(props, 1))
print("device 1:", props.name.decode(), props.gcnArchName.decode())

print("Compiled:", hsaco_file)

with open(hsaco_file, "rb") as f:
    hsaco_bytes = f.read()

hsaco_buffer = ctypes.create_string_buffer(hsaco_bytes)
hsaco_ptr = ctypes.cast(hsaco_buffer, ctypes.c_void_p)



check(hip.hipSetDevice(1))
module = check(hip.hipModuleLoadData(hsaco_ptr))[0]
kernel = check(hip.hipModuleGetFunction(module, b"train_kernel"))[0]

# --- 5. Execution ---
# Add HIP events for timing
start_events = []
stop_events = []
for _ in range(K_CHUNKS):
    start_events.append(check(hip.hipEventCreate())[0])
    stop_events.append(check(hip.hipEventCreate())[0])

d_X = check(hip.hipMalloc(X_train.nbytes))[0]
d_Y = check(hip.hipMalloc(y_train.nbytes))[0]
d_W = check(hip.hipMalloc(n_features * n_classes * 4))[0]
done_flags = check(hip.hipMalloc(K_CHUNKS * 4))[0]
done_flags_host = np.zeros(K_CHUNKS, dtype=np.int32)

check(hip.hipMemset(done_flags, 0, K_CHUNKS * 4))
# We now store grads for each of the 200 chunks
d_grads = check(hip.hipMalloc(K_CHUNKS * n_features * n_classes * 4))[0]

check(hip.hipMemcpyHtoD(d_X, X_train.ctypes.data, X_train.nbytes))
check(hip.hipMemcpyHtoD(d_Y, y_train.ctypes.data, y_train.nbytes))

weights = np.zeros((n_features, n_classes), dtype=np.float32)
lr = 0.01
sim = GCSimulator(M_WORKERS, K_CHUNKS, L_REDUNDANCY)

class KernelArgs(ctypes.Structure):
    _fields_ = [("X", ctypes.c_void_p), ("Y", ctypes.c_void_p), ("W", ctypes.c_void_p),
                ("G", ctypes.c_void_p), ("D", ctypes.c_void_p), ("S", ctypes.c_int32), 
                ("F", ctypes.c_int32), ("C", ctypes.c_int32), ("K", ctypes.c_int32)]

print(f"Workers (M): {M_WORKERS} | Chunks (K): {K_CHUNKS} | Redundancy (L): {L_REDUNDANCY}")

straggler_percents = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] # Test 5% to 30%
trials_per_percent = 5
results = {}

for p in straggler_percents:
    print(f"\n{'='*20} Testing {p*100:.0f}% Stragglers {'='*20}")
    mcmf_times_at_p = []
    opt_times_at_p = []
    
    for trial in range(trials_per_percent):
        # 1. Reset weights for a clean trial
        current_weights = np.zeros((n_features, n_classes), dtype=np.float32)
        
        # 2. Run training epochs
        for epoch in range(6):
            check(hip.hipMemset(d_grads, 0, K_CHUNKS * n_features * n_classes * 4))
            check(hip.hipMemcpyHtoD(d_W, current_weights.ctypes.data, current_weights.nbytes))
            
            # --- Kernel Launch (Same as before) ---
            k_args = KernelArgs(int(d_X), int(d_Y), int(d_W), int(d_grads), int(done_flags), 
                                n_samples, n_features, n_classes, K_CHUNKS)
            arg_ptr = ctypes.addressof(k_args)
            arg_size = ctypes.sizeof(k_args)
            config = (ctypes.c_void_p * 5)(
                hip.HIP_LAUNCH_PARAM_BUFFER_POINTER, ctypes.c_void_p(arg_ptr),
                hip.HIP_LAUNCH_PARAM_BUFFER_SIZE, ctypes.c_void_p(ctypes.addressof(ctypes.c_size_t(arg_size))),
                hip.HIP_LAUNCH_PARAM_END
            )

            for i in range(K_CHUNKS): check(hip.hipEventRecord(start_events[i], None))
            check(hip.hipModuleLaunchKernel(kernel, K_CHUNKS, 1, 1, 64, 1, 1, 0, None, None, config))
            check(hip.hipDeviceSynchronize())
            for i in range(K_CHUNKS): check(hip.hipEventRecord(stop_events[i], None))
            check(hip.hipDeviceSynchronize())

            # 3. Calculate chunk times
            chunk_times = np.zeros(K_CHUNKS, dtype=np.float32)
            for i in range(K_CHUNKS):
                check(hip.hipEventSynchronize(stop_events[i]))
                ms = check(hip.hipEventElapsedTime(start_events[i], stop_events[i]))[0]
                chunk_times[i] = ms / 1000.0

            # 4. Update Weights
            chunk_grads = np.zeros((K_CHUNKS, n_features, n_classes), dtype=np.float32)
            check(hip.hipMemcpyDtoH(chunk_grads.ctypes.data, int(d_grads), chunk_grads.nbytes))
            current_weights -= lr * np.mean(chunk_grads, axis=0)

            # 5. Simulate Worker Delays with Dynamic Straggler %
            worker_delays = np.zeros(M_WORKERS, dtype=np.float32)
            for i in range(M_WORKERS):
                assigned_chunks = np.where(sim.A[i] == 1)[0]
                worker_delays[i] = np.mean(chunk_times[assigned_chunks])

            print(f"Mean worker time: {np.mean(worker_delays)}, max: {np.max(worker_delays)}, min: {np.min(worker_delays)}")

            # Apply straggler percentage 'p'
            num_stragglers = int(M_WORKERS * p)
            straggler_indices = np.random.choice(M_WORKERS, num_stragglers, replace=False)
            worker_delays[straggler_indices] = 1e6 # Simulate extreme delay

            times = sim.get_recovery_times(worker_delays, chunk_times)
            mcmf_times_at_p.append(times['MCMF'])
            opt_times_at_p.append(times['Opt'])

        acc = np.mean(np.argmax(X_test @ current_weights, axis=1) == np.argmax(y_test, axis=1))
        print(f"Trial {trial+1} | Acc: {acc:.4f} | MCMF Delay: {times['MCMF']:.4f}s")

    # Store stats for this percentage
    results[p] = {
        'mcmf_avg': np.mean(mcmf_times_at_p),
        'opt_avg': np.mean(opt_times_at_p)
    }

# Final Comparison
print("\n" + "="*40)
print("STRAGGLER % | AVG MCMF TIME | AVG OPT TIME")
for p, data in results.items():
    print(f"{p*100:>10.0f}% | {data['mcmf_avg']:>12.4f}s | {data['opt_avg']:>11.4f}s")


A = generate_random_regular_expander(M_WORKERS, 8)
O = get_optimal_ordering(A)
R = generate_R(M_WORKERS, L_REDUNDANCY)

# start_event = check(hip.hipEventCreate())[0]

time_prev = 0.0

mcmf_time = 676767.0
opt_time  = 676767.0 

stragglers = np.random.choice(M_WORKERS, int(M_WORKERS * 0.15), replace=False)

#real-time simulation
# O is a matrix where O[worker, chunk] = step_index (1, 2, 3...)
# A_completed will be updated step-by-step to reflect real GPU timing
# delta = 8
for iter in range(8):
    for i in range(K_CHUNKS):
        check(hip.hipEventRecord(start_events[i], None))
    # Tracking matrix: 0 = incomplete, 1 = completed
    A_completed = np.zeros((M_WORKERS, K_CHUNKS), dtype=int)
    
    # Reset and launch
    #check(hip.hipEventRecord(start_event, None))
    check(hip.hipModuleLaunchKernel(kernel, K_CHUNKS, 1, 1, 64, 1, 1, 0, None, None, config))
    check(hip.hipDeviceSynchronize())

    for i in range(K_CHUNKS):
        check(hip.hipEventRecord(stop_events[i], None))

    # 1. Capture the raw completion times from the GPU hardware
    raw_timings = []
    for i in range(K_CHUNKS):
        # i is the physical block index
        check(hip.hipEventSynchronize(stop_events[i]))
        ms = check(hip.hipEventElapsedTime(start_events[i], stop_events[i]))[0]
        raw_timings.append(ms)

    # 2. Sort timings to get a timeline of "events"
    # The i-th value in this list is the time the i-th chunk finished
    sorted_timings = sorted(raw_timings)

    print(f"time_prev {time_prev} sorted timings[-1] {sorted_timings[-1]}")

    time_prev += sorted_timings[-1]

    # 3. Map Order 'O' to Timings
    # We find all (worker, chunk) pairs for Step 1, then Step 2, etc.
    # and assign them the next available completion timestamps.
    
    max_steps = int(O[O < 999].max())
    time_idx = 0
    
    for step in range(1, max_steps + 1):
        # Find all worker-chunk pairs assigned to this step
        workers, chunks = np.where(O == step)
        
        for w, c in zip(workers, chunks):
            if time_idx < len(sorted_timings):
                event_time = sorted_timings[time_idx]

                # if w in stragglers:
                #     time_idx +=1 
                #     continue
                
                # Update our completion matrix
                A_completed[w, c] = 1
                
                # Log completion for analysis
                # print(f"Step {step}: Worker {w} Chunk {c} finished at {event_time:.3f}ms")

                if (run_mcmf(np.zeros(M_WORKERS), M_WORKERS, K_CHUNKS, L_REDUNDANCY, 67.0, A, A_completed) < 1e-7 and mcmf_time >= 676767.0):
                    mcmf_time = event_time + time_prev
                
                if (run_optimal_error(np.zeros(M_WORKERS), M_WORKERS, K_CHUNKS, L_REDUNDANCY, 67.0, A, O, R, np.repeat(A_completed, L_REDUNDANCY, axis=0)) < 1e7 and opt_time >= 676767.0):
                    opt_time = event_time + time_prev

                time_idx += 1
            if (mcmf_time < 676767.0 and opt_time < 676767.0):
                break

        if (mcmf_time < 676767.0 and opt_time < 676767.0):
                break
    if (mcmf_time < 676767.0 and opt_time < 676767.0):
                break


    print(f"Iteration {iter} simulation complete. Total GPU Time: {sorted_timings[-1]+time_prev:.2f}ms")

print(f"MCMF done in {mcmf_time}ms and Opt done in {opt_time}ms")

for p in [d_X, d_Y, d_W, d_grads]:
    check(hip.hipFree(p))
for e_start, e_stop in zip(start_events, stop_events):
    check(hip.hipEventDestroy(e_start))
    check(hip.hipEventDestroy(e_stop))

