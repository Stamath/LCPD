import numpy as np
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import timeit

# Plugin estimator: estimates block probability matrix
def plugin_estimator(A_mean, K, labels):
    N = A_mean.shape[0]
    Z = np.eye(K)[labels]
    O_mat = Z.T @ A_mean @ Z
    N_mat = Z.T @ np.ones((N, N)) @ Z
    P_hat = O_mat / N_mat
    return P_hat

def compute_cbic_for_K(U, K, A_sample, A_mean, N):
    """
    Compute the CBIC score for a given K.
    """
    # Extract the first K singular vectors
    V = U[:,:K]    
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)

    # Perform KMeans clustering on the singular vectors
    labels = KMeans(n_clusters=K).fit(V).labels_
    
    # Estimate the community structure
    B_hat = plugin_estimator(A_mean, K, labels)
    
    # Construct the probability matrix P from the labels
    Z = np.eye(K)[labels]
    P = Z @ B_hat @ Z.T
    P = np.clip(P, 1e-8, 1 - 1e-8)

    # Log-likelihood over all graphs
    log_likelihood = 0
    for A in A_sample:
        log_likelihood += np.sum(A * np.log(P) + (1 - A) * np.log(1 - P)) / 2

    # Penalized likelihood: Community BIC
    L = len(A_sample)
    penalty = K * (K + 1) / 2 * np.log(L * N) + N * np.log(K)
    CBIC_score= log_likelihood - penalty
    
    # Compute the CBIC score
    return CBIC_score, labels

def CBIC(A_sample, K_max, K_min=2, sparse=True):
    # Compute the mean adjacency matrix
    A_mean = np.mean(A_sample, axis=0)
    N = A_mean.shape[0]
    K_candidates = np.arange(K_min, K_max + 1)
    cbic_scores = {}
    clusters_set= {}

    # Compute the leading K_max singular vectors
    if sparse:
        degree_vec = np.sum(A_mean, axis=0)
        delta = np.mean(degree_vec) / N
        A_new_mean = 0.1 * delta * np.ones((N, N)) + A_mean
        U, s, _ = svds(A_new_mean, k=K_max)
    else:
        U, s, _ = svds(A_mean, k=K_max)

    # Sort singular values in descending order
    idx_sorted = np.argsort(-s)
    U_sorted= U[:, idx_sorted]
    
    for K in K_candidates:
        cbic_score, est_labels = compute_cbic_for_K(U_sorted, K, A_sample, A_mean, N)
        cbic_scores[K] = cbic_score
        clusters_set[K]= est_labels

    # Identify the best K based on the maximum CBIC score
    best_K = max(cbic_scores, key=cbic_scores.get)
    scores= cbic_scores[best_K]
    est_labels= clusters_set[best_K]
    
    return best_K, scores, est_labels


# Plugin estimator: estimates block probability matrix P
def compute_change_point_for_tau(tau, A_seq, K_max, K_min, sparse):
    # Split the sequence into two segments at tau
    A1 = A_seq[:tau]
    A2 = A_seq[tau:]

    # Run CBIC on both segments
    K1, obj1, est_labels_1 = CBIC(A1, K_max, K_min, sparse)
    K2, obj2, est_labels_2 = CBIC(A2, K_max, K_min, sparse)
    cbic_value= obj1 + obj2
    # The community structure after change point 
    clusters_1= {K1: est_labels_1}
    clusters_2 = {K2: est_labels_2}
    # Return the sum of the two CBIC scores
    return tau, cbic_value, clusters_1, clusters_2

def LCPD(A_seq, T, K_max, K_min=2, sparse=True):
    # Start timing
    time_start = timeit.default_timer()
    tau_seq= np.arange(10,T-9)
    results = {}
    clusters_estimation = {}
    # Parallelize the CBIC computation for each tau in tau_seq
    def _cp_task(tau, A_seq, K_max, K_min, sparse):
        # keep BLAS/OpenMP single-threaded inside each worker
        with threadpool_limits(limits=1):
            return compute_change_point_for_tau(tau, A_seq, K_max, K_min, sparse)
    # run in parallel
    N_WORKERS = min(8, len(tau_seq))
    results_list = Parallel(n_jobs = N_WORKERS, backend="loky")(
        delayed(_cp_task)(tau, A_seq, K_max, K_min, sparse) for tau in tau_seq
    )
    # collect results
    for tau, obj_sum, clusters_1, clusters_2 in results_list:
        results[tau] = obj_sum
        clusters_estimation[tau] = [clusters_1, clusters_2]

    # Identify the tau with the highest CBIC score
    est_tau = max(results, key=results.get)
    est_clusters_1, est_clusters_2 = clusters_estimation[est_tau]
    
    # Stop timing
    time_end = timeit.default_timer()
    time_used = time_end - time_start
    
    # the change point estimation and the clusters before and after the change point
    return est_tau, est_clusters_1, est_clusters_2, time_used




