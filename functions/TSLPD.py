import numpy as np
import random
import timeit
import pandas as pd

from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

# ============================================================
# 2. Plugin estimator for SBM block probability matrix
# ============================================================
def plugin_estimator(A_mean, K, labels):
    N = A_mean.shape[0]
    Z = np.eye(K)[labels]
    O_mat = Z.T @ A_mean @ Z
    N_mat = Z.T @ np.ones((N, N)) @ Z
    B_hat = O_mat / np.maximum(N_mat, 1e-12)
    return B_hat

# ============================================================
# 3. Segment-level CBIC
# ============================================================
def CBIC(A_sample, K_max, K_min=2, sparse=True):
    A_mean = np.mean(A_sample, axis=0)
    N = A_mean.shape[0]
    L = len(A_sample)
    K_candidates = np.arange(K_min, K_max + 1)
    cbic_scores = {}
    loglik_scores = {}
    clusters_set = {}
    
    if sparse:
        degree_vec = np.sum(A_mean, axis=0)
        delta = np.mean(degree_vec) / N
        A_new_mean = 0.1 * delta * np.ones((N, N)) + A_mean
        U, s, _ = svds(A_new_mean, k=K_max)
    else:
        U, s, _ = svds(A_mean, k=K_max)

    idx_sorted = np.argsort(-s)
    U_sorted = U[:, idx_sorted]

    for K in K_candidates:

        V = U_sorted[:, :K]
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)

        est_labels = KMeans(
            n_clusters=K,
            n_init=10,
            random_state=123
        ).fit(V).labels_

        B_hat = plugin_estimator(A_mean, K, est_labels)

        Z = np.eye(K)[est_labels]
        P = Z @ B_hat @ Z.T
        P = np.clip(P, 1e-8, 1 - 1e-8)

        log_likelihood = 0.0
        for A in A_sample:
            log_likelihood += np.sum(
                A * np.log(P) + (1 - A) * np.log(1 - P)
            ) / 2

        penalty = K * (K + 1) / 2 * np.log(L * N) + N * np.log(K)

        cbic_scores[K] = log_likelihood - penalty
        loglik_scores[K] = log_likelihood
        clusters_set[K] = est_labels

    best_K = max(cbic_scores, key=cbic_scores.get)

    best_cbic_score = cbic_scores[best_K]
    best_loglik = loglik_scores[best_K]
    est_labels = clusters_set[best_K]

    return best_K, best_cbic_score, best_loglik, est_labels


# ============================================================
# 4. Single change point detection
# ============================================================
def LCPD(A_seq, Tt, K_max, K_min=2, sparse=True, min_cut=10, n_workers=8):
    time_start = timeit.default_timer()

    if Tt <= 2 * min_cut:
        raise ValueError(f"T={Tt} is too small for min_cut={min_cut}.")

    tau_seq = np.arange(min_cut, Tt - min_cut)

    results = {}
    loglik_results = {}
    clusters_estimation = {}

    def _cp_task(tau, A_seq, K_max, K_min, sparse):
        with threadpool_limits(limits=1):

            A1 = A_seq[:tau]
            A2 = A_seq[tau:]

            K1, obj1, loglik1, est_labels_1 = CBIC(
                A1, K_max, K_min=K_min, sparse=sparse
            )

            K2, obj2, loglik2, est_labels_2 = CBIC(
                A2, K_max, K_min=K_min, sparse=sparse
            )

            obj_sum = obj1 + obj2
            loglik_sum = loglik1 + loglik2

            clusters_1 = {K1: est_labels_1}
            clusters_2 = {K2: est_labels_2}

            return tau, obj_sum, loglik_sum, clusters_1, clusters_2

    results_list = Parallel(n_jobs=n_workers, backend="loky")(
        delayed(_cp_task)(tau, A_seq, K_max, K_min, sparse)
        for tau in tau_seq
    )

    for tau, obj_sum, loglik_sum, clusters_1, clusters_2 in results_list:
        results[tau] = obj_sum
        loglik_results[tau] = loglik_sum
        clusters_estimation[tau] = [clusters_1, clusters_2]

    est_tau = max(results, key=results.get)

    cbic_score = results[est_tau]
    loglik_score = loglik_results[est_tau]

    est_clusters_1, est_clusters_2 = clusters_estimation[est_tau]

    time_end = timeit.default_timer()
    time_used = time_end - time_start

    return est_tau, cbic_score, loglik_score, est_clusters_1, est_clusters_2, time_used

# ============================================================
# 5. Multiple candidate change points for a given Mn
# ============================================================
def CPD_for_Mn(A_list, T, Mn, K_max, K_min=2, sparse=True,
               min_cut=10, rng=None, n_workers=8):
    if rng is None:
        rng = np.random.default_rng()

    if Mn < 0:
        raise ValueError("Mn must be >= 0, because Mn is the candidate number of change points.")

    if Mn == 0:
        best_K, cbic_score, loglik_score, est_labels = CBIC(
            A_list, K_max, K_min=K_min, sparse=sparse
        )

        est_tau_set = []
        clusters_set = [{best_K: est_labels}]

        return est_tau_set, cbic_score, loglik_score, clusters_set

    sorted_indices = np.round(
        np.linspace(0, T, Mn + 1)
    ).astype(int)

    sorted_indices = np.unique(sorted_indices)

    if sorted_indices[0] != 0:
        sorted_indices = np.concatenate(([0], sorted_indices))

    if sorted_indices[-1] != T:
        sorted_indices = np.concatenate((sorted_indices, [T]))

    est_tau_set = []
    clusters_set = []

    obj_value = 0.0
    loglik_value = 0.0

    for m in range(len(sorted_indices) - 1):
        
        #m=1
        start = int(sorted_indices[m])
        end = int(sorted_indices[m + 1])

        A_seq = A_list[start:end]
        Tt = len(A_seq)

        if Tt <= 2 * min_cut:
            continue

        tau_value, cbic_score, loglik_score, est_clusters_1, est_clusters_2, _ = LCPD(
            A_seq=A_seq,
            Tt=Tt,
            K_max=K_max,
            K_min=K_min,
            sparse=sparse,
            min_cut=min_cut,
            n_workers=n_workers
        )
        
        est_tau = start + int(tau_value)
        est_tau_set.append(est_tau)

        obj_value += cbic_score
        loglik_value += loglik_score

        clusters_set.append((est_clusters_1, est_clusters_2))

    est_tau_set = sorted(set(est_tau_set))

    return est_tau_set, obj_value, loglik_value, clusters_set


# ============================================================
# Global score for candidate CP set
# ============================================================
def global_score_for_cp_set(A_list, T, cp_set, K_max, K_min=2,
                            sparse=True, min_seg_len=10, cache=None):
    
    if cache is None:
        cache = {}
        
    cp_set = sorted(set(int(round(x)) for x in cp_set if 0 < int(round(x)) < T))
    boundaries = [0] + cp_set + [T]

    # Avoid extremely short segments
    seg_lengths = np.diff(boundaries)
    if np.any(seg_lengths < min_seg_len):
        return {
            "valid": False,
            "segment_cbic_score": -np.inf,
            "sum_of_likelihood": -np.inf,
            "segments": [],
            "segment_Ks": [],
            "clusters_set": []
        }

    total_cbic = 0.0
    total_loglik = 0.0
    segments = []
    segment_Ks = []
    clusters_set = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):

        key = (int(start), int(end))

        if key not in cache:
            best_K, cbic_score, loglik_score, est_labels = CBIC(
                A_list[start:end],
                K_max=K_max,
                K_min=K_min,
                sparse=sparse
            )

            cache[key] = {
                "best_K": best_K,
                "cbic_score": cbic_score,
                "loglik_score": loglik_score,
                "est_labels": est_labels
            }

        res = cache[key]

        total_cbic += res["cbic_score"]
        total_loglik += res["loglik_score"]

        segments.append((start, end))
        segment_Ks.append(res["best_K"])
        clusters_set.append({res["best_K"]: res["est_labels"]})

    return {
        "valid": True,
        "segment_cbic_score": float(total_cbic),
        "sum_of_likelihood": float(total_loglik),
        "segments": segments,
        "segment_Ks": segment_Ks,
        "clusters_set": clusters_set
    }


def TSLPD(A_list, Mn_set, K_max, K_min=2, sparse=True, min_cut=10, rng=None, n_workers=8):    
    time_start = timeit.default_timer()
    # ============================================================
    # Basic dimensions
    # ============================================================
    T = len(A_list)
    N = A_list[0].shape[0]

    omega = np.log(N) * np.log(T)
    
    # ============================================================
    # Step 1: generate candidate results (former Ours)
    # ============================================================
    candidate_results = []
    segment_cache = {}

    for Mn in Mn_set:

        est_tau_set, _, _, _ = CPD_for_Mn(
            A_list=A_list,
            T=T,
            Mn=Mn,
            K_max=K_max,
            K_min=K_min,
            sparse=sparse,
            min_cut=min_cut,
            rng=rng,
            n_workers=n_workers
        )

        score_res = global_score_for_cp_set(
            A_list=A_list,
            T=T,
            cp_set=est_tau_set,
            K_max=K_max,
            K_min=K_min,
            sparse=sparse,
            min_seg_len=min_cut,
            cache=segment_cache
        )

        candidate_results.append({
            "Mn": int(Mn),
            "m_estimated": len(est_tau_set),
            "est_tau_set": est_tau_set,
            "segment_cbic_score": float(score_res["segment_cbic_score"]),
            "sum_of_likelihood": float(score_res["sum_of_likelihood"]),
            "segments": score_res["segments"],
            "segment_Ks": score_res["segment_Ks"],
            "clusters_set": score_res["clusters_set"]
        })

    # ============================================================
    # Step 2: IC selection 
    # ============================================================
    for res in candidate_results:
        m_penalty = len(res["est_tau_set"])
        res["omega"] = float(omega)
        res["IC_score"] = res["segment_cbic_score"] - m_penalty * omega

    best_res = max(candidate_results, key=lambda x: x["IC_score"])

    time_used = timeit.default_timer() - time_start

    return best_res, time_used



