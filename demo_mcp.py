import numpy as np

import pandas as pd

import sys
import os

# Add local "functions" folder to system path so that we can import user-defined modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'functions'))

from TSLPD import TSLPD # multiple change-point detection method for dynamic networks

# Stochastic Block Model data generator
def SBM(labels, rho, beta):
    N = len(labels)
    K = len(np.unique(labels))

    Theta = beta * np.ones((K, K)) + (1 - beta) * np.eye(K)
    P = rho * Theta

    Prob_mat = P[labels][:, labels]

    RM = np.triu(np.random.rand(N, N))
    RM = RM + RM.T - np.diag(np.diag(RM))

    A = (RM < Prob_mat).astype(float)
    np.fill_diagonal(A, 0)

    return A

# Hausdorff distance
def hausdorff_distance(cp, cp0, T=None, include_endpoints=True):
    A = sorted(set([] if cp is None else list(cp)))
    B = sorted(set([] if cp0 is None else list(cp0)))
    if include_endpoints and (T is not None):
        if 0.0 not in A:
            A.insert(0, 0.0)
        if float(T) not in A:
            A.append(float(T))
        if 0.0 not in B:
            B.insert(0, 0.0)
        if float(T) not in B:
            B.append(float(T))
    if len(A) == 0 and len(B) == 0:
        return 0.0
    if len(A) == 0:
        return float(T) if (T is not None) else float("inf")
    if len(B) == 0:
        return float(T) if (T is not None) else float("inf")
    def directed_sup_min(X, Y):
        sup_min = 0.0
        j = 0
        m = len(Y)
        for x in X:
            while j + 1 < m and abs(Y[j + 1] - x) <= abs(Y[j] - x):
                j += 1
            sup_min = max(sup_min, abs(Y[j] - x))
        return sup_min
    dA_B = directed_sup_min(A, B)
    dB_A = directed_sup_min(B, A)
    return float(max(dA_B, dB_A))


# the network size 
N = 300

# number of true change points
M = 2

# spacing between true change points
Delta = 60

# length of the time series
T = (M + 1) * Delta

# N=100
K1, K2, K3  = 2, 3, 5

Pi1 = np.ones((K1,)) / K1
Pi2 = np.ones((K2,)) / K2
Pi3 = np.ones((K3,)) / K3

# network density
rho = 0.003

# within/between community connectivity strength
beta = 0.2

# generate label vectors
seed = 2026000
np.random.seed(seed)

# generate community label assignments
labels_1 = np.random.choice(K1, N, p=Pi1)
labels_2 = np.random.choice(K2, N, p=Pi2)
labels_3 = np.random.choice(K3, N, p=Pi3)

K_max, K_min = 10, 2

# Candidate number of segments
Mn_set = np.arange(2,10,1)


# location of true change points (ensure they're integers)
tau_true = np.array([Delta, 2 * Delta], dtype=int)

# generate adjacency list A_list (one adjacency matrix per t)
A_list = []

for t in range(T):

    if t < tau_true[0]:
        A = SBM(labels_1, rho, beta)
        
    elif t < tau_true[1]:
        A = SBM(labels_2, rho, beta)

    else:
        A = SBM(labels_3, rho, beta)
    
    A_list.append(A)    

# run change-point detection algorithm (TSLPD)
# output: estimated change-point set
best_res, time_used = TSLPD(A_list, Mn_set, K_max)

est_tau_set = best_res["est_tau_set"]

print("Estimated change point set:", est_tau_set)


            
            
            
            