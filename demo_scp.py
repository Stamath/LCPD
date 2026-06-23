import numpy as np
import sys
import os

# Add local "functions" folder to system path so that we can import user-defined modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'functions'))

from LCPD import LCPD # change-point detection method for dynamic networks
from sklearn.metrics import confusion_matrix # for clustering evaluation
from scipy.optimize import linear_sum_assignment # Hungarian algorithm for label matching


def MisRate(labelhat,label):
    # Step 1: Calculate the confusion matrix
    confusion_mat = confusion_matrix(labelhat,label)
    N = len(label)
    # Step 2: Use linear_sum_assignment to find the optimal permutation
    row_ind, col_ind = linear_sum_assignment(-confusion_mat)
    permuted_confusion_mat = confusion_mat[row_ind][:,col_ind]
    diagonal_sum = np.sum(np.diag(permuted_confusion_mat))
    return 1-diagonal_sum/N

# Stochastic Block Model (SBM) data generator
def SBM(labels, rho, beta):
    N = len(labels)
    K = len(np.unique(labels))
    Theta = beta * np.ones((K, K)) + (1-beta) * np.eye(K)
    
    P = rho * Theta
    Prob_mat = P[labels][:, labels]
    
    RM = np.triu(np.random.rand(N, N))
    RM = RM + RM.T - np.diag(np.diag(RM))
    # Bernoulli sampling
    A = (RM < Prob_mat).astype(float)
    np.fill_diagonal(A, 0)    
    return A

# ============================================================
# Simulation setup: single change-point detection
# ============================================================

# number of observed networks (time points)
T = 100

# number of nodes
N = 100

# number of clusters
K1 = K2 = 3

# network sparsity level
rho1 = rho2 = 0.003

# within/between community separation
beta1 = beta2 = 0.2

# community proportions (before change point)
Pi1 = np.array([0.3, 0.3, 0.4])

# community proportions (after change point)
Pi2 = np.array([0.3, 0.4, 0.3])

# candidate range for number of clusters in LCPD
K_max, K_min = 10, 2

# true change point location (midpoint of sequence)
tau_true = int(0.5 * T)

# Generate node labels (depends on N)
np.random.seed(2026000)
# node labels before change point
labels_1 = np.random.choice(K1, N, p=Pi1)
# node labels after change point
labels_2 = np.random.choice(K2, N, p=Pi2)

# Generate dynamic network sequence
A_list = []

for t in range(T):
    # choose corresponding latent structure
    labels = labels_1 if t < tau_true else labels_2
    # generate adjacency matrix under SBM
    A_list.append(SBM(labels, rho1, beta1) if t < tau_true else SBM(labels_2, rho2, beta2))
    
# Apply change-point detection method (LCPD)
est_tau, clusters_1, clusters_2, _ = LCPD(A_list, T, K_max, K_min=2, sparse=True)

# Output results
print("estimated change point:", est_tau)

print("pre-change clusters:", clusters_1)

print("post-change clusters:", clusters_2)














