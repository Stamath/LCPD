# LCPD: Likelihood-Based Change Point Detection in Dynamic Networks

This repository implements a likelihood-based change point detection method (**LCPD**) for analyzing the temporal evolution of community structures in dynamic networks.

---

## 📌 Overview

We study dynamic networks generated from dynamic stochastic block models (DSBM), where community structures evolve over time.

We propose **LCPD**, a likelihood-based method that detects change points by aggregating structural information at the community level, rather than relying on noisy edge-level signals.

To handle multiple change points, we further develop **TSLPD**, a two-stage procedure:

1. **Candidate Generation**: construct an overcomplete set of potential change points;
2. **Selection Step**: refine candidates using an information criterion.

This framework is particularly effective for sparse dynamic networks, where community-level signals are more stable than individual edges.

---

## 📂 Repository Structure

```text
LCPD/
│
├── demo_scp.py        # Single change point detection (LCPD)
├── demo_mcp.py        # Multiple change point detection (TSLPD)
│
└── functions/         # Core utilities for LCPD / TSLPD

