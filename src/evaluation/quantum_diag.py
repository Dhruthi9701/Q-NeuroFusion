r"""Empirical Quantum Kernel Concentration & Barren Plateau Diagnostics.

Directly verifies Thanasilp, Wang, Cerezo & Holmes (Nature Communications, 2024):
1. Off-diagonal quantum kernel variance `Var_{i != j}[K_n(x_i, x_j)]` across increasing
   qubit counts `n`, demonstrating exponential concentration toward a constant value.
2. Variational parameter gradient variance `Var[d<O>/dtheta]` comparing LOCAL Pauli-Z
   observables (`1/n sum_q <Z_q>`) vs GLOBAL tensor-product observable (`<Z^{\otimes n}>`).
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np
import pennylane as qml
import torch


