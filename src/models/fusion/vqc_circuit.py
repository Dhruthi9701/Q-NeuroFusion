r"""Option C (Quantum Ablation): Shallow Data-Reuploading VQC with Local Pauli-Z Observables.

Grounded in Thanasilp, Wang, Cerezo & Holmes (Nature Communications, 2024):
- Restricts qubit count to trainable regime (`n_qubits` in {4, 8, 12})
- Uses scaled angle + pairwise ZZ entangling feature map (`ZZFeatureMap`-style)
- Measures strictly LOCAL single-qubit `<Z_i>` observables rather than global `<Z^{\otimes n}>`
  to avoid exponential concentration and measurement-induced barren plateaus.
- Uses PennyLane's native vectorized PyTorch backpropagation over `(Batch, n_qubits)` tensors.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


