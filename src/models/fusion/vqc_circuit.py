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


class LocalObservableVQCFusion(nn.Module):
    """Hybrid Variational Quantum Circuit multimodal fusion module."""

    def __init__(
        self,
        token_dim: int = 32,
        num_modalities: int = 5,
        n_qubits: int = 8,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_modalities = num_modalities
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Compress multimodal tokens into bounded [-pi/2, pi/2] angles to prevent kernel wrap-around
        self.pre_net = nn.Sequential(
            nn.Linear(token_dim * num_modalities + num_modalities, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, n_qubits),
            nn.Tanh(),
        )

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _vqc_qnode(inputs: torch.Tensor, weights: torch.Tensor):
            # ZZFeatureMap-style encoding (Hadamard + RZ + nearest-neighbor ZZ interaction)
            for q in range(n_qubits):
                qml.Hadamard(wires=q)
                qml.RZ(np.pi * inputs[..., q], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
                qml.RZ(0.5 * np.pi * inputs[..., q] * inputs[..., q + 1], wires=q + 1)
                qml.CNOT(wires=[q, q + 1])

            # Shallow hardware-efficient variational ansatz
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

            # Strictly local Pauli-Z expectation values <Z_q> in [-1, 1]
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self._qnode = _vqc_qnode
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        # Small initialization around identity avoids initial barren plateau trap
        self.q_weights = nn.Parameter(0.05 * torch.randn(weight_shape))

        self.post_net = nn.Linear(n_qubits, token_dim)
        self.res_proj = nn.Linear(token_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)
