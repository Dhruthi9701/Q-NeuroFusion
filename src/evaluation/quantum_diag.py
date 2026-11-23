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


def run_quantum_concentration_diagnostics(
    qubit_grid: Sequence[int] = (4, 6, 8, 10, 12),
    n_pairs: int = 24,
    n_grad_trials: int = 20,
    n_layers: int = 3,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Measure kernel concentration and local-vs-global gradient variance across qubit counts."""
    rng = np.random.default_rng(seed)
    results: List[Dict[str, float]] = []

    for n_q in qubit_grid:
        dev = qml.device("default.qubit", wires=n_q)

        @qml.qnode(dev)
        def _state_qnode(x: np.ndarray):
            for q in range(n_q):
                qml.Hadamard(wires=q)
                qml.RZ(np.pi * x[q], wires=q)
            for q in range(n_q - 1):
                qml.CNOT(wires=[q, q + 1])
                qml.RZ(0.5 * np.pi * x[q] * x[q + 1], wires=q + 1)
                qml.CNOT(wires=[q, q + 1])
            return qml.state()

        # 1. Off-diagonal fidelity kernel entries K(x, x') = |<phi(x)|phi(x')>|^2
        samples = rng.uniform(-1.0, 1.0, size=(n_pairs, 2, n_q))
        kernel_vals = []
        for p_idx in range(n_pairs):
            psi_a = _state_qnode(samples[p_idx, 0])
            psi_b = _state_qnode(samples[p_idx, 1])
            fidelity = float(np.abs(np.vdot(psi_a, psi_b)) ** 2)
            kernel_vals.append(fidelity)

        kernel_var = float(np.var(kernel_vals))
        kernel_mean = float(np.mean(kernel_vals))

        # 2. Local vs Global observable gradient variance under random parameter initialization
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _local_cost(x_in: torch.Tensor, weights: torch.Tensor):
            for q in range(n_q):
                qml.Hadamard(wires=q)
                qml.RZ(x_in[q], wires=q)
            qml.StronglyEntanglingLayers(weights, wires=range(n_q))
            return [qml.expval(qml.PauliZ(q)) for q in range(n_q)]

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _global_cost(x_in: torch.Tensor, weights: torch.Tensor):
            for q in range(n_q):
                qml.Hadamard(wires=q)
                qml.RZ(x_in[q], wires=q)
            qml.StronglyEntanglingLayers(weights, wires=range(n_q))
            obs = qml.PauliZ(0)
            for q in range(1, n_q):
                obs = obs @ qml.PauliZ(q)
            return qml.expval(obs)

        w_shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_q)
        local_grads = []
        global_grads = []

        for _ in range(n_grad_trials):
            x_t = torch.tensor(rng.uniform(-np.pi, np.pi, size=(n_q,)), dtype=torch.float64)
            w_init = rng.uniform(0.0, 2.0 * np.pi, size=w_shape)

            w_loc = torch.tensor(w_init, dtype=torch.float64, requires_grad=True)
            loc_out = torch.stack(_local_cost(x_t, w_loc)).mean()
            loc_out.backward()
            local_grads.append(float(w_loc.grad[0, 0, 0].item()))

            w_glob = torch.tensor(w_init, dtype=torch.float64, requires_grad=True)
            glob_out = _global_cost(x_t, w_glob)
            glob_out.backward()
            global_grads.append(float(w_glob.grad[0, 0, 0].item()))

        results.append(
            {
                "n_qubits": int(n_q),
                "kernel_offdiag_mean": kernel_mean,
                "kernel_offdiag_var": kernel_var,
                "local_z_grad_var": float(np.var(local_grads)),
                "global_z_grad_var": float(np.var(global_grads)),
            }
        )

    return results
