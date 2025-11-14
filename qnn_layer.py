# qnn_layer.py
import pennylane as qml
from pennylane import numpy as np
import torch
from torch import nn

class QuantumLayer(nn.Module):
    def __init__(self, n_qubits=4):
        super().__init__()
        self.n_qubits = n_qubits
        self.dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def circuit(inputs, weights):
            # If inputs come batched (batch_size, 4)
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # Wrap as a TorchLayer with defined input shape
        weight_shapes = {"weights": (3, n_qubits, 3)}  # 3 layers of entanglement
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x):
        outputs = []
        for sample in x:  # each sample has shape (4,)
            outputs.append(self.q_layer(sample))
        return torch.stack(outputs)