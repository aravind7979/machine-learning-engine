import numpy as np

class DenseLayer:
    def __init__(self, n_inputs: int, n_neurons: int, activation: str = "sigmoid"):
        self.weights = np.random.randn(n_inputs, n_neurons) * 0.1

        self.biases = np.zeros((1, n_neurons))

        self.activation = activation

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.z = np.dot(inputs, self.weights) + self.biases

        if self.activation == "sigmoid":
            self.output = 1.0 / (1.0 + np.exp(-self.z))
        elif self.activation == "relu":
            self.output = np.maximum(0, self.z)
        else:
            self.output = self.z

        return self.output

if __name__ == "__main__":
    np.random.seed(42)

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    hidden_layer = DenseLayer(n_inputs=2, n_neurons=3, activation="relu")
    output_layer = DenseLayer(n_inputs=3, n_neurons=1, activation="sigmoid")

    hidden_output = hidden_layer.forward(X)
    predictions = output_layer.forward(hidden_output)

    print("Raw Hidden Z (before ReLU):\n", hidden_layer.z)
    print("\nAfter ReLU:\n", hidden_output)

    print("\nInput Batch Shape:        ", X.shape)
    print("Hidden Layer Output Shape:", hidden_output.shape)
    print("Final Output Shape:       ", predictions.shape)
    print("\nPredictions:\n", predictions)