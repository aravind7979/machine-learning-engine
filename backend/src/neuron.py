import math

def sigmoid(z: float):
    return 1 / (1 + math.exp(-z))

class SingleNeuron:
    def __init__(self, weights: list[float], bias: float):
        self.weights = weights
        self.bias = bias
   
    def forward(self, inputs: list[float]) -> float:
        weighted_sum = 0.0

        for x, w in zip(inputs, self.weights):
            weighted_sum += x*w

        z = weighted_sum + self.bias

        output = sigmoid(z)
        return output

add_neuron = SingleNeuron(weights=[3.0, 3.0], bias = -4.5)
# add_neuron2 = SingleNeuron(weights=[3.0, 3.0], bias = -1.5)

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]

for input in inputs:
    res = add_neuron.forward(input)
    print(f"{inputs}: {res:.4f}")