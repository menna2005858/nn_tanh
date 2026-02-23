

import random
import math

class NeuralNetwork:
    def __init__(self, seed=None):
        if seed is not None:
            random.seed(seed)

        # Initialize weights [-0.5, 0.5]
        self.w_ih = [[random.uniform(-0.5, 0.5) for _ in range(2)] for _ in range(2)]
        self.w_ho = [[random.uniform(-0.5, 0.5) for _ in range(2)] for _ in range(2)]

        self.b1 = 0.5
        self.b2 = 0.7
        self.learning_rate = 0.5

    def tanh(self, x):
        return math.tanh(x)

    def tanh_derivative(self, output):
        return 1 - output ** 2

    def forward(self, inputs):
        self.hidden_out = [self.tanh(sum(inputs[i] * self.w_ih[h][i] for i in range(2)) + self.b1) for h in range(2)]
        self.output_out = [self.tanh(sum(self.hidden_out[h] * self.w_ho[o][h] for h in range(2)) + self.b2) for o in range(2)]
        return self.output_out

    def calculate_error(self, targets):
        return sum(0.5 * (targets[o] - self.output_out[o]) ** 2 for o in range(2))

    def backward(self, inputs, targets):
        output_deltas = [(self.output_out[o] - targets[o]) * self.tanh_derivative(self.output_out[o]) for o in range(2)]
        hidden_deltas = [sum(output_deltas[o] * self.w_ho[o][h] for o in range(2)) * self.tanh_derivative(self.hidden_out[h]) for h in range(2)]

        for o in range(2):
            for h in range(2):
                self.w_ho[o][h] -= self.learning_rate * output_deltas[o] * self.hidden_out[h]

        for h in range(2):
            for i in range(2):
                self.w_ih[h][i] -= self.learning_rate * hidden_deltas[h] * inputs[i]


# -------- Run Training Loop --------
nn = NeuralNetwork(seed=42)
inputs = [0.05, 0.10]
targets = [0.01, 0.99]

for step in range(1, 101):
    nn.forward(inputs)
    nn.backward(inputs, targets)

    if step % 10 == 0:
        error = nn.calculate_error(targets)
        print(f"Step {step}: Output = {nn.output_out}, Error = {error:.6f}")
