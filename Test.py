from Layers import Layer
from Activations_functions import Sigmoid
import numpy as np

np.random.seed(42)

X = np.array([[0,0],
            [0,1],
            [1,0],
            [1,1]])
y_xor = np.array([[0], [1], [1], [0]])
y_or = np.array([[0], [1], [1], [1]])

layers = [
    Layer(2, 4, Sigmoid()),
    Layer(4, 1, Sigmoid()),
]

for _ in range(10000):
    out = X
    for layer in layers:
        out = layer.forward(out)

    grad = (out - y_xor) / len(X)

    for layer in reversed(layers):
        grad = layer.backward(1.0, grad)

pred = X
for layer in layers:
    pred = layer.forward(pred)

print(pred)
print((pred > 0.5).astype(int))