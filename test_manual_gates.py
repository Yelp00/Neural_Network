from Layers import Layer
from Activations_functions import Sigmoid
from Loss_functions import BinaryCrossEntropy
import numpy as np

seed = 3
np.random.seed(seed)

X = np.array([[0,0],
            [0,1],
            [1,0],
            [1,1]])
y_xor = np.array([[0], [1], [1], [0]])
y_or = np.array([[0], [1], [1], [1]])


loss_f = BinaryCrossEntropy()
for y in [y_xor, y_or]:
    layers = [
    Layer(2, 4, Sigmoid()),
    Layer(4, 1, Sigmoid()),
]
    
    for _ in range(10000):
        out = X
        for layer in layers:
            out = layer.forward(out)

        grad = loss_f.grad(y, out)

        for layer in reversed(layers):
            grad = layer.backward(1, grad)

    pred = X
    for layer in layers:
        pred = layer.forward(pred)

    print((pred > 0.5).astype(int))