import numpy as np

from Activations_functions import Sigmoid, Relu
from Layers import Layer
from Neural_network import Neural_network

X = np.array([[0,0],
            [0,1],
            [1,0],
            [1,1]])
y_xor = np.array([[0], [1], [1], [0]])
np.random.seed(3)

model = Neural_network([
    Layer(2, 4, Sigmoid()),
    Layer(4, 1, Sigmoid()),
], 1)

model.train(X,y_xor,2000)
print(model.layers[0].a)
print(model.test(X))