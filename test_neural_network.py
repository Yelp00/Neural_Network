import numpy as np
from Activations_functions import Sigmoid
from Layers import Layer
from Neural_network import Neural_network

seed = 3
np.random.seed(seed)

X = np.array([[0,0],
            [0,1],
            [1,0],
            [1,1]])
y_xor = np.array([[0], [1], [1], [0]])

model = Neural_network([
    Layer(2, 4, Sigmoid()),
    Layer(4, 1, Sigmoid()),
], 1)

model.train(X,y_xor,2000)
print(model.test(X))
