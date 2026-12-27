import numpy as np
from Activations_functions import Sigmoid

class Layer:
    def __init__(self, n_in, n_out, activation = Sigmoid):
        self.w = np.random.randn(n_in, n_out)
        self.b = np.zeros((1, n_out))
        self.activation = activation() if isinstance(activation, type) else activation
                
    def forward(self, X):
        self.input = X
        self.z = X @ self.w + self.b
        self.a = self.activation.forward(self.z)
        return self.a
    
    def backward(self, lr, gradient):
        gradient = self.activation.backward(gradient)
        grad_input = gradient @ self.w.T    
    
        self.w -= lr *(self.input.T @ gradient)
        self.b -= lr *(np.sum(gradient, axis=0, keepdims=True))
        return grad_input