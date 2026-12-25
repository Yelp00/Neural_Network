import numpy as np
from Loss_functions import BinaryCrossEntropy
class Neural_network:
    def __init__(self,layers:list, lr, loss_function=None):
        self.layers = layers
        self.lr = lr
        if loss_function is None:
            self.loss_function = BinaryCrossEntropy() 
        else:
            self.loss_function = loss_function()
        
    def train(self, X_train, y, epochs):
        y = y.reshape(-1,1)
        for e in range(epochs):
            out = X_train
            for layer in self.layers:
                out = layer.forward(out)
            if e == 0:
                continue
            else:
                if (e) % 100 == 0:
                    loss = self.loss_function.formula()
                    print(f"Epoca: {e} | error: {loss:.4f}")
#########   
            grad = self.loss_function.grad(y,out)
#########
            for layer in reversed(self.layers):
                grad = layer.backward(self.lr, grad)
                
    def test(self,X_test):
        pred = X_test
        for layer in self.layers:
            pred = layer.forward(pred)
        return pred
            