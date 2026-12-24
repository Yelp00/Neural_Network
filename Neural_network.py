import numpy as np

class Neural_network:
    def __init__(self,layers:list, lr):
        self.layers = layers
        self.lr = lr
    
    def train(self, X_train, y, epochs):
        y = y.reshape(-1,1)
        for e in range(epochs):
            out = X_train
            for layer in self.layers:
                out = layer.forward(out)

            if e % 100 == 0:
                loss = 0.5 * np.mean((out - y) ** 2)
                print(f"Epoca: {e} | error: {loss:.4f}")
      
            grad = (out - y) / len(X_train)

            for layer in reversed(self.layers):
                grad = layer.backward(self.lr, grad)
                
    def test(self,X_test):
        pred = X_test
        for layer in self.layers:
            pred = layer.forward(pred)
        return pred
            