import numpy as np
from Loss_functions import BinaryCrossEntropy, CategoricalCrossEntropy

class Neural_network:
    def __init__(self,layers:list, lr, loss_function=BinaryCrossEntropy):
        self.layers = layers
        self.lr = lr
        self.loss_function = loss_function() if isinstance(loss_function, type) else loss_function
                    
    def train(self, X_train, y, epochs, batch_size=32):
        for e in range(epochs):
            idx = np.random.permutation(len(X_train))
            X_shuf = X_train[idx]
            y_shuf = y[idx]

            loss_sum = 0.0
            steps = 0
            for start in range(0, len(X_train), batch_size):
                xb = X_shuf[start:start + batch_size]
                yb = y_shuf[start:start + batch_size]
                out = xb
                
                for layer in self.layers:
                    out = layer.forward(out)
                if not isinstance(self.loss_function, CategoricalCrossEntropy):
                    assert yb.shape == out.shape, f"y={yb.shape}, out={out.shape}"
                
                grad = self.loss_function.grad(yb, out)
                loss_sum += self.loss_function.formula()
                steps += 1

                for layer in reversed(self.layers):
                    grad = layer.backward(self.lr, grad)

            print(f"Epoca: {e} | error: {loss_sum / steps:.4f}")        
                
    def test(self,X_test):
        pred = X_test
        for layer in self.layers:
            pred = layer.forward(pred)
        return pred
            