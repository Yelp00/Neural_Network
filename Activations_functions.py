import numpy as np

class Relu:
    def forward(self, x):
        self.input = x
        self.output = np.maximum(0, x)
        return self.output
    
    def backward(self, gradient):
        return gradient*(self.input > 0)    
    
     
class Sigmoid:
    def forward(self, x):
        self.output = 1 /(1 + np.exp(-x))
        return self.output
    
    def backward(self, gradient):
        return gradient*self.output*(1-self.output)
    
    
class Softmax:
    def forward(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        self.output = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self.output
    
    def backward(self, gradient):
        return self.output * (gradient - np.sum(self.output * gradient, axis=1, keepdims=True))


    