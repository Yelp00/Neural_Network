import numpy as np

class MSE:
    def formula(self):
        return np.mean((self.y - self.y_pred) ** 2)
    
    def grad(self,y,y_pred):
        self.y = y
        self.y_pred = y_pred        
        return (2 / self.y.shape[0]) * (self.y_pred - self.y)
    

class MAE:
    def formula(self):
        return np.mean(np.abs(self.y - self.y_pred))

    def grad(self, y, y_pred):
        self.y = y
        self.y_pred = y_pred
        return np.sign(self.y_pred - self.y) / self.y.shape[0]


class Huber:
    def __init__(self, delta=1.0):
        self.delta = delta

    def formula(self):
        e = np.abs(self.y_pred - self.y)
        cuadratica = 0.5 * (e ** 2)
        lineal = self.delta * (e - 0.5 * self.delta)
        return np.mean(np.where(e <= self.delta, cuadratica, lineal))

    def grad(self, y, y_pred):
        self.y = y
        self.y_pred = y_pred
        diff = self.y_pred - self.y
        step = np.where(np.abs(diff) <= self.delta, diff, self.delta * np.sign(diff))
        return step / self.y.shape[0]
    
    
class BinaryCrossEntropy:
    def __init__(self, eps=1e-12):
        self.eps = eps

    def formula(self):
        return -np.mean(self.y * np.log(self.p) + (1.0 - self.y) * np.log(1.0 - self.p))

    def grad(self, y, y_pred):
        self.y = y
        self.p = np.clip(y_pred, self.eps, 1.0 - self.eps)
        return ((self.p - self.y) / (self.p * (1.0 - self.p))) / self.y.shape[0]


class CategoricalCrossEntropy:
    def __init__(self, eps=1e-12):
        self.eps = eps

    def formula(self):
        return -np.mean(np.sum(self.y * np.log(self.p), axis=1))

    def grad(self, y, y_pred):
        if y.ndim == 1:
            self.y = np.eye(y_pred.shape[1])[y]
        else:
            self.y = y
        self.p = np.clip(y_pred, self.eps, 1.0 - self.eps)
        return -(self.y / self.p) / self.y.shape[0]
