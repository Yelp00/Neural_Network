import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from Loss_functions import CategoricalCrossEntropy
from Activations_functions import Relu, Softmax
from Neural_network import Neural_network
from Layers import Layer

seed = 3
np.random.seed(seed)

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train_flat = X_train.reshape(len(X_train), -1) / 255
X_test_flat = X_test.reshape(len(X_test), -1) / 255

layers = [
    Layer(784, 128,Relu),
    Layer(128,10,Softmax)]

model = Neural_network(layers,0.05,CategoricalCrossEntropy)
model.train(X_train_flat, y_train, 15,128)

y_pred = model.test(X_test_flat)
pred_classes = np.argmax(y_pred, axis=1)
accuracy = np.mean(pred_classes == y_test)
print(f"accuracy:{accuracy * 100:.2f}%")


t = (pred_classes == y_test)
t = np.where(t)[0]
random_indices = np.random.choice(t, size=5, replace=False)

fig, ax = plt.subplots(1, 5, figsize=(15, 6))
for i,idx in enumerate(random_indices):
    ax[i].imshow(X_test[idx], cmap="gray")
    prediction = pred_classes[idx]
    actual = y_test[idx]

    ax[i].set_title(f"Pred: {prediction}\nActual: {actual}")
    ax[i].axis("off")
plt.tight_layout()
plt.show()


e = (pred_classes != y_test)
e = np.where(e)[0]
random_e_indices = np.random.choice(e, size=5, replace=False)

fig, ax = plt.subplots(1, 5, figsize=(15, 4))
for i, idx in enumerate(random_e_indices):
    ax[i].imshow(X_test[idx], cmap="gray")
    prediction = pred_classes[idx]
    actual = y_test[idx]

    ax[i].set_title(f"Pred: {prediction}\nActual: {actual}")
    ax[i].axis("off")
plt.tight_layout()
plt.show()
