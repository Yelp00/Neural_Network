# Neural Network from Scratch

A neural network built from scratch in Python with NumPy to understand forward propagation, loss functions, backpropagation, and gradient descent.

## Features
- Dense layers with forward and backward propagation
- Activations: Sigmoid, ReLu, Softmax
- Losses: MSE, MAE, Huber, Binary Cross-Entropy, Categorical Cross-Entropy
- Mini-batch gradient descent

## Project structure
- `Layers.py`: dense layer
- `Activations_functions.py`: activation functions
- `Loss_functions.py`: loss functions
- `Neural_network.py`: training and prediction
- `test_manual_gates.py`: XOR and OR with a manual training loop
- `test_neural_network.py`: XOR using `Neural_network`
- `test_cce.py`: MNIST digit classification

## Requirements
Python 3 and the packages in `requirements.txt`. Keras and TensorFlow are only needed to load MNIST; the network itself uses NumPy.

## Results
MNIST test accuracy: **92.19%** (784-128-10, ReLU and Softmax, lr = 0.05, batch size 128, 15 epochs)

## Next steps
- Try other weight initializations