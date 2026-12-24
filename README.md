# Neural Network from Scratch

Implementing a neural network from scratch in Python using NumPy to understand forward propagation, loss functions, backpropagation, and gradient descent.

## Features
- Dense layers with forward and backward propagation
- Sigmoid and ReLU activations
- Mean squared error loss (scaled by 1/2)
- Full-batch gradient descent

## Project structure
- `Layers.py`: dense layer
- `Activations_functions.py`: Sigmoid and ReLU
- `Neural_network.py`: training and prediction
- `Test_1.py`: XOR example using `Neural_network`
- `Test.py`: XOR example with a manual training loop

## Requirements
Python 3 and NumPy.

## Next steps
- Test on a new dataset with a train/test split
- Add an accuracy metric
- Add more loss functions and activation functions
