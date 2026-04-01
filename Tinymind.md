# Introduction
Years ago, I began writing C++ template libraries with the goal of instantiating and running neural networks and machine learning algorithms within embedded systems. I did not have an FPU (floating point unit), GPU (graphics processing unit), or any vectorized instructions(e.g. SIMD) at my disposal so I needed to ensure I could run these algorithms with only a very simple CPU. Memory to store code and data was also highly constrained in my environment. I didn't have room to store code and data that I wasn't going to use. I also did not have any standard math libraries available for tanh, sigmoid, etc. Therefore, tinymind uses lookup tables for all activation functions. Within the repository is the [source code](https://github.com/danmcleran/tinymind/blob/master/apps/activation/activationTableGenerator.cpp) for an application which generates all of the supported LUTs. Which LUTs get included is controlled via build switches to keep the generated binary image as small as possible.

My inspiration for these libraries was Andrei Alexandrescu's [Modern C++ Design](https://en.wikipedia.org/wiki/Modern_C%2B%2B_Design). This book was my first exposure to the power of C++ templates and [template metaprogramming](https://en.wikipedia.org/wiki/Template_metaprogramming). In the book he describes how to design your code using policy classes as template parameters to customize behavior. This fit my needs perfectly since I wanted the code to be scalable from one problem to the next (e.g. resolution, activation function(s), etc.) I also used this technique to make the code within these libraries as small and efficient as possible.

# What TinyMind Provides

Today, tinymind provides a comprehensive set of neural network and machine learning capabilities, all as header-only C++ templates:

## Network Architectures
- **Feed-forward neural networks** (`NeuralNetwork`, `MultilayerPerceptron`) with arbitrary depth and width
- **Recurrent neural networks** (`ElmanNeuralNetwork`, `RecurrentNeuralNetwork`) with configurable recurrent connection depth
- **LSTM networks** (`LstmNeuralNetwork`) with gated cell state, supporting single and multi-layer configurations
- **GRU networks** (`GruNeuralNetwork`) with 3-gate architecture -- ~25% less memory than LSTM per hidden neuron
- **Kolmogorov-Arnold Networks** (`KolmogorovArnoldNetwork`) with learnable B-spline activation functions on edges
- **Binary neural networks** (`BinaryDense`) with XNOR+popcount forward pass -- 32x weight memory reduction
- **Ternary neural networks** (`TernaryDense`) with {-1, 0, +1} weights -- 16x weight memory reduction

## Signal Processing Layers
- **1D convolution** (`Conv1D`) for time-series feature extraction
- **1D pooling** (`MaxPool1D`, `AvgPool1D`) for downsampling
- **Batch normalization** (`BatchNorm1D`) with learnable affine parameters
- **Dropout** regularization with training/inference mode toggle

## Training Policies
- **Adam** and **RMSprop** optimizers with adaptive learning rates
- **Gradient clipping** to prevent exploding gradients (critical for fixed-point)
- **L2 weight decay** (ridge regularization)
- **Learning rate scheduling** with step decay
- **Early stopping** for convergence detection
- **Teacher forcing / scheduled sampling** and **truncated BPTT** for recurrent training

## Fixed-Point Arithmetic
- **Q-Format** (`QValue`) template supporting Q8.8, Q16.16, Q24.8, Q32.32, and more (up to 128-bit)
- Also supports `float` and `double` as value types for prototyping

## Q-Learning
- **Tabular Q-learning** with configurable reward and learning policies
- **Deep Q-Network (DQN)** with neural network function approximation
- **Dyna-Q** hybrid model-free/model-based learning

## Weight Interoperability
- **Weight import/export** in CSV and binary formats for all network types
- **PyTorch integration** -- train in PyTorch, export weights, deploy in tinymind C++

# Wiki Contents

- [Q-Format](https://github.com/danmcleran/tinymind/wiki/Q-Format) -- Fixed-point arithmetic with QValue templates
- [Tinymind Neural Networks](https://github.com/danmcleran/tinymind/wiki/Tinymind-Neural-Networks) -- Neural network template parameters and design
- [LSTM and GRU Recurrent Networks](https://github.com/danmcleran/tinymind/wiki/LSTM-and-GRU-Recurrent-Networks) -- Recurrent architectures with gated hidden layers
- [Advanced Training Techniques](https://github.com/danmcleran/tinymind/wiki/Advanced-Training-Techniques) -- Optimizers, regularization, and learning rate scheduling
- [Convolutional and Pooling Layers](https://github.com/danmcleran/tinymind/wiki/Convolutional-and-Pooling-Layers) -- Conv1D, MaxPool1D, AvgPool1D, BatchNorm1D, and Dropout
- [Quantized Neural Networks](https://github.com/danmcleran/tinymind/wiki/Quantized-Neural-Networks) -- BinaryDense and TernaryDense layers
- [Kolmogorov-Arnold Networks](https://github.com/danmcleran/tinymind/wiki/Kolmogorov-Arnold-Networks) -- KAN with B-spline edge functions
- [Weight Import Export and PyTorch Interoperability](https://github.com/danmcleran/tinymind/wiki/Weight-Import-Export-and-PyTorch-Interoperability) -- Train in PyTorch, deploy in C++
- [A Neural Network In Under 4KB](https://github.com/danmcleran/tinymind/wiki/A-Neural-Network-In-Under-4KB) -- XOR example demonstrating size constraints
- [Table-Based Q-Learning In Under 1KB](https://github.com/danmcleran/tinymind/wiki/Table-Based-Q-Learning-In-Under-1KB) -- Maze example with tabular Q-learning
- [DQN Maze Solver](https://github.com/danmcleran/tinymind/wiki/DQN-Maze-Solver) -- Maze example with Deep Q-Networks

Dan McLeran

danmcleran@gmail.com
