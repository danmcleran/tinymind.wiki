# Introduction
Years ago, I began writing C++ template libraries with the goal of instantiating and running neural networks and machine learning algorithms within embedded systems. I did not have an FPU (floating point unit), GPU (graphics processing unit), or any vectorized instructions(e.g. SIMD) at my disposal so I needed to ensure I could run these algorithms with only a very simple CPU. Memory to store code and data was also highly constrained in my environment. I didn't have room to store code and data that I wasn't going to use. I also did not have any standard math libraries available for tanh, sigmoid, etc. Therefore, tinymind uses lookup tables for all activation functions. Within the repository is the [source code](https://github.com/danmcleran/tinymind/blob/master/apps/activation/activationTableGenerator.cpp) for an application which generates all of the supported LUTs. Which LUTs get included is controlled via build switches to keep the generated binary image as small as possible.

My inspiration for these libraries was Andrei Alexandrescu's [Modern C++ Design](https://en.wikipedia.org/wiki/Modern_C%2B%2B_Design). This book was my first exposure to the power of C++ templates and [template metaprogramming](https://en.wikipedia.org/wiki/Template_metaprogramming). In the book he describes how to design your code using policy classes as template parameters to customize behavior. This fit my needs perfectly since I wanted the code to be scalable from one problem to the next (e.g. resolution, activation function(s), etc.) I also used this technique to make the code within these libraries as small and efficient as possible.

# Why TinyMind?

Most machine learning frameworks assume abundant resources: gigabytes of RAM, a GPU, an operating system, floating-point hardware. Tinymind assumes none of these. It targets the opposite end of the spectrum -- microcontrollers and embedded processors where every byte matters.

| | TinyMind (Q8.8 MLP) | TF Lite Micro | PyTorch |
|---|---|---|---|
| Minimum footprint | 144 bytes (inference) | ~50-100 KB | ~100 MB |
| Trainable XOR network | 328 bytes | N/A (inference only) | ~100 MB |
| Requires FPU | No | Recommended | Yes |
| Requires OS | No | No | Yes |
| Runtime library | None (header-only) | ~50 KB interpreter | ~100 MB |
| GPU required | No | No | Recommended |

Because tinymind is a header-only template library, there is no runtime library to link. The compiler generates code only for the specific network topology, value type, and activation functions you use. Unused features are never compiled.

## What Fits Where?

Tinymind networks are small enough to deploy on the most constrained microcontrollers:

| Target Device | Flash | RAM | What Fits |
|---|---|---|---|
| ARM Cortex-M0+ (e.g. STM32L0) | 16-64 KB | 4-8 KB | MLP, Elman, Q-learner (inference and training) |
| ARM Cortex-M4 (e.g. STM32L4) | 256 KB-1 MB | 64-128 KB | All architectures including LSTM, GRU, KAN, DQN |
| ARM Cortex-M7 (e.g. STM32H7) | 1-2 MB | 512 KB+ | Multiple networks, full Conv1D pipelines, on-device training |

A trainable LSTM with 3 hidden neurons in Q8.8 fixed-point occupies just 952 bytes. A non-trainable MLP for inference takes 144 bytes. Even BinaryDense layers with 64x16 connections need only 128 bytes of packed weights for deployment.

## Train in PyTorch, Deploy in TinyMind

For many embedded applications, the optimal workflow is:

1. **Train** with PyTorch on a workstation with GPU acceleration and the full Python ecosystem
2. **Export** weights to a text file, converting to fixed-point Q-format
3. **Deploy** in tinymind C++ as a non-trainable network at 40-60% less memory than the trainable version

This gives you state-of-the-art training infrastructure without paying the runtime cost on the embedded device. See the [Weight Import Export and PyTorch Interoperability](https://github.com/danmcleran/tinymind/wiki/Weight-Import-Export-and-PyTorch-Interoperability) page for details.

# What TinyMind Provides

Today, tinymind provides a comprehensive set of neural network and machine learning capabilities, all as header-only C++ templates:

## Network Architectures
- **Feed-forward neural networks** (`NeuralNetwork`) with arbitrary depth and width (`MultilayerPerceptron` is a convenience alias for uniform hidden layers)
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
- On hardware without an FPU, fixed-point runs at full integer speed -- no software floating-point emulation penalty
- Pre-computed **[lookup tables](https://github.com/danmcleran/tinymind/wiki/Activation-Function-Lookup-Tables)** replace `exp()`, `tanh()`, `sigmoid()` when standard math libraries are unavailable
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
- [Activation Function Lookup Tables](https://github.com/danmcleran/tinymind/wiki/Activation-Function-Lookup-Tables) -- LUT generation, runtime lookup, and memory footprint for fixed-point activations
- [Weight Import Export and PyTorch Interoperability](https://github.com/danmcleran/tinymind/wiki/Weight-Import-Export-and-PyTorch-Interoperability) -- Train in PyTorch, deploy in C++
- [A Neural Network In Under 4KB](https://github.com/danmcleran/tinymind/wiki/A-Neural-Network-In-Under-4KB) -- XOR example demonstrating size constraints
- [Table-Based Q-Learning In Under 1KB](https://github.com/danmcleran/tinymind/wiki/Table-Based-Q-Learning-In-Under-1KB) -- Maze example with tabular Q-learning
- [DQN Maze Solver](https://github.com/danmcleran/tinymind/wiki/DQN-Maze-Solver) -- Maze example with Deep Q-Networks

Dan McLeran

danmcleran@gmail.com
