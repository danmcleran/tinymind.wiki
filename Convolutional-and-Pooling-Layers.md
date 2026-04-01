# Introduction
Tinymind provides standalone composable signal processing layers for time-series feature extraction: `Conv1D`, `MaxPool1D`, `AvgPool1D`, `BatchNorm1D`, and `Dropout`. These layers sit outside the neural network template and can be chained together into a feature extraction pipeline whose output feeds into a standard neural network for classification or regression.

These layers are particularly useful for embedded sensor applications where raw time-series data needs to be transformed into discriminative features before feeding into a small classifier network:

- **Accelerometer/IMU** -- gesture recognition, fall detection, activity classification on wearables
- **ECG/PPG** -- arrhythmia detection, heart rate variability analysis on medical devices
- **Vibration sensors** -- bearing fault detection, motor health monitoring on industrial edge nodes
- **Microphone** -- keyword spotting, anomaly detection on always-on audio devices

A complete Conv1D -> MaxPool1D -> Dropout pipeline in Q8.8 fixed-point takes 1,825 bytes -- feasible on any ARM Cortex-M class device. No FPU is needed: all convolution and pooling operations use integer arithmetic when instantiated with a `QValue` type. For inference-only deployment, `AvgPool1D` (1 byte, stateless) can replace `MaxPool1D` (1,536 bytes of argmax storage) to dramatically shrink the pipeline footprint.

# Conv1D - 1D Convolution Layer

Conv1D applies a set of learned filters (kernels) to a 1D input signal, producing a multi-channel feature map.

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t InputLength,
    size_t KernelSize,
    size_t Stride = 1,
    size_t NumFilters = 1>
class Conv1D
```

**Template Parameters:**
- `ValueType` - Numeric type (`QValue`, `float`, or `double`)
- `InputLength` - Number of input time steps
- `KernelSize` - Convolution kernel width
- `Stride` - Step size between kernel positions (default 1)
- `NumFilters` - Number of output feature channels (default 1)

**Static Properties:**
- `OutputLength = (InputLength - KernelSize) / Stride + 1`
- `OutputSize = NumFilters * OutputLength`
- `TotalWeights = NumFilters * (KernelSize + 1)` (kernel weights + bias per filter)

## Key Methods

- `void forward(ValueType const* const input, ValueType* output) const` - Convolve input with all filters. Output layout is filter-major: `[f0_pos0, f0_pos1, ..., f1_pos0, f1_pos1, ...]`
- `void computeGradients(ValueType const* const outputDeltas, ValueType const* const input)` - Backward pass
- `void updateWeights(const ValueType& learningRate)` - SGD weight update
- `void initializeWeights<RNG>()` - Initialize weights from a random number generator policy
- `void setFilterWeight(size_t filter, size_t position, const ValueType& value)` / `ValueType getFilterWeight(size_t filter, size_t position) const`

## Example

```cpp
#include "conv1d.hpp"

// 5-point input, kernel size 3, stride 1, 1 filter
tinymind::Conv1D<double, 5, 3, 1, 1> conv;

// Set kernel weights: [1, 0, -1] with bias 0 (difference filter)
conv.setFilterWeight(0, 0, 1.0);
conv.setFilterWeight(0, 1, 0.0);
conv.setFilterWeight(0, 2, -1.0);
conv.setFilterWeight(0, 3, 0.0); // bias

double input[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
double output[3]; // OutputLength = (5 - 3) / 1 + 1 = 3

conv.forward(input, output);
// output[0] = 1*1 + 0*2 + (-1)*3 + 0 = -2.0
// output[1] = 1*2 + 0*3 + (-1)*4 + 0 = -2.0
// output[2] = 1*3 + 0*4 + (-1)*5 + 0 = -2.0
```

## Multi-Filter Example

```cpp
// 4-point input, kernel size 2, stride 1, 2 filters
tinymind::Conv1D<double, 4, 2, 1, 2> conv;

// Filter 0: [1, 1] bias=0 (sum filter)
conv.setFilterWeight(0, 0, 1.0);
conv.setFilterWeight(0, 1, 1.0);
conv.setFilterWeight(0, 2, 0.0);

// Filter 1: [1, -1] bias=0 (difference filter)
conv.setFilterWeight(1, 0, 1.0);
conv.setFilterWeight(1, 1, -1.0);
conv.setFilterWeight(1, 2, 0.0);

double input[4] = {1.0, 2.0, 3.0, 4.0};
double output[6]; // 2 filters * 3 positions

conv.forward(input, output);
// Filter 0 outputs: 3.0, 5.0, 7.0
// Filter 1 outputs: -1.0, -1.0, -1.0
```

## Fixed-Point Support

```cpp
typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> ValueType;
tinymind::Conv1D<ValueType, 5, 3, 1, 1> conv;
// Use setFilterWeight with QValue types -- same API
```

# MaxPool1D - 1D Max Pooling Layer

MaxPool1D downsamples by selecting the maximum value within each pooling window. It tracks argmax indices for gradient routing during backpropagation.

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t InputLength,
    size_t PoolSize,
    size_t Stride = PoolSize,
    size_t NumChannels = 1>
class MaxPool1D
```

**Template Parameters:**
- `ValueType` - Numeric type
- `InputLength` - Number of input elements per channel
- `PoolSize` - Width of the pooling window
- `Stride` - Step size between pooling windows (default = PoolSize, non-overlapping)
- `NumChannels` - Number of input channels (default 1)

**Static Properties:**
- `OutputLength = (InputLength - PoolSize) / Stride + 1`
- `OutputSize = NumChannels * OutputLength`

## Example

```cpp
#include "pool1d.hpp"

// 6-element input, pool size 2, stride 2, 1 channel
tinymind::MaxPool1D<double, 6, 2, 2, 1> pool;
double input[6] = {1.0, 3.0, 2.0, 5.0, 4.0, 6.0};
double output[3]; // (6 - 2) / 2 + 1 = 3

pool.forward(input, output);
// output[0] = max(1.0, 3.0) = 3.0
// output[1] = max(2.0, 5.0) = 5.0
// output[2] = max(4.0, 6.0) = 6.0

// Backward pass: gradients route to argmax positions
double outputDeltas[3] = {0.1, 0.2, 0.3};
double inputDeltas[6];
pool.backward(outputDeltas, inputDeltas);
// inputDeltas = [0, 0.1, 0, 0.2, 0, 0.3]
// Gradients go to positions 1, 3, 5 (the argmax indices)
```

## Memory Note

MaxPool1D stores argmax indices (`size_t` per output) for backpropagation. For memory-constrained deployments where training is not needed, consider `AvgPool1D` which is stateless (1 byte).

# AvgPool1D - 1D Average Pooling Layer

AvgPool1D downsamples by computing the mean within each pooling window. During backpropagation, gradients are distributed uniformly across the window.

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t InputLength,
    size_t PoolSize,
    size_t Stride = PoolSize,
    size_t NumChannels = 1>
class AvgPool1D
```

Template parameters are identical to MaxPool1D.

## Example

```cpp
tinymind::AvgPool1D<double, 6, 2, 2, 1> pool;
double input[6] = {1.0, 3.0, 2.0, 6.0, 4.0, 8.0};
double output[3];

pool.forward(input, output);
// output[0] = (1.0 + 3.0) / 2 = 2.0
// output[1] = (2.0 + 6.0) / 2 = 4.0
// output[2] = (4.0 + 8.0) / 2 = 6.0

// Backward: gradients split evenly
double outputDeltas[3] = {0.2, 0.4, 0.6};
double inputDeltas[6];
pool.backward(outputDeltas, inputDeltas);
// inputDeltas = [0.1, 0.1, 0.2, 0.2, 0.3, 0.3]
```

AvgPool1D is **stateless** (1 byte) -- it has no per-instance storage since gradients are computed directly from the pool size.

# BatchNorm1D - 1D Batch Normalization

BatchNorm1D normalizes each feature to zero mean and unit variance, then applies learnable affine parameters (gamma, beta). It maintains running statistics for inference.

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t Size,
    unsigned MomentumPercent = 10,
    unsigned EpsilonPercent = 1>
class BatchNorm1D
```

**Template Parameters:**
- `ValueType` - Numeric type
- `Size` - Number of features to normalize
- `MomentumPercent` - Running average momentum as percentage (default 10, meaning `running_mean = 0.9 * running_mean + 0.1 * batch_mean`)
- `EpsilonPercent` - Epsilon for numerical stability as percentage (default 1, meaning epsilon = 0.01)

## Training vs Inference

- **Training mode:** Computes mean/variance from the current input, updates running statistics, normalizes: `y = gamma * (x - mean) / sqrt(variance + epsilon) + beta`
- **Inference mode:** Uses stored running mean/variance for stable, deterministic normalization

## Key Methods

- `void forward(ValueType const* const input, ValueType* output)` - Normalize and apply affine transform
- `void backward(ValueType const* const outputDeltas, ValueType* inputDeltas)` - Compute gradients for gamma/beta
- `void updateParameters(const ValueType& learningRate)` - Update gamma and beta via SGD
- `void setTraining(bool training)` / `bool isTraining() const` - Toggle between training and inference
- `void setGamma(size_t index, const ValueType& value)` / `void setBeta(size_t index, const ValueType& value)`
- `ValueType getRunningMean(size_t index) const` / `ValueType getRunningVariance(size_t index) const`

## Example

```cpp
#include "batchnorm.hpp"

tinymind::BatchNorm1D<double, 4> bn;
bn.setTraining(true);

double input[4] = {2.0, 4.0, 6.0, 8.0};
double output[4];

bn.forward(input, output);
// Output has zero mean, unit variance (with gamma=1, beta=0 defaults)

// Switch to inference mode
bn.setTraining(false);
bn.forward(input, output);
// Uses running statistics instead of batch statistics
```

## Fixed-Point Support

```cpp
typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> ValueType;
tinymind::BatchNorm1D<ValueType, 4> bn;
```

# Dropout - Inverted Dropout Regularization

Dropout randomly zeros elements during training to prevent overfitting. Tinymind uses inverted dropout: surviving elements are scaled by `1/(1-p)` during training so that no scaling is needed at inference time.

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t Size,
    unsigned DropoutPercent = 50>
class Dropout
```

**Template Parameters:**
- `ValueType` - Numeric type
- `Size` - Number of elements in the layer
- `DropoutPercent` - Probability of zeroing each element (0-99, default 50)

## Key Methods

- `void forward(ValueType const* const input, ValueType* output)` - Training: zero dropped elements, scale survivors. Inference: identity pass-through
- `void backward(ValueType const* const outputDeltas, ValueType* inputDeltas) const` - Apply same mask, scale gradients
- `void setTraining(bool training)` / `bool isTraining() const`
- `bool getMask(size_t index) const` - Get current mask (true = kept)

## Example

```cpp
#include "dropout.hpp"

tinymind::Dropout<double, 100, 50> dropout; // 50% dropout

// Training mode (default)
double input[100], output[100];
for (size_t i = 0; i < 100; ++i) input[i] = 1.0;

dropout.forward(input, output);
// ~50 outputs are 0.0 (dropped)
// ~50 outputs are 2.0 (kept and scaled by 1/0.5)

// Switch to inference
dropout.setTraining(false);
dropout.forward(input, output);
// All outputs equal input (identity pass-through)
```

## Memory

Dropout stores a boolean mask (1 byte per element) plus a training mode flag: `Size + 1` bytes total, independent of value type.

# Full Pipeline Example

Here is a complete feature extraction pipeline: Conv1D -> MaxPool1D -> Dropout -> Neural Network.

```cpp
#include "conv1d.hpp"
#include "pool1d.hpp"
#include "dropout.hpp"
#include "neuralnet.hpp"

// Conv1D: 100-point input, kernel=5, stride=1, 4 filters -> 96 * 4 = 384 outputs
typedef tinymind::Conv1D<double, 100, 5, 1, 4> ConvType;

// MaxPool1D: pool size 2, stride 2, 4 channels -> 48 * 4 = 192 outputs
typedef tinymind::MaxPool1D<double, ConvType::OutputLength, 2, 2, 4> PoolType;

// Dropout: 50% dropout on the 192 pooled features
typedef tinymind::Dropout<double, PoolType::OutputSize, 50> DropoutType;

ConvType conv;
PoolType pool;
DropoutType dropout;

double sensorData[100];
double convOut[ConvType::OutputSize];   // 384
double poolOut[PoolType::OutputSize];   // 192
double dropOut[PoolType::OutputSize];   // 192

// Forward pipeline
conv.forward(sensorData, convOut);
pool.forward(convOut, poolOut);
dropout.forward(poolOut, dropOut);

// Feed into classifier
typedef tinymind::NeuralNetwork<double, 192, tinymind::HiddenLayers<32>, 4,
    TransferFunctions> ClassifierType;
ClassifierType classifier;
classifier.feedForward(dropOut);

// Switch to inference (disable dropout)
dropout.setTraining(false);
```

# Pipeline Size

| Value Type | Conv1D (100, k=5, s=1, 4f) | MaxPool1D (96, p=2, s=2, 4ch) | Dropout (192, 50%) | Total |
|---|---|---|---|---|
| `double` | 384 bytes | 1,536 bytes | 193 bytes | **2,113 bytes** |
| Q8.8 | 96 bytes | 1,536 bytes | 193 bytes | **1,825 bytes** |

MaxPool1D dominates pipeline memory due to argmax index storage. For memory-constrained deployments, AvgPool1D eliminates this overhead entirely (1 byte vs 1,536 bytes).
