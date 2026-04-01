# Introduction
Tinymind provides two extreme-quantization layer types for ultra-low-power inference: `BinaryDense` and `TernaryDense`. These layers replace full-precision multiply-accumulate operations with bitwise logic (XNOR + popcount for binary) or conditional add/subtract/skip (for ternary), achieving massive memory reduction and eliminating multiplication entirely from the forward pass.

- **BinaryDense**: Weights and activations constrained to {-1, +1}. 32x memory reduction via 1-bit packing.
- **TernaryDense**: Weights constrained to {-1, 0, +1}. 16x memory reduction via 2-bit packing. Zero weights are skipped, providing sparsity.

Both layers support training via the Straight-Through Estimator (STE) and work with both fixed-point and floating-point value types.

## Why Extreme Quantization on Embedded?

On the smallest microcontrollers, even Q8.8 fixed-point may be too large for wide layers. Binary and ternary quantization make previously impossible deployments feasible:

| 64x16 layer weights | `double` | Q8.8 | Binary (1-bit) | Ternary (2-bit) |
|---|---|---|---|---|
| Weight storage | 8,192 bytes | 2,048 bytes | 128 bytes | 256 bytes |

A layer that would consume 8 KB in full precision fits in 128 bytes with binary packing -- small enough for an ARM Cortex-M0+ with 4 KB of RAM to run multiple layers simultaneously.

Beyond memory, these layers eliminate multiplication entirely. On processors without a hardware multiplier (some 8-bit and 16-bit MCUs, and even ARM Cortex-M0 which has a single-cycle multiply but no MAC), this translates directly to faster inference. BinaryDense uses only XNOR and popcount; TernaryDense uses only conditional add/subtract. Both are pure integer operations that require no FPU.

# BinaryDense

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t InputSize,
    size_t OutputSize>
class BinaryDense
```

**Template Parameters:**
- `ValueType` - Numeric type for biases and latent weights during training (`QValue`, `float`, or `double`)
- `InputSize` - Number of input elements
- `OutputSize` - Number of output neurons

**Static Properties:**
- `TotalBinaryWeights = InputSize * OutputSize`
- `PackedWeightWords = (TotalBinaryWeights + 31) / 32` (32 binary weights per `uint32_t`)
- `PackedInputWords = (InputSize + 31) / 32`

## How It Works

### Forward Pass
1. **Binarize inputs**: `sign(x)` maps each input to +1 or -1
2. **Pack**: Both inputs and weights are stored as single bits (1 = +1, 0 = -1)
3. **XNOR**: Bitwise XNOR gives 1 where input and weight have the same sign
4. **Popcount**: Count the set bits to get the number of agreements
5. **Dot product**: `output = 2 * popcount(XNOR(input, weight)) - InputSize + bias`

No multiplication is performed. The entire forward pass uses only bitwise operations and integer addition.

### Training (Straight-Through Estimator)
During training, real-valued "latent" weights are maintained alongside the packed binary weights. The STE passes gradients through the `sign()` binarization as if it were the identity function, with one important exception: gradients are clipped to zero for latent weights outside [-1, +1]. After each weight update, the latent weights are re-binarized.

## Key Methods

- `void forward(ValueType const* const input, ValueType* output) const` - XNOR+popcount forward pass
- `void backward(ValueType const* const outputDeltas, ValueType const* const input, ValueType* inputDeltas)` - STE backward pass
- `void updateWeights(const ValueType& learningRate)` - Update latent weights and re-binarize
- `void binarizeWeights()` - Pack `sign(latent_weight)` into binary storage. **Must be called after setting weights and before first `forward()`**
- `void setLatentWeight(size_t outputIdx, size_t inputIdx, const ValueType& value)` / `ValueType getLatentWeight(...) const`
- `ValueType getBinaryWeight(size_t outputIdx, size_t inputIdx) const` - Returns +1 or -1
- `void setBias(size_t outputIdx, const ValueType& value)` / `ValueType getBias(...) const`

## Example

```cpp
#include "binarylayer.hpp"

// 4 inputs, 2 outputs
tinymind::BinaryDense<double, 4, 2> layer;

// Set latent weights (real-valued, used during training)
layer.setLatentWeight(0, 0,  0.5);  // binarizes to +1
layer.setLatentWeight(0, 1,  0.3);  // binarizes to +1
layer.setLatentWeight(0, 2, -0.7);  // binarizes to -1
layer.setLatentWeight(0, 3, -0.2);  // binarizes to -1
layer.setLatentWeight(1, 0,  0.9);
layer.setLatentWeight(1, 1, -0.4);
layer.setLatentWeight(1, 2,  0.6);
layer.setLatentWeight(1, 3, -0.1);
layer.setBias(0, 0.0);
layer.setBias(1, 0.0);

layer.binarizeWeights(); // pack into bits

double input[4] = {1.0, -1.0, 1.0, -1.0};
double output[2];
layer.forward(input, output);
// output[0] = XNOR+popcount dot product + bias
// output[1] = XNOR+popcount dot product + bias
```

## Training Example

```cpp
tinymind::BinaryDense<double, 2, 1> layer;

// Initialize latent weights
layer.setLatentWeight(0, 0,  0.5);
layer.setLatentWeight(0, 1, -0.3);
layer.setBias(0, 0.0);
layer.binarizeWeights();

// Forward
double input[2] = {1.0, -1.0};
double output[1];
layer.forward(input, output);

// Backward (STE)
double outputDeltas[1] = {1.0};
double inputDeltas[2];
layer.backward(outputDeltas, input, inputDeltas);

// Update latent weights and re-binarize
layer.updateWeights(-0.1);
// w0: 0.5 + (-0.1) * gradient -> latent weight updated, then re-binarized
// Weights outside [-1, 1] have their gradients clipped to zero
```

# TernaryDense

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t InputSize,
    size_t OutputSize,
    unsigned ThresholdPercent = 50>
class TernaryDense
```

**Template Parameters:**
- `ValueType` - Numeric type for biases and latent weights
- `InputSize` - Number of input elements
- `OutputSize` - Number of output neurons
- `ThresholdPercent` - Ternarization threshold as percentage of mean |weight| (default 50)

**Static Properties:**
- `TotalTernaryWeights = InputSize * OutputSize`
- `PackedWeightWords = (TotalTernaryWeights + 15) / 16` (2 bits per weight, 16 weights per `uint32_t`)

## How It Works

### Ternarization
Weights are quantized to {-1, 0, +1} based on a threshold:
1. Compute the mean absolute weight: `mean_abs = mean(|w|)`
2. Apply threshold: `threshold = ThresholdPercent/100 * mean_abs`
3. For each weight: if `|w| < threshold` -> 0, else `sign(w)` -> +1 or -1

### Forward Pass
For each output neuron, iterate over inputs:
- Weight = +1: add input to accumulator
- Weight = -1: subtract input from accumulator
- Weight = 0: skip (no operation)

No multiplication is performed. Zero weights provide natural sparsity.

### Packed Storage
Each ternary value is encoded as 2 bits: `00` = 0, `01` = +1, `10` = -1. This gives 16x memory reduction over full-precision storage.

## Key Methods

- `void forward(ValueType const* const input, ValueType* output) const` - Multiply-free forward pass
- `void backward(ValueType const* const outputDeltas, ValueType const* const input, ValueType* inputDeltas)` - STE backward
- `void updateWeights(const ValueType& learningRate)` - Update latent weights and re-ternarize
- `void ternarizeWeights()` - Apply threshold-based ternarization. **Must be called after setting weights and before first `forward()`**
- `void setLatentWeight(size_t outputIdx, size_t inputIdx, const ValueType& value)` / `ValueType getLatentWeight(...) const`
- `ValueType getTernaryWeightValue(size_t outputIdx, size_t inputIdx) const` - Returns +1, 0, or -1
- `void setBias(size_t outputIdx, const ValueType& value)` / `ValueType getBias(...) const`

## Example

```cpp
#include "ternarylayer.hpp"

// 4 inputs, 2 outputs, 50% threshold
tinymind::TernaryDense<double, 4, 2, 50> layer;

layer.setLatentWeight(0, 0,  0.9);   // large magnitude -> +1
layer.setLatentWeight(0, 1,  0.01);  // small magnitude -> 0 (pruned)
layer.setLatentWeight(0, 2, -0.8);   // large magnitude -> -1
layer.setLatentWeight(0, 3,  0.02);  // small magnitude -> 0 (pruned)
layer.setLatentWeight(1, 0, -0.7);
layer.setLatentWeight(1, 1,  0.85);
layer.setLatentWeight(1, 2,  0.03);
layer.setLatentWeight(1, 3, -0.9);
layer.setBias(0, 0.0);
layer.setBias(1, 0.0);

layer.ternarizeWeights();

double input[4] = {2.0, 3.0, 4.0, 5.0};
double output[2];
layer.forward(input, output);
// output[0] = (+1)*2 + 0*3 + (-1)*4 + 0*5 = -2.0
// output[1] = (-1)*2 + (+1)*3 + 0*4 + (-1)*5 = -4.0
```

# Fixed-Point Support

Both layers work with Q-format fixed-point types:

```cpp
typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> ValueType;

// Binary layer with Q8.8
tinymind::BinaryDense<ValueType, 4, 1> binaryLayer;

// Ternary layer with Q8.8
tinymind::TernaryDense<ValueType, 4, 1, 10> ternaryLayer;
```

# Size Comparison

## Trainable Instance Sizes

| Configuration | BinaryDense (double) | BinaryDense (Q8.8) | TernaryDense (double) | TernaryDense (Q8.8) |
|---|---|---|---|---|
| 4 inputs, 2 outputs | 168 bytes | 44 bytes | 168 bytes | 44 bytes |
| 16 inputs, 8 outputs | 2,192 bytes | 560 bytes | 2,208 bytes | 576 bytes |
| 64 inputs, 16 outputs | 16,768 bytes | 4,288 bytes | 16,896 bytes | 4,416 bytes |

Trainable instances include latent weights, gradients, packed weights, and biases.

## Inference-Only Packed Weight Storage

After training, only packed weights and biases are needed:

| Configuration | Binary (packed) | Ternary (packed) | Full `double` | Full Q8.8 |
|---|---|---|---|---|
| 64x16 weights + biases | 256 bytes | 384 bytes | 8,320 bytes | 2,080 bytes |
| 32x32 weights + biases | 384 bytes | 512 bytes | 8,448 bytes | 2,112 bytes |

## Compression Ratios (64x16 layer)

| Storage | Bytes | vs `double` | vs Q8.8 |
|---|---|---|---|
| Full `double` | 8,192 bytes | 1x | -- |
| Full Q8.8 | 2,048 bytes | 4x | 1x |
| Packed binary (1-bit) | 128 bytes | **64x** | **16x** |
| Packed ternary (2-bit) | 256 bytes | **32x** | **8x** |

Binary packing achieves 64x compression over `double` and 16x over Q8.8. Ternary packing achieves 32x over `double` and 8x over Q8.8 while supporting weight sparsity.

# When To Use Binary vs Ternary

- **BinaryDense**: Maximum compression (32x). Best when the problem is simple enough that {-1, +1} weights suffice. XNOR+popcount is extremely fast on hardware with popcount instructions.
- **TernaryDense**: Slightly less compression (16x) but supports pruning via zero weights. The sparsity can skip operations entirely, and the ability to "turn off" connections gives more expressiveness than pure binary.

Both are best suited for the later (wider) layers of a network where weight storage dominates memory. Earlier layers with fewer connections may not benefit as much from the compression.
