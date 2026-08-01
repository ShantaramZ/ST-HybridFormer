# ST-HybridFormer

Reference implementation of the dual-stream ST-HybridFormer architecture for classifying three interface-degradation states and one controlled structural-looseness state from synchronized vibration and sequence-voltage windows.

This repository accompanies the manuscript *Physics-Embedded Structure-Temporal Hybrid Transformer for Unraveling Electro-Mechanical Aliasing in Current-Carrying Friction*. Version 0.1.0 exposes the model, array-level preprocessing, batched inference, and causal decision smoothing without bundling data, trained weights, or an experiment-specific training pipeline.

## Model scope

ST-HybridFormer accepts two synchronized tensors:

| Input | Shape | Processing path |
| --- | --- | --- |
| Five-channel vibration | `(B, 5, 2048)` | Trainable Ricker-initialized CWT, spatial enhancement, and difference-aware transformer blocks |
| Sequence voltage | `(B, 1, 2048)` | RevIN, overlapping temporal patches, physics-guided positional encoding, and a transformer encoder |

The two 256-dimensional stream representations are concatenated, normalized, and classified by a late-fusion head. The default configuration contains 4,085,458 trainable parameters and produces four logits per window.

The labels are S1 running-in, S2 linear oxidation/transition, S3 severe deterioration, and S4 controlled nut-loosening disturbance. The Mechanical-Contact Impedance Index (MCII) and coefficient of friction (COF) are not classifier inputs and do not enter the loss.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

PyTorch installation can be platform-specific. When GPU support is required, install the appropriate PyTorch build before the editable package installation.

Verify the canonical parameter count and a CPU forward pass:

```bash
python -m st_hybridformer.smoke
```

## Python API

```python
import torch

from st_hybridformer import ModelConfig, STHybridFormer

config = ModelConfig()
model = STHybridFormer(config).eval()

vibration = torch.randn(2, 5, 2048)
sequence_voltage = torch.randn(2, 1, 2048)

with torch.inference_mode():
    fusion, logits = model(vibration, sequence_voltage)

print(fusion.shape)  # (2, 512)
print(logits.shape)  # (2, 4)
```

Set `return_features=True` to obtain the two projected stream features, the fused representation, the penultimate classifier feature, and the logits as a dictionary.

For larger arrays, `predict_probabilities` performs a memory-bounded forward pass and returns softmax probabilities:

```python
from st_hybridformer import predict_probabilities

probabilities = predict_probabilities(
    model,
    vibration_windows,
    voltage_windows,
    batch_size=128,
)
```

Load a compatible state dictionary before this call when trained weights are available. No checkpoint is distributed in this repository.

## Preprocessing primitives

The package deliberately works with arrays rather than assuming a proprietary file layout.

```python
from st_hybridformer import fuse_dual_gain, window_signals

# Nominal inverse gains are 20 and 2. The first mapped high-gain value
# above 0.45 V causes a persistent switch for the rest of the recording.
sequence_voltage, switched = fuse_dual_gain(
    high_gain_transmitter_output,
    low_gain_transmitter_output,
)

vibration_windows = window_signals(
    vibration,
    window_size=2048,
    hop_size=1024,
)
voltage_windows = window_signals(
    sequence_voltage,
    window_size=2048,
    hop_size=1024,
)
```

The dual-gain defaults reproduce the retained acquisition-scale preprocessing: nominal inverse gains of 20 and 2, a 0.45-V switch threshold below the high-gain path's 0.5-V input range, and no switch back within a recording. When processing consecutive chunks, pass the returned state as `already_switched`. These nominal values are not a substitute for end-to-end calibrated engineering units.

`window_signals` returns only complete windows and does not infer labels, recording identity, or data splits. Stored extraction used a 1,024-sample hop for S1-S3 and a 5,120-sample hop for S4; reported voting analyses used a uniform 1,024-sample evaluation hop for every state.

## Documented configuration

| Setting | Manuscript configuration |
| --- | --- |
| Sampling and window | 51.2 kSamples/s; 2,048 samples |
| Training balance | Class-weighted cross entropy `[1.0, 1.8, 1.0, 1.0]` and weighted sampling |
| Trainable CWT | 64 Ricker-initialized kernels; 129 points; `64 x 64` output |
| Vibration transformer | `16 x 16` patches; dimension 256; 4 layers; 8 heads |
| Voltage transformer | Length-128 patches; stride 64; dimension 128; 3 layers; 4 heads |
| Fusion/classifier | 256 dimensions per stream; `512 -> 128 -> 4`; dropout 0.5 |
| Reported causal voting | `N=20`; 1,024-sample index step; reset at recording/discontinuity boundaries |

## Causal voting

`causal_prefix_mean` smooths class scores using the current and preceding scores only. Its history is reset when the segment identifier changes or the supplied sample index does not advance by `index_step`.

```python
from st_hybridformer import causal_prefix_mean, causal_vote

smoothed = causal_prefix_mean(
    scores,
    segment_ids=segment_ids,
    sample_indices=sample_indices,
    window=20,
    index_step=1024,
)
predicted_class = causal_vote(
    scores,
    segment_ids=segment_ids,
    sample_indices=sample_indices,
    window=20,
    index_step=1024,
)
```

The default voting window is `N=20`, matching the documented inference setting. Select or tune `N` using an appropriate development protocol; do not select it from held-out test outcomes.

## Data and reproducibility boundary

The associated *ST-HybridFormer dataset* is hosted by IEEE DataPort: [https://doi.org/10.21227/fe1w-gf81](https://doi.org/10.21227/fe1w-gf81). Its DataCite record identifies Zaizheng Yang as creator, IEEE DataPort as publisher, publication year 2026, and CC BY 4.0 as the data license.

This repository does not include the dataset, a dataset-specific loader, trained checkpoints, experiment logs, or cached predictions. The supplied code verifies the architecture and the stated input/output contract, but it cannot by itself reproduce the manuscript's numerical results. Users must construct synchronized arrays and provide their own calibration, labels, partitions, training procedure, and model weights.

The reported evidence concerns the measured task and operating condition described in the manuscript. It does not establish cross-condition, cross-machine, cross-domain, or naturally occurring fault robustness.

## Repository contents

```text
src/st_hybridformer/
  config.py          Default architecture configuration
  model.py           ST-HybridFormer modules and forward pass
  preprocessing.py   Array validation, dual-gain fusion, and windowing
  inference.py       Batched softmax inference
  voting.py          Boundary-aware causal score smoothing
  smoke.py           Parameter-count and forward-pass check
tests/test_core.py    Focused tests for the public API
```

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Citation

The manuscript citation is pending publication. Until a final bibliographic record is available, cite this repository version and the IEEE DataPort dataset DOI separately; do not use the dataset DOI as a software or article DOI.

## License

The source code is released under the [MIT License](LICENSE). The IEEE DataPort dataset is licensed separately under CC BY 4.0 and is not covered by the code license.
