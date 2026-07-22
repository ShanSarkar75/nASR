# nASR

**nASR** is an end-to-end trainable neural layer for channel-level EEG artifact subspace reconstruction. It is intended for integration into TensorFlow/Keras models and accepts EEG windows arranged as:

```text
(batch, channels, samples)
```

This repository provides the standalone nASR implementation and a synthetic-data notebook that verifies model construction, inference, gradient-based training, and model serialization. No experimental dataset is required to run the example.

## Repository contents

```text
nASR.py             Standalone nASR and weighted-reconstruction layers
Test_nASR.ipynb     Executable verification notebook using synthetic EEG
pyproject.toml      Python package metadata and dependencies
requirements.txt    Direct environment-installation dependencies
CITATION.cff        Software citation metadata
LICENSE             MIT license
```

## Installation

### Option 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/nASR.git
cd nASR
python -m pip install -r requirements.txt
```

### Option 2: Install directly from GitHub

After replacing `YOUR-USERNAME` with the repository owner's GitHub username:

```bash
python -m pip install "git+https://github.com/YOUR-USERNAME/nASR.git"
```

## Basic usage

```python
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

from nASR import nASR_NHoodMean

channels = 28
window = 256

eeg = Input(shape=(channels, window), name="eeg")
reconstructed_eeg, noise_mask = nASR_NHoodMean(
    TotalCh=channels,
    WinSize=window,
    StrideBy=20,
    nHoodFlag=True,
    SlidingWin=True,
    name="nASR",
)(eeg)

model = Model(eeg, [reconstructed_eeg, noise_mask])

test_eeg = tf.random.normal((4, channels, window))
clean_eeg, detected_mask = model(test_eeg, training=False)

print(clean_eeg.shape)       # (4, 28, 256)
print(detected_mask.shape)   # (4, 28, 1)
```

The layer returns:

- `reconstructed_eeg`: artifact-reconstructed EEG with the same shape as the input.
- `noise_mask`: channel-level binary mask with shape `(batch, channels, 1)`, where `1` identifies a channel selected for reconstruction.

## Verification notebook

Keep `Test_nASR.ipynb` and `nASR.py` in the same directory, then run:

```bash
jupyter notebook Test_nASR.ipynb
```

Run all cells in order. The notebook verifies:

1. Model construction with the nASR layer.
2. Forward inference with synthetic EEG artifacts.
3. Output shapes and finite values.
4. Gradient generation and one optimization step.
5. Keras model saving and reloading.

Successful execution ends with:

```text
All nASR tests passed successfully.
```

## Default configuration

The included default neighborhood mask is defined for the 28-channel montage used in the original implementation. For another montage or number of channels, provide a matching square neighborhood mask through `nHoodMask` and set `TotalCh` accordingly.

Important defaults include:

- Window length: 256 samples
- Stride: 20 samples
- Trainable artifact threshold: `K`
- Trainable channel-noise threshold: `L`
- Threshold slopes: `tauD=20`, `tauL=20`
- Neighborhood reconstruction: enabled

## Compatibility

The initial release targets the environment in which the source implementation was developed:

- Python 3.8 or 3.9
- TensorFlow 2.12 or 2.13
- NumPy 1.23–1.24

Broader TensorFlow/Keras compatibility has not yet been formally tested.

## Citation

If you use this code, please cite the accompanying manuscript:

> S. Sarkar et al., “nASR: An End-to-End Trainable Neural Layer for Channel-Level EEG Artifact Subspace Reconstruction in Real-Time BCI,” 2026. [arXiv:2605.14941](https://arxiv.org/abs/2605.14941).

GitHub can also generate a software citation from `CITATION.cff`.

## License

Released under the [MIT License](LICENSE).

## Status

This is the initial research-code release (`v0.1.0`). The software is provided for research use without a warranty of clinical performance or fitness for safety-critical applications.
