# Investigation Report: Pixel Agent Implementation

## 1. Overview
The `make_sac_pixel_agent` function in `launcher.py` creates a Soft Actor-Critic (SAC) agent that operates on pixel observations. It uses a ResNet-based encoder to process images and an MLP for the actor and critic networks.

## 2. Findings

### Implementation Status
The implementation was mostly complete but contained critical bugs that prevented it from working, specifically when using the `encoder_type="resnet"` (training from scratch) configuration.

### Issues Identified & Fixed

1.  **Missing `encode` argument in `ResNetEncoder`**
    *   **Issue:** The `EncodingWrapper` passes an `encode` argument to the encoder, but `ResNetEncoder.__call__` did not accept it. This caused a `TypeError` when using `encoder_type="resnet"`.
    *   **Fix:** Added `encode` argument to `ResNetEncoder.__call__` in `serl_launcher/vision/resnet_v1.py`.

2.  **Incorrect Encoder Configuration for `resnet`**
    *   **Issue:** When `encoder_type="resnet"`, `SACAgent.create_pixels` (and hybrid variants) instantiated `ResNetEncoder` with the default `pre_pooling=True`. This caused the encoder to return spatial feature maps (e.g., shape `(4, 4, 512)`) instead of pooled embeddings. This mismatched dimensions when `EncodingWrapper` tried to concatenate it with the proprioception vector (shape `(64,)`), causing a concatenation error.
    *   **Fix:** Updated `create_pixels` in `sac.py`, `sac_hybrid_single.py`, and `sac_hybrid_dual.py` to set `pre_pooling=False` when using `encoder_type="resnet"`.

3.  **Deprecated `jax.tree_map`**
    *   **Issue:** The code was using `jax.tree_map`, which has been removed in newer JAX versions (v0.6.0+). This caused `AttributeError: jax.tree_map was removed`.
    *   **Fix:** Replaced all occurrences of `jax.tree_map` with `jax.tree_util.tree_map` in `serl_launcher/common/common.py`.

### Limitations
*   The pixel agent enforces `use_proprio=True` in `make_sac_pixel_agent`. If pure pixel-based control is desired without proprioception, the function arguments would need modification.
*   The `encoder_type` defaults to `resnet-pretrained`, which attempts to download weights from the internet. In air-gapped environments, this will fail or hang. The alternative `resnet` type now works correctly with the applied fixes.

## 3. Dependencies
*   **JAX / Flax / Optax:** Core ML libraries.
*   **OpenCV (`opencv-python`):** Used by `agentlace`. Note that in server environments without X11/GL, `opencv-python-headless` should be used to avoid `libGL.so.1` errors.
*   **Agentlace:** Used for training infrastructure.

## 4. Verification
A reproduction script `reproduce_agent.py` was created to instantiate the agent with `encoder_type="resnet"` and sample actions. After applying the fixes, the agent was successfully created and action sampling worked correctly.
