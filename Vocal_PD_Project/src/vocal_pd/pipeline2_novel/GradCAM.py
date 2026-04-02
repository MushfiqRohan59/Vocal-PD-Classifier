# src/vocal_pd/pipeline2_novel/GradCAM.py
# ---------------------------------------------------------------------------
# Grad-CAM (Gradient-weighted Class Activation Mapping) for Pipeline 2.
#
# Generates visual explanations of which spectrogram regions the model
# focuses on when making PD/Control predictions. Supports both
# single-channel native spectrograms (time_frames, n_mels, 1) and
# 3-channel RGB images (for optional TL models).
#
# Pipeline:
#   1. Forward pass through model up to the gradcam_target conv layer
#   2. Compute gradients of the predicted class score w.r.t. that layer
#   3. Pool gradients across spatial dims → per-channel importance weights
#   4. Weighted sum of feature maps → ReLU → normalize → heatmap
#   5. Overlay heatmap on a colorized spectrogram for visualization
#
# Output: 3-panel figure (Original Spectrogram | Heatmap | Overlay)
#   saved as PNG for each selected sample, organized per model.
#
# References:
#   Selvaraju et al. (2017) "Grad-CAM: Visual Explanations from Deep
#   Networks via Gradient-based Localization" — ICCV 2017.
# ---------------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ---------------------------------------------------------------------------
# Input preparation helpers
# ---------------------------------------------------------------------------

def _ensure_batch(image: np.ndarray) -> np.ndarray:
    """
    Ensure the input has a batch dimension: (1, H, W, C).

    Accepts:
      - (H, W, C) → adds batch dim → (1, H, W, C)
      - (1, H, W, C) → returns as-is
      - (H, W) → adds channel + batch → (1, H, W, 1)

    Parameters
    ----------
    image : np.ndarray
        Single image or spectrogram.

    Returns
    -------
    np.ndarray
        Batched input of shape (1, H, W, C), float32.

    Raises
    ------
    ValueError
        If input shape is not recognized.
    """
    if image.ndim == 2:
        # (H, W) → (1, H, W, 1) — raw spectrogram without channel dim
        return image[np.newaxis, ..., np.newaxis].astype(np.float32)

    if image.ndim == 3:
        # (H, W, C) → (1, H, W, C)
        return np.expand_dims(image, axis=0).astype(np.float32)

    if image.ndim == 4 and image.shape[0] == 1:
        # Already batched
        return image.astype(np.float32)

    raise ValueError(
        f"Expected shape (H, W), (H, W, C), or (1, H, W, C), got {image.shape}"
    )


def _to_display_rgb(image: np.ndarray) -> np.ndarray:
    """
    Convert an image/spectrogram to a displayable RGB uint8 array.

    Handles:
      - Single-channel (H, W, 1): colorize with magma colormap
      - Single-channel (H, W): colorize with magma colormap
      - 3-channel (H, W, 3): normalize to [0, 255] uint8
      - Already uint8: return as-is

    The magma colormap is perceptually uniform and well-suited for
    spectrogram visualization (dark = low energy, bright = high energy).

    Parameters
    ----------
    image : np.ndarray
        Input image of shape (H, W), (H, W, 1), or (H, W, 3).

    Returns
    -------
    np.ndarray
        RGB image of shape (H, W, 3), dtype uint8.
    """
    x = image.copy()

    # Remove batch dimension if present
    if x.ndim == 4:
        x = x[0]

    # Handle single-channel spectrogram → colorize with magma
    if x.ndim == 2 or (x.ndim == 3 and x.shape[-1] == 1):
        if x.ndim == 3:
            x = x[..., 0]  # (H, W, 1) → (H, W)

        # Normalize to [0, 1]
        x_min, x_max = x.min(), x.max()
        x_norm = (x - x_min) / (x_max - x_min + 1e-9)

        # Apply magma colormap
        colormap = cm.get_cmap("magma")
        rgb = colormap(x_norm)[:, :, :3]  # Drop alpha
        return (rgb * 255).astype(np.uint8)

    # Handle 3-channel image
    if x.ndim == 3 and x.shape[-1] == 3:
        if x.max() <= 1.0:
            x = x * 255.0
        return np.clip(x, 0, 255).astype(np.uint8)

    raise ValueError(
        f"Cannot convert shape {image.shape} to displayable RGB"
    )


# ---------------------------------------------------------------------------
# Grad-CAM heatmap computation
# ---------------------------------------------------------------------------

def gradcam_heatmap(
    model: tf.keras.Model,
    image: np.ndarray,
    target_layer_name: str = "gradcam_target",
    pred_index: int | None = None,
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for a single input image/spectrogram.

    This implementation uses the model's single input tensor directly
    (`model.input`) instead of `model.inputs` so the temporary Grad-CAM
    submodel has the same expected input structure as the original model.
    That avoids the TensorFlow/Keras input-structure mismatch seen earlier.

    Returns
    -------
    np.ndarray
        Heatmap of shape (layer_H, layer_W), float32, values in [0, 1].
    """
    img = _ensure_batch(image)
    img_tensor = tf.convert_to_tensor(img, dtype=tf.float32)

    target_layer = model.get_layer(target_layer_name)
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)

        if predictions.shape[-1] == 1:
            score = predictions[:, 0]
        else:
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            score = predictions[:, pred_index]

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise ValueError(
            f"Gradients were None for target layer '{target_layer_name}'. "
            "Check that the layer is connected to the model output."
        )

    conv_out = conv_outputs[0]               # (H, W, C)
    pooled_grads = tf.reduce_mean(grads[0], axis=(0, 1))  # (C,)

    heatmap = tf.reduce_sum(
        conv_out * pooled_grads[tf.newaxis, tf.newaxis, :],
        axis=-1,
    )

    heatmap = tf.nn.relu(heatmap)

    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0.0:
        heatmap = heatmap / max_val

    return heatmap.numpy().astype(np.float32)



# ---------------------------------------------------------------------------
# Heatmap overlay on spectrogram
# ---------------------------------------------------------------------------

def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap onto an image/spectrogram.

    The heatmap is resized to match the image dimensions, colorized
    using the JET colormap, and blended with the original image.

    Parameters
    ----------
    image : np.ndarray
        Original spectrogram or image. Any shape accepted by
        _to_display_rgb().
    heatmap : np.ndarray
        Grad-CAM heatmap of shape (layer_H, layer_W), values in [0, 1].
    alpha : float
        Blending weight for the heatmap overlay. Default 0.4.
        Higher values make the heatmap more prominent.

    Returns
    -------
    np.ndarray
        Blended RGB image of shape (H, W, 3), dtype uint8.
    """
    # Convert base image to displayable RGB
    base = _to_display_rgb(image)
    h, w = base.shape[:2]

    # Resize heatmap to match image dimensions
    hm = cv2.resize(heatmap, (w, h))
    hm = np.uint8(np.clip(hm, 0, 1) * 255)

    # Colorize heatmap with JET colormap (blue=low, red=high)
    hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)

    # Blend original and heatmap
    overlay = cv2.addWeighted(base, 1.0 - alpha, hm_color, alpha, 0)
    return overlay


# ---------------------------------------------------------------------------
# Save Grad-CAM figure (3-panel: Original | Heatmap | Overlay)
# ---------------------------------------------------------------------------

def save_gradcam_figure(
    image: np.ndarray,
    heatmap: np.ndarray,
    out_path: str | Path,
    title: str = "",
    alpha: float = 0.4,
) -> Path:
    """
    Save a 3-panel Grad-CAM visualization figure.

    Panels:
      1. Original — colorized spectrogram (magma) or RGB image
      2. Heatmap  — raw Grad-CAM activation map (jet colormap)
      3. Overlay  — heatmap blended onto the original

    Parameters
    ----------
    image : np.ndarray
        Original spectrogram or image input to the model.
    heatmap : np.ndarray
        Grad-CAM heatmap from gradcam_heatmap().
    out_path : str or Path
        Output file path for the saved PNG.
    title : str
        Optional figure title (displayed above all panels).
    alpha : float
        Overlay blending weight. Default 0.4.

    Returns
    -------
    Path
        Path to the saved figure file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare display images
    original = _to_display_rgb(image)
    overlay = overlay_heatmap(image, heatmap, alpha=alpha)

    # Create 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Panel 1: Original spectrogram
    axes[0].imshow(original)
    axes[0].set_title("Spectrogram")
    axes[0].axis("off")

    # Panel 2: Raw heatmap (jet colormap for activation visibility)
    axes[1].imshow(heatmap, cmap="jet", aspect="auto")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    # Panel 3: Overlay
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=10, y=1.02)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Batch Grad-CAM generation for selected samples
# ---------------------------------------------------------------------------

def generate_gradcam_examples(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    output_dir: Path,
    model_name: str,
    target_layer_name: str = "gradcam_target",
    n_per_class: int = 3,
    alpha: float = 0.4,
) -> list[Path]:
    """
    Generate and save Grad-CAM figures for a selection of test samples.

    Selects up to `n_per_class` samples from each class (Control and PD),
    generates Grad-CAM heatmaps, and saves 3-panel visualization figures.

    Parameters
    ----------
    model : tf.keras.Model
        Trained model with a gradcam_target layer.
    X : np.ndarray
        Test set spectrograms, shape (N, time_frames, n_mels, 1) or
        (N, H, W, 3) for TL models.
    y : np.ndarray
        Test set ground truth labels (0=Control, 1=PD).
    output_dir : Path
        Directory to save Grad-CAM figures. Created if it does not exist.
    model_name : str
        Model name, used in figure titles and file naming.
    target_layer_name : str
        Name of the conv layer for Grad-CAM. Default "gradcam_target".
    n_per_class : int
        Number of samples per class to visualize. Default 3.
    alpha : float
        Overlay blending weight. Default 0.4.

    Returns
    -------
    list[Path]
        Paths to all saved Grad-CAM figure files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select sample indices: up to n_per_class from each class
    idx_control = np.where(y == 0)[0][:n_per_class]
    idx_pd = np.where(y == 1)[0][:n_per_class]
    selected = list(np.concatenate([idx_control, idx_pd]))

    if len(selected) == 0:
        print(f"  [WARN] No samples available for Grad-CAM ({model_name})")
        return []

    # Get model predictions for selected samples using a direct forward pass.
    # This keeps the input structure consistent and avoids extra predict-time
    # tracing/noise for single-input functional models.
    selected_X = np.asarray(X[selected], dtype=np.float32)
    probs = np.asarray(
        model(tf.convert_to_tensor(selected_X), training=False)
    ).reshape(-1).astype(float)


    saved_paths: list[Path] = []

    for sample_idx, array_pos in enumerate(selected):
        image = selected_X[sample_idx]
        prob = probs[sample_idx]
        pred = int(prob >= 0.5)
        true_label = int(y[array_pos])

        true_text = "PD" if true_label == 1 else "Control"
        pred_text = "PD" if pred == 1 else "Control"

        # Compute Grad-CAM heatmap
        try:
            heatmap = gradcam_heatmap(
                model=model,
                image=image,
                target_layer_name=target_layer_name,
            )
        except Exception as e:
            print(
                f"  [WARN] Grad-CAM failed for idx={array_pos} "
                f"({model_name}): {e}"
            )
            continue

        # Build descriptive filename
        filename = (
            f"idx_{array_pos:03d}_true_{true_label}_"
            f"pred_{pred}_prob_{prob:.3f}.png"
        )
        out_path = output_dir / filename

        # Build figure title
        title = (
            f"{model_name} | idx={array_pos} | "
            f"true={true_text} | pred={pred_text} | p={prob:.3f}"
        )

        # Save 3-panel figure
        save_gradcam_figure(
            image=image,
            heatmap=heatmap,
            out_path=out_path,
            title=title,
            alpha=alpha,
        )

        saved_paths.append(out_path)

    return saved_paths