from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512
STRIDE = 256
THRESHOLD = 0.55

VAL_CSV = Path("data/splits/val.csv")

MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_augmented_best.keras")

RESULTS_DIR = Path("results/final_examples_patch_augmented_overlap")
FIGURES_DIR = RESULTS_DIR / "figures"
MASKS_DIR = RESULTS_DIR / "masks"
PROB_DIR = RESULTS_DIR / "probability_maps"
OVERLAYS_DIR = RESULTS_DIR / "overlays"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MASKS_DIR.mkdir(parents=True, exist_ok=True)
PROB_DIR.mkdir(parents=True, exist_ok=True)
OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)

# Number of validation images to generate.
# Increase this to generate more examples.
NUM_IMAGES = 20

# Options:
# "first"  -> first NUM_IMAGES from val.csv
# "random" -> random NUM_IMAGES from val.csv
SELECTION_MODE = "random"

RANDOM_SEED = 42


# ============================================================
# Custom loss and metric
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true * y_pred)

    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Loading helpers
# ============================================================

def load_full_image_and_mask(image_path, mask_path):
    """
    Loads one full satellite image and its corresponding mask.
    """

    image_bgr = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    binary_mask = (mask > 128).astype(np.uint8)

    return image_rgb, binary_mask


def pad_image(image_rgb, patch_size, stride):
    """
    Pads image so overlapping patches cover the full image.
    """

    height, width, _ = image_rgb.shape

    if height <= patch_size:
        padded_height = patch_size
    else:
        padded_height = int(np.ceil((height - patch_size) / stride) * stride + patch_size)

    if width <= patch_size:
        padded_width = patch_size
    else:
        padded_width = int(np.ceil((width - patch_size) / stride) * stride + patch_size)

    pad_bottom = padded_height - height
    pad_right = padded_width - width

    image_padded = cv2.copyMakeBorder(
        image_rgb,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=cv2.BORDER_REFLECT
    )

    return image_padded, height, width


# ============================================================
# Patch reconstruction
# ============================================================

def predict_full_image_from_patches(model, image_rgb):
    """
    Predicts a full image by:
        1. padding the image
        2. extracting overlapping 512x512 patches
        3. predicting each patch
        4. averaging overlapping probability maps
        5. cropping back to original size
    """

    image_padded, original_height, original_width = pad_image(
        image_rgb=image_rgb,
        patch_size=PATCH_SIZE,
        stride=STRIDE
    )

    padded_height, padded_width, _ = image_padded.shape

    probability_sum = np.zeros((padded_height, padded_width), dtype=np.float32)
    count_map = np.zeros((padded_height, padded_width), dtype=np.float32)

    for y in range(0, padded_height - PATCH_SIZE + 1, STRIDE):
        for x in range(0, padded_width - PATCH_SIZE + 1, STRIDE):
            patch = image_padded[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            # Important:
            # EfficientNetB0 model expects input in 0-255 float range.
            # Do NOT divide by 255.
            patch_input = patch.astype(np.float32)
            patch_input = np.expand_dims(patch_input, axis=0)

            prediction = model.predict(patch_input, verbose=0)
            probability_patch = prediction[0, :, :, 0]

            probability_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += probability_patch
            count_map[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1.0

    count_map[count_map == 0] = 1.0

    probability_map = probability_sum / count_map

    # Crop back to original image size
    probability_map = probability_map[:original_height, :original_width]

    return probability_map


# ============================================================
# Metrics and visualization
# ============================================================

def compute_metrics(y_true, y_pred):
    y_true = y_true.astype(np.uint8).flatten()
    y_pred = y_pred.astype(np.uint8).flatten()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    smooth = 1e-6

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    accuracy = (tp + tn + smooth) / (tp + tn + fp + fn + smooth)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "binary_accuracy": accuracy,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def create_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def create_error_map(true_mask, predicted_mask):
    """
    Error map:
        green = true positive
        red   = false positive
        blue  = false negative
        black = true negative
    """

    height, width = true_mask.shape
    error_map = np.zeros((height, width, 3), dtype=np.uint8)

    tp = (true_mask == 1) & (predicted_mask == 1)
    fp = (true_mask == 0) & (predicted_mask == 1)
    fn = (true_mask == 1) & (predicted_mask == 0)

    error_map[tp] = [0, 255, 0]      # Green
    error_map[fp] = [255, 0, 0]      # Red
    error_map[fn] = [0, 0, 255]      # Blue

    return error_map


def save_final_figure(
    image_rgb,
    true_mask,
    probability_map,
    predicted_mask,
    overlay,
    error_map,
    metrics,
    output_path,
    sample_index
):
    plt.figure(figsize=(20, 12))

    plt.subplot(2, 3, 1)
    plt.title("Satellite Image")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Reconstructed Probability")
    plt.imshow(probability_map, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title(f"Predicted Mask - T={THRESHOLD}")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Prediction Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("Error Map: TP green | FP red | FN blue")
    plt.imshow(error_map)
    plt.axis("off")

    title = (
        f"Final Model Example {sample_index} | "
        f"Dice={metrics['dice']:.3f} | "
        f"IoU={metrics['iou']:.3f} | "
        f"Precision={metrics['precision']:.3f} | "
        f"Recall={metrics['recall']:.3f}"
    )

    plt.suptitle(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    if SELECTION_MODE == "random":
        val_df = val_df.sample(
            n=min(NUM_IMAGES, len(val_df)),
            random_state=RANDOM_SEED
        )
    elif SELECTION_MODE == "first":
        val_df = val_df.head(NUM_IMAGES)
    else:
        raise ValueError("SELECTION_MODE must be 'random' or 'first'.")

    print(f"Images selected: {len(val_df)}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print(f"Loading final model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Model loaded successfully.")

    metrics_records = []

    for local_index, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        print(f"\nGenerating final example {local_index}/{len(val_df)}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        image_rgb, true_mask = load_full_image_and_mask(image_path, mask_path)

        probability_map = predict_full_image_from_patches(model, image_rgb)
        predicted_mask = (probability_map >= THRESHOLD).astype(np.uint8)

        metrics = compute_metrics(true_mask, predicted_mask)

        overlay = create_overlay(image_rgb, predicted_mask)
        error_map = create_error_map(true_mask, predicted_mask)

        base_name = image_path.stem.replace("_sat", "")
        output_name = f"final_example_{local_index:02d}_{base_name}"

        figure_path = FIGURES_DIR / f"{output_name}.png"
        mask_path_out = MASKS_DIR / f"{output_name}_mask.png"
        probability_path_out = PROB_DIR / f"{output_name}_probability.png"
        overlay_path_out = OVERLAYS_DIR / f"{output_name}_overlay.png"

        save_final_figure(
            image_rgb=image_rgb,
            true_mask=true_mask,
            probability_map=probability_map,
            predicted_mask=predicted_mask,
            overlay=overlay,
            error_map=error_map,
            metrics=metrics,
            output_path=figure_path,
            sample_index=local_index
        )

        cv2.imwrite(
            str(mask_path_out),
            (predicted_mask * 255).astype(np.uint8)
        )

        cv2.imwrite(
            str(probability_path_out),
            (probability_map * 255).astype(np.uint8)
        )

        # Convert overlay RGB to BGR before saving with OpenCV
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(overlay_path_out), overlay_bgr)

        metrics_record = {
            "local_index": local_index,
            "source_index": idx,
            "image_path": str(image_path),
            "mask_path": str(row["mask_path"]),
            "figure_path": str(figure_path),
            "predicted_mask_path": str(mask_path_out),
            "probability_path": str(probability_path_out),
            "overlay_path": str(overlay_path_out),
            "threshold": THRESHOLD,
            "patch_size": PATCH_SIZE,
            "stride": STRIDE,
            **metrics
        }

        metrics_records.append(metrics_record)

        print(f"Saved figure: {figure_path}")
        print(
            f"Metrics | Dice={metrics['dice']:.4f} | "
            f"IoU={metrics['iou']:.4f} | "
            f"Precision={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f}"
        )

    metrics_df = pd.DataFrame(metrics_records)

    metrics_csv = RESULTS_DIR / "final_examples_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    print("\nFinal example generation finished successfully!")
    print(f"Metrics saved at: {metrics_csv}")
    print(f"Figures saved in: {FIGURES_DIR}")
    print(f"Masks saved in: {MASKS_DIR}")
    print(f"Probability maps saved in: {PROB_DIR}")
    print(f"Overlays saved in: {OVERLAYS_DIR}")


if __name__ == "__main__":
    main()