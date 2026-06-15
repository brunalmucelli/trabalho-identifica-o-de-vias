from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 512

# Best threshold found for previous EfficientNetB0 experiment.
# We start with 0.45, then you can optimize again for E1.
THRESHOLD = 0.45

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_efficientnetb0_512_e1_finetune_best.keras")

RESULTS_DIR = Path("results/evaluation_efficientnetb0_512_e1")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use 800 to match the E1 validation subset.
# Use 400 if you want it faster.
MAX_EVAL_SAMPLES = 800


# ============================================================
# Custom loss and metric used during training
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true * y_pred)

    dice = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

    return dice


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    """
    Binary Crossentropy + Dice Loss.
    """

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Loading helpers
# ============================================================

def load_image(image_path):
    """
    Loads and preprocesses one satellite image.

    Important:
        This model was trained with EfficientNetB0 from tf.keras.
        EfficientNetB0 includes internal preprocessing.
        Therefore, the input image must stay in 0-255 float range.
        Do NOT divide by 255.
    """

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image_float = image_resized.astype(np.float32)

    image_input = np.expand_dims(image_float, axis=0)

    return image_input


def load_mask(mask_path):
    """
    Loads and binarizes the ground truth mask.
    """

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    mask_resized = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    binary_mask = (mask_resized > 128).astype(np.uint8)

    return binary_mask


# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """
    Computes segmentation metrics.

    y_true:
        1 = road
        0 = background

    y_pred:
        1 = predicted road
        0 = predicted background
    """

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


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    if MAX_EVAL_SAMPLES is not None:
        val_df = val_df.head(MAX_EVAL_SAMPLES)

    print(f"Samples to evaluate: {len(val_df)}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print(f"Loading model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Model loaded successfully.")

    results = []

    for sample_number, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image_input = load_image(image_path)
        true_mask = load_mask(mask_path)

        prediction = model.predict(image_input, verbose=0)
        probability_map = prediction[0, :, :, 0]

        predicted_mask = (probability_map >= THRESHOLD).astype(np.uint8)

        metrics = compute_metrics(true_mask, predicted_mask)

        metrics["sample_index"] = idx
        metrics["image_path"] = str(image_path)
        metrics["mask_path"] = str(mask_path)

        results.append(metrics)

        if sample_number % 50 == 0:
            print(f"Evaluated {sample_number} samples...")

    results_df = pd.DataFrame(results)

    output_csv = RESULTS_DIR / "evaluation_efficientnetb0_512_e1_metrics.csv"
    results_df.to_csv(output_csv, index=False)

    summary = results_df[
        ["dice", "iou", "precision", "recall", "binary_accuracy"]
    ].mean()

    summary_path = RESULTS_DIR / "evaluation_efficientnetb0_512_e1_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("U-Net EfficientNetB0 512 E1 evaluation summary\n")
        file.write("==============================================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Samples evaluated: {len(results_df)}\n\n")

        for metric_name, metric_value in summary.items():
            file.write(f"{metric_name}: {metric_value:.4f}\n")

    print("\nEvaluation finished successfully!")
    print(f"Metrics CSV saved at: {output_csv}")
    print(f"Summary saved at: {summary_path}")

    print("\nAverage metrics:")
    print(summary)


if __name__ == "__main__":
    main()