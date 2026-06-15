from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 256

# CLAHE preprocessing is slower than regular RGB loading.
# Start with BATCH_SIZE = 4. If memory error happens, reduce to 2.
BATCH_SIZE = 4

# First CLAHE experiment.
# If this works well, we can increase samples/epochs later.
EPOCHS = 8

MAX_TRAIN_SAMPLES = 2000
MAX_VAL_SAMPLES = 400

TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CLAHE preprocessing
# ============================================================

def apply_clahe_rgb(image_bgr):
    """
    Applies CLAHE to the luminance channel of the image.

    OpenCV loads images in BGR.
    The image is converted to LAB.
    CLAHE is applied only to the L channel.
    The image is converted back to RGB.
    """

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_clahe = clahe.apply(l_channel)

    lab_clahe = cv2.merge((l_clahe, a_channel, b_channel))

    image_rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    return image_rgb_clahe


def load_image_and_mask_py(image_path, mask_path):
    """
    Python/OpenCV loader used through tf.py_function.

    This is necessary because CLAHE is easier to apply using OpenCV.
    """

    image_path = image_path.numpy().decode("utf-8")
    mask_path = mask_path.numpy().decode("utf-8")

    # Fix Windows paths if needed
    image_path = image_path.replace("\\", "/")
    mask_path = mask_path.replace("\\", "/")

    # -------------------------
    # Load and preprocess image
    # -------------------------

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr = cv2.resize(
        image_bgr,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image_rgb_clahe = apply_clahe_rgb(image_bgr)

    image = image_rgb_clahe.astype(np.float32) / 255.0

    # -------------------------
    # Load and preprocess mask
    # -------------------------

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    mask = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    mask = (mask > 128).astype(np.float32)

    # Add channel dimension: (256, 256) -> (256, 256, 1)
    mask = np.expand_dims(mask, axis=-1)

    return image, mask


def load_image_and_mask(image_path, mask_path):
    """
    TensorFlow wrapper for the Python/OpenCV loader.
    """

    image, mask = tf.py_function(
        func=load_image_and_mask_py,
        inp=[image_path, mask_path],
        Tout=[tf.float32, tf.float32]
    )

    # Required because tf.py_function loses static shape information
    image.set_shape((IMG_SIZE, IMG_SIZE, 3))
    mask.set_shape((IMG_SIZE, IMG_SIZE, 1))

    return image, mask


def create_dataset(csv_path, shuffle=False, max_samples=None):
    """
    Creates a TensorFlow dataset from a CSV file.
    """

    df = pd.read_csv(csv_path)

    if max_samples is not None:
        df = df.head(max_samples)

    image_paths = df["image_path"].values
    mask_paths = df["mask_path"].values

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df), seed=42)

    dataset = dataset.map(load_image_and_mask, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ============================================================
# U-Net architecture
# ============================================================

def conv_block(inputs, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    return x


def encoder_block(inputs, filters):
    x = conv_block(inputs, filters)
    p = layers.MaxPooling2D((2, 2))(x)

    return x, p


def decoder_block(inputs, skip_features, filters):
    x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(inputs)
    x = layers.Concatenate()([x, skip_features])
    x = conv_block(x, filters)

    return x


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = layers.Input(input_shape)

    # Encoder
    s1, p1 = encoder_block(inputs, 32)
    s2, p2 = encoder_block(p1, 64)
    s3, p3 = encoder_block(p2, 128)
    s4, p4 = encoder_block(p3, 256)

    # Bridge
    b1 = conv_block(p4, 512)

    # Decoder
    d1 = decoder_block(b1, s4, 256)
    d2 = decoder_block(d1, s3, 128)
    d3 = decoder_block(d2, s2, 64)
    d4 = decoder_block(d3, s1, 32)

    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(d4)

    model = models.Model(inputs, outputs, name="U-Net-CLAHE")

    return model


# ============================================================
# Loss and metrics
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
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Training
# ============================================================

def main():
    print("Loading CLAHE datasets...")

    train_dataset = create_dataset(
        TRAIN_CSV,
        shuffle=True,
        max_samples=MAX_TRAIN_SAMPLES
    )

    val_dataset = create_dataset(
        VAL_CSV,
        shuffle=False,
        max_samples=MAX_VAL_SAMPLES
    )

    print("Building U-Net CLAHE model...")

    model = build_unet()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=combined_loss,
        metrics=[
            dice_coefficient,
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "unet_deepglobe_clahe_best.keras"),
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(RESULTS_DIR / "training_clahe_log.csv")
        ),
    ]

    print("Starting CLAHE training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    final_model_path = MODELS_DIR / "unet_deepglobe_clahe_final.keras"
    model.save(final_model_path)

    print(f"Final CLAHE model saved at: {final_model_path}")

    # ========================================================
    # Save training history plot
    # ========================================================

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], marker="o", label="Training loss")
    plt.plot(history.history["val_loss"], marker="o", label="Validation loss")
    plt.title("Loss - U-Net CLAHE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(
        history.history["dice_coefficient"],
        marker="o",
        label="Training Dice"
    )
    plt.plot(
        history.history["val_dice_coefficient"],
        marker="o",
        label="Validation Dice"
    )
    plt.title("Dice Coefficient - U-Net CLAHE")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()

    plt.tight_layout()

    plot_path = RESULTS_DIR / "training_clahe_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"Training history plot saved at: {plot_path}")
    print("U-Net CLAHE training finished successfully!")


if __name__ == "__main__":
    main()