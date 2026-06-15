
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

# Image size used by the U-Net.
# Original DeepGlobe images are larger, so we resize them to 256x256.
IMG_SIZE = 256

# Number of images processed at once.
# If your computer gets too slow or runs out of memory, reduce this to 2.
BATCH_SIZE = 4

# First test: only 1 epoch.
# This is just to check if the full pipeline works.
EPOCHS = 12

# First test: use only a small subset of the dataset.
# Later we can increase these values.
MAX_TRAIN_SAMPLES = 4000
MAX_VAL_SAMPLES = 800

# CSV files created earlier
TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

# Output folders
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Data loading and preprocessing
# ============================================================

def load_image_and_mask(image_path, mask_path):
    """
    Loads one satellite image and its corresponding mask.

    Image:
        - Read as RGB
        - Resize to IMG_SIZE x IMG_SIZE
        - Normalize pixel values from 0-255 to 0-1

    Mask:
        - Read as grayscale
        - Resize using nearest-neighbor interpolation
        - Convert to binary: 1 = road, 0 = background
    """

    # Fix Windows path separators if needed
    image_path = tf.strings.regex_replace(image_path, r"\\", "/")
    mask_path = tf.strings.regex_replace(mask_path, r"\\", "/")

    # ---------- Load image ----------
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0

    # ---------- Load mask ----------
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)

    # Important: use "nearest" for masks so class values are preserved
    mask = tf.image.resize(mask, (IMG_SIZE, IMG_SIZE), method="nearest")

    # Binarize mask: road pixels become 1, background becomes 0
    mask = tf.cast(mask > 128, tf.float32)

    return image, mask


def create_dataset(csv_path, shuffle=False, max_samples=None):
    """
    Creates a TensorFlow dataset from a CSV file.

    The CSV must have two columns:
        image_path
        mask_path
    """

    df = pd.read_csv(csv_path)

    # Use only a small subset for the first test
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
    """
    Two convolutional layers used repeatedly inside the U-Net.
    """

    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    return x


def encoder_block(inputs, filters):
    """
    Encoder block:
        convolution block + max pooling
    """

    x = conv_block(inputs, filters)
    p = layers.MaxPooling2D((2, 2))(x)

    return x, p


def decoder_block(inputs, skip_features, filters):
    """
    Decoder block:
        upsampling + skip connection + convolution block
    """

    x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(inputs)
    x = layers.Concatenate()([x, skip_features])
    x = conv_block(x, filters)

    return x


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    Builds a simple U-Net model for binary segmentation.
    Output:
        one channel with sigmoid activation
        values close to 1 = road
        values close to 0 = background
    """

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

    # Output layer
    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(d4)

    model = models.Model(inputs, outputs, name="U-Net")

    return model


# ============================================================
# Loss and metric
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice coefficient measures overlap between predicted mask and true mask.
    Higher is better.
    """

    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true * y_pred)

    dice = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

    return dice


def dice_loss(y_true, y_pred):
    """
    Dice loss is 1 - Dice coefficient.
    Lower is better.
    """

    return 1.0 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    """
    Combination of binary crossentropy and Dice loss.
    This is commonly useful for binary segmentation.
    """

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Training
# ============================================================

def main():
    print("Loading datasets...")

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

    print("Building U-Net model...")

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
        filepath=str(MODELS_DIR / "unet_deepglobe_large_best.keras"),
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
        str(RESULTS_DIR / "training_large_log.csv")
    ),
]

    print("Starting training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    final_model_path = MODELS_DIR / "unet_deepglobe_large_final.keras"
    model.save(final_model_path)

    print(f"Final large model saved at: {final_model_path}")

    # ========================================================
    # Save training history plot
    # ========================================================

    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], marker="o", label="Training loss")
    plt.plot(history.history["val_loss"], marker="o", label="Validation loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # Dice plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history["dice_coefficient"], marker="o", label="Training Dice")
    plt.plot(history.history["val_dice_coefficient"], marker="o", label="Validation Dice")
    plt.title("Dice Coefficient")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()

    plt.tight_layout()

    plot_path = RESULTS_DIR / "training_large_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"Training history plot saved at: {plot_path}")
    print("First training large finished successfully!")


if __name__ == "__main__":
    main()
