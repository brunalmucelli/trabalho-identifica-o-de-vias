from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 256

# MobileNetV2 is relatively light, so batch 4 should be okay.
# If memory error happens, reduce to 2.
BATCH_SIZE = 4

# Initial experiment with pretrained encoder
EPOCHS = 8

MAX_TRAIN_SAMPLES = 2000
MAX_VAL_SAMPLES = 400

TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Freeze MobileNetV2 encoder during the first experiment.
# This makes training faster and tests whether pretrained features help.
FREEZE_ENCODER = True


# ============================================================
# Data loading and preprocessing
# ============================================================

def load_image_and_mask(image_path, mask_path):
    """
    Loads one satellite image and its corresponding mask.

    Image:
        - RGB
        - resized to IMG_SIZE x IMG_SIZE
        - preprocessed with MobileNetV2 preprocess_input

    Mask:
        - grayscale
        - resized with nearest-neighbor
        - binarized: 1 = road, 0 = background
    """

    image_path = tf.strings.regex_replace(image_path, r"\\", "/")
    mask_path = tf.strings.regex_replace(mask_path, r"\\", "/")

    # -------------------------
    # Load image
    # -------------------------
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))

    # MobileNetV2 preprocess_input expects values in 0-255
    # and converts internally to the expected scale.
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)

    # -------------------------
    # Load mask
    # -------------------------
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, (IMG_SIZE, IMG_SIZE), method="nearest")
    mask = tf.cast(mask > 128, tf.float32)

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
# Decoder blocks
# ============================================================

def conv_block(inputs, filters):
    """
    Two convolutional layers used in the decoder.
    """

    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    return x


def decoder_block(inputs, skip_features, filters):
    """
    Decoder block:
        upsampling + skip connection + convolution block
    """

    x = layers.Conv2DTranspose(
        filters,
        kernel_size=2,
        strides=2,
        padding="same"
    )(inputs)

    if skip_features is not None:
        x = layers.Concatenate()([x, skip_features])

    x = conv_block(x, filters)

    return x


# ============================================================
# U-Net with MobileNetV2 encoder
# ============================================================

def build_unet_mobilenetv2(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    Builds a U-Net style segmentation model using MobileNetV2
    as the pretrained encoder.

    Skip connection layers for input 256x256:
        block_1_expand_relu   -> 128x128
        block_3_expand_relu   -> 64x64
        block_6_expand_relu   -> 32x32
        block_13_expand_relu  -> 16x16
        out_relu              -> 8x8
    """

    inputs = layers.Input(shape=input_shape)

    encoder = MobileNetV2(
        input_tensor=inputs,
        include_top=False,
        weights="imagenet"
    )

    encoder.trainable = not FREEZE_ENCODER

    # Skip connections from MobileNetV2
    skip_1 = encoder.get_layer("block_1_expand_relu").output    # 128x128
    skip_2 = encoder.get_layer("block_3_expand_relu").output    # 64x64
    skip_3 = encoder.get_layer("block_6_expand_relu").output    # 32x32
    skip_4 = encoder.get_layer("block_13_expand_relu").output   # 16x16

    bridge = encoder.get_layer("out_relu").output               # 8x8

    # Decoder
    d1 = decoder_block(bridge, skip_4, 256)   # 16x16
    d2 = decoder_block(d1, skip_3, 128)       # 32x32
    d3 = decoder_block(d2, skip_2, 64)        # 64x64
    d4 = decoder_block(d3, skip_1, 32)        # 128x128

    # Final upsampling to 256x256
    d5 = decoder_block(d4, None, 16)          # 256x256

    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        padding="same",
        activation="sigmoid"
    )(d5)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="U-Net-MobileNetV2"
    )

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
    """
    Binary Crossentropy + Dice Loss.
    """

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Training
# ============================================================

def main():
    print("Loading MobileNetV2 datasets...")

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

    print("Building U-Net with MobileNetV2 encoder...")

    model = build_unet_mobilenetv2()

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
            filepath=str(MODELS_DIR / "unet_mobilenetv2_256_best.keras"),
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
            str(RESULTS_DIR / "training_mobilenetv2_256_log.csv")
        ),
    ]

    print("Starting MobileNetV2 U-Net training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    final_model_path = MODELS_DIR / "unet_mobilenetv2_256_final.keras"
    model.save(final_model_path)

    print(f"Final MobileNetV2 model saved at: {final_model_path}")

    # ========================================================
    # Save training history plot
    # ========================================================

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], marker="o", label="Training loss")
    plt.plot(history.history["val_loss"], marker="o", label="Validation loss")
    plt.title("Loss - U-Net MobileNetV2 256")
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
    plt.title("Dice Coefficient - U-Net MobileNetV2 256")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()

    plt.tight_layout()

    plot_path = RESULTS_DIR / "training_mobilenetv2_256_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"Training history plot saved at: {plot_path}")
    print("U-Net MobileNetV2 training finished successfully!")


if __name__ == "__main__":
    main()