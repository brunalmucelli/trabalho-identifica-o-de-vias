from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 512
BATCH_SIZE = 1

# Few epochs because the model is already strong.
# If validation keeps improving, we can train more later.
EPOCHS = 3

TRAIN_PATCHES_CSV = Path("data/splits/train_patches_512.csv")
VAL_PATCHES_CSV = Path("data/splits/val_patches_512.csv")

# Best current model before augmentation
BASE_MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_finetune_best.keras")

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use same patch limits as previous patch fine-tuning for fair comparison
MAX_TRAIN_PATCHES = None
MAX_VAL_PATCHES = None

# Small learning rate because this is fine-tuning
LEARNING_RATE = 1e-6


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
# Data loading
# ============================================================

def load_patch_and_mask(image_path, mask_path):
    """
    Loads a 512x512 patch and its mask.

    Important:
        EfficientNetB0 model expects image values in 0-255 float range.
        Do NOT divide by 255.
    """

    image_path = tf.strings.regex_replace(image_path, r"\\", "/")
    mask_path = tf.strings.regex_replace(mask_path, r"\\", "/")

    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, (IMG_SIZE, IMG_SIZE), method="nearest")
    mask = tf.cast(mask > 128, tf.float32)

    return image, mask


# ============================================================
# Data augmentation
# ============================================================

def augment_image_and_mask(image, mask):
    """
    Applies light and safe augmentation.

    Geometric augmentations are applied to both image and mask:
        - horizontal flip
        - vertical flip
        - rotation by 0, 90, 180 or 270 degrees

    Photometric augmentations are applied only to image:
        - light brightness change
        - light contrast change

    Image remains in 0-255 range because EfficientNetB0 has internal preprocessing.
    """

    # Random horizontal flip
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    # Random vertical flip
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)

    # Random rotation by multiples of 90 degrees
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    mask = tf.image.rot90(mask, k)

    # Light brightness variation
    image = tf.image.random_brightness(image, max_delta=15.0)

    # Light contrast variation
    image = tf.image.random_contrast(image, lower=0.90, upper=1.10)

    # Keep image in valid 0-255 range
    image = tf.clip_by_value(image, 0.0, 255.0)

    return image, mask


def create_dataset(csv_path, shuffle=False, max_samples=None, augment=False):
    df = pd.read_csv(csv_path)

    if max_samples is not None:
        df = df.head(max_samples)

    image_paths = df["image_path"].values
    mask_paths = df["mask_path"].values

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df), seed=42)

    dataset = dataset.map(load_patch_and_mask, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        dataset = dataset.map(
            augment_image_and_mask,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ============================================================
# Model utilities
# ============================================================

def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=combined_loss,
        metrics=[
            dice_coefficient,
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def freeze_batch_norm_layers(model):
    """
    Keeps BatchNormalization layers frozen during fine-tuning.
    This usually stabilizes training with pretrained encoders.
    """

    for layer in model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


# ============================================================
# Main
# ============================================================

def main():
    print("Loading patch datasets with augmentation...")

    train_dataset = create_dataset(
        TRAIN_PATCHES_CSV,
        shuffle=True,
        max_samples=MAX_TRAIN_PATCHES,
        augment=True
    )

    val_dataset = create_dataset(
        VAL_PATCHES_CSV,
        shuffle=False,
        max_samples=MAX_VAL_PATCHES,
        augment=False
    )

    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Base model not found: {BASE_MODEL_PATH}")

    print(f"Loading base model: {BASE_MODEL_PATH}")

    model = tf.keras.models.load_model(
        BASE_MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Base model loaded successfully.")

    # Continue training from current weights
    model.trainable = True

    # Keep BatchNorm frozen
    freeze_batch_norm_layers(model)

    model = compile_model(model, learning_rate=LEARNING_RATE)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "unet_efficientnetb0_512_patch_augmented_moredata_best.keras"),
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(RESULTS_DIR / "training_patch_augmented_moredata_efficientnetb0_512_log.csv")
        ),
    ]

    print("Starting patch fine-tuning with augmentation...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    final_model_path = MODELS_DIR / "unet_efficientnetb0_512_patch_augmented_moredata_final.keras"
    model.save(final_model_path)

    print(f"Final augmented patch model saved at: {final_model_path}")

    # Save plot
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], marker="o", label="Training loss")
    plt.plot(history.history["val_loss"], marker="o", label="Validation loss")
    plt.title("Loss - Patch Fine-tuning with Augmentation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["dice_coefficient"], marker="o", label="Training Dice")
    plt.plot(history.history["val_dice_coefficient"], marker="o", label="Validation Dice")
    plt.title("Dice - Patch Fine-tuning with Augmentation")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()

    plt.tight_layout()

    plot_path = RESULTS_DIR / "training_patch_augmented_moredata_efficientnetb0_512_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"Training history plot saved at: {plot_path}")
    print("Patch fine-tuning with augmentation finished successfully!")


if __name__ == "__main__":
    main()