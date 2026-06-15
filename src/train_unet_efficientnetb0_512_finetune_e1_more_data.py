
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 512

# EfficientNetB0 + 512x512 can be memory-heavy.
# Start with 1. If your computer handles it well, later you can try 2.
BATCH_SIZE = 1

# Phase 1: train only decoder with frozen encoder
WARMUP_EPOCHS = 2

# Phase 2: fine-tune last encoder layers
FINETUNE_EPOCHS = 6

# Moderate subset because 512x512 is expensive
MAX_TRAIN_SAMPLES = 4000
MAX_VAL_SAMPLES = 800

TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Number of EfficientNetB0 layers to unfreeze during fine-tuning.
# If training becomes unstable, reduce this value to 30.
# If training is stable and you want more adaptation, increase to 70.
UNFREEZE_LAST_N_LAYERS = 50


# ============================================================
# Data loading and preprocessing
# ============================================================

def load_image_and_mask(image_path, mask_path):
    """
    Loads one satellite image and its corresponding mask.

    Image:
        - RGB
        - resized to 512x512
        - kept in 0-255 float range

    Important:
        EfficientNet models in tf.keras include internal preprocessing.
        Therefore, we do not manually divide by 255 here.

    Mask:
        - grayscale
        - resized with nearest-neighbor interpolation
        - binarized: 1 = road, 0 = background
    """

    image_path = tf.strings.regex_replace(image_path, r"\\", "/")
    mask_path = tf.strings.regex_replace(mask_path, r"\\", "/")

    # Load image
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)

    # Load mask
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, (IMG_SIZE, IMG_SIZE), method="nearest")
    mask = tf.cast(mask > 128, tf.float32)

    return image, mask


def create_dataset(csv_path, shuffle=False, max_samples=None):
    """
    Creates a TensorFlow dataset from train.csv or val.csv.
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
# U-Net with EfficientNetB0 encoder
# ============================================================

def build_unet_efficientnetb0(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    Builds a U-Net style segmentation model using EfficientNetB0
    as pretrained encoder.

    This function returns both:
        model   -> full segmentation model
        encoder -> EfficientNetB0 encoder object
    """

    inputs = layers.Input(shape=input_shape)

    encoder = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )

    # Phase 1 starts with frozen encoder
    encoder.trainable = False

    # Skip connections for input 512x512
    skip_1 = encoder.get_layer("stem_activation").output       # 256x256
    skip_2 = encoder.get_layer("block2b_add").output           # 128x128
    skip_3 = encoder.get_layer("block3b_add").output           # 64x64
    skip_4 = encoder.get_layer("block5c_add").output           # 32x32

    bridge = encoder.get_layer("top_activation").output        # 16x16

    # Decoder
    d1 = decoder_block(bridge, skip_4, 256)    # 32x32
    d2 = decoder_block(d1, skip_3, 128)        # 64x64
    d3 = decoder_block(d2, skip_2, 64)         # 128x128
    d4 = decoder_block(d3, skip_1, 32)         # 256x256
    d5 = decoder_block(d4, None, 16)           # 512x512

    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        padding="same",
        activation="sigmoid"
    )(d5)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="U-Net-EfficientNetB0-512-FineTune"
    )

    return model, encoder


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
# Utility functions
# ============================================================

def compile_model(model, learning_rate):
    """
    Compiles model with selected learning rate.
    """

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


def set_finetuning_layers(encoder, unfreeze_last_n_layers):
    """
    Unfreezes only the last N layers of the EfficientNetB0 encoder.
    Keeps BatchNormalization layers frozen for stability.
    """

    encoder.trainable = True

    total_layers = len(encoder.layers)

    for layer_index, layer in enumerate(encoder.layers):
        # Keep BatchNormalization frozen. This usually stabilizes fine-tuning.
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            continue

        if layer_index >= total_layers - unfreeze_last_n_layers:
            layer.trainable = True
        else:
            layer.trainable = False

    trainable_count = sum(1 for layer in encoder.layers if layer.trainable)
    frozen_count = sum(1 for layer in encoder.layers if not layer.trainable)

    print("\nFine-tuning configuration:")
    print(f"EfficientNetB0 total layers: {total_layers}")
    print(f"Trainable encoder layers: {trainable_count}")
    print(f"Frozen encoder layers: {frozen_count}")


def merge_histories(history_warmup, history_finetune):
    """
    Merges Keras history objects from phase 1 and phase 2.
    """

    merged = {}

    for key, values in history_warmup.history.items():
        merged[key] = list(values)

    for key, values in history_finetune.history.items():
        if key not in merged:
            merged[key] = []
        merged[key].extend(list(values))

    return merged


def save_training_plot(history_dict, output_path):
    """
    Saves training history plot for both phases combined.
    """

    epochs = list(range(1, len(history_dict["loss"]) + 1))

    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_dict["loss"], marker="o", label="Training loss")
    plt.plot(epochs, history_dict["val_loss"], marker="o", label="Validation loss")
    plt.axvline(
        x=WARMUP_EPOCHS,
        color="gray",
        linestyle="--",
        label="Fine-tuning starts"
    )
    plt.title("Loss - EfficientNetB0 512 Fine-tuning")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # Dice plot
    plt.subplot(1, 2, 2)
    plt.plot(
        epochs,
        history_dict["dice_coefficient"],
        marker="o",
        label="Training Dice"
    )
    plt.plot(
        epochs,
        history_dict["val_dice_coefficient"],
        marker="o",
        label="Validation Dice"
    )
    plt.axvline(
        x=WARMUP_EPOCHS,
        color="gray",
        linestyle="--",
        label="Fine-tuning starts"
    )
    plt.title("Dice - EfficientNetB0 512 Fine-tuning")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ============================================================
# Training
# ============================================================

def main():
    print("Loading EfficientNetB0 512 datasets...")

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

    print("Building U-Net with EfficientNetB0 encoder...")

    model, encoder = build_unet_efficientnetb0()

    model.summary()

    # ========================================================
    # Phase 1: frozen encoder warm-up
    # ========================================================

    print("\n============================================================")
    print("Phase 1: frozen EfficientNetB0 encoder")
    print("============================================================")

    model = compile_model(model, learning_rate=1e-4)

    warmup_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "unet_efficientnetb0_512_e1_warmup_best.keras"),
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(RESULTS_DIR / "training_efficientnetb0_512_e1_warmup_log.csv")
        ),
    ]

    history_warmup = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=WARMUP_EPOCHS,
        callbacks=warmup_callbacks,
    )

    # ========================================================
    # Phase 2: partial fine-tuning
    # ========================================================

    print("\n============================================================")
    print("Phase 2: partial EfficientNetB0 fine-tuning")
    print("============================================================")

    set_finetuning_layers(
        encoder,
        unfreeze_last_n_layers=UNFREEZE_LAST_N_LAYERS
    )

    # Recompile after changing trainable layers
    model = compile_model(model, learning_rate=1e-5)

    finetune_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "unet_efficientnetb0_512_e1_finetune_best.keras"),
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
            str(RESULTS_DIR / "training_efficientnetb0_512_e1_finetune_log.csv")
        ),
    ]

    history_finetune = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=FINETUNE_EPOCHS,
        callbacks=finetune_callbacks,
    )

    # Save final model
    final_model_path = MODELS_DIR / "unet_efficientnetb0_512_e1_finetune_final.keras"
    model.save(final_model_path)

    print(f"\nFinal EfficientNetB0 fine-tuned model saved at: {final_model_path}")

    # Save combined training plot
    combined_history = merge_histories(history_warmup, history_finetune)

    plot_path = RESULTS_DIR / "training_efficientnetb0_512_e1_finetune_history.png"
    save_training_plot(combined_history, plot_path)

    print(f"Combined training history plot saved at: {plot_path}")

    # Save combined history CSV
    combined_history_df = pd.DataFrame(combined_history)
    combined_history_csv = RESULTS_DIR / "training_efficientnetb0_512_e1_finetune_combined_log.csv"
    combined_history_df.to_csv(combined_history_csv, index=False)

    print(f"Combined training log saved at: {combined_history_csv}")
    print("EfficientNetB0 512 fine-tuning training finished successfully!")


if __name__ == "__main__":
    main()
