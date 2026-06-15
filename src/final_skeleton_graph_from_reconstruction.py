from pathlib import Path
from collections import deque
import json
import math

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512
STRIDE = 256
THRESHOLD = 0.55

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_augmented_best.keras")

RESULTS_DIR = Path("results/final_skeleton_graph")
FIGURES_DIR = RESULTS_DIR / "figures"
MASKS_DIR = RESULTS_DIR / "masks"
SKELETONS_DIR = RESULTS_DIR / "skeletons"
GRAPHS_DIR = RESULTS_DIR / "graphs"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MASKS_DIR.mkdir(parents=True, exist_ok=True)
SKELETONS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

NUM_IMAGES = 5
SELECTION_MODE = "random"  # "first" or "random"
RANDOM_SEED = 42

# For skeleton visualization and graph extraction
APPLY_LIGHT_CLOSING_FOR_SKELETON = True
CLOSING_KERNEL_SIZE = 3

NODE_MERGE_RADIUS = 8
MIN_EDGE_LENGTH = 12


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
# Image loading and reconstruction
# ============================================================

def load_full_image_and_mask(image_path, mask_path):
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


def predict_full_image_from_patches(model, image_rgb):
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

            # EfficientNetB0 expects 0-255 float input.
            patch_input = patch.astype(np.float32)
            patch_input = np.expand_dims(patch_input, axis=0)

            prediction = model.predict(patch_input, verbose=0)
            probability_patch = prediction[0, :, :, 0]

            probability_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += probability_patch
            count_map[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1.0

    count_map[count_map == 0] = 1.0

    probability_map = probability_sum / count_map
    probability_map = probability_map[:original_height, :original_width]

    return probability_map


# ============================================================
# Metrics and masks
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


def apply_light_closing(binary_mask):
    mask_uint8 = (binary_mask * 255).astype(np.uint8)
    kernel = np.ones((CLOSING_KERNEL_SIZE, CLOSING_KERNEL_SIZE), np.uint8)

    closed = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return (closed > 0).astype(np.uint8)


def create_skeleton(binary_mask):
    mask_bool = binary_mask.astype(bool)
    skeleton_bool = skeletonize(mask_bool)
    skeleton = skeleton_bool.astype(np.uint8)

    return skeleton


# ============================================================
# Graph extraction helpers
# ============================================================

def get_neighbors(y, x, height, width):
    neighbors = []

    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dy == 0 and dx == 0:
                continue

            ny = y + dy
            nx = x + dx

            if 0 <= ny < height and 0 <= nx < width:
                neighbors.append((ny, nx))

    return neighbors


def count_skeleton_neighbors(skeleton, y, x):
    height, width = skeleton.shape

    count = 0

    for ny, nx in get_neighbors(y, x, height, width):
        if skeleton[ny, nx] == 1:
            count += 1

    return count


def detect_candidate_nodes(skeleton):
    endpoints = []
    junctions = []

    ys, xs = np.where(skeleton == 1)

    for y, x in zip(ys, xs):
        n = count_skeleton_neighbors(skeleton, y, x)

        if n == 1:
            endpoints.append((y, x))
        elif n >= 3:
            junctions.append((y, x))

    return endpoints, junctions


def merge_nearby_nodes(candidate_nodes, merge_radius):
    if len(candidate_nodes) == 0:
        return [], {}

    candidate_nodes = list(candidate_nodes)
    visited = set()
    merged_nodes = []
    pixel_to_node = {}

    for start_pixel in candidate_nodes:
        if start_pixel in visited:
            continue

        queue = deque([start_pixel])
        visited.add(start_pixel)
        cluster = []

        while queue:
            pixel = queue.popleft()
            cluster.append(pixel)

            py, px = pixel

            for other_pixel in candidate_nodes:
                if other_pixel in visited:
                    continue

                oy, ox = other_pixel
                distance = math.sqrt((py - oy) ** 2 + (px - ox) ** 2)

                if distance <= merge_radius:
                    visited.add(other_pixel)
                    queue.append(other_pixel)

        cluster_array = np.array(cluster)

        center_y = int(round(cluster_array[:, 0].mean()))
        center_x = int(round(cluster_array[:, 1].mean()))

        node_id = len(merged_nodes)

        merged_nodes.append({
            "id": node_id,
            "y": center_y,
            "x": center_x,
            "pixels": cluster
        })

        for pixel in cluster:
            pixel_to_node[pixel] = node_id

    return merged_nodes, pixel_to_node


def assign_skeleton_pixels_to_nearest_node(skeleton, merged_nodes, merge_radius):
    height, width = skeleton.shape
    node_map = {}

    for node in merged_nodes:
        node_id = node["id"]
        cy = node["y"]
        cx = node["x"]

        y_min = max(0, cy - merge_radius)
        y_max = min(height - 1, cy + merge_radius)
        x_min = max(0, cx - merge_radius)
        x_max = min(width - 1, cx + merge_radius)

        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                if skeleton[y, x] == 1:
                    distance = math.sqrt((cy - y) ** 2 + (cx - x) ** 2)

                    if distance <= merge_radius:
                        node_map[(y, x)] = node_id

    return node_map


def trace_edges(skeleton, node_map):
    height, width = skeleton.shape

    graph_edges = []
    visited_steps = set()

    for start_pixel, start_node_id in node_map.items():
        sy, sx = start_pixel

        for neighbor in get_neighbors(sy, sx, height, width):
            ny, nx = neighbor

            if skeleton[ny, nx] != 1:
                continue

            if neighbor in node_map and node_map[neighbor] == start_node_id:
                continue

            edge_key = tuple(sorted([start_pixel, neighbor]))

            if edge_key in visited_steps:
                continue

            path = [start_pixel]
            previous = start_pixel
            current = neighbor

            while True:
                path.append(current)

                step_key = tuple(sorted([previous, current]))
                visited_steps.add(step_key)

                if current in node_map:
                    end_node_id = node_map[current]

                    if end_node_id != start_node_id and len(path) >= MIN_EDGE_LENGTH:
                        graph_edges.append({
                            "source": start_node_id,
                            "target": end_node_id,
                            "length": len(path),
                            "path": path.copy()
                        })

                    break

                cy, cx = current

                skeleton_neighbors = [
                    pixel
                    for pixel in get_neighbors(cy, cx, height, width)
                    if skeleton[pixel[0], pixel[1]] == 1
                ]

                next_candidates = [
                    pixel
                    for pixel in skeleton_neighbors
                    if pixel != previous
                ]

                if len(next_candidates) == 0:
                    break

                if len(next_candidates) > 1:
                    # Ambiguous branch not mapped as node region
                    break

                previous = current
                current = next_candidates[0]

    unique_edges = []
    seen_pairs = set()

    for edge in graph_edges:
        source = edge["source"]
        target = edge["target"]

        if source == target:
            continue

        pair = tuple(sorted([source, target]))

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)
        unique_edges.append(edge)

    return unique_edges


def extract_graph_from_skeleton(skeleton):
    endpoints, junctions = detect_candidate_nodes(skeleton)

    candidate_nodes = endpoints + junctions

    merged_nodes, _ = merge_nearby_nodes(
        candidate_nodes,
        NODE_MERGE_RADIUS
    )

    node_map = assign_skeleton_pixels_to_nearest_node(
        skeleton,
        merged_nodes,
        NODE_MERGE_RADIUS
    )

    graph_edges = trace_edges(skeleton, node_map)

    return {
        "endpoints_count": len(endpoints),
        "junction_pixels_count": len(junctions),
        "nodes": merged_nodes,
        "edges": graph_edges
    }


def export_graph_json(graph_data, output_path):
    nodes = []

    for node in graph_data["nodes"]:
        nodes.append({
            "id": int(node["id"]),
            "x": int(node["x"]),
            "y": int(node["y"])
        })

    edges = []

    for edge in graph_data["edges"]:
        edges.append({
            "source": int(edge["source"]),
            "target": int(edge["target"]),
            "length": int(edge["length"])
        })

    json_data = {
        "nodes": nodes,
        "edges": edges,
        "endpoints_count": int(graph_data["endpoints_count"]),
        "junction_pixels_count": int(graph_data["junction_pixels_count"])
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(json_data, file, indent=4)

    return json_data


# ============================================================
# Visualization
# ============================================================

def create_mask_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def create_skeleton_overlay(image_rgb, skeleton, color=(0, 255, 0)):
    overlay = image_rgb.copy()

    skeleton_uint8 = (skeleton * 255).astype(np.uint8)
    skeleton_visible = cv2.dilate(
        skeleton_uint8,
        np.ones((2, 2), np.uint8),
        iterations=1
    )

    overlay[skeleton_visible > 0] = color

    return overlay


def create_graph_overlay(image_rgb, graph_data):
    canvas = image_rgb.copy()

    # Draw edges in green
    for edge in graph_data["edges"]:
        path = edge["path"]

        for y, x in path:
            if 0 <= y < canvas.shape[0] and 0 <= x < canvas.shape[1]:
                canvas[y, x] = [0, 255, 0]

    # Draw nodes in red
    for node in graph_data["nodes"]:
        x = int(node["x"])
        y = int(node["y"])

        cv2.circle(
            canvas,
            center=(x, y),
            radius=4,
            color=(255, 0, 0),
            thickness=-1
        )

    return canvas


def save_final_skeleton_graph_figure(
    image_rgb,
    true_mask,
    predicted_mask,
    skeleton,
    mask_overlay,
    skeleton_overlay,
    graph_overlay,
    metrics,
    graph_json,
    output_path,
    sample_index
):
    plt.figure(figsize=(20, 14))

    plt.subplot(2, 3, 1)
    plt.title("Satellite Image")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Final Predicted Mask")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Skeleton")
    plt.imshow(skeleton, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Skeleton Overlay")
    plt.imshow(skeleton_overlay)
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("Graph Overlay")
    plt.imshow(graph_overlay)
    plt.axis("off")

    title = (
        f"Final Skeleton/Graph Example {sample_index} | "
        f"Dice={metrics['dice']:.3f} | "
        f"IoU={metrics['iou']:.3f} | "
        f"Nodes={len(graph_json['nodes'])} | "
        f"Edges={len(graph_json['edges'])}"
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

    summary_records = []

    for local_index, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        print(f"\nProcessing final skeleton/graph example {local_index}/{len(val_df)}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        image_rgb, true_mask = load_full_image_and_mask(image_path, mask_path)

        probability_map = predict_full_image_from_patches(model, image_rgb)
        predicted_mask = (probability_map >= THRESHOLD).astype(np.uint8)

        metrics = compute_metrics(true_mask, predicted_mask)

        if APPLY_LIGHT_CLOSING_FOR_SKELETON:
            graph_mask = apply_light_closing(predicted_mask)
        else:
            graph_mask = predicted_mask.copy()

        skeleton = create_skeleton(graph_mask)

        graph_data = extract_graph_from_skeleton(skeleton)

        mask_overlay = create_mask_overlay(image_rgb, predicted_mask)
        skeleton_overlay = create_skeleton_overlay(image_rgb, skeleton)
        graph_overlay = create_graph_overlay(image_rgb, graph_data)

        base_name = image_path.stem.replace("_sat", "")
        output_name = f"final_skeleton_graph_{local_index:02d}_{base_name}"

        figure_path = FIGURES_DIR / f"{output_name}.png"
        predicted_mask_path = MASKS_DIR / f"{output_name}_predicted_mask.png"
        skeleton_path = SKELETONS_DIR / f"{output_name}_skeleton.png"
        graph_json_path = GRAPHS_DIR / f"{output_name}_graph.json"

        cv2.imwrite(
            str(predicted_mask_path),
            (predicted_mask * 255).astype(np.uint8)
        )

        cv2.imwrite(
            str(skeleton_path),
            (skeleton * 255).astype(np.uint8)
        )

        graph_json = export_graph_json(graph_data, graph_json_path)

        save_final_skeleton_graph_figure(
            image_rgb=image_rgb,
            true_mask=true_mask,
            predicted_mask=predicted_mask,
            skeleton=skeleton,
            mask_overlay=mask_overlay,
            skeleton_overlay=skeleton_overlay,
            graph_overlay=graph_overlay,
            metrics=metrics,
            graph_json=graph_json,
            output_path=figure_path,
            sample_index=local_index
        )

        summary_records.append({
            "local_index": local_index,
            "source_index": idx,
            "image_path": str(image_path),
            "mask_path": str(row["mask_path"]),
            "figure_path": str(figure_path),
            "predicted_mask_path": str(predicted_mask_path),
            "skeleton_path": str(skeleton_path),
            "graph_json_path": str(graph_json_path),
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "binary_accuracy": metrics["binary_accuracy"],
            "nodes": len(graph_json["nodes"]),
            "edges": len(graph_json["edges"]),
            "endpoints_count": graph_json["endpoints_count"],
            "junction_pixels_count": graph_json["junction_pixels_count"],
            "threshold": THRESHOLD,
            "patch_size": PATCH_SIZE,
            "stride": STRIDE,
        })

        print(f"Saved figure: {figure_path}")
        print(f"Saved graph JSON: {graph_json_path}")
        print(
            f"Metrics | Dice={metrics['dice']:.4f} | "
            f"IoU={metrics['iou']:.4f} | "
            f"Nodes={len(graph_json['nodes'])} | "
            f"Edges={len(graph_json['edges'])}"
        )

    summary_df = pd.DataFrame(summary_records)
    summary_csv = RESULTS_DIR / "final_skeleton_graph_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nFinal skeleton and graph generation finished successfully!")
    print(f"Summary CSV saved at: {summary_csv}")
    print(f"Figures saved in: {FIGURES_DIR}")
    print(f"Masks saved in: {MASKS_DIR}")
    print(f"Skeletons saved in: {SKELETONS_DIR}")
    print(f"Graphs saved in: {GRAPHS_DIR}")


if __name__ == "__main__":
    main()