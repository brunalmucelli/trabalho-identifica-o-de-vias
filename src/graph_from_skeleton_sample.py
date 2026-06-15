
from pathlib import Path
from collections import deque
import json
import math

import cv2
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

SKELETON_DIR = Path("results/skeletonization")
RESULTS_DIR = Path("results/graph")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Which skeleton sample to use.
# This file should exist after running skeletonization_sample.py
SAMPLE_INDEX = 2

SKELETON_PATH = SKELETON_DIR / f"skeleton_{SAMPLE_INDEX}.png"
PREDICTED_MASK_PATH = SKELETON_DIR / f"predicted_mask_{SAMPLE_INDEX}.png"

OUTPUT_GRAPH_IMAGE = RESULTS_DIR / f"graph_sample_{SAMPLE_INDEX}.png"
OUTPUT_GRAPH_JSON = RESULTS_DIR / f"graph_sample_{SAMPLE_INDEX}.json"

# Radius used to merge nearby junction/endpoints into one node
NODE_MERGE_RADIUS = 8

# Minimum edge length in pixels.
# Very small edges are usually noise.
MIN_EDGE_LENGTH = 12


# ============================================================
# Basic helpers
# ============================================================

def load_binary_image(image_path):
    """
    Loads a binary image.
    White pixels are converted to 1, black pixels to 0.
    """

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    binary = (image > 0).astype(np.uint8)

    return binary


def get_neighbors(y, x, height, width):
    """
    Returns 8-connected neighbors of a pixel.
    """

    neighbors = []

    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dy == 0 and dx == 0:
                continue

            ny = y + dy
            nx_ = x + dx

            if 0 <= ny < height and 0 <= nx_ < width:
                neighbors.append((ny, nx_))

    return neighbors


def count_skeleton_neighbors(skeleton, y, x):
    """
    Counts how many neighboring pixels belong to the skeleton.
    """

    height, width = skeleton.shape
    count = 0

    for ny, nx_ in get_neighbors(y, x, height, width):
        if skeleton[ny, nx_] == 1:
            count += 1

    return count


# ============================================================
# Node detection
# ============================================================

def detect_candidate_nodes(skeleton):
    """
    Detects candidate graph nodes:
        - endpoint: skeleton pixel with 1 neighbor
        - junction: skeleton pixel with 3 or more neighbors

    Pixels with 2 neighbors are regular path pixels.
    """

    height, width = skeleton.shape

    endpoints = []
    junctions = []

    ys, xs = np.where(skeleton == 1)

    for y, x in zip(ys, xs):
        neighbor_count = count_skeleton_neighbors(skeleton, y, x)

        if neighbor_count == 1:
            endpoints.append((y, x))
        elif neighbor_count >= 3:
            junctions.append((y, x))

    return endpoints, junctions


def merge_nearby_nodes(candidate_nodes, merge_radius):
    """
    Groups nearby candidate nodes into a single node.

    This is important because an intersection often produces several
    adjacent junction pixels in the skeleton.
    """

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
    """
    Creates a map from skeleton pixels near a node center to the node id.
    This helps edge tracing stop when it reaches a node region.
    """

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


# ============================================================
# Edge tracing
# ============================================================

def trace_edges(skeleton, node_map):
    """
    Traces edges between nodes by walking through skeleton pixels.

    A graph edge is created when a path connects one node region
    to another node region.
    """

    height, width = skeleton.shape

    graph_edges = []
    visited_edges = set()

    # For each node pixel, start walking through neighboring path pixels
    for start_pixel, start_node_id in node_map.items():
        sy, sx = start_pixel

        for neighbor in get_neighbors(sy, sx, height, width):
            ny, nx_ = neighbor

            if skeleton[ny, nx_] != 1:
                continue

            if neighbor in node_map and node_map[neighbor] == start_node_id:
                continue

            edge_key = tuple(sorted([start_pixel, neighbor]))

            if edge_key in visited_edges:
                continue

            path = [start_pixel]
            previous = start_pixel
            current = neighbor

            while True:
                path.append(current)

                step_key = tuple(sorted([previous, current]))
                visited_edges.add(step_key)

                # If current pixel belongs to a different node, edge is complete
                if current in node_map:
                    end_node_id = node_map[current]

                    if end_node_id != start_node_id:
                        if len(path) >= MIN_EDGE_LENGTH:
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

                # Avoid going back to previous pixel
                next_candidates = [
                    pixel
                    for pixel in skeleton_neighbors
                    if pixel != previous
                ]

                if len(next_candidates) == 0:
                    # Dead end not assigned as node
                    break

                if len(next_candidates) > 1:
                    # Branch point not properly mapped as node
                    # Stop to avoid ambiguous tracing
                    break

                previous = current
                current = next_candidates[0]

    # Remove duplicate edges
    unique_edges = []
    seen_node_pairs = set()

    for edge in graph_edges:
        source = edge["source"]
        target = edge["target"]

        if source == target:
            continue

        pair = tuple(sorted([source, target]))

        # Allow only one edge between each pair for this simple prototype
        if pair in seen_node_pairs:
            continue

        seen_node_pairs.add(pair)
        unique_edges.append(edge)

    return unique_edges


# ============================================================
# Graph construction and export
# ============================================================

def build_networkx_graph(merged_nodes, graph_edges):
    """
    Builds a NetworkX graph from nodes and edges.
    """

    graph = nx.Graph()

    for node in merged_nodes:
        graph.add_node(
            node["id"],
            x=int(node["x"]),
            y=int(node["y"])
        )

    for edge in graph_edges:
        graph.add_edge(
            edge["source"],
            edge["target"],
            length=int(edge["length"])
        )

    return graph


def export_graph_to_json(graph, output_path):
    """
    Exports graph nodes and edges to JSON.
    """

    nodes = []

    for node_id, attrs in graph.nodes(data=True):
        nodes.append({
            "id": int(node_id),
            "x": int(attrs["x"]),
            "y": int(attrs["y"])
        })

    edges = []

    for source, target, attrs in graph.edges(data=True):
        edges.append({
            "source": int(source),
            "target": int(target),
            "length": int(attrs["length"])
        })

    graph_data = {
        "nodes": nodes,
        "edges": edges
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(graph_data, file, indent=4)

    return graph_data


# ============================================================
# Visualization
# ============================================================

def visualize_graph(skeleton, merged_nodes, graph_edges, output_path):
    """
    Saves a visualization of the skeleton graph.

    Colors:
        - white: skeleton
        - red: nodes
        - green: graph edges
    """

    height, width = skeleton.shape

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # Draw skeleton in white
    canvas[skeleton == 1] = [255, 255, 255]

    # Draw edges in green
    for edge in graph_edges:
        path = edge["path"]

        for y, x in path:
            canvas[y, x] = [0, 255, 0]

    # Draw nodes in red
    for node in merged_nodes:
        x = int(node["x"])
        y = int(node["y"])

        cv2.circle(
            canvas,
            center=(x, y),
            radius=3,
            color=(255, 0, 0),
            thickness=-1
        )

    plt.figure(figsize=(8, 8))
    plt.title("Graph from Skeleton")
    plt.imshow(canvas)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def visualize_graph_on_mask(predicted_mask, skeleton, merged_nodes, graph_edges, output_path):
    """
    Saves graph visualization over the predicted mask.
    """

    height, width = skeleton.shape

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # Predicted mask in dark gray
    canvas[predicted_mask == 1] = [80, 80, 80]

    # Skeleton in white
    canvas[skeleton == 1] = [255, 255, 255]

    # Edges in green
    for edge in graph_edges:
        for y, x in edge["path"]:
            canvas[y, x] = [0, 255, 0]

    # Nodes in red
    for node in merged_nodes:
        x = int(node["x"])
        y = int(node["y"])

        cv2.circle(
            canvas,
            center=(x, y),
            radius=3,
            color=(255, 0, 0),
            thickness=-1
        )

    output_path_mask = output_path.with_name(
        output_path.stem + "_on_mask.png"
    )

    plt.figure(figsize=(8, 8))
    plt.title("Graph Overlay on Predicted Mask")
    plt.imshow(canvas)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path_mask, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path_mask


# ============================================================
# Main
# ============================================================

def main():
    print(f"Loading skeleton: {SKELETON_PATH}")

    skeleton = load_binary_image(SKELETON_PATH)

    print("Detecting candidate nodes...")
    endpoints, junctions = detect_candidate_nodes(skeleton)

    print(f"Endpoints detected: {len(endpoints)}")
    print(f"Junction pixels detected: {len(junctions)}")

    candidate_nodes = endpoints + junctions

    print("Merging nearby nodes...")
    merged_nodes, _ = merge_nearby_nodes(
        candidate_nodes,
        NODE_MERGE_RADIUS
    )

    print(f"Merged graph nodes: {len(merged_nodes)}")

    print("Creating node map...")
    node_map = assign_skeleton_pixels_to_nearest_node(
        skeleton,
        merged_nodes,
        NODE_MERGE_RADIUS
    )

    print("Tracing graph edges...")
    graph_edges = trace_edges(skeleton, node_map)

    print(f"Graph edges detected: {len(graph_edges)}")

    print("Building NetworkX graph...")
    graph = build_networkx_graph(merged_nodes, graph_edges)

    print(f"NetworkX nodes: {graph.number_of_nodes()}")
    print(f"NetworkX edges: {graph.number_of_edges()}")

    print("Exporting graph to JSON...")
    graph_data = export_graph_to_json(graph, OUTPUT_GRAPH_JSON)

    print(f"Graph JSON saved at: {OUTPUT_GRAPH_JSON}")

    print("Saving graph visualization...")
    visualize_graph(
        skeleton=skeleton,
        merged_nodes=merged_nodes,
        graph_edges=graph_edges,
        output_path=OUTPUT_GRAPH_IMAGE
    )

    print(f"Graph image saved at: {OUTPUT_GRAPH_IMAGE}")

    if PREDICTED_MASK_PATH.exists():
        predicted_mask = load_binary_image(PREDICTED_MASK_PATH)

        output_mask_graph = visualize_graph_on_mask(
            predicted_mask=predicted_mask,
            skeleton=skeleton,
            merged_nodes=merged_nodes,
            graph_edges=graph_edges,
            output_path=OUTPUT_GRAPH_IMAGE
        )

        print(f"Graph on mask image saved at: {output_mask_graph}")

    print("\nGraph extraction finished successfully!")

    print("\nGraph summary:")
    print(f"Nodes: {len(graph_data['nodes'])}")
    print(f"Edges: {len(graph_data['edges'])}")


if __name__ == "__main__":
    main()
