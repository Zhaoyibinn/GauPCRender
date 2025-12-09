#!/usr/bin/env python3
"""Sample a mesh stored in STL and export a fixed-size colored point cloud (.ply)."""

import argparse
import logging
from pathlib import Path

import numpy as np
import open3d as o3d


def sample_mesh(mesh_path: Path, output_path: Path, num_points: int, color: np.ndarray):
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise RuntimeError(f"Failed to read mesh: {mesh_path}")

    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    pts = np.asarray(pcd.points)
    if pts.shape[0] == 0:
        raise RuntimeError("Sampled point cloud is empty after sampling")

    if mesh.has_vertex_colors():
        # open3d copies vertex colors to sampled points
        colors = np.asarray(pcd.colors)
        if colors.shape[0] != pts.shape[0]:
            colors = np.zeros_like(pts)
    else:
        colors = np.tile(color.reshape(1, 3), (pts.shape[0], 1))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), pcd, write_ascii=True)
    logging.info("Saved %d points to %s", pts.shape[0], output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Sample colored point cloud from an STL mesh.")
    parser.add_argument("--mesh", required=True, help="Input STL mesh path.")
    parser.add_argument("--output", required=True, help="Output PLY path.")
    parser.add_argument("--points", type=int, default=100_000, help="Number of points to sample.")
    parser.add_argument("--color", nargs=3, type=float, default=[0.5, 0.5, 0.5], help="RGB color (0-1) when mesh has no colors.")
    args = parser.parse_args()
    args.color = np.array(args.color, dtype=np.float32)
    args.mesh = Path(args.mesh)
    args.output = Path(args.output)
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sample_mesh(args.mesh, args.output, args.points, args.color)


if __name__ == "__main__":
    main()
