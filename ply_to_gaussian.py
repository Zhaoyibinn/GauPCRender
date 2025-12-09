#!/usr/bin/env python3
"""Convert a standalone point cloud into the gaussian scene saved by eval_util.save_gs_file."""

import argparse
import logging
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "util"))
sys.path.append(str(ROOT / "util" / "plane_gs"))

from network.model import GauPCRender
from network.dataset import estimate_normal
from util.plane_gs.arguments import ModelParams, OptimizationParams, PipelineParams


def build_2dgs_args():
    parser = ArgumentParser(description="Auxiliary 2DGS arguments")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    args = parser.parse_args([])
    args.save_iterations.append(args.iterations)
    return args, lp, op, pp


def read_ply_points(ply_path):
    plydata = PlyData.read(ply_path)
    vertex = plydata.elements[0].data
    xyz = np.stack((vertex["x"], vertex["y"], vertex["z"]), axis=-1)
    if "red" in vertex.dtype.names and "green" in vertex.dtype.names and "blue" in vertex.dtype.names:
        rgb = np.stack((vertex["red"], vertex["green"], vertex["blue"]), axis=-1)
    else:
        pcd = o3d.io.read_point_cloud(ply_path)
        rgb = np.asarray(pcd.colors)
        if rgb.size == 0:
            rgb = np.zeros_like(xyz)
        else:
            if rgb.max() <= 1:
                rgb = rgb * 255.0
    return xyz.astype(np.float32), rgb.astype(np.float32)


def random_sample(xyz, rgb, number):
    n = xyz.shape[0]
    if n == 0:
        raise ValueError("Point cloud is empty")
    idx = np.random.permutation(n)
    if idx.shape[0] < number:
        extra = np.random.randint(n, size=number - idx.shape[0])
        idx = np.concatenate([idx, extra])
    idx = idx[:number]
    return xyz[idx], rgb[idx]


def gen_gaussians_vis_dir(base_path, xyz, p_rgb, p_o, p_sxyz, p_q, p_sh, iteration=7000):
    one_line = np.full((p_sxyz.shape[0], 1), 1e-10)
    one_line = np.log(one_line)
    p_sxyz = np.concatenate((p_sxyz, one_line), axis=1)

    attr_name = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attr_name.append(f"f_dc_{i}")
    for i in range(p_sh.shape[1]):
        attr_name.append(f"f_rest_{i}")
    attr_name.append("opacity")
    for i in range(3):
        attr_name.append(f"scale_{i}")
    for i in range(4):
        attr_name.append(f"rot_{i}")

    normals = np.zeros_like(xyz)
    f_dc = p_rgb
    f_rest = p_sh
    opacities = p_o
    scale = p_sxyz
    rotation = p_q

    dtype_full = [(attribute, "f4") for attribute in attr_name]
    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, "vertex")

    res_path = Path(base_path) / "point_cloud" / f"iteration_{iteration}"
    res_path.mkdir(parents=True, exist_ok=True)
    PlyData([el]).write(res_path / "point_cloud.ply")


def prepare_point_cloud(ply_path, point_number):
    xyz, rgb = read_ply_points(ply_path)
    if point_number != -1 and xyz.shape[0] > point_number:
        xyz, rgb = random_sample(xyz, rgb, point_number)
    normal = estimate_normal(xyz)
    return xyz, rgb, normal


def main():
    parser = argparse.ArgumentParser(description="Render a single PLY into the saved gaussian scene format.")
    parser.add_argument("--ply", required=True, help="Path to the input point cloud (.ply) to convert.")
    parser.add_argument("--weight-path", required=True, help="Path to the trained GauPCRender weights (.pkl).")
    parser.add_argument("--output-root", default="rendered_gaussians", help="Directory where the gaussian files will be stored.")
    parser.add_argument("--point-number", type=int, default=20000, help="Number of points to sample from the input.")
    parser.add_argument("--split-number", type=int, default=4, help="Number of gaussian splits per point.")
    parser.add_argument("--sh", type=int, default=2, help="SH degree used during training.")
    parser.add_argument("--resolution", type=int, default=-1, help="Resolution passed to 2DGS pipeline.")
    parser.add_argument("--image-number", type=int, default=8, help="Number of images used during gaussian training (drives args_2dgs.pre_data_image_num).")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--scene-name", default=None, help="Optional name for the output folder. Defaults to the PLY stem.")
    parser.add_argument("--skip-npy", action="store_true", help="Do not save the intermediate numpy bundle, only produce the PLY output.")
    args = parser.parse_args()

    if args.scene_name is None:
        scene_name = Path(args.ply).stem
    else:
        scene_name = args.scene_name

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    args_2dgs, lp_2dgs, op_2dgs, pp_2dgs = build_2dgs_args()
    lp_2dgs._resolution = args.resolution
    args_2dgs.resolution = args.resolution
    lp_2dgs.sh_degree = args.sh
    args_2dgs.sh_degree = args.sh
    args_2dgs.data_device = "cpu"
    args_2dgs.pre_data_image_num = args.image_number

    cmd_args = argparse.Namespace()
    cmd_args.args_2dgs = args_2dgs
    cmd_args.lp_2dgs = lp_2dgs
    cmd_args.op_2dgs = op_2dgs
    cmd_args.pp_2dgs = pp_2dgs
    cmd_args.split_number = args.split_number
    cmd_args.sh = args.sh
    cmd_args.patch = False
    cmd_args.scene_cate = False
    cmd_args.point_number = args.point_number
    cmd_args.batch_size = 1
    cmd_args.save_path = args.output_root
    cmd_args.image_number = args.image_number
    cmd_args.cate = "custom"
    cmd_args.ignore_missing = False

    model = GauPCRender(cmd_args, cmd_args.patch).cuda()
    state = torch.load(args.weight_path, map_location="cuda")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    xyz, rgb, normal = prepare_point_cloud(args.ply, args.point_number)
    xyz_t = torch.from_numpy(xyz).unsqueeze(0).cuda()
    rgb_t = torch.from_numpy(rgb).unsqueeze(0).cuda()
    normal_t = torch.from_numpy(normal).unsqueeze(0).cuda()

    with torch.no_grad():
        output = model([xyz_t, rgb_t, normal_t])

    out_tensors = []
    for tensor in output:
        if tensor is None:
            out_tensors.append(np.zeros((xyz.shape[0], 0), dtype=np.float32))
        else:
            out_tensors.append(tensor.squeeze(0).cpu().numpy())
    base_out = Path(args.output_root) / scene_name / "gs"
    base_out.mkdir(parents=True, exist_ok=True)

    if not args.skip_npy:
        numpy_path = base_out / f"{scene_name}_gaussians.npy"
        np.save(numpy_path, {
            "input": [xyz, rgb, normal],
            "output": out_tensors,
        }, allow_pickle=True)

    gen_gaussians_vis_dir(base_out / "ply", *out_tensors)
    logging.info("Gaussian scene written to %s", base_out)


if __name__ == "__main__":
    main()
