"""COLMAP binary export and depth unprojection, without COLMAP/SfM execution."""
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def unproject(depth, intrinsic, extrinsic, xy):
    """OpenCV camera-from-world extrinsics; xy is in the depth image."""
    rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(intrinsic).T
    camera_points = rays * depth[:, None]
    return (camera_points - extrinsic[:3, 3]) @ extrinsic[:3, :3]


def write_colmap(directory, names, sizes, extrinsics, intrinsics, points, colors):
    """Write PINHOLE cameras and initial colored points with empty tracks.

    Empty tracks are sufficient for the standard 3DGS loader. This export
    is not intended for subsequent bundle adjustment.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("No finite initialization points")
    with (directory / "cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(names)))
        for index, ((width, height), intrinsic) in enumerate(zip(sizes, intrinsics), 1):
            params = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
            if not np.isfinite(params).all() or min(params[:2]) <= 0:
                raise ValueError("Invalid predicted camera intrinsics")
            stream.write(struct.pack("<iiQQdddd", index, 1, width, height, *params))
    with (directory / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(names)))
        for index, (name, extrinsic) in enumerate(zip(names, extrinsics), 1):
            if Path(name).name != name:
                raise ValueError("Unsafe image name")
            quat_xyzw = Rotation.from_matrix(extrinsic[:3, :3]).as_quat()
            quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
            stream.write(struct.pack("<i7di", index, *quat_wxyz, *extrinsic[:3, 3], index))
            stream.write(name.encode() + b"\x00")
            stream.write(struct.pack("<Q", 0))
    with (directory / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(points)))
        for index, (point, rgb) in enumerate(zip(points, colors), 1):
            stream.write(struct.pack("<QdddBBBdQ", index, *point, *map(int, rgb), 0.0, 0))
