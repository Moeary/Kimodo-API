"""CPU-side constraint conditioning, native MotionCorrection and SOMA-77 export."""
from dataclasses import dataclass
import io

import numpy as np
from scipy.spatial.transform import Rotation

from . import FPS


def pin_keyframes(local, root, keys, subset, radius=8):
    """Blend residual rotations on SO(3), including fingers absent from SOMA-30.

    Limit each side by the neighbouring key. Every specified transform is
    reached exactly. A smoothstep ramp avoids hard steps at the falloff edges.
    """
    targets = {
        frame: (rotations, position)
        for key in keys
        for frame, rotations, position in zip(
            key.frame_indices, key.local_joints_rot, key.root_positions, strict=True
        )
    }
    indices = sorted(targets)
    for i, index in enumerate(indices):
        vectors, target_position = targets[index]
        selected = subset if len(vectors) == 30 else list(range(77))
        start = max(index - radius, indices[i - 1] if i else index - radius)
        end = min(index + radius, indices[i + 1] if i + 1 < len(indices) else index + radius)
        frames = np.arange(max(0, start), min(len(local), end + 1))
        distance = np.where(frames < index, index - start, end - index)
        t = 1 - np.abs(frames - index) / distance
        blend = t * t * (3 - 2 * t)
        target = Rotation.from_rotvec(vectors).as_matrix()
        residual = target @ local[index, selected].transpose(0, 2, 1)
        angles = blend[:, None, None] * Rotation.from_matrix(residual).as_rotvec()
        rotation = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix()
        region = np.ix_(frames, selected)
        local[region] = rotation.reshape(len(frames), len(selected), 3, 3) @ local[region]
        root[frames] += blend[:, None] * (target_position - root[index])
        local[index, selected] = target
        root[index] = target_position


@dataclass
class Artifact:
    joints: list
    parents: list
    bvh: bytes
    npz: bytes


def finalize(rep, sample, constraints, request):
    from kimodo.exports.bvh import motion_to_bvh_bytes
    from kimodo.postprocess import post_process_motion

    decoded = rep.inverse(sample, is_normalized=True, return_numpy=False)
    corrected = post_process_motion(
        decoded["local_rot_mats"], decoded["root_positions"], decoded["foot_contacts"],
        rep.skeleton, constraints,
    )
    skeleton = rep.skeleton.somaskel77
    local = rep.skeleton.to_SOMASkeleton77(corrected["local_rot_mats"][0])
    root = corrected["root_positions"][0].contiguous()
    if constraints:
        pin_keyframes(local.numpy(), root.numpy(), request.constraints, rep.skeleton.get_skel_slice(skeleton))
    global_rot, posed, relative = skeleton.fk(local, root)
    contacts = decoded["foot_contacts"][0]
    arrays = {
        "local_rot_mats": local.numpy(),
        "global_rot_mats": global_rot.numpy(),
        "root_positions": root.numpy(),
        "posed_joints": posed.numpy(),
        "posed_joints_norootpos": relative.numpy(),
        "foot_contacts": contacts[:, [0, 1, 1, 2, 3, 3]].numpy(),
        "smooth_root_pos": decoded["smooth_root_pos"][0].numpy(),
        "global_root_heading": decoded["global_root_heading"][0].numpy(),
        "fps": np.int32(FPS),
    }
    if posed.shape != (request.frames, 77, 3) or not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError("Invalid motion output")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    bvh = motion_to_bvh_bytes(local, root, skeleton=skeleton, fps=FPS, standard_tpose=True)
    return Artifact(posed.numpy().round(6).tolist(), skeleton.joint_parents.tolist(), bvh, buffer.getvalue())
