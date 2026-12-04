import numpy as np
from pyquaternion import Quaternion


def camera_pose(nusc, sample_data_token: str):
    record = nusc.get("sample_data", sample_data_token)
    calibration = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", record["ego_pose_token"])
    ego_rotation = Quaternion(ego["rotation"]).rotation_matrix
    mount_rotation = Quaternion(calibration["rotation"]).rotation_matrix
    rotation = ego_rotation @ mount_rotation
    translation = ego_rotation @ np.array(calibration["translation"]) + np.array(ego["translation"])
    return rotation, translation, np.array(calibration["camera_intrinsic"])


def relative_pose(pose_a, pose_b):
    rotation_a, translation_a = pose_a[0], pose_a[1]
    rotation_b, translation_b = pose_b[0], pose_b[1]
    rotation = rotation_b.T @ rotation_a
    translation = rotation_b.T @ (translation_a - translation_b)
    return rotation, translation


def depth_in_camera(pose, point_global: np.ndarray) -> float:
    rotation, translation = pose[0], pose[1]
    return float((rotation.T @ (np.asarray(point_global) - translation))[2])


def camera_chain(nusc, scene_token: str, channel: str = "CAM_FRONT") -> list:
    scene = nusc.get("scene", scene_token)
    token = nusc.get("sample", scene["first_sample_token"])["data"][channel]
    chain = []
    while token:
        chain.append(token)
        token = nusc.get("sample_data", token)["next"]
    return chain
