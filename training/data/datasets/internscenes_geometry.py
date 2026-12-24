from __future__ import annotations

import math
import cv2
import numpy as np
from PIL import Image


def crop_resize_affine(crop_box, target_shape):
    left, top, width, height = crop_box
    out_h, out_w = target_shape
    sx, sy = out_w / width, out_h / height
    return np.array([
        [sx, 0, sx * (0.5 - left) - 0.5],
        [0, sy, sy * (0.5 - top) - 0.5],
        [0, 0, 1],
    ], dtype=np.float32)


def resize_crop_and_intrinsic(image, intrinsic, target_shape, crop_box, track=None):
    left, top, width, height = crop_box
    if (width <= 0 or height <= 0 or left < 0 or top < 0
            or left + width > image.shape[1] or top + height > image.shape[0]):
        raise ValueError(f"Invalid crop {crop_box} for image {image.shape[:2]}")
    affine = crop_resize_affine(crop_box, target_shape)
    resampling = (Image.Resampling.LANCZOS if max(affine[0, 0], affine[1, 1]) < 1
                  else Image.Resampling.BICUBIC)
    image = np.array(Image.fromarray(image[top:top + height, left:left + width]).resize(
        (int(target_shape[1]), int(target_shape[0])), resample=resampling,
    ))
    intrinsic = affine @ intrinsic
    if track is not None:
        track = track @ affine[:2, :2].T + affine[:2, 2]
    return image, intrinsic, track


class FOVCropAugmentation:

    def __init__(self, p=0.5, crop_scale=(0.75, 1.0), min_visible_fraction=0.6,
                 min_mask_pixels=16, max_attempts=10):
        self.p = float(p)
        self.crop_scale = tuple(float(value) for value in crop_scale)
        self.min_visible_fraction = float(min_visible_fraction)
        self.min_mask_pixels = int(min_mask_pixels)
        self.max_attempts = int(max_attempts)
        if not 0 <= self.p <= 1:
            raise ValueError("fov_crop.p must lie in [0, 1]")
        if (len(self.crop_scale) != 2
                or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1):
            raise ValueError("fov_crop.crop_scale must satisfy 0 < min <= max <= 1")
        if not 0 < self.min_visible_fraction <= 1:
            raise ValueError("fov_crop.min_visible_fraction must lie in (0, 1]")
        if self.min_mask_pixels < 1 or self.max_attempts < 1:
            raise ValueError("fov_crop.min_mask_pixels and max_attempts must be positive")

    def sample_crop(self, segmentation, chosen_ids, target_shape, prompt_point=None):
        if self.p == 0 or np.random.random() >= self.p:
            return None
        height, width = segmentation.shape
        out_h, out_w = (int(value) for value in target_shape)
        base_h = min(height, width * out_h / out_w)
        masks = [(segmentation == iid).astype(np.uint8) for iid in chosen_ids]
        visible = [(mask, int(mask.sum())) for mask in masks if mask.any()]
        if not visible:
            return None
        for _ in range(self.max_attempts):
            scale = np.random.uniform(*self.crop_scale)
            crop_h = max(1, min(height, round(base_h * scale)))
            crop_w = max(1, min(width, round(base_h * scale * out_w / out_h)))
            left = int(np.random.randint(width - crop_w + 1))
            top = int(np.random.randint(height - crop_h + 1))
            box = (left, top, crop_w, crop_h)
            affine = crop_resize_affine(box, target_shape)
            if prompt_point is not None:
                point = affine[:2, :2] @ prompt_point + affine[:2, 2]
                if not (0 < point[0] < out_w - 1 and 0 < point[1] < out_h - 1):
                    continue
            if any(mask[top:top + crop_h, left:left + crop_w].sum()
                   < self.min_visible_fraction * count for mask, count in visible):
                continue
            if any(cv2.warpAffine(mask, affine[:2], (out_w, out_h),
                                  flags=cv2.INTER_NEAREST).sum() < self.min_mask_pixels
                   for mask, _ in visible):
                continue
            return box
        return None


def get_fov_crop_augmentation(config, split):
    if split != "train" or not config or not config.get("enabled", False):
        return None
    return FOVCropAugmentation(**{key: value for key, value in config.items()
                                 if key != "enabled"})


def crop_image_and_intrinsic(
    image,
    intrinsic,
    target_shape,
    track=None,
    filepath=None,
    strict=False,
):
    original_size = np.array(image.shape)
    intrinsic = np.copy(intrinsic)
    if original_size[0] < target_shape[0] or original_size[1] < target_shape[1]:
        raise AssertionError(
            f"image shape {tuple(original_size[:2])} is smaller than "
            f"target {tuple(target_shape)}"
        )

    center_x = float(intrinsic[1, 2])
    center_y = float(intrinsic[0, 2])
    if strict:
        half_x = min(target_shape[0] / 2, center_x)
        half_y = min(target_shape[1] / 2, center_y)
    else:
        half_x = min(target_shape[0] / 2, center_x, original_size[0] - center_x)
        half_y = min(target_shape[1] / 2, center_y, original_size[1] - center_y)

    start_x = math.floor(center_x) - math.floor(half_x)
    start_y = math.floor(center_y) - math.floor(half_y)
    if strict:
        end_x = start_x + target_shape[0]
        end_y = start_y + target_shape[1]
    else:
        end_x = start_x + 2 * math.floor(half_x)
        end_y = start_y + 2 * math.floor(half_y)

    image = image[start_x:end_x, start_y:end_y]
    intrinsic[1, 2] -= start_x
    intrinsic[0, 2] -= start_y
    if track is not None:
        track[:, 1] -= start_x
        track[:, 0] -= start_y

    if strict and tuple(image.shape[:2]) != tuple(target_shape):
        current_height, current_width = image.shape[:2]
        pad_height = int(target_shape[0]) - current_height
        pad_width = int(target_shape[1]) - current_width
        if pad_height < 0 or pad_width < 0:
            raise ValueError(
                f"cropped image {image.shape[:2]} exceeds target {tuple(target_shape)}"
            )
        if filepath:
            print(f"{filepath} does not meet the target shape")
        image = np.pad(image, ((0, pad_height), (0, pad_width), (0, 0)))
    return image, intrinsic, track


def resize_image_and_intrinsic(
    image,
    intrinsic,
    target_shape,
    original_size,
    track=None,
    pixel_center=True,
    safe_bound=4,
):
    max_resize_scale = np.max((target_shape + safe_bound) / original_size)
    intrinsic = np.copy(intrinsic)

    pil_image = Image.fromarray(image)
    input_resolution = np.array(pil_image.size)
    output_resolution = np.floor(input_resolution * max_resize_scale).astype(int)
    resampling = Image.Resampling.LANCZOS if max_resize_scale < 1 else Image.Resampling.BICUBIC
    image = np.array(pil_image.resize(tuple(output_resolution), resample=resampling))

    actual_resize_scale = np.max(np.array(image.shape[:2]) / original_size)
    if pixel_center:
        intrinsic[0, 2] += 0.5
        intrinsic[1, 2] += 0.5
    intrinsic[:2] *= actual_resize_scale
    if track is not None:
        track *= actual_resize_scale
    if pixel_center:
        intrinsic[0, 2] -= 0.5
        intrinsic[1, 2] -= 0.5

    return image, intrinsic, track
