from __future__ import annotations

import random
from typing import Optional

import torch
import torch.nn.functional as F
from torchvision import transforms


def augment_scene_and_crop(transform, images, crop_source=None):
    state = torch.get_rng_state()
    images = transform(images)
    if crop_source is not None:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(state)
            crop_source = transform(crop_source)
    return images, crop_source


def get_image_augmentation(
    color_jitter: Optional[dict] = None,
    gray_scale: bool = False,
    gau_blur: bool = False,
) -> Optional[transforms.Compose]:
    transform_list = []
    default_jitter = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9,
    }

    if color_jitter is not None:
        effective_jitter = {**default_jitter, **dict(color_jitter)}
        transform_list.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=effective_jitter["brightness"],
                        contrast=effective_jitter["contrast"],
                        saturation=effective_jitter["saturation"],
                        hue=effective_jitter["hue"],
                    )
                ],
                p=effective_jitter["p"],
            )
        )

    if gray_scale:
        transform_list.append(transforms.RandomGrayscale(p=0.05))

    if gau_blur:
        transform_list.append(
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05)
        )

    return transforms.Compose(transform_list) if transform_list else None


class BackgroundAugmentation:

    def __init__(
        self,
        color_jitter: Optional[dict] = None,
        gray_scale: bool = False,
        gray_scale_p: float = 0.2,
        gau_blur: bool = False,
        gau_blur_p: float = 0.35,
        blur_kernel_size: int = 9,
        blur_sigma: tuple[float, float] = (0.1, 2.0),
        solarize: bool = False,
        solarize_p: float = 0.15,
        solarize_threshold: float = 0.5,
        noise_std: float = 0.0,
        noise_p: float = 0.5,
        random_background_p: float = 0.0,
        random_background_mix: tuple[float, float] = (0.8, 1.0),
        random_background_grid_size: int = 8,
        foreground_dilate_pixels: int = 0,
    ) -> None:
        transform_list = []
        default_jitter = {
            "brightness": 0.8,
            "contrast": 0.8,
            "saturation": 0.8,
            "hue": 0.2,
            "p": 0.95,
        }
        if color_jitter is not None:
            effective_jitter = {**default_jitter, **dict(color_jitter)}
            transform_list.append(
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=effective_jitter["brightness"],
                            contrast=effective_jitter["contrast"],
                            saturation=effective_jitter["saturation"],
                            hue=effective_jitter["hue"],
                        )
                    ],
                    p=float(effective_jitter["p"]),
                )
            )
        if gray_scale:
            transform_list.append(transforms.RandomGrayscale(p=float(gray_scale_p)))
        if gau_blur:
            kernel_size = int(blur_kernel_size)
            if kernel_size < 3 or kernel_size % 2 == 0:
                raise ValueError("blur_kernel_size must be an odd integer >= 3")
            transform_list.append(
                transforms.RandomApply(
                    [
                        transforms.GaussianBlur(
                            kernel_size,
                            sigma=tuple(float(x) for x in blur_sigma),
                        )
                    ],
                    p=float(gau_blur_p),
                )
            )
        if solarize:
            transform_list.append(
                transforms.RandomSolarize(
                    threshold=float(solarize_threshold),
                    p=float(solarize_p),
                )
            )
        self.transform = transforms.Compose(transform_list) if transform_list else None
        self.noise_std = max(float(noise_std), 0.0)
        self.noise_p = float(noise_p)
        self.random_background_p = float(random_background_p)
        self.random_background_mix = tuple(
            float(x) for x in random_background_mix
        )
        self.random_background_grid_size = max(int(random_background_grid_size), 2)
        self.foreground_dilate_pixels = max(int(foreground_dilate_pixels), 0)
        if len(self.random_background_mix) != 2:
            raise ValueError("random_background_mix must contain [min, max]")
        if not 0.0 <= self.random_background_mix[0] <= self.random_background_mix[1] <= 1.0:
            raise ValueError("random_background_mix must lie within [0, 1]")

    def __bool__(self) -> bool:
        return (
            self.transform is not None
            or self.noise_std > 0.0
            or self.random_background_p > 0.0
        )

    def _random_background_like(self, image: torch.Tensor) -> torch.Tensor:
        channels, height, width = image.shape
        grid = self.random_background_grid_size
        coarse = torch.rand(
            (1, channels, grid, grid),
            dtype=image.dtype,
            device=image.device,
        )
        texture = F.interpolate(
            coarse,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
        base_color = torch.rand(
            (channels, 1, 1),
            dtype=image.dtype,
            device=image.device,
        )
        return (texture.mul(0.75) + base_color.mul(0.25)).clamp(0.0, 1.0)

    def __call__(self, images: torch.Tensor, instance_masks: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"background augmentation expects images (V,3,H,W), got {tuple(images.shape)}")
        if instance_masks.ndim == 3:
            instance_masks = instance_masks.unsqueeze(0)
        if instance_masks.ndim != 4:
            raise ValueError(
                "background augmentation expects instance_masks (K,V,H,W), "
                f"got {tuple(instance_masks.shape)}"
            )
        if tuple(instance_masks.shape[1:]) != (images.shape[0], *images.shape[-2:]):
            raise ValueError(
                "instance_masks must align with images: "
                f"images={tuple(images.shape)}, masks={tuple(instance_masks.shape)}"
            )

        foreground = instance_masks.bool().any(dim=0)
        if self.foreground_dilate_pixels > 0:
            radius = self.foreground_dilate_pixels
            foreground = F.max_pool2d(
                foreground.float().unsqueeze(1),
                kernel_size=radius * 2 + 1,
                stride=1,
                padding=radius,
            ).squeeze(1).bool()
        augmented_views = []
        for image in images:
            augmented = self.transform(image) if self.transform is not None else image
            if random.random() < self.random_background_p:
                mix_min, mix_max = self.random_background_mix
                mix = random.uniform(mix_min, mix_max)
                random_background = self._random_background_like(augmented)
                augmented = torch.lerp(augmented, random_background, mix)
            if self.noise_std > 0.0 and random.random() < self.noise_p:
                noise = torch.randn_like(augmented).mul(self.noise_std)
                augmented = (augmented + noise).clamp(0.0, 1.0)
            augmented_views.append(augmented)
        augmented_images = torch.stack(augmented_views, dim=0)
        return torch.where(foreground.unsqueeze(1), images, augmented_images)


def get_background_augmentation(config: Optional[dict]) -> Optional[BackgroundAugmentation]:
    if not config or not bool(config.get("enabled", False)):
        return None
    return BackgroundAugmentation(
        color_jitter=config.get("color_jitter", None),
        gray_scale=bool(config.get("gray_scale", False)),
        gray_scale_p=float(config.get("gray_scale_p", 0.2)),
        gau_blur=bool(config.get("gau_blur", False)),
        gau_blur_p=float(config.get("gau_blur_p", 0.35)),
        blur_kernel_size=int(config.get("blur_kernel_size", 9)),
        blur_sigma=tuple(config.get("blur_sigma", (0.1, 2.0))),
        solarize=bool(config.get("solarize", False)),
        solarize_p=float(config.get("solarize_p", 0.15)),
        solarize_threshold=float(config.get("solarize_threshold", 0.5)),
        noise_std=float(config.get("noise_std", 0.0)),
        noise_p=float(config.get("noise_p", 0.5)),
        random_background_p=float(config.get("random_background_p", 0.0)),
        random_background_mix=tuple(
            config.get("random_background_mix", (0.8, 1.0))
        ),
        random_background_grid_size=int(
            config.get("random_background_grid_size", 8)
        ),
        foreground_dilate_pixels=int(config.get("foreground_dilate_pixels", 0)),
    )
