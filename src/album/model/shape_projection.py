from __future__ import annotations

from collections.abc import Mapping
import numpy as np
import torch
import torch.nn as nn

from album.model.attention_blocks import Transformer


def orthographic_depth_to_xyz(depth: torch.Tensor) -> torch.Tensor:
    if depth.ndim != 4 or depth.shape[1] != 3:
        raise ValueError(f"depth must have shape (N,3,H,W), got {tuple(depth.shape)}")
    height, width = depth.shape[-2:]
    rows = torch.arange(height, device=depth.device, dtype=depth.dtype)
    cols = torch.arange(width, device=depth.device, dtype=depth.dtype)
    v = (rows[:, None] + 0.5) / float(height) - 0.5
    u = (cols[None, :] + 0.5) / float(width) - 0.5
    u = u.expand(depth.shape[0], height, width)
    v = v.expand(depth.shape[0], height, width)
    xyz = torch.stack(
        (
            torch.stack((u, depth[:, 0], -v), dim=1),
            torch.stack((u, v, -depth[:, 1]), dim=1),
            torch.stack((-depth[:, 2], -u, -v), dim=1),
        ),
        dim=1,
    )
    return torch.where(torch.isfinite(depth).unsqueeze(2), xyz, torch.zeros_like(xyz))


class ProjectionConditioningMixin:

    def _init_projection_conditioning(
        self,
        *,
        n_codes: int,
        layer_dim: int,
        n_heads: int,
        projection_path: str | None,
        projection_res: int,
        projection_patch: int,
        projection_encoder_layers: int,
    ) -> None:
        if getattr(self,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
            from .canonical_layout import ALBUMCanonicalGeometryViT
            if not self.layout_projection_enabled:raise ValueError('Canonical layout requires geometry queries')
            self.layout_shape_projection_res=int(projection_res)
            self.layout_shape_projection_patch=int(projection_patch)
            self.proj_canonical_vit=ALBUMCanonicalGeometryViT(layer_dim,n_heads,int(projection_res),int(projection_patch),int(projection_encoder_layers))
            return
        if not getattr(self, 'layout_projection_enabled', True):
            self.layout_shape_projection_res = int(projection_res)
            self.layout_shape_projection_patch = int(projection_patch)
            self._orbit_projection_banks = self._orthographic_orbit_banks = None
            self._projection_libraries = None
            self._projection_bank_count = n_codes
            self._orbit_projection_mixed = False
            self._proj_depth_mm = self._proj_rgb_mm = None
            self._proj_depth_path = self._proj_rgb_path = None
            self._init_projection_layers(projection_res, projection_patch, layer_dim,
                                         n_heads, projection_encoder_layers)
            for name, parameter in self.named_parameters():
                if name.startswith('proj_'):
                    parameter.requires_grad_(False)
            return
        projection_paths = (
            {str(k): v for k, v in projection_path.items()}
            if isinstance(projection_path, Mapping) else None
        )
        if projection_paths:
            projection_path = next(iter(projection_paths.values()))
        if not projection_path or not str(projection_path).endswith(".meta.pt"):
            raise ValueError("The review model requires a projection-depth .meta.pt bank")

        res = int(projection_res)
        patch = int(projection_patch)
        if res <= 0 or patch <= 0 or res % patch != 0:
            raise ValueError(
                f"projection resolution must be a positive multiple of patch size; "
                f"got {res}/{patch}"
            )

        metadata = torch.load(
            str(projection_path),
            map_location="cpu",
            weights_only=False,
        )
        self._orbit_projection_banks = None
        self._orthographic_orbit_banks = None
        self._orbit_projection_mixed = bool(projection_paths)
        if metadata.get('schema_version') == 'orthographic_orbit_depth_rgb_v1':
            from .orthographic_orbit import load_orthographic_orbit_libraries
            self._orthographic_orbit_banks = load_orthographic_orbit_libraries(
                projection_paths or {'0': projection_path}, res, n_codes)
            metadata = dict(metadata, schema_version='proj_depth_rgb_v3_mesh_raster',
                            depth_shape=(n_codes, 3, res, res), rgb_shape=(n_codes, 3, 3, res, res))
        if metadata.get("schema_version") == "perspective_rgb_nocs_ray_v1":
            from .orbit_projection import load_orbit_libraries
            self._orbit_projection_banks = load_orbit_libraries(
                projection_paths or {"0": projection_path}, res, n_codes)
            metadata = dict(metadata, schema_version="proj_depth_rgb_v3_mesh_raster",
                            depth_shape=(n_codes, 3, res, res), depth_npy=None)
        if metadata.get("schema_version") != "proj_depth_rgb_v3_mesh_raster":
            raise ValueError(
                f"Unsupported projection bank schema: {metadata.get('schema_version')!r}"
            )
        depth_shape = tuple(metadata["depth_shape"])
        expected_depth = (n_codes, 3, res, res)
        if depth_shape != expected_depth:
            raise ValueError(
                f"projection depth shape {depth_shape} does not match {expected_depth}"
            )
        rgb_shape = tuple(metadata["rgb_shape"])
        expected_rgb = (n_codes, 3, 3, res, res)
        if rgb_shape != expected_rgb:
            raise ValueError(f"projection RGB shape {rgb_shape} does not match {expected_rgb}")

        self.layout_shape_projection_res = res
        self.layout_shape_projection_patch = patch
        self._proj_depth_path = str(metadata["depth_npy"])
        self._proj_rgb_path = str(metadata["rgb_npy"])
        self._proj_depth_mm = None
        self._proj_rgb_mm = None
        self._projection_bank_count = n_codes
        self._projection_libraries = None
        if projection_paths and self._orbit_projection_banks is None and self._orthographic_orbit_banks is None:
            self._projection_libraries = {}
            for key, path in projection_paths.items():
                meta = torch.load(str(path), map_location="cpu", weights_only=False)
                count = int(meta["depth_shape"][0])
                if (meta.get("schema_version") != "proj_depth_rgb_v3_mesh_raster"
                        or tuple(meta["depth_shape"]) != (count, 3, res, res)
                        or tuple(meta["rgb_shape"]) != (count, 3, 3, res, res)):
                    raise ValueError(f"Incompatible projection library {key}")
                self._projection_libraries[key] = {
                    "count": count, "depth_path": str(meta["depth_npy"]),
                    "rgb_path": str(meta["rgb_npy"]), "depth": None, "rgb": None,
                }

        self._init_projection_layers(res, patch, layer_dim, n_heads, projection_encoder_layers)

    def _init_projection_layers(self, res, patch, layer_dim, n_heads, projection_encoder_layers):
        res, patch = int(res), int(patch)
        if res <= 0 or patch <= 0 or res % patch:
            raise ValueError(f'Invalid projection resolution/patch size: {res}/{patch}')
        grid_tokens = (res // patch) ** 2
        self.proj_patchify = nn.Conv2d(
            9,
            layer_dim,
            kernel_size=patch,
            stride=patch,
            bias=True,
        )
        self.proj_pos_embed = nn.Parameter(torch.zeros(1, 1, grid_tokens, layer_dim))
        self.proj_norm = nn.LayerNorm(layer_dim)
        self.proj_type_embed = nn.Parameter(torch.zeros(1, 1, layer_dim))

        self.proj_encoder = None
        if projection_encoder_layers > 0:
            self.proj_encoder = Transformer(
                n_ctx=3 * grid_tokens,
                width=layer_dim,
                layers=int(projection_encoder_layers),
                heads=n_heads,
            )

    def _load_orthographic_images(
        self,
        code_id: torch.Tensor,
        batch_size: int,
        n_instances: int,
        device: torch.device,
        dtype: torch.dtype,
        bank_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids = code_id.detach().long().reshape(batch_size * n_instances).cpu()
        libraries = getattr(self, "_projection_libraries", None)
        if libraries is not None:
            from .bank_routing import bank_groups
            groups = list(bank_groups(bank_ids, batch_size, libraries))
        elif bank_ids is not None:
            raise ValueError("bank_ids supplied to a single projection library")
        elif getattr(self, "reference_candidates", None) is not None:
            if ((ids < 0) | (ids >= self._projection_bank_count)).any():
                raise ValueError("Selected dynamic asset has no layout projection")
        else:
            ids = ids.clamp(0, self.n_codes - 1)

        with torch.no_grad():
            if libraries is None:
                if self._proj_depth_mm is None:
                    self._proj_depth_mm = np.load(self._proj_depth_path, mmap_mode="r")
                if self._proj_rgb_mm is None:
                    self._proj_rgb_mm = np.load(self._proj_rgb_path, mmap_mode="r")
                raw_depth = np.ascontiguousarray(self._proj_depth_mm[ids.numpy()])
                raw_rgb = np.ascontiguousarray(self._proj_rgb_mm[ids.numpy()])
            else:
                res = self.layout_shape_projection_res
                raw_depth = np.empty((len(ids), 3, res, res), dtype=np.float32)
                raw_rgb = np.empty((len(ids), 3, 3, res, res), dtype=np.uint8)
                for key, rows in groups:
                    bank = libraries[key]
                    positions = (rows[:, None] * n_instances + torch.arange(n_instances)).flatten()
                    local_ids = ids[positions]
                    if ((local_ids < 0) | (local_ids >= bank["count"])).any():
                        raise ValueError(f"Selected asset outside projection library {key}")
                    if bank["depth"] is None:
                        bank["depth"] = np.load(bank["depth_path"], mmap_mode="r")
                        bank["rgb"] = np.load(bank["rgb_path"], mmap_mode="r")
                    raw_depth[positions.numpy()] = bank["depth"][local_ids.numpy()]
                    raw_rgb[positions.numpy()] = bank["rgb"][local_ids.numpy()]
            depth = torch.from_numpy(raw_depth).to(device, non_blocking=True)
            rgb = torch.from_numpy(raw_rgb).to(device, non_blocking=True).float().div_(255.0)
            xyz = orthographic_depth_to_xyz(depth)
            images = torch.cat([xyz, rgb], dim=2)

            directions = images.new_tensor(((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)))
            raymap = directions.view(1, 3, 3, 1, 1).expand(
                images.shape[0],
                -1,
                -1,
                self.layout_shape_projection_res,
                self.layout_shape_projection_res,
            )
            images = torch.cat([images, raymap], dim=2)

        return images

    def _build_proj_tokens(
        self, code_id: torch.Tensor, batch_size: int, n_instances: int,
        device: torch.device, dtype: torch.dtype, bank_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(self, 'layout_projection_enabled', True):
            raise RuntimeError('Layout projection encoding is disabled in this ablation')
        if getattr(self, '_orthographic_orbit_banks', None) is not None or getattr(self, "_orbit_projection_banks", None) is not None:
            raise ValueError("Legacy orbit projection banks are not supported")
        else:
            images = self._load_orthographic_images(code_id, batch_size, n_instances,
                                                    device, dtype, bank_ids)

        res = self.layout_shape_projection_res
        grid = res // self.layout_shape_projection_patch
        tokens = self.proj_patchify(
            images.reshape(batch_size * n_instances * 3, 9, res, res).to(dtype)
        )
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens.reshape(batch_size * n_instances, 3, grid * grid, -1)
        tokens = tokens + self.proj_pos_embed.to(dtype)
        tokens = tokens.reshape(batch_size * n_instances, 3 * grid * grid, -1)
        if self.proj_encoder is not None:
            tokens = self.proj_encoder(tokens)
        tokens = self.proj_norm(tokens)
        return tokens + self.proj_type_embed.to(dtype=dtype)
