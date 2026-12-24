from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from album.model.attention_processors import CrossAttentionProcessor


class Transformer(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        layers: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                ResidualAttentionBlock(
                    n_ctx=n_ctx,
                    width=width,
                    heads=heads,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    qk_norm=qk_norm,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class QueryMemoryDecoder(nn.Module):

    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        layers: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                QueryMemoryDecoderBlock(
                    n_ctx=n_ctx,
                    width=width,
                    heads=heads,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    qk_norm=qk_norm,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(layers)
            ]
        )

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
        self_attention_bias: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        for block in self.resblocks:
            if gradient_checkpointing and self.training and torch.is_grad_enabled():
                query = checkpoint(
                    block, query, memory,
                    attention_bias=attention_bias,
                    self_attention_bias=self_attention_bias,
                    use_reentrant=False,
                )
            else:
                query = block(
                    query,
                    memory,
                    attention_bias=attention_bias,
                    self_attention_bias=self_attention_bias,
                )
        return query


class TwoWayQueryMemoryDecoder(nn.Module):

    def __init__(
        self,
        *,
        width: int,
        layers: int,
        heads: int,
        attention_downsample_rate: int = 2,
        norm_layer=nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.layers = int(layers)
        self.resblocks = nn.ModuleList(
            TwoWayQueryMemoryBlock(
                width=width,
                heads=heads,
                attention_downsample_rate=attention_downsample_rate,
                skip_first_layer_pe=(layer_index == 0),
                norm_layer=norm_layer,
            )
            for layer_index in range(layers)
        )
        self.final_token_to_memory = TwoWayAttention(
            width=width,
            heads=heads,
            downsample_rate=attention_downsample_rate,
        )
        self.final_norm = norm_layer(width, elementwise_affine=True, eps=1e-6)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_pe: torch.Tensor,
        memory_pe: torch.Tensor,
        memory_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query.shape != query_pe.shape:
            raise ValueError(
                "query and query_pe shapes must match: "
                f"query={tuple(query.shape)}, query_pe={tuple(query_pe.shape)}"
            )
        if memory.shape != memory_pe.shape:
            raise ValueError(
                "memory and memory_pe shapes must match: "
                f"memory={tuple(memory.shape)}, memory_pe={tuple(memory_pe.shape)}"
            )
        if memory_bias is not None and memory_bias.shape[-1] != memory.shape[1]:
            raise ValueError(
                "memory_bias must cover every memory token: "
                f"bias={tuple(memory_bias.shape)}, memory={tuple(memory.shape)}"
            )
        for block in self.resblocks:
            query, memory = block(
                query,
                memory,
                query_pe=query_pe,
                memory_pe=memory_pe,
                memory_bias=memory_bias,
            )
        query = query + self.final_token_to_memory(
            query + query_pe,
            memory + memory_pe,
            memory,
            attn_bias=memory_bias,
        )
        return self.final_norm(query), memory


class TwoWayQueryMemoryBlock(nn.Module):

    def __init__(
        self,
        *,
        width: int,
        heads: int,
        attention_downsample_rate: int,
        skip_first_layer_pe: bool,
        norm_layer=nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.skip_first_layer_pe = bool(skip_first_layer_pe)
        self.token_self_attn = TwoWayAttention(width=width, heads=heads)
        self.token_to_memory = TwoWayAttention(
            width=width,
            heads=heads,
            downsample_rate=attention_downsample_rate,
        )
        self.memory_to_token = TwoWayAttention(
            width=width,
            heads=heads,
            downsample_rate=attention_downsample_rate,
        )
        self.mlp = MLP(width=width)
        self.norm_self = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.norm_cross = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.norm_mlp = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.norm_memory = norm_layer(width, elementwise_affine=True, eps=1e-6)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_pe: torch.Tensor,
        memory_pe: torch.Tensor,
        memory_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.skip_first_layer_pe:
            query = self.token_self_attn(query, query, query)
        else:
            query_with_pe = query + query_pe
            query = query + self.token_self_attn(
                query_with_pe,
                query_with_pe,
                query,
            )
        query = self.norm_self(query)

        query = query + self.token_to_memory(
            query + query_pe,
            memory + memory_pe,
            memory,
            attn_bias=memory_bias,
        )
        query = self.norm_cross(query)
        query = self.norm_mlp(query + self.mlp(query))

        memory = memory + self.memory_to_token(
            memory + memory_pe,
            query + query_pe,
            query,
        )
        return query, self.norm_memory(memory)


class TwoWayAttention(nn.Module):

    def __init__(
        self,
        *,
        width: int,
        heads: int,
        downsample_rate: int = 1,
    ) -> None:
        super().__init__()
        if downsample_rate <= 0 or width % downsample_rate != 0:
            raise ValueError(
                "width must be divisible by a positive downsample_rate, "
                f"got width={width}, rate={downsample_rate}"
            )
        internal_width = width // downsample_rate
        if internal_width % heads != 0:
            raise ValueError(
                "attention width must be divisible by heads, "
                f"got internal_width={internal_width}, heads={heads}"
            )
        self.heads = int(heads)
        self.internal_width = int(internal_width)
        self.q_proj = nn.Linear(width, internal_width)
        self.k_proj = nn.Linear(width, internal_width)
        self.v_proj = nn.Linear(width, internal_width)
        self.out_proj = nn.Linear(internal_width, width)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(
            batch,
            tokens,
            self.heads,
            self.internal_width // self.heads,
        ).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        if attn_bias is not None:
            attn_bias = attn_bias.to(dtype=q.dtype)
        output = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        output = output.transpose(1, 2).reshape(
            query.shape[0],
            query.shape[1],
            self.internal_width,
        )
        return self.out_proj(output)


class QueryMemoryDecoderBlock(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.self_attn = MultiheadAttention(
            n_ctx=n_ctx,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.cross_attn = MultiheadCrossAttention(
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.ln_self = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_cross_q = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_cross_mem = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_mlp = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, drop_path_rate=drop_path_rate)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
        self_attention_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = query + self.self_attn(
            self.ln_self(query),
            attention_bias=self_attention_bias,
        )
        query = query + self.drop_path(
            self.cross_attn(
                self.ln_cross_q(query),
                self.ln_cross_mem(memory),
                attention_bias=attention_bias,
            )
        )
        query = query + self.mlp(self.ln_mlp(query))
        return query


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_data: Optional[int] = None,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        data_width: Optional[int] = None,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
    ):
        super().__init__()

        if data_width is None:
            data_width = width

        self.attn = MultiheadCrossAttention(
            n_data=n_data,
            width=width,
            heads=heads,
            data_width=data_width,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_2 = norm_layer(data_width, elementwise_affine=True, eps=1e-6)
        self.ln_3 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, expand_ratio=mlp_expand_ratio)

    def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        x = x + self.mlp(self.ln_3(x))
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.attn = MultiheadAttention(
            n_ctx=n_ctx,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, drop_path_rate=drop_path_rate)
        self.ln_2 = norm_layer(width, elementwise_affine=True, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


scaled_dot_product_attention = nn.functional.scaled_dot_product_attention


class QKVMultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_ctx: int,
        width: int | None = None,
        qk_norm: bool = False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.n_ctx = n_ctx
        if width is None:
            raise ValueError("width is required")
        head_width = width // heads
        self.q_norm = (
            norm_layer(head_width, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(head_width, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )

    def forward(
        self,
        qkv: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, n_ctx, width = qkv.shape
        attn_ch = width // self.heads // 3
        qkv = qkv.view(batch, n_ctx, self.heads, -1)
        q, k, v = torch.split(qkv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q, k, v = map(lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v))
        out = (
            scaled_dot_product_attention(q, k, v, attn_mask=attention_bias)
            .transpose(1, 2)
            .reshape(batch, n_ctx, -1)
        )
        return out


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadAttention(
            heads=heads,
            n_ctx=n_ctx,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.c_qkv(x)
        x = self.attention(x, attention_bias=attention_bias)
        x = self.drop_path(self.c_proj(x))
        return x


class MultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        n_data: Optional[int] = None,
        data_width: Optional[int] = None,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.n_data = n_data
        self.width = width
        self.heads = heads
        self.data_width = width if data_width is None else data_width
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(self.data_width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadCrossAttention(
            heads=heads,
            n_data=n_data,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )

    def forward(
        self,
        x: torch.Tensor,
        data: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.c_q(x)
        data = self.c_kv(data)
        x = self.attention(x, data, attention_bias=attention_bias)
        return self.c_proj(x)


class QKVMultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_data: Optional[int] = None,
        width: int | None = None,
        qk_norm: bool = False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.n_data = n_data
        if width is None:
            raise ValueError("width is required")
        head_width = width // heads
        self.q_norm = (
            norm_layer(head_width, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(head_width, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.attn_processor = CrossAttentionProcessor()

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, n_ctx, _ = q.shape
        batch, n_data, width = kv.shape
        attn_ch = width // self.heads // 2
        q = q.view(batch, n_ctx, self.heads, -1)
        kv = kv.view(batch, n_data, self.heads, -1)
        k, v = torch.split(kv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k, v = map(lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v))
        out = self.attn_processor(self, q, k, v, attention_bias=attention_bias)
        return out.transpose(1, 2).reshape(batch, n_ctx, -1)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    def extra_repr(self) -> str:
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"


class MLP(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        expand_ratio: int = 4,
        output_width: int | None = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.c_fc = nn.Linear(width, width * expand_ratio)
        out_width = output_width if output_width is not None else width
        self.c_proj = nn.Linear(width * expand_ratio, out_width)
        self.gelu = nn.GELU()
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop_path(self.c_proj(self.gelu(self.c_fc(x))))
