import torch
from torch import nn

from .attention_blocks import QueryMemoryDecoderBlock


class CandidateDecoderBlock(QueryMemoryDecoderBlock):

    def forward(self, query, memory, attention_bias=None):
        instances, candidates, tokens, width = query.shape
        query = query.reshape(instances * candidates, tokens, width)
        query = query + self.self_attn(self.ln_self(query))
        read = self.cross_attn(
            self.ln_cross_q(query).reshape(instances, candidates * tokens, width),
            self.ln_cross_mem(memory),
            attention_bias=attention_bias,
        )
        query = query + self.drop_path(read.reshape_as(query))
        query = query + self.mlp(self.ln_mlp(query))
        return query.reshape(instances, candidates, tokens, width)


class ALBUMReferenceMatcher(nn.Module):

    def __init__(self, width, heads, tokens_per_candidate, layers):
        super().__init__()
        if min(width, heads, layers) < 1 or width % heads:
            raise ValueError('Decoder width/layers/heads must be positive and width divisible by heads')
        if tokens_per_candidate != 48:
            raise ValueError('decoder49 requires three views with 16 reference tokens each')
        self.width = int(width)
        self.tokens_per_candidate = int(tokens_per_candidate)
        self.reference_norm = nn.LayerNorm(width)
        self.match_token = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.reference_type = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.layers = nn.ModuleList(
            CandidateDecoderBlock(n_ctx=49, width=width, heads=heads)
            for _ in range(layers)
        )
        self.match_norm = nn.LayerNorm(width)
        self.score_head = nn.Linear(width, 1, bias=False)

    def forward(self, references, memory, memory_pe, query_condition, memory_bias=None,
                *, return_match_tokens=False, query_residual=None):
        if references.ndim != 4:
            raise ValueError('References must have shape (instances, candidates, 48, width)')
        instances, candidates, tokens, width = references.shape
        if candidates < 1 or tokens != self.tokens_per_candidate or width != self.width:
            raise ValueError('decoder49 requires nonempty candidates and 48 full-width reference tokens')
        if memory.ndim != 3 or memory.shape[0] != instances or memory.shape[1] < 1 or memory.shape[2] != width:
            raise ValueError('Full scene memory must have shape (instances, nonempty scene tokens, width)')
        if memory_pe is not None:
            raise ValueError('decoder49 uses full_scene_click memory without added memory PE')
        if query_condition.shape != (instances, 1, width):
            raise ValueError('Click condition must have shape (instances, 1, width)')
        if query_residual is not None and query_residual.shape != query_condition.shape:
            raise ValueError('Query residual must align with the click condition')
        if memory_bias is not None and (memory_bias.ndim != 4 or
                memory_bias.shape[0] not in (1, instances) or memory_bias.shape[-2:] != (1, memory.shape[1])):
            raise ValueError('Scene attention bias must broadcast over all candidate queries')

        condition = query_condition if query_residual is None else query_condition + query_residual
        match = self.match_token.expand(instances, candidates, 1, width)
        reference = self.reference_norm(references) + self.reference_type
        sequence = torch.cat((match, reference), dim=2) + condition[:, None]
        for layer in self.layers:
            sequence = layer(sequence, memory, attention_bias=memory_bias)
        summary = self.match_norm(sequence[:, :, 0])
        with torch.autocast(device_type=summary.device.type, enabled=False):
            logits = self.score_head(summary.float()).squeeze(-1)
        return (logits, summary) if return_match_tokens else logits
