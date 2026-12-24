import torch


class SelectedReferenceAttention:
    def __init__(self, module, *, instance, candidate, tokens_per_candidate):
        self.module = module
        self.instance = int(instance)
        self.candidate = int(candidate)
        self.tokens = int(tokens_per_candidate)
        self.offset = 0
        self.active = False
        self.q = self.k = self.bias = None
        self.handles = []

    def __enter__(self):
        self.handles = [
            self.module.register_forward_pre_hook(self._select, with_kwargs=True),
            self.module.q_proj.register_forward_hook(self._query),
            self.module.k_proj.register_forward_hook(self._key),
        ]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _select(self, module, inputs, kwargs):
        query, key = inputs[:2]
        if query.shape[1] % self.tokens:
            raise ValueError('Reference attention query count must be a whole number of candidates')
        count = query.shape[1] // self.tokens
        self.active = self.offset <= self.candidate < self.offset + count
        if self.active:
            self.start = (self.candidate - self.offset) * self.tokens
            bias = kwargs.get('attn_bias')
            if bias is not None:
                shape = (query.shape[0], module.heads, query.shape[1], key.shape[1])
                self.bias = torch.broadcast_to(bias, shape)[
                    self.instance, :, self.start:self.start + self.tokens
                ].detach().cpu()
        self.offset += count

    def _query(self, module, inputs, output):
        if self.active:
            selected = output[self.instance:self.instance + 1, self.start:self.start + self.tokens]
            self.q = self.module._split_heads(selected).detach().cpu()

    def _key(self, module, inputs, output):
        if self.active:
            self.k = self.module._split_heads(
                output[self.instance:self.instance + 1]
            ).detach().cpu()

    def weights(self):
        if self.q is None or self.k is None:
            raise RuntimeError('Selected reference candidate was not visited during validation')
        scores = self.q.float() @ self.k.float().transpose(-1, -2) / self.q.shape[-1] ** .5
        if self.bias is not None:
            scores = scores + self.bias.to(self.q.dtype).float()
        return scores.softmax(-1)[0]
