from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import faulthandler
import logging
from time import perf_counter

import torch

_EXHAUSTED = object()


class ReferencePrefetchIterator:
    def __init__(self, loader_iter, bank, *, device, dtype, training=False, lookahead=1, layout_cache=None, direction_bank=None, layout_asset_conditioning='predicted_v1'):
        self.layout_cache=layout_cache
        self.layout_asset_conditioning=layout_asset_conditioning
        self.direction_bank=direction_bank
        self.loader_iter = loader_iter
        self.bank = bank
        self.device = torch.device(device)
        self.dtype = dtype
        self.training = training
        self.batch_key = getattr(bank, 'batch_key', 'reference_features')
        self.output_dtype = getattr(bank, 'prefetch_dtype', dtype)
        self.variant_generator = torch.Generator().manual_seed(torch.initial_seed())
        if int(lookahead) != lookahead or lookahead < 1:
            raise ValueError('Reference lookahead must be a positive integer')
        self.lookahead = int(lookahead)
        self.buffers = [None] * (self.lookahead + 1)
        self.tail_buffers = [None] * len(self.buffers)
        self.events = [None] * len(self.buffers)
        self.next_slot = self.lookahead
        self.closed = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reference-prefetch")
        self.pending = deque((slot, self.executor.submit(self._prepare, slot))
                             for slot in range(self.lookahead))

    def _prepare(self, slot):
        started = perf_counter()
        batch = next(self.loader_iter, _EXHAUSTED)
        if batch is _EXHAUSTED:
            return _EXHAUSTED, False
        sample_seconds = perf_counter() - started
        if "candidate_ids" not in batch or self.batch_key in batch:
            return batch, False
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        started = perf_counter()
        packed = getattr(self.bank, 'packed', self.batch_key == 'reference_images')
        pin_memory = self.device.type == 'cuda' and (self.training or not packed)
        timings = {}
        if packed:
            from album.model.reference_encoder import reference_image_buffer
            capacity = batch['candidate_ids'].numel() * len(self.bank.views)
            buffer_factory = getattr(self.bank, 'prefetch_buffer', reference_image_buffer)
            self.buffers[slot] = buffer_factory(
                self.buffers[slot], capacity, pin_memory=pin_memory, timings=timings,
            )
        lookup = self.bank.lookup_packed_cpu if packed else self.bank.lookup_cpu
        tail_kwargs = {}
        if hasattr(self.bank, 'tail_rgb_capacity'):
            from album.model.reference_encoder import reference_image_buffer
            self.tail_buffers[slot] = reference_image_buffer(
                self.tail_buffers[slot], self.bank.tail_rgb_capacity, pin_memory=pin_memory)
            tail_kwargs['tail_out'] = self.tail_buffers[slot]
        appearance=torch.zeros_like(batch['candidate_ids'],device='cpu',dtype=torch.bool)
        result = lookup(
            batch["candidate_ids"], out=self.buffers[slot],
            pin_memory=pin_memory,
            training=self.training,
            generator=self.variant_generator,
            **({"bank_ids": batch["bank_ids"]}
               if "bank_ids" in batch and hasattr(self.bank, 'banks') else {}),
            **({'timings': timings} if packed else {}),
            **tail_kwargs,
            **({'appearance_out':appearance} if hasattr(self.bank,'white_probability') else {}),
        )
        if packed:
            images, indices, *tail = result
            batch[self.batch_key] = images
            batch['reference_image_indices'] = indices
            if tail:
                batch['reference_tail_images'] = tail[0]
        else:
            self.buffers[slot] = result
            batch[self.batch_key] = self.buffers[slot]
        if self.layout_cache is not None:
            layout_started=perf_counter()
            selected_ids=None
            if self.training and self.layout_asset_conditioning=='gt_train_predicted_eval_v1':
                selected_ids=batch['gt_id']
            self.layout_cache.prepare(batch,appearance,selected_ids=selected_ids)
            timings['layout_reference_prepare_s']=perf_counter()-layout_started
            timings['layout_reference_assets']=len(batch['layout_references'].xyz)
        if self.direction_bank is not None:
            batch['reference_directions']=self.direction_bank.lookup_directions(batch['candidate_ids'],device='cpu',dtype=torch.float32,
                **({'bank_ids':batch['bank_ids']} if hasattr(self.direction_bank,'banks') else {}))
        batch['_input_timing'] = {
            'scene_wait_s': sample_seconds,
            'reference_prepare_s': perf_counter() - started,
            **timings,
            **({'reference_images_total': indices.numel(),
                'reference_images_unique': len(images)} if packed else {}),
        }
        return batch, True

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        try:
            slot, future = self.pending.popleft()
            while True:
                try:
                    batch, prepared = future.result(timeout=30)
                    break
                except TimeoutError:
                    if future.done():
                        raise
                    logging.warning('Reference prefetch has waited 30s; dumping thread stacks')
                    faulthandler.dump_traceback(all_threads=True)
            if batch is _EXHAUSTED:
                self._shutdown_workers()
                raise StopIteration
            if prepared:
                started = perf_counter()
                batch[self.batch_key] = batch[self.batch_key].to(
                    device=self.device, dtype=self.output_dtype, non_blocking=True, copy=True,
                )
                if 'reference_tail_images' in batch:
                    batch['reference_tail_images'] = batch['reference_tail_images'].to(
                        device=self.device, dtype=torch.float16, non_blocking=True, copy=True)
                batch['_input_timing']['reference_h2d_enqueue_s'] = perf_counter() - started
                if self.device.type == "cuda":
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(self.device))
                    self.events[slot] = event
            slot = self.next_slot
            self.pending.append((slot, self.executor.submit(self._prepare, slot)))
            self.next_slot = (slot + 1) % len(self.buffers)
            return batch
        except BaseException:
            self._shutdown_workers()
            raise

    def _shutdown_workers(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
            for event in self.events:
                if event is not None:
                    event.synchronize()
        finally:
            if self.layout_cache is not None:self.layout_cache.close()
            self.pending.clear()
            self.buffers = [None] * len(self.buffers)
            self.tail_buffers = [None] * len(self.tail_buffers)
            shutdown = getattr(self.loader_iter, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()
