"""An iteration-based train loop that resumes without loading the batches already trained.

mmengine's ``IterBasedTrainLoop`` resumes by drawing the first ``iter`` batches through the whole dataloader
(images decoded, pipelines run): hours for a long run. This loop instead moves the index stream to the resumed
iteration, the sampler state only, and then starts the dataloader from there, so the batches after the resume are
exactly those of an uninterrupted run. Two sampler kinds are supported:

- a sampler with ``skip_samples(num_samples)`` and ``set_epoch`` (``ResumableDefaultSampler``, the train sampler of
  the config conversion) under the dataloader's own batch sampler: the epochs before are skipped by ``set_epoch``,
  the batches of the current epoch by dropping their indices;
- a batch sampler with ``skip_batches(num_batches, seed)`` (as StreamMapNet's streaming batch sampler).

With any other sampler the loop falls back to mmengine's behaviour (draw the batches). The sampler's seed is the
runner's seed after resuming (mmengine restores the checkpoint's seed only after the dataloader is built).
Augmentation randomness (numpy / torch RNG of the pipelines and the model) is not restored, as with mmengine's loop.
"""
import logging

from mmengine.logging import print_log
from mmengine.runner.base_loop import BaseLoop
from mmengine.runner.loops import IterBasedTrainLoop, _InfiniteDataloaderIterator
from mmengine.runner.utils import calc_dynamic_intervals

from mmdet3d.registry import LOOPS


class _LazyInfiniteDataloaderIterator(_InfiniteDataloaderIterator):
    """Starts the dataloader at the first batch: with workers, ``iter(dataloader)`` starts loading (prefetching)
    at once, before a resume could move the sampler."""

    def __init__(self, dataloader):
        self._dataloader = dataloader
        self._iterator = None
        self._epoch = 0

    def __next__(self):
        if self._iterator is None:
            self._iterator = iter(self._dataloader)
        return super().__next__()


@LOOPS.register_module()
class ResumableIterBasedTrainLoop(IterBasedTrainLoop):

    def __init__(self, runner, dataloader, max_iters, val_begin=1, val_interval=1000, dynamic_intervals=None):
        """``IterBasedTrainLoop.__init__`` (mmengine 0.10) with the dataloader iterator started lazily."""
        BaseLoop.__init__(self, runner, dataloader)
        self._max_iters = int(max_iters)
        assert self._max_iters == max_iters, f'`max_iters` should be a integer number, but get {max_iters}'
        self._max_epochs = 1  # for compatibility with EpochBasedTrainLoop
        self._epoch = 0
        self._iter = 0
        self.val_begin = val_begin
        self.val_interval = val_interval
        self.stop_training = False  # updated by EarlyStoppingHook
        if hasattr(self.dataloader.dataset, 'metainfo'):
            self.runner.visualizer.dataset_meta = self.dataloader.dataset.metainfo
        else:
            print_log(f'Dataset {self.dataloader.dataset.__class__.__name__} has no metainfo. ``dataset_meta`` in '
                      'visualizer will be None.', logger='current', level=logging.WARNING)
        self.dataloader_iterator = _LazyInfiniteDataloaderIterator(self.dataloader)
        self.dynamic_milestones, self.dynamic_intervals = calc_dynamic_intervals(
            self.val_interval, dynamic_intervals)

    def run(self):
        """mmengine's ``IterBasedTrainLoop.run`` with the fast-forward instead of drawing the trained batches."""
        self.runner.call_hook('before_train')
        self.runner.call_hook('before_train_epoch')
        if self._iter > 0 and not self.fast_forward(self._iter):
            print_log(f'Advance dataloader {self._iter} steps to skip data that has already been trained',
                      logger='current', level=logging.WARNING)
            for _ in range(self._iter):
                next(self.dataloader_iterator)
        while self._iter < self._max_iters and not self.stop_training:
            self.runner.model.train()
            data_batch = next(self.dataloader_iterator)
            self.run_iter(data_batch)
            self._decide_current_val_interval()
            if (self.runner.val_loop is not None and self._iter >= self.val_begin
                    and (self._iter % self.val_interval == 0 or self._iter == self._max_iters)):
                self.runner.val_loop.run()
        self.runner.call_hook('after_train_epoch')
        self.runner.call_hook('after_train')
        return self.runner.model

    def fast_forward(self, num_batches):
        """Move the dataloader's index stream past ``num_batches`` batches without loading them; False if its
        sampler does not support it."""
        dataloader = self.dataloader
        batch_sampler = getattr(dataloader, 'batch_sampler', None)
        sampler = getattr(dataloader, 'sampler', None)
        seed = self.runner.seed
        if hasattr(batch_sampler, 'skip_batches'):
            batch_sampler.skip_batches(num_batches, seed=seed)
            epoch = 0
        elif hasattr(sampler, 'skip_samples') and getattr(batch_sampler, 'batch_size', None):
            if hasattr(sampler, 'seed'):
                sampler.seed = seed
            # the dataloader's batches per epoch; _InfiniteDataloaderIterator restarts it with set_epoch(epoch + 1)
            epoch, offset = divmod(num_batches, len(dataloader))
            sampler.set_epoch(epoch)
            sampler.skip_samples(offset * batch_sampler.batch_size)
        else:
            return False
        self.dataloader_iterator = _LazyInfiniteDataloaderIterator(dataloader)
        self.dataloader_iterator._epoch = epoch
        print_log(f'Resumed the sampler at iteration {num_batches} (epoch {epoch}) without loading the trained '
                  'batches', logger='current', level=logging.INFO)
        return True
