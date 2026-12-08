import itertools

from mmengine.dataset import DefaultSampler
from mmdet3d.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class ResumableDefaultSampler(DefaultSampler):
    """mmengine's ``DefaultSampler`` (same order: seed + epoch) that can drop the first indices of its next pass:
    ``ResumableIterBasedTrainLoop`` (plugin/core/loops.py) resumes with ``set_epoch`` + ``skip_samples`` instead of
    loading the batches already trained."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._skip = 0

    def skip_samples(self, num_samples):
        """Drop the first ``num_samples`` indices of the next pass (once)."""
        self._skip = int(num_samples)

    def __iter__(self):
        skip, self._skip = self._skip, 0
        return itertools.islice(super().__iter__(), skip, None)
