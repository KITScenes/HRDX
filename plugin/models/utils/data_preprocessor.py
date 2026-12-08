from mmengine.model import BaseDataPreprocessor
from mmdet3d.registry import MODELS as MMDET3D_MODELS
import torch

from plugin.kitscenes_loading import decode_deferred_batch, has_deferred_batch
from plugin.utils.data_container import DataContainer


@MMDET3D_MODELS.register_module()
class MapDataPreprocessor(BaseDataPreprocessor):
    """Minimal data preprocessor that moves tensors to the target device.

    With deferred camera images (``img_decoder='dali'``/``'gpu'`` of ``LoadMultiViewImagesFromKITScenes``,
    plugin/kitscenes_loading.py) it also decodes them on this device and replays the transforms the workers recorded
    (resize, photometric distortion, ``Normalize3D``, pad): each ``DataContainer(DeferredJpegs)`` of the batch, those
    of the previous frames in ``all_prev_data`` included, becomes the ``(num_cams, 3, H, W)`` tensor the CPU pipeline
    gives. Batches without deferred images (``img_decoder='cpu'``, the code default) are handled as before.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def forward(self, data, training: bool = False):  # type: ignore[override]
        data = self.decode_images(data)  # first: the steps below copy lists and would drop the DeferredJpegs type
        data = self.cast_data(data)
        return self._to_device(data)

    def decode_images(self, data):
        """Decode the deferred camera images of *data* on this device (nothing to do for decoded images)."""
        if has_deferred_batch(data, containers=(DataContainer,)):
            data = decode_deferred_batch(data, self.device, containers=(DataContainer,))
        return data

    def _to_device(self, data):
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        if isinstance(data, dict):
            return {k: self._to_device(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._to_device(v) for v in data]
        if isinstance(data, tuple):
            return tuple(self._to_device(v) for v in data)
        return data
