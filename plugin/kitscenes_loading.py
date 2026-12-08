"""KITScenes camera images (and aerial crops) through the installed kitscenes-mmdet3d: the one place the project
imports that package (``pip install kitscenes-mmdet3d``, pinned in ``requirements.txt``; docs/kitscenes.md).

The camera JPEGs are read through the kitscenes API from ``data_root`` (extracted release or zips) by
``LoadMultiViewImagesFromKITScenes`` (the package's OpenMMLab 2.x loader, ``kitscenes_mmdet3d.mmcv2``).
``img_decoder`` (the KITScenes configs' top-level variable; the code defaults to ``'cpu'``):

- ``'cpu'``: decode in the dataloader workers (OpenCV), as the file-based loaders.
- ``'dali'`` (the configs' choice) / ``'gpu'``: the workers only read the bytes; the camera transforms record their
  steps on ``DeferredJpeg`` objects with the same random draws (``record_*``, ``draw_photometric(swap=False)``:
  this family's photometric distortion has no channel swap), ``FormatBundleMap`` passes them on as
  ``DataContainer(DeferredJpegs, cpu_only=True)``, and the model's ``MapDataPreprocessor`` decodes and replays them
  on its device (``decode_deferred_batch``), normalisation included.

The torch parts (``decode_deferred_batch``, ``has_deferred_batch``, ...) are imported on first use. ``source()``
names the package version and the folder it is imported from (``python -c "import plugin.kitscenes_loading as k;
print(k.source())"``); the environment check is ``python -m kitscenes_mmdet3d.check``.
"""
import importlib
import os

import kitscenes_mmdet3d as ksm
from kitscenes_mmdet3d import (  # noqa: F401
    DeferredJpeg, DeferredJpegs, check_dataset, check_infos, deferred_decoders, draw_photometric, is_deferred,
    iter_transforms, record_normalize, record_pad, record_photometric, record_resize, register_loaders, sample_inputs)

FRAMEWORK = 'mmcv2'  # the OpenMMLab 2.x loaders (kitscenes_mmdet3d.mmcv2)
_loaders = importlib.import_module(f'{ksm.__name__}.{FRAMEWORK}')
LoadMultiViewImagesFromKITScenes = _loaders.LoadMultiViewImagesFromKITScenes
LoadAerialFromKITScenes = _loaders.LoadAerialFromKITScenes

_TORCH_NAMES = ('decode_deferred_batch', 'has_deferred_batch', 'decode_deferred_images', 'has_deferred_images')


def __getattr__(name):  # PEP 562: the torch parts of the package on first use
    if name in _TORCH_NAMES:
        return getattr(ksm, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def source():
    """The kitscenes-mmdet3d in use: version and the folder it is imported from."""
    return f'kitscenes_mmdet3d {ksm.__version__} from {os.path.dirname(os.path.abspath(ksm.__file__))}'
