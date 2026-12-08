"""KITScenes info files of kitscenes-map-converter: what the configs, the dataset and the evaluation read from them.

- :func:`infos_num_samples`, :func:`check_train_schedule`: the number of samples of an info file
  (``metadata.num_samples``, else ``len(samples)``); ``tools/train.py`` checks that the schedule a KITScenes config
  computed when it was read (the same count, read there with the standard library) belongs to the train infos.
- :func:`labels_key`: the identity of the labels of an info file: ``metadata.labels_id`` of the conversion (it
  changes whenever the labels or frames could change). The evaluation GT is keyed on it, so a new conversion is
  never evaluated against the GT of an earlier one.
- :func:`has_labels`: ``False`` for the converter's label-free test infos (``metadata.has_labels``).
- :func:`eval_tokens`: the scored frames of an info file (``metadata.eval_tokens``, the converter's ``eval_frames``
  rule: by default per scene every 4th frame index; the paper recipe every 4th sample of the val list), the same
  set for every model; the evaluation and the submissions use them, ``metadata.frames_id`` names them.
- :func:`check_label_recipe`: the configs' ``label_recipe`` (``'default'`` or ``'paper-v2.0.0'``) against the infos'.
- :func:`register_kitscenes_loaders`, :func:`check_kitscenes_dataset`: kitscenes-mmdet3d's ``register_loaders`` and
  ``check_dataset`` (images, decoders, aerial crops, ``check_infos``) as the KITScenes datasets call them.
- :func:`map_submission`: a kitscenes-map-eval submission (``kitscenes-map-eval/map-pred``) from the predictions.

Standard library and numpy only.
"""
import functools
import os
import pickle

SUBMISSION_FORMAT = 'kitscenes-map-eval/map-pred'
SUBMISSION_VERSION = 1


def _stat(path):
    st = os.stat(path)
    return os.path.abspath(path), st.st_size, st.st_mtime_ns


@functools.lru_cache(maxsize=16)
def _summary(path, size, mtime_ns):  # size / mtime_ns: a new file at the same path is read again
    with open(path, 'rb') as f:
        infos = pickle.load(f)
    if isinstance(infos, dict):
        samples, metadata = infos.get('samples', infos.get('infos', [])), dict(infos.get('metadata') or {})
    else:
        samples, metadata = infos, {}
    n = len(samples)
    if metadata.get('num_samples') is not None and int(metadata['num_samples']) != n:
        raise ValueError(f'{path}: metadata.num_samples = {metadata["num_samples"]} but the file holds {n} samples '
                         f'(a damaged or hand-edited info file; convert again)')
    return n, metadata


def infos_metadata(path):
    """``metadata`` of an info file (empty dict for files without it)."""
    return dict(_summary(*_stat(path))[1])


def infos_num_samples(path, missing_ok=True):
    """Number of samples of the info file at *path*; ``None`` if it does not exist and *missing_ok* (a config read
    for something other than training; ``tools/train.py`` refuses a schedule computed without the train infos)."""
    if not os.path.exists(path):
        if missing_ok:
            print(f'[kitscenes] {path} does not exist: the schedule cannot be computed from the train infos '
                  f'(training refuses to start; set ann_root in the config)')
            return None
        raise FileNotFoundError(path)
    return _summary(*_stat(path))[0]


def labels_key(path, metadata=None):
    """Identity of the labels of an info file: ``labels_id:<id>`` of its conversion (kitscenes-map-converter writes
    ``metadata.labels_id`` into every info file)."""
    if metadata is None:
        metadata = infos_metadata(path)
    if not metadata.get('labels_id'):
        raise ValueError(f'{path}: no metadata.labels_id; convert with kitscenes-map-converter')
    return f'labels_id:{metadata["labels_id"]}'


def has_labels(metadata):
    """``False`` for label-free infos (the converter's test splits: ``metadata.has_labels = False``)."""
    return bool(metadata.get('has_labels', True))


LABEL_RECIPES = ('default', 'paper-v2.0.0')


def register_kitscenes_loaders(registry):
    """Register kitscenes-mmdet3d's loaders (``LoadMultiViewImagesFromKITScenes``, ``LoadAerialFromKITScenes``) of the
    project's framework (``plugin.kitscenes_loading.FRAMEWORK``) in *registry*."""
    from plugin.kitscenes_loading import FRAMEWORK, register_loaders
    return register_loaders(registry, framework=FRAMEWORK)


def check_kitscenes_dataset(data_root, samples, pipeline, ann_file, metadata, cat2id, roi_size):
    """kitscenes-mmdet3d's start-up checks of a dataset (``check_dataset``, main process): the pipeline can be replayed
    after deferred decoding, the first sample's images are readable and of the stored size, no camera needs an image
    correction, the deferred decoders are installed, the aerial crops if the pipeline loads them, and the infos fit
    the config (``check_infos``: format, the config's classes among the file's, ROI, the ring cameras, the road
    frame). The label recipe is checked by :func:`check_label_recipe`. Returns ``dict(decoders, aerial)``."""
    from plugin.kitscenes_loading import check_dataset
    file_classes = list(metadata.get('classes') or [])
    # the config's classes in the file's order (check_infos compares the order; the ports map classes by name)
    classes = sorted(cat2id, key=lambda c: file_classes.index(c) if c in file_classes else len(file_classes))
    return check_dataset(data_root, samples, pipeline, what=ann_file, metadata=metadata, classes=classes,
                         roi=tuple(roi_size), ego_frame='road')


def check_label_recipe(wanted, metadata, ann_file):
    """Refuse infos converted with another label recipe than the config's ``label_recipe`` (None: no check)."""
    if wanted is None:
        return
    if wanted not in LABEL_RECIPES:
        raise ValueError(f'label_recipe {wanted!r}: expected one of {LABEL_RECIPES}')
    got = metadata.get('label_recipe')
    if got is None:
        raise ValueError(f'{ann_file}: no metadata.label_recipe; convert with kitscenes-map-converter')
    if got != wanted:
        raise ValueError(f'{ann_file}: converted with the label recipe {got!r}, the config asks for {wanted!r}: convert '
                         f'with kitscenes-map-converter --labels {wanted} into the folder of that recipe, or set '
                         f'label_recipe = {got!r} in the config (docs/kitscenes.md, "Reproducing the paper")')


def eval_tokens(metadata, ann_file, tokens=None):
    """The scored tokens of an info file, in order (``metadata.eval_tokens``). *tokens*: the tokens the dataset holds;
    every scored token must be among them (predictions are made on the dataset's samples)."""
    scored = metadata.get('eval_tokens')
    if scored is None:
        raise ValueError(f'{ann_file}: no metadata.eval_tokens (the scored frames, the same for every model): '
                         f'convert with kitscenes-map-converter')
    scored = list(scored)
    if tokens is not None:
        have = set(tokens)
        missing = [t for t in scored if t not in have]
        if missing:
            raise ValueError(f'{ann_file}: {len(missing)} of the {len(scored)} scored frames (metadata.eval_tokens, '
                             f'e.g. {missing[0]}) are not samples of these infos: the model cannot predict them')
    return scored


def check_train_schedule(num_train_samples, ann_file):
    """``tools/train.py``: the schedule the config computed from ``num_train_samples`` must belong to the train
    infos it trains on (a config computes its schedule when it is read; ``--cfg-options data.train.ann_file=...``
    or a child config cannot change it)."""
    if num_train_samples is None:
        raise ValueError(f'the config computed its schedule without the train infos (not found when it was read); '
                         f'set ann_root in the config to the converter output with {os.path.basename(ann_file)}')
    n = infos_num_samples(ann_file, missing_ok=False)
    if n != num_train_samples:
        raise ValueError(f'the config computed its schedule for {num_train_samples} train samples, but '
                         f'{ann_file} holds {n}: set ann_root in the config (the schedule is computed when the '
                         f'config is read, --cfg-options data.train.ann_file=... does not change it)')


def map_submission(results, id2cat, metadata, roi_size, producer, extra_meta=None):
    """A kitscenes-map-eval submission (``kitscenes-map-eval/map-pred``, version 1). The caller passes the results of
    the scored frames (:func:`eval_tokens`); their order is kept.

    Args:
        results (dict): ``token -> {'vectors': [(N, 2|3) metres, ego frame], 'scores': [...], 'labels': [...]}``
            and optionally ``'track_ids'`` (one per vector: kitscenes-map-eval's C-mAP reads them as ``track``).
        id2cat (dict): label -> class name (the infos' class names, as the converter's eval GT).
        metadata (dict): the infos' ``metadata`` (``ego_frame``, ``labels_id``, ``label_recipe``, ``split``, ...).
        roi_size (tuple): (x, y) size of the box around the ego origin.
        producer (str): the model / repository.

    Returns:
        dict: the JSON document (numpy-free).
    """
    import numpy as np

    samples = {}
    for token, pred in results.items():
        per_class = {name: [] for name in id2cat.values()}
        tracks = pred.get('track_ids')
        for i, (vec, score, label) in enumerate(zip(pred['vectors'], pred['scores'], pred['labels'])):
            pts = np.asarray(vec, dtype=np.float64)
            if pts.ndim != 2 or len(pts) < 2 or not np.isfinite(pts).all():
                continue
            inst = {'points': pts.round(4).tolist(), 'score': float(score)}
            if tracks is not None:
                inst['track'] = int(tracks[i])
            per_class[id2cat[int(label)]].append(inst)
        samples[str(token)] = per_class
    x, y = float(roi_size[0]), float(roi_size[1])
    dims = max((len(inst['points'][0]) for per in samples.values() for insts in per.values() for inst in insts),
               default=2)
    meta = {
        'ego_frame': metadata.get('ego_frame', 'road'),
        'dims': dims,  # kitscenes-map-eval --dims 2 for 2D points
        'classes': list(id2cat.values()),
        'roi': [-x / 2, -y / 2, x / 2, y / 2],
        'labels_id': metadata.get('labels_id'),
        'label_recipe': metadata.get('label_recipe'),
        'frames_id': metadata.get('frames_id'),
        'eval_frames': metadata.get('eval_frames'),
        'split': metadata.get('split'),
        'has_labels': has_labels(metadata),
        'producer': producer,
    }
    meta.update(extra_meta or {})
    return {'format': SUBMISSION_FORMAT, 'version': SUBMISSION_VERSION, 'meta': meta, 'samples': samples}
