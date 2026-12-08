import logging
import os.path as osp
import pickle

import numpy as np
from mmdet3d.registry import DATASETS, TRANSFORMS
from mmengine.fileio import dump, load
from mmengine.logging import print_log
from shapely.geometry import LineString

from plugin.kitscenes_infos import (check_kitscenes_dataset, check_label_recipe, eval_tokens, has_labels, labels_key,
                                    map_submission, register_kitscenes_loaders)
from plugin.kitscenes_loading import iter_transforms, sample_inputs

from .argo_dataset import AV2Dataset

register_kitscenes_loaders(TRANSFORMS)  # kitscenes-mmdet3d's camera and aerial loaders (kitscenes_mmdet3d.mmcv2)

SUBMISSION_FILE = 'submission_kitscenes.json'
SUBMISSION_TRACKS_FILE = 'submission_kitscenes_tracks.json'
SENSOR_LOADERS = ('LoadMultiViewImagesFromKITScenes', 'LoadAerialFromKITScenes')


@DATASETS.register_module()
class KITScenesDataset(AV2Dataset):
    """KITScenes from kitscenes-map-converter's StreamMapNet infos (``kitscenes_stream_infos_<split>.pkl``) and GT
    tracks (``..._gt_tracks.pkl`` next to them, read with ``matching=True``).

    The GT is the infos' ``annotation`` (road frame, already cropped to the ROI; no AV2 maps), the images are read
    through the kitscenes API (``LoadMultiViewImagesFromKITScenes``; kitscenes-mmdet3d, installed, see
    plugin/kitscenes_loading.py). The infos hold every ``--stream-interval``-th frame of a scene and the tracks index
    into exactly these samples: keep ``interval=1``.

    ``img_decoder`` of the loader (the configs' top-level variable): ``'cpu'`` decodes in the workers, ``'dali'``
    on the GPU in the model's ``MapDataPreprocessor``.

    Start-up checks (at construction, not in a worker or hours into a run): a pipeline with a transform that cannot be
    replayed after deferred decoding and a decoder that is not installed (DALI) are refused, the first sample's
    images must be readable; a training dataset needs GT in every sample (``MapTracker.batch_data`` asserts it in
    every batch, history frames included: convert with the converter's default, frames without GT left out) and
    refuses label-free test infos (``metadata.has_labels = False``), which are for inference and a submission only;
    the GT tracks are checked against the samples (:meth:`load_gt_tracks`).

    ``format_results`` writes ``submission_vector.json`` (with the infos' ``labels_key``, checked by the evaluation)
    and two kitscenes-map-eval submissions: ``submission_kitscenes.json`` (every prediction, as the mAP here)
    and ``submission_kitscenes_tracks.json`` (the tracked instances with their track ids, ``track``: what
    MapTracker's C-mAP evaluates, ``pos_predictions.pkl``).

    Aerial crops (the aerial configs, docs/kitscenes.md): ``LoadAerialFromKITScenes`` in the pipeline reads the
    frame's ego-aligned crop through the API (``aerial_ref`` of the sample), for the previous frames of a multi-frame
    sample too (the pipeline runs per frame). The dataset reports at construction how many samples get a crop (every
    split with map labels has crops; a frame without one: ``aerial_img`` None, ``aerial_img_missing`` True with
    ``missing='none'``).

    Args:
        data_root (str): KITScenes release root (``data/<split>/<scene>``, extracted or zips).
        **kwargs: see :class:`BaseMapDataset`.
    """

    def __init__(self, data_root, label_recipe=None, **kwargs):
        self.data_root = data_root
        self.label_recipe = label_recipe  # the config's; infos of another recipe are refused (None: no check)
        test_mode = kwargs.get('test_mode', False)
        loads_sensors = any((t.get('type') if isinstance(t, dict) else type(t).__name__) in SENSOR_LOADERS
                            for t in iter_transforms(kwargs.get('pipeline') or []))
        # a training dataset (not the GT-only eval / match pipelines): checked in load_annotations, before the GT
        # tracks are read
        self._training = loads_sensors and not test_mode
        self._loads_sensors = loads_sensors
        super().__init__(**kwargs)
        self._check_start_up(test_mode)
        self.aerial_coverage = check_kitscenes_dataset(data_root, self.samples, self.pipeline, self.ann_file,
                                                       self.metadata, self.cat2id, self.roi_size)['aerial']
        if self.aerial_coverage is not None:
            cov = self.aerial_coverage
            msg = (f'aerial crops: {cov["present"]} of {len(self.samples)} samples of {self.ann_file}; without: '
                   f'{cov["missing_by_reason"] or 0} (missing={cov["missing_policy"]!r})')
            print_log(msg, logger='current', level=logging.WARNING if cov['missing'] else logging.INFO)

    def _check_training_samples(self):
        if self._training:
            if not self.has_labels:
                raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels = False, a test split): '
                                 f'for inference and a submission only (tools/test.py --format-only), not training')
            empty = [s['token'] for s in self.samples if not any(len(v) for v in (s.get('annotation') or {}).values())]
            if empty:
                raise ValueError(
                    f'{self.ann_file}: {len(empty)} of {len(self.samples)} samples have no GT element (e.g. '
                    f'{empty[0]}); MapTracker trains only on samples with GT: convert the infos with '
                    f'kitscenes-map-converter\'s default (frames without GT left out; not --keep-empty), '
                    f'docs/kitscenes.md')

    def _check_start_up(self, test_mode):
        if self._loads_sensors and test_mode and self.has_labels and self.metadata.get('drop_empty') is False:
            print(f'[kitscenes] {self.ann_file}: converted with the frames without GT (--keep-empty); the other '
                  f'models evaluate on val without them (the converter\'s default)')

    def load_annotations(self, ann_file):
        ann = load(ann_file)
        self.metadata = dict(ann.get('metadata') or {})
        self.has_labels = has_labels(self.metadata)
        self.labels_key = labels_key(ann_file, self.metadata)
        check_label_recipe(self.label_recipe, self.metadata, ann_file)
        tracks_cat2id = self.metadata.get('cat2id', {})  # the labels of the GT tracks
        if any(tracks_cat2id.get(name, label) != label for name, label in self.cat2id.items()):
            raise ValueError(f'cat2id {self.cat2id} differs from the labels of the GT tracks {tracks_cat2id}')
        self.id2map = {}  # the AV2 map extractor stays empty
        self.samples = ann['samples'][::self.interval]
        print(f'collected {len(self.samples)} samples from {ann_file} ({self.labels_key}'
              f'{"" if self.has_labels else ", no labels"})')
        self._check_training_samples()

    def load_matching(self, matching_file):
        """The GT tracks for multi-frame training (``matching=True``), checked against the samples."""
        self.matching_meta = self.load_gt_tracks(matching_file)
        print(f'loaded matching meta for {len(self.matching_meta)} scenes')

    def load_gt_tracks(self, tracks_file=None):
        """The GT tracks (default ``ann_file[:-4] + '_gt_tracks.pkl'``), checked against the samples of this dataset
        (as the mmcv-1.x MapTracker port): per scene, ``sample_ids`` are the dataset indices of its samples in order,
        and the IDs of each frame cover its GT elements in the order of ``annotation`` (the local index VectorizeMap
        keeps) and equal the infos' ``annotation_track_ids``. Used for training and by
        ``tools/tracking/calculate_cmap.py`` (C-mAP), so both see the tracks of exactly the samples evaluated.

        Returns:
            ``{scene_name: {"sample_ids": [...], "instance_ids": [{label: {local index: track id}}]}}``.
        """
        tracks_file = tracks_file or self.ann_file[:-4] + '_gt_tracks.pkl'
        with open(tracks_file, 'rb') as f:
            tracks = pickle.load(f)
        by_scene = {}
        for idx, sample in enumerate(self.samples):
            by_scene.setdefault(sample['scene_name'], []).append(idx)
        if set(tracks) != set(by_scene):
            raise ValueError(f'{tracks_file}: scenes differ from {self.ann_file} (tracks of other infos?)')
        for scene, info in tracks.items():
            if list(info['sample_ids']) != by_scene[scene] or len(info['instance_ids']) != len(by_scene[scene]):
                raise ValueError(f'{tracks_file}: the tracks of scene {scene} do not cover its samples in order '
                                 f'(interval={self.interval}: keep 1; tracks of other infos?)')
            for idx, ids in zip(info['sample_ids'], info['instance_ids']):
                sample = self.samples[idx]
                track_ids = sample.get('annotation_track_ids')
                for name, label in self.cat2id.items():
                    n = len(sample['annotation'].get(name, ()))
                    got = ids.get(label, {})
                    if sorted(got) != list(range(n)) or (
                            track_ids is not None and [got[i] for i in range(n)] != list(track_ids.get(name, ()))):
                        raise ValueError(f'{tracks_file}: sample {sample["token"]}, {name}: track IDs {got} do not '
                                         f'match its {n} GT elements / annotation_track_ids')
        return tracks

    def submission_meta(self):
        return dict(labels_key=self.labels_key, labels_id=self.metadata.get('labels_id'),
                    label_recipe=self.metadata.get('label_recipe'), has_labels=self.has_labels,
                    frames_id=self.metadata.get('frames_id'))

    def after_format_results(self, submissions, prefix, pos_results=None):
        """The kitscenes-map-eval submissions (``kitscenes-map-eval/map-pred``): tokens, class names, ROI, the infos'
        ``ego_frame``, ``labels_id`` and ``label_recipe``; the tracked instances with ``track`` in a second file."""
        id2cat = {v: k for k, v in self.cat2id.items()}
        results = self._scored(load(osp.join(prefix, 'submission_vector.json'))['results'])
        extra = dict(info_file=osp.basename(self.ann_file))
        doc = map_submission(results, id2cat, self.metadata, self.roi_size, producer='HRDX (MapTracker)',
                             extra_meta=dict(extra, instances='all predictions (mAP)'))
        out_path = osp.join(prefix, SUBMISSION_FILE)
        dump(doc, out_path)
        print(f'kitscenes-map-eval submission ({len(doc["samples"])} samples, {doc["meta"]["ego_frame"]} frame) '
              f'written to {out_path}')
        if pos_results:
            tracked = {}
            for pos in pos_results:
                vecs = np.asarray(_numpy(pos['vectors']), dtype=np.float64)
                vecs = vecs.reshape(len(vecs), -1, 2) if len(vecs) else np.zeros((0, 2, 2))  # no tracked instance
                tracked[pos['meta']['token']] = dict(
                    vectors=list(vecs), scores=list(_numpy(pos['scores'])),
                    labels=list(_numpy(pos['labels'])), track_ids=list(_numpy(pos['global_ids'])))
            doc = map_submission(self._scored(tracked), id2cat, self.metadata, self.roi_size, producer='HRDX (MapTracker)',
                                 extra_meta=dict(extra, instances='tracked instances with track ids (C-mAP)'))
            out_path = osp.join(prefix, SUBMISSION_TRACKS_FILE)
            dump(doc, out_path)
            print(f'kitscenes-map-eval submission with tracks ({len(doc["samples"])} samples) written to {out_path}')

    def _scored(self, results):
        """*results* (token -> prediction) with the scored frames (``metadata.eval_tokens``) first, in their order,
        then the other predicted frames (kept, as the mmcv-1.x ports: the evaluation ignores them); a scored frame
        without a prediction is an error."""
        scored = eval_tokens(self.metadata, self.ann_file, [s['token'] for s in self.samples])
        missing = [t for t in scored if t not in results]
        if missing:
            raise ValueError(f'no prediction for {len(missing)} of the {len(scored)} scored frames of {self.ann_file} '
                             f'(e.g. {missing[0]})')
        out = {t: results[t] for t in scored}
        out.update((t, r) for t, r in results.items() if t not in out)
        return out

    def evaluate(self, results, logger=None, **kwargs):
        if not self.has_labels:
            raise ValueError(f'{self.ann_file}: label-free infos (a test split) cannot be evaluated; write the '
                             f'submission with tools/test.py --format-only')
        return super().evaluate(results, logger=logger, **kwargs)

    def get_sample(self, idx):
        sample = self.samples[idx]
        k = sample_inputs(sample, self.data_root)
        # element order as in the infos: the GT tracks index into it
        map_geoms = {label: [LineString(pts) for pts in (sample.get('annotation') or {}).get(name, [])]
                     for name, label in self.cat2id.items()}
        return {
            'token': sample['token'],
            'img_refs': k['img_refs'],
            'img_root': k['img_root'],
            'aerial_ref': k['aerial_ref'],
            'cam_intrinsics': k['cam_intrinsics'],
            'cam_extrinsics': k['cam_extrinsics'],
            'ego2img': k['ego2img'],
            'map_geoms': map_geoms,
            'ego2global_translation': k['ego2global_translation'],
            'ego2global_rotation': k['ego2global_rotation'].tolist(),
            'sample_idx': sample['modified_sample_idx'],
            'scene_name': sample['scene_name'],
        }


def _numpy(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)
