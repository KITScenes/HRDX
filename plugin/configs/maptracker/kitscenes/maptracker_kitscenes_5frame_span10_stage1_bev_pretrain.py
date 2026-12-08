# KITScenes, 60 x 30 m, stage1_bev_pretrain: the AV2 newsplit config with the KITScenes data (docs/kitscenes.md).
# Differences: 6 ring cameras of 3504 x 2272 resized to 480 x 736 (about AV2's 608 x 608 pixels per camera, aspect
# kept), images read through the kitscenes API, resize before the photometric distortion, the converter's GT tracks
# (ID-based), interval 1 (the infos are at 2.5 Hz already), the schedule from the KITScenes train infos (MapTracker's
# epochs per stage).
_base_ = ['../av2_newsplit/maptracker_av2_newsplit_5frame_span10_stage1_bev_pretrain.py']

custom_imports = dict(imports=['plugin.datasets.kitscenes_dataset'], allow_failed_imports=False)
import pickle  # noqa: E402  (the schedule below follows the train infos; standard library only: every tool
# reads this config, from any directory)

data_root = '/data/kitscenes'  # KITScenes release root, extracted or zips
# label recipe of the infos: 'default', or 'paper-v2.0.0' to reproduce the paper (docs/kitscenes.md, "Reproducing the
# paper"); it selects the label folder below and the dataset refuses infos converted with another recipe
label_recipe = 'default'
# kitscenes-map-converter output folder (its OUT; it writes streammapnet/ etc. into it), converted with its
# defaults (frames without GT left out of train and val: MapTracker asserts GT in every training sample, the dataset
# refuses samples without GT at start-up); the paper recipe's folder is OUT + '_paper-v2.0.0'
labels_out = './datasets/kitscenes'
ann_root = labels_out + ('' if label_recipe == 'default' else '_' + label_recipe) + '/streammapnet/'  # or a folder
train_infos = ann_root + 'kitscenes_stream_infos_train.pkl'
val_infos = ann_root + 'kitscenes_stream_infos_val.pkl'
# tools/test.py: --eval on the val infos; a test-split submission (--format-only) from the label-free test infos
# (kitscenes_stream_infos_test.pkl, metadata.has_labels = False): set test_infos to them (docs/kitscenes.md)
test_infos = val_infos
# Camera JPEGs: 'dali' decodes them on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes;
# the model's data preprocessor decodes and replays resize, photometric distortion, normalisation and padding).
# 'cpu' is the fallback: it decodes in the dataloader workers (OpenCV), needs no DALI and works with any pipeline.
# Same images up to decoder rounding (docs/kitscenes.md). Change it here: the pipelines below are built from it.
img_decoder = 'dali'
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
img_size = (480, 736)  # H, W
num_cams = 6

num_gpus = 8
batch_size = 1  # as the AV2 config of this stage (model batch sizes are taken from there)
# samples of the train infos (metadata.num_samples, else len(samples)), read with the config; None if the file is not
# there (tools/train.py then refuses, and also when data.train.ann_file holds another number of samples)
try:
    with open(train_infos, 'rb') as _f:
        _infos = pickle.load(_f)
    num_train_samples = (_infos.get('metadata') or {}).get('num_samples') or len(_infos['samples'])
    del _f, _infos
except FileNotFoundError:
    num_train_samples = None
del pickle
num_iters_per_epoch = max((num_train_samples or 0) // (num_gpus * batch_size), 1)
num_epochs = 12  # MapTracker's AV2 default of this stage (12 / 3 / 20); the iterations from the train infos
num_epochs_interval = num_epochs // 6  # evaluation and checkpoints every 2 epochs, as MapTracker's
total_iters = num_epochs * num_iters_per_epoch
eval_interval = num_epochs_interval * num_iters_per_epoch

cat2id = {'ped_crossing': 0, 'divider': 1, 'boundary': 2}
roi_size = (60, 30)
coords_dim = 2
num_points = 20
permute = True
canvas_size = (200, 100)
thickness = 3
bev_embed_dims = 256
num_feat_levels = 3
meta = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=False,
            output_format='vector')
meta_keys = ('token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation', 'img_shape',
             'scene_name')

model = dict(
    backbone_cfg=dict(
        transformer=dict(
            num_cams=num_cams,
            encoder=dict(
                transformerlayers=dict(
                    attn_cfgs=[
                        dict(type='TemporalSelfAttention', embed_dims=bev_embed_dims, num_levels=1),
                        dict(
                            type='SpatialCrossAttention',
                            deformable_attention=dict(type='MSDeformableAttention3D', embed_dims=bev_embed_dims,
                                                      num_points=8, num_levels=num_feat_levels),
                            embed_dims=bev_embed_dims,
                            num_cams=num_cams),
                    ])))),
)

vectorize = dict(type='VectorizeMap', coords_dim=coords_dim, roi_size=roi_size, sample_num=num_points, normalize=True,
                 permute=permute)
rasterize = dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size,
                 thickness=thickness, semantic_mask=True)
load_images = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
]
finish_images = [
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
]

train_pipeline = [vectorize, rasterize] + load_images + [dict(type='PhotoMetricDistortionMultiViewImage')] + \
    finish_images + [
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['img', 'vectors', 'semantic_mask'], meta_keys=meta_keys)]

test_pipeline = load_images + finish_images + [
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img'], meta_keys=meta_keys)]

kitscenes = dict(type='KITScenesDataset', data_root=data_root, label_recipe=label_recipe, meta=meta,
                 roi_size=roi_size, cat2id=cat2id, interval=1)
eval_config = dict(
    kitscenes, ann_file=val_infos,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=True, normalize=False, roi_size=roi_size),
        dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size,
             thickness=thickness, semantic_mask=True),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors', 'semantic_mask'], meta_keys=meta_keys)])
match_config = dict(
    kitscenes, ann_file=val_infos,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=False, normalize=True, roi_size=roi_size,
             sample_num=num_points),
        dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size,
             thickness=thickness),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors', 'semantic_mask'], meta_keys=meta_keys)])

data = dict(
    train=dict(kitscenes, ann_file=train_infos, pipeline=train_pipeline),
    val=dict(kitscenes, ann_file=val_infos, pipeline=test_pipeline, eval_config=eval_config),
    test=dict(kitscenes, ann_file=test_infos, pipeline=test_pipeline, eval_config=eval_config),
)

evaluation = dict(interval=eval_interval)
checkpoint_config = dict(interval=eval_interval)
runner = dict(max_iters=total_iters)
