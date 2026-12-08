# KITScenes, 60 x 30 m, stage3_joint_finetune, aerial only (docs/kitscenes.md, "Aerial imagery"): the camera
# config of this stage (data paths and schedule there) with HRDX's aerial-only model of
# maptracker_aerial_only/rdx_dataset/maptracker_rdx_stage3_joint_finetune_aerial_only.py: the BEV comes from
# the sat encoder alone (aerial_only=True; the camera backbone is built but never run, lr_mult 0 as in HRDX's
# optimizer keys). Learning rates and batch sizes stay the camera config's (HRDX scaled its own for 4 x 6-8
# samples). The cameras are still loaded (MapTracker reads the batch size and device from them). A frame without a
# crop gives a zero BEV (HRDX's fallback); every split with map labels has crops. Crops as in the fuse configs
# (200 x 400, RGB, ImageNet mean/std).
_base_ = ['../../maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage3_joint_finetune.py']
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

# aerial tiles: None = <data_root>/aerial (the release's tiles, zips or extracted); for training a tile store
# (`kitscenes aerial store DIR --tiles ROOT`): tiles=['DIR']. Or a prepared crop cache: cache_id / cache_dir.
aerial_tiles = None
aerial_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])  # ImageNet, RGB, 0..255
roi_size = (60, 30)
bev_h, bev_w = 50, 100
bev_embed_dims = 256
load_aerial = dict(type='LoadAerialFromKITScenes', roi=roi_size, tiles=aerial_tiles, size=(4 * bev_h, 4 * bev_w),
                   img_norm_cfg=aerial_norm_cfg, to_float32=True, missing='none', read_retry_s=read_retry_s)

model = dict(
    aerial_only=True,
    sat_bev_cfg=dict(enabled=True, resunet_out_channels=64, down_hidden_dim=128),  # 2 x 128 = bev_embed_dims
)
optimizer = dict(paramwise_cfg=dict(custom_keys={
    '_delete_': True, 'backbone': dict(lr_mult=0.0), 'sat_encoder': dict(lr_mult=0.1),
    'sat_downsampler': dict(lr_mult=0.1), 'seg_decoder': dict(lr_mult=0.5)}))
load_from = 'work_dirs/maptracker_kitscenes_5frame_span10_stage2_warmup_aerial_only/latest.pth'

# Camera JPEGs: 'dali' decodes them on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes;
# the model's data preprocessor decodes and replays resize, photometric distortion, normalisation and padding).
# 'cpu' is the fallback: it decodes in the dataloader workers (OpenCV), needs no DALI and works with any pipeline.
# Same images up to decoder rounding (docs/kitscenes.md). Change it here: the pipelines below are built from it.
img_decoder = 'dali'

# the camera config's pipelines with the crop loaded after the images and collected
coords_dim = 2
num_points = 20
permute = True
canvas_size = (200, 100)
thickness = 3
img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
img_size = (480, 736)
meta_keys = ('token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation', 'img_shape',
             'scene_name')
train_pipeline = [
    dict(type='VectorizeMap', coords_dim=coords_dim, roi_size=roi_size, sample_num=num_points, normalize=True,
         permute=permute),
    dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size, thickness=thickness,
         semantic_mask=True),
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    load_aerial,
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'vectors', 'semantic_mask', 'aerial_img'], meta_keys=meta_keys),
]
test_pipeline = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    load_aerial,
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'aerial_img'], meta_keys=meta_keys),
]
data = dict(train=dict(pipeline=train_pipeline), val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
