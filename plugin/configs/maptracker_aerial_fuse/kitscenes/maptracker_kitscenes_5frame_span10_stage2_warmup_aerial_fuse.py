# KITScenes, 60 x 30 m, stage2_warmup, camera + aerial fusion (docs/kitscenes.md, "Aerial imagery"): the
# camera config of this stage (data paths and schedule there) plus HRDX's aerial branch of
# maptracker_aerial_fuse/rdx_dataset/maptracker_rdx_stage2_warmup_aerial_fuse.py: ResNet-50 UNet sat encoder +
# DownsampleCNN + deformable alignment, FusionBEV with a gate. The crops come from the kitscenes API
# (kitscenes_mmdet3d's LoadAerialFromKITScenes): 150 x 300 px at 0.2 m/px, resized to 4 x the BEV (200 x 400,
# 0.15 m/px) so that the sat features are the 50 x 100 BEV grid without interpolation; RGB, ImageNet mean/std as
# HRDX's LoadAerialImageFromFile. Same orientation as HRDX's BEV (row 0 = left, column 0 = rear): no flip.
_base_ = ['../../maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage2_warmup.py']
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600
# As HRDX's stage 2: freeze_bev (camera config) freezes the camera BEV and the seg head; the aerial branch and the
# fusion keep training, at lr_mult 0.1 / 0.5.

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
    sat_bev_cfg=dict(enabled=True, resunet_out_channels=64, down_hidden_dim=128),
    fusion_bev_cfg=dict(
        enabled=True, type='FusionBEV', num_heads=8, cam_channels=bev_embed_dims,
        gate_cfg=dict(enabled=True, apply_mode='pre_attn', in_mode='cam_aux_absdiff', hidden_channels=64,
                      init_prob=0.2, lambda_gate=1e-3, log_stats=True)),
)
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'sat_encoder': dict(lr_mult=0.1), 'sat_downsampler': dict(lr_mult=0.1), 'fusion_bev': dict(lr_mult=0.5)}))
load_from = 'work_dirs/maptracker_kitscenes_5frame_span10_stage1_bev_pretrain_aerial_fuse/latest.pth'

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
