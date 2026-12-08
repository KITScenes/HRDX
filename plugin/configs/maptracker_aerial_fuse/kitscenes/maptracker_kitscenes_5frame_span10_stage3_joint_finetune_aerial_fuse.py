# KITScenes, 60 x 30 m, stage3_joint_finetune, camera + aerial fusion (docs/kitscenes.md, "Aerial imagery"): the
# camera config of this stage (data paths and schedule there) plus HRDX's aerial branch of
# maptracker_aerial_fuse/rdx_dataset/maptracker_rdx_stage3_joint_finetune_aerial_fuse.py: ResNet-50 UNet sat encoder +
# DownsampleCNN + deformable alignment, FusionBEV with a gate. The crops come from the kitscenes API
# (kitscenes_mmdet3d's LoadAerialFromKITScenes): 150 x 300 px at 0.2 m/px, resized to 4 x the BEV (200 x 400,
# 0.15 m/px) so that the sat features are the 50 x 100 BEV grid without interpolation; RGB, ImageNet mean/std as
# HRDX's LoadAerialImageFromFile. Same orientation as HRDX's BEV (row 0 = left, column 0 = rear): no flip.
_base_ = ['../../maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage3_joint_finetune.py']
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600
# HRDX's stage-3 recipe for the fusion model: spatial patch dropout on the aerial BEV, the gate's loss schedule
# (at the same fractions of the schedule as HRDX's 25k / 75k of ~121k iterations: 0.2 and 0.6), lr 2e-4 with lr_mult 0.1 for the
# sat encoder and 0.5 for the fusion, min_lr_ratio 1e-2, seg loss weight 5 (the camera stage 3 has 5e-4, 3e-3, 10).
# Not taken: the gate supervision from a CSV of HRDX's own analysis (disabled there).

# aerial tiles: None = <data_root>/aerial (the release's tiles, zips or extracted); for training a tile store
# (`kitscenes aerial store DIR --tiles ROOT`): tiles=['DIR']. Or a prepared crop cache: cache_id / cache_dir.
aerial_tiles = None
aerial_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])  # ImageNet, RGB, 0..255
roi_size = (60, 30)
bev_h, bev_w = 50, 100
bev_embed_dims = 256
load_aerial = dict(type='LoadAerialFromKITScenes', roi=roi_size, tiles=aerial_tiles, size=(4 * bev_h, 4 * bev_w),
                   img_norm_cfg=aerial_norm_cfg, to_float32=True, missing='none', read_retry_s=read_retry_s)

# the camera config's schedule (from its train infos; the base config's values, read here through _base_): only for
# the gate's loss schedule
total_iters = _base_.total_iters

model = dict(
    sat_bev_cfg=dict(
        enabled=True, resunet_out_channels=64, down_hidden_dim=128,
        spatial_patch_dropout=dict(enabled=True, mask_ratio_range=(0.08, 0.16), num_patches_range=(1, 3),
                                   patch_hw_ratio_range=(0.05, 0.15), max_tries_per_patch=4)),
    fusion_bev_cfg=dict(
        enabled=True, type='FusionBEV', num_heads=8, cam_channels=bev_embed_dims,
        gate_cfg=dict(
            enabled=True, apply_mode='pre_attn', in_mode='cam_aux_absdiff', hidden_channels=64, proj_channels=64,
            normalize_inputs=True, init_prob=0.85, lambda_gate=0.0, lambda_entropy=0.0, lambda_masked_gate=0.0,
            entropy_eps=1e-6, log_stats=True,
            loss_schedule=dict(enabled=True, start_iter=int(0.2 * total_iters), end_iter=int(0.6 * total_iters),
                               lambda_masked_gate_target=0.005, lambda_gate_after=5e-5, lambda_entropy_after=0.0))),
    seg_cfg=dict(loss_seg=dict(loss_weight=5.0)),
)
optimizer = dict(lr=2e-4, paramwise_cfg=dict(custom_keys={
    'sat_encoder': dict(lr_mult=0.1), 'sat_downsampler': dict(lr_mult=0.1), 'fusion_bev': dict(lr_mult=0.5)}))
lr_config = dict(min_lr_ratio=1e-2)
load_from = 'work_dirs/maptracker_kitscenes_5frame_span10_stage2_warmup_aerial_fuse/latest.pth'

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
