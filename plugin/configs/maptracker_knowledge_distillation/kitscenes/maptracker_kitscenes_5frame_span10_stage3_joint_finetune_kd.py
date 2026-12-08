# KITScenes, 60 x 30 m, stage3_joint_finetune, knowledge distillation aerial -> camera (docs/kitscenes.md,
# "Aerial imagery"): HRDX's
# maptracker_knowledge_distillation/rdx_dataset/maptracker_rdx_stage3_joint_finetune_kd_head_only.py on the
# KITScenes configs. Student: the camera-only model of this stage; teacher: the camera + aerial fusion model of
# this stage (frozen, from its checkpoint). Training reads the aerial crops for the teacher; validation and testing
# run the student alone on the cameras (forward_test): a camera-only model at test time. The data
# paths and the schedule are the camera config's (_base_); the attribute KD weights do nothing here (no attribute
# heads).
_base_ = ['../../maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage3_joint_finetune.py']
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

# relative to this file (mmengine's fileDirname), so the cwd does not matter
student_config = ('{{ fileDirname }}/../../maptracker/kitscenes/'
                  'maptracker_kitscenes_5frame_span10_stage3_joint_finetune.py')
teacher_config = ('{{ fileDirname }}/../../maptracker_aerial_fuse/kitscenes/'
                  'maptracker_kitscenes_5frame_span10_stage3_joint_finetune_aerial_fuse.py')
ckpt = 'work_dirs/maptracker_kitscenes_5frame_span10_{}/latest.pth'  # tools/train.py's work dirs
model = dict(
    _delete_=True,
    type='MapTrackerDistiller',
    student_cfg=student_config,
    student_pretrained=ckpt.format('stage3_joint_finetune'),  # as HRDX: the camera-only stage 3
    teacher_cfgs=[dict(config=teacher_config, checkpoint=ckpt.format('stage3_joint_finetune_aerial_fuse'),
                       weight=1.0, name='aerial_teacher')],
    distill_weight=1.0, bev_kd_weight=1.0, seg_kd_weight=1.0, head_kd_weight=30.0, head_cls_weight=1.0,
    head_point_weight=1.0, head_attr_weight=1.0, head_attr_temperature=1.0,
)
load_from = None  # the student is initialised by student_pretrained (load_from would miss the student. prefix)

# aerial tiles: None = <data_root>/aerial (the release's tiles, zips or extracted); for training a tile store
# (`kitscenes aerial store DIR --tiles ROOT`): tiles=['DIR']. Or a prepared crop cache: cache_id / cache_dir.
aerial_tiles = None
aerial_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])  # ImageNet, RGB, 0..255
roi_size = (60, 30)
bev_h, bev_w = 50, 100
bev_embed_dims = 256
load_aerial = dict(type='LoadAerialFromKITScenes', roi=roi_size, tiles=aerial_tiles, size=(4 * bev_h, 4 * bev_w),
                   img_norm_cfg=aerial_norm_cfg, to_float32=True, missing='none', read_retry_s=read_retry_s)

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
data = dict(train=dict(pipeline=train_pipeline))  # val / test: the camera config's camera-only pipelines
