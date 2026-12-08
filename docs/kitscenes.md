# MapTracker on KITScenes (MMEngine)

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | the three MapTracker stages in `plugin/configs/maptracker/kitscenes/`, and the aerial modes `maptracker_aerial_fuse/`, `maptracker_aerial_only/`, `maptracker_knowledge_distillation/` (each with a `kitscenes/` folder) |
| Cameras | the 6 ring cameras (3504 × 2272, JPEG), read through the [kitscenes API](https://github.com/KIT-MRT/kitscenes) by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d), from any copy of the release (zipped, extracted, half-size images) |
| Input | 480 × 736 per camera (aspect kept), as the AV2 60 × 30 m configs |
| Decoding | on the GPU with NVIDIA DALI (`img_decoder = 'dali'` in the configs); `'cpu'` decodes in the dataloader workers |
| ROI | 60 × 30 m around the ego vehicle |
| Classes | 3: `ped_crossing`, `divider`, `boundary` (the converter's MapTR grouping) |
| Labels | [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) `--profile benchmark`: StreamMapNet-style infos, every 4th frame index per scene (2.5 Hz), road frame (z = 0 on the road) |
| Label recipes | `default` (IMU-refined ego motion, exact cut at the ROI) or `paper-v2.0.0` (the paper's labels); `label_recipe` in the config, the converter's `--labels` |
| Splits | train / val of the default geo split `v2.0.0_default_geosplit`; test without labels (the test GT is not published: submissions go to the benchmark) |
| Schedule | MapTracker's AV2 schedule: 12 / 3 / 20 epochs (stages 1 / 2 / 3) |
| Aerial | DOP20 orthophoto crops of [KITScenes Aerial](https://kitscenes.com/aerial/) ([paper](https://arxiv.org/abs/2610.40455)) through the API ([Aerial imagery](#aerial-imagery)) |
| Tracks | ID-based GT tracks from the converter (`*_gt_tracks.pkl`) for training and C-mAP |
| Evaluation | mAP and C-mAP; [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) submissions (Chamfer AP, 2D: `--dims 2`) |

## Where the code is

The port: `plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`, a subclass of `AV2Dataset` without the AV2
maps), the three stage configs in `plugin/configs/maptracker/kitscenes/` and this page. Each config inherits the AV2
newsplit 60 x 30 m config of its stage (`plugin/configs/maptracker/av2_newsplit/`, upstream MapTracker's) and changes
only the data. Info files, GT and GT tracks come from
[kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the images are read through the
kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d)
(`LoadMultiViewImagesFromKITScenes`; installed, pinned by tag in `requirements.txt`). The configs decode
the camera JPEGs on the GPU with NVIDIA DALI, `img_decoder='cpu'` decodes in the dataloader workers (see
[Camera images](#camera-images-img_decoder-gpu-decoding-with-dali)).

- 6 ring cameras of 3504 x 2272 resized to 480 x 736 (aspect kept, divisible by 32), resized before the photometric
  distortion; no top crop.
- 3 classes `ped_crossing`, `divider`, `boundary` (the converter's MapTR grouping; the dataset refuses a config
  whose `cat2id` differs from the labels of the GT tracks); no HRDX attributes.
- No camera-view masks (`PV_Map`) in any stage: HRDX's own stages have none and the model never reads `pv_mask`.
- Not inherited from `plugin/configs/maptracker/rdx_dataset/`: those are HRDX's own dataset with its attribute heads.

## Environment

**Python 3.10** (the kitscenes API needs >= 3.9; HRDX's `docs/installation.md` / `environment.yml` are Python 3.8
and do not take it), then:

```bash
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2" mmengine==0.10.5 "setuptools<81" wheel        # setuptools >= 81 has no pkg_resources: mmcv fails
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html --no-build-isolation
pip install mmdet==3.3.0 mmsegmentation==1.2.0 mmdet3d==1.4.0      # mmdet3d from PyPI
pip install -r requirements.txt && pip install nuscenes-devkit==1.2.0 --no-deps   # incl. the KITScenes packages
pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda120   # img_decoder='dali' (CUDA 12; -cuda110 for 11)
```

- mmcv 2.1.0: without a prebuilt wheel for the torch / CUDA pair, pip builds the sdist; that needs
  `"setuptools<81"` and `--no-build-isolation` (otherwise `No module named 'pkg_resources'`).
- `requirements.txt` holds the tested pins (numpy 1.26.4, Shapely 2.1.2, einops 0.6.1, av2 0.2.1); nuscenes-devkit
  1.2.0 goes in with `--no-deps` (its pins would downgrade numpy and Shapely; 1.1.9 to 1.1.11 fail at import with
  matplotlib >= 3.8, `'seaborn-whitegrid' is not a valid package style`).
- Multi-GPU on hosts whose GPUs cannot talk peer to peer, NCCL hangs silently: set
  `NCCL_P2P_DISABLE=1` for `tools/dist_train.sh` / `dist_test.sh`.
- CPU-only checks in Docker on a host whose default runtime is nvidia: `-e NVIDIA_VISIBLE_DEVICES=void` (otherwise
  every GPU is visible), `img_decoder='cpu'` and `data.workers_per_gpu=0`; a CPU step of stage 1 needs ~15 GB
  (cap >= 24 GB), ~3 min per iteration.

Checked with torch 2.1.2, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmsegmentation 1.2.0, mmdet3d 1.4.0, numpy
1.26.4, Shapely 2.1.2, einops 0.6.1, av2 0.2.1 and nuscenes-devkit 1.2.0 (`--no-deps`).

## Camera images: `img_decoder` (GPU decoding with DALI)

The code defaults to `img_decoder='cpu'` everywhere (loader, transforms, data preprocessor, tools); the KITScenes
configs set `'dali'` through one top-level variable, `img_decoder = 'dali'`, that their pipelines' loader uses
(the three camera configs, the aerial-fusion and aerial-only configs and the KD configs (each has its own `img_decoder` for its own pipelines; the KD configs' val/test pipelines are the camera config's)).

| `img_decoder` | dataloader workers | model's data preprocessor (GPU) |
| --- | --- | --- |
| `'cpu'` | read and decode the JPEGs (OpenCV), resize, photometric distortion, `Normalize3D`, pad | moves the tensors |
| `'dali'` (configs) | read the JPEG bytes, compute the shapes and camera matrices (`ego2img`), draw the photometric parameters | decodes with NVIDIA DALI (`fn.decoders.image`, device "mixed"), replays resize, photometric distortion, `Normalize3D`, pad |
| `'gpu'` | as `'dali'` | decodes with nvJPEG through `kitscenes.decode` (torchvision), then as `'dali'` |

- How: the loader (kitscenes-mmdet3d's `mmcv2.LoadMultiViewImagesFromKITScenes`) puts a `DeferredJpeg` per camera
  where the decoded image would be, with its shape; `ResizeMultiViewImages`, `PhotoMetricDistortionMultiViewImage`
  (the same random draws from the same stream in the same order; this family has no channel swap),
  `Normalize3D` and `PadMultiViewImages` record their steps on it; `FormatBundleMap` passes the views on as
  `DataContainer(DeferredJpegs, cpu_only=True)`; `MapDataPreprocessor` (`plugin/models/utils/data_preprocessor.py`) decodes before it moves the batch (its list copies would drop the `DeferredJpegs` type); all of a batch's images in one pass, MapTracker's previous frames (`all_prev_data[t]['img']`) included. The camera matrices, `img_shape` and everything else
  are computed in the workers exactly as with `'cpu'`.
- Aerial crops (`LoadAerialFromKITScenes`) are read, resized and normalised in the workers as before (`aerial_img`); the deferred path touches only the camera views.
- `tools/test.py`: a single process sends the batch through the data preprocessor as before; under a launcher (DDP wrapper) `custom_multi_gpu_test` calls `data_preprocessor.decode_images` itself.
- Not replayable, refused at start-up with `'dali'`: `CropTopMultiViewImages`, `PV_Map` (not in the KITScenes configs).
- Start-up checks (dataset construction, main process): a pipeline with a transform that cannot be replayed after
  deferred decoding is refused (`check_dataset_images`), and so is `'dali'` without DALI installed
  (`check_decoders_installed`), instead of failing in a worker or at the first batch.
- Same images up to decoder rounding: DALI decodes part of a batch bit for bit as OpenCV and part with nvJPEG's
  GPU path (up to 4 grey levels at full size); the replay differs from OpenCV's float resize / HSV by ~1e-4 grey
  levels on average, single pixels more where OpenCV's float HSV conversion is discontinuous (V near 0).
- Use `'cpu'` without DALI or a GPU (CPU debugging), for transforms without a deferred implementation, or when the
  dataloader is not the bottleneck. Edit `img_decoder` at the top of the config: the pipelines are built from it
  when the file is read, so `--cfg-options img_decoder=cpu` does not reach them; a single pipeline can be switched
  with e.g. `data.train.pipeline.2.img_decoder=cpu` (camera configs).
- Check an environment on its GPU (decoders vs OpenCV, the 2.x batch path, memory growth; < 1 GB):

  ```bash
  python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali --mmcv2
  ```

### Read retries

A failed image read (an expired Kerberos ticket on an NFS mount, a stale file handle, a short `PermissionError` of
a network file system) is retried with growing pauses and the dataset is opened again before each retry, 600 s in
total, before the error ends the training; every retry is logged in the worker. Budget: `read_retry_s` of
`LoadMultiViewImagesFromKITScenes` (and `LoadAerialFromKITScenes`) in the config; `None` (default): the environment
variable `KITSCENES_READ_RETRY_S`, else 600; `0`: no retries. A really missing image fails within seconds.

### kitscenes-mmdet3d (installed)

The KITScenes packages are pinned by git tag in `requirements.txt`: the kitscenes API `[map]` 0.2.0 and
kitscenes-mmdet3d 0.2.0 (`kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0`,
`kitscenes-mmdet3d @ git+https://github.com/KITScenes/kitscenes-mmdet3d.git@v0.2.0`). Without network,
install local checkouts:
`pip install <path>/kitscenes[map] <path>/kitscenes-mmdet3d`. The project imports the package in one place,
`plugin/kitscenes_loading.py` (the loaders of `kitscenes_mmdet3d.mmcv2`; the torch parts on first use); which copy
is in use: `python -c "import plugin.kitscenes_loading as k; print(k.source())"`. The datasets register its loaders
(`register_loaders`) and run its start-up checks (`check_dataset`: images, image sizes, image corrections, decoders,
aerial crops, and `check_infos`: info format, classes, ROI, ring cameras, road frame) through
`plugin/kitscenes_infos.py`. Environment check: `python -m kitscenes_mmdet3d.check` (or `kitscenes-mmdet3d-check`).

Tested (CPU) with kitscenes-mmdet3d 0.2.0 and the API 0.2.0 installed (`source()` names them) and infos of
kitscenes-map-converter 0.2.0: the [evaluation checks](#evaluation-checks) pass (configs, start-up refusals, GT as
prediction AP 1.0 and through kitscenes-map-eval, C-mAP 1.0, test-split submissions valid), `tools/train.py` stage 1,
1 iteration.

### Tested: image loading and training

Environment: Python 3.10, torch 2.1.2+cu121, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmdet3d 1.4.0,
nvidia-dali-cuda120 2.4.0, a development version of the kitscenes API; NVIDIA RTX 6000 Ada; small KITScenes test
sets (extracted and zips), kitscenes-map-converter infos.

| check | result |
| --- | --- |
| CPU: `'cpu'` vs deferred replayed on the CPU (decoder `"cv2"`), stage 3 train, 2 batches of 2 samples x 5 frames (current + 4 previous), through the runner's dataloader (`pseudo_collate`) and `MapDataPreprocessor` | 127 M values: mean abs diff 1.5e-4 grey levels, 8 values above 1 (OpenCV's float HSV near V = 0), all metas / GT / camera matrices identical; extracted and zips alike |
| CPU: test path (`tools/test.py`'s dataloader + unwrap), 3 val frames | mean 1.6e-4, max 0.03 grey levels |
| CPU: aerial-fusion stage 3 train | camera images as above; `aerial_img` identical |
| CPU: extracted vs zips; the `'cpu'` path vs the port's loader before deferred decoding | bit-identical (train and test) |
| GPU check (`python -m kitscenes_mmdet3d.check ... --mmcv2`) | passed: DALI ~60 ms per 18 images, no memory growth |
| GPU, `tools/train.py`, stage 3 (5 frames, memory), batch 1, 2 workers, 6 iterations, DALI | losses finite (total 1082 -> 511), 8.0 GB, data_time 0.20 s (cpu decoder: 0.69 s), ~1 s per iteration after warm-up |
| GPU, aerial-fusion stage 1, 4 iterations, DALI | losses finite (72 -> 28), 24 GB, crops for 114/114 samples |
| GPU, `tools/test.py --eval`, stage-3 checkpoint above, 12 val frames, DALI | 12/12 inferred with the memory bank (~0.5 s/frame), evaluation finishes (mAP 0 after 6 iterations, as expected) |

### Evaluation checks

CPU, the OpenMMLab 2.x environment above, a small KITScenes test set, kitscenes-map-converter infos (train 114, val
64 stream samples without empty frames; test 76, label-free); `img_decoder='cpu'`, workers 0.

| check | result |
| --- | --- |
| configs load and convert; schedule from the train infos | 12 configs; MapTracker's epochs per stage (12 / 3 / 20), `sync_bn='torch'`, seed 0, cosine from iteration 0; fusion stage 3 gate schedule at 0.2 / 0.6 of the camera config's |
| training datasets: a sample without GT, label-free test infos | refused at start-up (`--keep-empty`, `has_labels`); GT tracks of other infos refused |
| val GT as prediction through the evaluation | AP 1.0 per class, no `tmp_gts_*` file; C-mAP 1.0 (`calculate_cmap.py`) |
| the same infos with a new `labels_id`; a missing or extra token | the earlier submission refused |
| `kitscenes-map-eval` on the submission vs the converter's val GT at the stream frames (`--dims 2`) | mAP 1.0 |
| `tools/train.py`, 2 iterations, then resume from `iter_1.pth` | stage 1, ~1.8 min per iteration: same learning rate after the resume |
| `tools/test.py --format-only` on the test infos | stage-3 config, inference on 6 test frames: both submissions (`submission_kitscenes.json`, `..._tracks.json`) valid for `kitscenes-map-eval --pred`; `--eval` refused |
| stream and scored frames every 4th frame index (144 / 80 / 96 samples); a paper-recipe conversion | label recipe of other infos refused; GT as prediction vs the converter's val GT through kitscenes-map-eval: mAP 1.0; tracks submission: C-mAP 1.0 (`--consistency`); paper recipe 0.998 (crosswalks clipped to the ROI); `frames_id` of other frames and infos without `eval_tokens` refused; train + resume as above |

## Convert

```bash
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16
# -> datasets/kitscenes/streammapnet/kitscenes_stream_infos_{train,val}.pkl and ..._gt_tracks.pkl (2.5 Hz)
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16 --splits test   # label-free test infos
```

- One label folder for train and val, converted with the converter's default: frames without any GT element are
  left out of train **and** val (and the eval GT follows the same frames), as for StreamMapNet / GlobalMapNet, so
  all three evaluate on the same val frames. MapTracker asserts GT in every sample of a batch (`MapTracker.py`,
  "make sure every sample has gts"): the dataset refuses training infos with an empty sample at start-up
  (`--keep-empty` infos; the message says so) instead of the assert hours into a run.
- Test splits (`test`, `map_change_test`) ship no maps: the converter writes the same info files with empty GT and
  `metadata.has_labels = False` (all frames, no GT tracks); they are for inference and a submission only
  ([Test split](#test-split-submission)).
- The GT tracks replace `tools/tracking/prepare_gt_tracks.py`: they are **ID-based** (the map element's identity,
  kept over gaps), stricter than MapTracker's IoU-based tracks; state "KITScenes ID-based tracks" with C-mAP numbers.
- The infos hold every 4th frame (2.5 Hz; MapTracker used every 4th on AV2 too). The tracks index into exactly these
  samples: keep `interval=1`.

## Train

Set `data_root` (the KITScenes release root, extracted or zips) and `ann_root` in the three configs. Then, from the
repo root:

```bash
C=plugin/configs/maptracker/kitscenes/maptracker_kitscenes_5frame_span10
bash tools/dist_train.sh ${C}_stage1_bev_pretrain.py 8
bash tools/dist_train.sh ${C}_stage2_warmup.py 8         # load_from: stage 1's work_dirs/.../latest.pth
bash tools/dist_train.sh ${C}_stage3_joint_finetune.py 8 # load_from: stage 2's
# one GPU, without a launcher:
PYTHONPATH=. python tools/train.py ${C}_stage1_bev_pretrain.py
```

Schedule: **MapTracker's AV2 epochs per stage**, 12 (stage 1), 3 (stage 2) and 20 (stage 3), with its evaluation and
checkpoint intervals (every 2 epochs, at the end, every 4 epochs) and memory warm-ups (StreamMapNet / GlobalMapNet
train 6 epochs). The
iterations follow from the train infos, read when the config is read (`num_train_samples`: `metadata.num_samples`,
else the number of samples), `num_gpus` and the stage's batch size; nothing is hard-coded. `tools/train.py` refuses a
schedule computed without the train infos, or for another file than `data.train.ann_file` (the schedule is computed
when the config is read: change `ann_root` in the config, `--cfg-options data.train.ann_file=...` does not reach it).
The schedule is in iterations for `num_gpus` GPUs (8); with fewer, set `num_gpus` or accept the shorter schedule.
The fusion stage 3 sets its gate's loss schedule from the camera config's `total_iters`.

As mmcv 1.x: the cosine learning rate runs over all iterations from iteration 0 with the linear warm-up as a factor
on it, `SyncBN = True` of the base configs converts the BatchNorms (`sync_bn='torch'`; `--sync_bn` overrides), the
seed is 0 (`plugin/utils/legacy_config.py`).

Smoke run on a small set (CPU: `img_decoder='cpu'` in the config, `CUDA_VISIBLE_DEVICES=`):

```bash
PYTHONPATH=. python tools/train.py ${C}_stage1_bev_pretrain.py --no-validate \
  --cfg-options runner.max_iters=2 checkpoint_config.interval=1 log_config.interval=1 data.workers_per_gpu=0
```

The per-GPU batch sizes are the AV2 configs' (1, 6, 2); the camera JPEGs are decoded as `img_decoder` says (the
configs: DALI on the GPU, see [Camera images](#camera-images-img_decoder-gpu-decoding-with-dali)).

Resuming (`--resume [checkpoint]`): the train loop (`ResumableIterBasedTrainLoop`, `plugin/core/loops.py`) continues
the sample order of the interrupted run (the checkpoint's seed, the epoch and position of `ResumableDefaultSampler`)
without loading the trained batches again, as mmengine's own loop would; the random choice of previous frames and
the augmentation are not restored.

## Evaluate

From the repo root, with `PYTHONPATH=.` (the configs import the dataset module through `custom_imports` when they
are read; `tools/dist_test.sh` sets it):

```bash
W=work_dirs/maptracker_kitscenes_5frame_span10_stage3_joint_finetune
bash tools/dist_test.sh ${C}_stage3_joint_finetune.py $W/latest.pth 8 --eval  # or: python tools/test.py ... --eval
# C-mAP with MapTracker's own track ids
PYTHONPATH=. python tools/tracking/calculate_cmap.py ${C}_stage3_joint_finetune.py --result_path $W/pos_predictions.pkl
# or with tracks formed from the predictions by IoU matching over --cons_frames frames
PYTHONPATH=. python tools/tracking/prepare_pred_tracks.py ${C}_stage3_joint_finetune.py --result_path $W/submission_vector.json --cons_frames 5
PYTHONPATH=. python tools/tracking/calculate_cmap.py ${C}_stage3_joint_finetune.py --result_path $W/pos_predictions_5.pkl
```

The training's validation (`LegacyValHook`, every `eval_interval` iterations) writes the same files to
`$W/val_results/`.

C-mAP is scored against the converter's GT tracks: report it as "C-mAP (KITScenes ID-based tracks)". The val GT given
as the prediction scores mAP 1 and C-mAP 1 with its own track ids; tracks formed by `prepare_pred_tracks.py` cannot
follow every ID-based GT track and score below 1 even then.

No GT cache for KITScenes: the evaluation and C-mAP collect the val GT from the info file each time (seconds), keyed
on the infos' labels (`metadata.labels_id` of the conversion). A submission made on
the infos of another conversion is refused, and so is one whose tokens (`<scene>_<frame index:04d>`) differ from the
GT's (a missing or an extra sample). C-mAP reads the GT tracks through `KITScenesDataset.load_gt_tracks`, checked
against the samples (scenes, order, one id per GT element).

Next to `submission_vector.json`, `format_results` writes two kitscenes-map-eval submissions
(`kitscenes-map-eval/map-pred`: tokens, class names, `roi`, `meta.ego_frame` (road), `meta.labels_id`,
`meta.label_recipe`): `submission_kitscenes.json` (every prediction, the mAP above) and
`submission_kitscenes_tracks.json` (the tracked instances of `pos_predictions.pkl` with their ids as `track`,
what C-mAP evaluates). 2D points: score them with `kitscenes-map-eval --dims 2`.

**Scored frames.** The evaluation and the submissions use the infos' scored frames, `metadata.eval_tokens` (the
converter's `eval_frames` rule; the same frames for every model on the benchmark: by default per scene every 4th
frame index, the stream infos' frames; the paper recipe every 4th sample of the val list), named by
`metadata.frames_id`. Every scored frame needs a prediction; predictions of other frames stay in the
submission and are ignored (and counted) by the evaluation and by kitscenes-map-eval. Infos without `eval_tokens` are
refused. The submissions carry `meta.frames_id` (and `meta.eval_frames`); one made for other scored
frames is refused.

## Reproducing the paper

Convert with the paper's label recipe into the folder next to the default one
(`kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes_paper-v2.0.0 --labels paper-v2.0.0`; it needs lanelet2
`1.2.3+kitscenes3`, the converter prints the install command otherwise, and implies the poses without the IMU
refinement), set `label_recipe = 'paper-v2.0.0'` at the top of the configs (the folder
follows from `labels_out`; the dataset refuses infos of another recipe), train as above and evaluate: the infos' scored
frames are then the paper's (every 4th sample of the val list). The schedule stays MapTracker's AV2 epochs per stage.

## Test split (submission)

```bash
# test_infos = ann_root + 'kitscenes_stream_infos_test.pkl' in the stage-3 config (label-free infos)
python tools/test.py ${C}_stage3_joint_finetune.py $W/latest.pth --format-only --work-dir $W/test
# -> $W/test/submission_kitscenes.json and submission_kitscenes_tracks.json
kitscenes-map-eval --pred $W/test/submission_kitscenes.json   # format check without GT
```

`--eval` on label-free infos is refused (no GT); training on them too.

## Aerial imagery

HRDX's aerial extensions (camera + aerial fusion, aerial only, aerial -> camera distillation) on KITScenes. The crops
come from the kitscenes API (`frame.aerial()`) through kitscenes-mmdet3d's `LoadAerialFromKITScenes` (registered by
the dataset module), cut on the fly from the release's DOP20 tiles; HRDX's own `LoadAerialImageFromFile` (pre-cut
AID4AD crop files) is not used.

### Tiles

The release ships the raw tiles of the state WMS services (0.2 m/px, ~2 GB for the three areas) as an optional
component, `kitscenes download ROOT --components none aerial-tiles` -> `ROOT/aerial/` (zips, or extracted with
`kitscenes extract ROOT --components aerial-tiles`). The configs read `<data_root>/aerial` (`aerial_tiles = None` at
the top of each aerial config); set `aerial_tiles = ['/path/to/aerial']` for tiles elsewhere.

For training use a **tile store** (memory-mapped `.npy` tiles, ~10 GB, about a minute with 4 processes): a crop takes
~1 ms in any order instead of ~60 ms from the JPEG tiles (each touched tile is decoded) when the sampler jumps
between scenes.

```bash
kitscenes aerial store /scratch/kitscenes_tiles --tiles $KITSCENES_ROOT
# then in the aerial configs: aerial_tiles = ['/scratch/kitscenes_tiles']
```

A prepared crop cache (`kitscenes aerial prepare ROOT --roi 60 30 --cache-dir DIR`, one PNG per frame) works too:
`cache_id='dop20_res020_roi60x30_ego_v1', cache_dir=DIR` in `load_aerial` instead of `tiles`. OpenCV (for the crops)
comes with mmcv; `kitscenes[aerial]` is not needed for reading.

Crops exist for every split with map labels (train, val, test, map_change_*; the test splits are
placed with their city's origin). Only `test-e2e` / `map_change_test-e2e` have none (no map labels either). The
dataset logs at construction how many samples get a crop (`aerial crops: N of M samples ...`).

### Conventions (checked)

- Crop: `roi=(60, 30)` -> 150 x 300 px at 0.2 m/px, RGB, cut at the frame's pose: the ego at the image centre,
  forward = +column, left = -row. HRDX's BEV has the same layout (BEVFormer's reference points with the y axis
  reversed, MapTransformer's "reverse y", the semantic mask flipped in `MapTracker`: row 0 = +15 m left, column 0
  = -30 m rear), so the crop goes in **without flip or rotation**, as HRDX's ego-aligned AID4AD crops (its renderer
  draws them with row 0 at +y).
- Resized to 200 x 400 (0.15 m/px, bilinear, extent kept): the sat encoder (ResNet-50 UNet, full resolution) and
  `DownsampleCNN` (/4) then give exactly the 50 x 100 BEV grid; at 150 x 300 they give 37 x 75, which MapTracker
  would stretch to 50 x 100 (up to 0.2 m off at the edges).
- Normalised as HRDX's loader: RGB, ImageNet mean/std (`(x / 255 - mean) / std`).
- The previous frames of a multi-frame sample get their own crops (the pipeline runs per frame); HRDX's
  `forward_train` uses them for the history BEVs.
- The converter's ego (road frame) and the crop's pose (base frame) differ by < 0.1 m in x-y and 0 in heading.

Checked with BEV cell centres vs crop cells, GT overlays on the crop as it enters the encoder, and the lane-paint
contrast.

### Configs

| mode | configs | what | needs at test time |
| --- | --- | --- | --- |
| fusion | `plugin/configs/maptracker_aerial_fuse/kitscenes/*_aerial_fuse.py` | camera BEV + aerial BEV (sat encoder, deformable alignment) fused by `FusionBEV` with a gate; stage 3 with spatial patch dropout on the aerial BEV and the gate's loss schedule | cameras + crops |
| aerial only | `plugin/configs/maptracker_aerial_only/kitscenes/*_aerial_only.py` | the BEV from the sat encoder alone (`aerial_only=True`); the camera backbone is built but not run (the cameras are still loaded) | crops (cameras loaded) |
| distillation | `plugin/configs/maptracker_knowledge_distillation/kitscenes/*_kd.py` | `MapTrackerDistiller`: the frozen fusion model of the same stage as teacher, the camera-only model as student (stage 1: BEV KD; stage 2: head KD; stage 3: BEV + seg + head KD) | cameras only (`forward_test` runs the student) |

Each config inherits the camera config of its stage (`_base_`: data paths, schedule, batch sizes stay there) and adds
the aerial parts of HRDX's RDX config of the same stage. Order (work dirs as `tools/train.py` names them):

```bash
A=plugin/configs/maptracker_aerial_fuse/kitscenes/maptracker_kitscenes_5frame_span10
K=plugin/configs/maptracker_knowledge_distillation/kitscenes/maptracker_kitscenes_5frame_span10
# fusion (the teacher), stages 1 -> 2 -> 3 (load_from: the previous fusion stage)
bash tools/dist_train.sh ${A}_stage1_bev_pretrain_aerial_fuse.py 8   # then stage2_warmup, stage3_joint_finetune
# distillation, per stage after the fusion stage of the same number:
#   stage 1: student from the fusion stage-1 checkpoint (as HRDX), teacher fusion stage 1
#   stage 2: student from KD stage 1, teacher fusion stage 2
#   stage 3: student from the camera-only stage 3 (maptracker/kitscenes), teacher fusion stage 3
bash tools/dist_train.sh ${K}_stage1_bev_pretrain_kd.py 8
```

Evaluation as for the camera configs (`tools/test.py` / `dist_test.sh`, C-mAP tools). The KD configs evaluate the
student on the cameras alone; their checkpoints hold the teacher too (`student.` / `teacher_models.` keys). The
distiller loads the teacher checkpoint and `student_pretrained` when it is built, also for testing; where these
files are not around, skip them (the KD checkpoint has all weights):

```bash
python tools/test.py ${K}_stage3_joint_finetune_kd.py work_dirs/maptracker_kitscenes_5frame_span10_stage3_joint_finetune_kd/latest.pth \
  --eval --cfg-options model.teacher_cfgs.0.checkpoint=None model.student_pretrained=None
```

Frames without a crop (`missing='none'` in `load_aerial`): fusion gives `FusionBEV` zero aerial features and
`force_camera_only` (camera BEV through the fusion), for the whole batch if any sample lacks one; aerial only gives
a zero BEV (meaningless predictions); distillation: the teacher falls back to camera only. With the release tiles
every frame of the labelled splits has a crop; `missing='raise'` makes a gap an error instead.

Differences from HRDX's RDX recipes (chosen, not tuned on KITScenes):

- fusion stage 3: HRDX's lr 2e-4, min_lr_ratio 1e-2, seg loss weight 5 and lr_mults (sat 0.1, fusion 0.5) are taken;
  its gate loss schedule (25k-75k of ~121k iterations) is set at the same fractions of the KITScenes schedule
  (0.2-0.6 x `total_iters` of the camera config); its gate supervision from a CSV of its own analysis (disabled
  there) is not.
- aerial only: HRDX's lr_mults (camera backbone 0, sat 0.1, ...) are taken, its learning rates and batch sizes
  (scaled for 4 GPUs x 6-8 samples) not: the camera config's are kept.
- crops: 200 x 400 at 0.15 m/px resampled from 0.2 m/px.

### Licence

The tiles and every crop cut from them are third-party data (Baden-Württemberg: LGL, dl-de/by-2-0; Hesse: HVBG,
dl-de/zero-2-0, a source note has to state the changes), not under the KITScenes licence: see `aerial/ATTRIBUTION.md` of the release and keep that
attribution when passing crops or models' visualisations of them on.
