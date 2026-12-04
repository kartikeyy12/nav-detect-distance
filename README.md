# nav-detect-distance

Detects traffic cones, barriers and stop signs in images and video and writes the estimated distance on each box, for example `Cone, 12.4m`. Distance comes from geometry: an object size prior and the ground plane, fused in log space. The detector is YOLO26n, exported and benchmarked for edge use.

![demo](docs/demo.gif)

Demo frames are nuScenes mini scene-0061 (CAM_FRONT, left) with the estimated positions in a bird's-eye view (right). nuScenes is CC BY-NC-SA 4.0, used here for non-commercial demonstration.

## Method

- **Detector.** YOLO26n fine-tuned from COCO weights at 640 px. Seven classes are trained: cone, barrier, stop sign, and four confusers (drum, tubular marker, vertical panel, fence) that are dropped at inference. Training stopped early at epoch 93, best epoch 73.
- **Size distance.** `Z = f * H / h_px`, with `H` the per-class median height from nuScenes trainval (606 scenes, mini scenes excluded). The stop sign height is the 0.762 m (30 in) standard sign and its spread is an assumption.
- **Ground distance.** From the box bottom, camera height and pitch: `Z = h / (sin p + ((v - cy) / f) cos p)`. Not used for stop signs, whose box does not touch the ground, or for boxes cut by the image bottom.
- **Fusion.** Inverse variance weighting of the two estimates in log space. Size variance is the prior spread plus a 2 px box error. Ground variance comes from a 2 px error and a 1.0 degree pitch error. The pitch figure is the RMS difference between per-scene fitted ground pitch and the mounted camera pitch on the nuScenes mini scenes (table below).
- **Distance is depth along the optical axis**, the same quantity nuScenes ground truth gives.
- **Camera for arbitrary images.** Without calibration the code assumes a 70 degree horizontal field of view, 1.5 m camera height and zero pitch. Distances on uncalibrated footage are therefore rough. Change them with `--hfov`, `--camera-height` and `--pitch`.

## Data

Detector: a subset of ROADWork (1,800 train and 500 val images) plus COCO stop sign images. ROADWork has no stop sign class, so stop sign boxes come from COCO and from pseudo labels made by a COCO-pretrained YOLO26n at confidence 0.6 on the ROADWork images. Stop sign accuracy is therefore only measured on COCO val.

Splits are the official ROADWork GPS splits. No file appears in both, but 118 videos have frames on both sides, with the closest pair 172 m apart. The detector table reports the full val set and the 177 images from videos never seen in training.

<!-- BEGIN dataset -->
| class | train boxes | val boxes |
|---|---|---|
| barrier | 2899 | 768 |
| cone | 5883 | 1581 |
| drum | 1583 | 441 |
| fence | 790 | 261 |
| tubular_marker | 1620 | 563 |
| vertical_panel | 3461 | 376 |

| stop sign source | train | val |
|---|---|---|
| COCO stop sign boxes | 1138 | 75 |
| ROADWork stop sign boxes (pseudo labels) | 55 | 20 |
<!-- END dataset -->

Distance validation uses nuScenes mini, which the detector never saw: 10 scenes, of which 6 contain cones or barriers. Boxes are kept at visibility 60 percent or more and a 2D height of at least 20 px.

## Results

### Detector

mAP on held-out images, 640 px. The `all` row on ROADWork is the mean over the six non stop sign classes, confusers included. COCO val has 69 images, so the stop sign number carries wide uncertainty.

<!-- BEGIN detector -->
| set | class | boxes | mAP50 | mAP50-95 |
|---|---|---|---|---|
| roadwork_val | cone | 1581 | 0.6334 | 0.3609 |
| roadwork_val | barrier | 768 | 0.3818 | 0.2021 |
| roadwork_val | all | 3990 | 0.4836 | 0.2628 |
| roadwork_val_clean | all | 1473 | 0.5593 | 0.3075 |
| coco_val | stop_sign | 75 | 0.8511 | 0.7084 |
| coco_val | all | 75 | 0.8511 | 0.7084 |
<!-- END detector -->

### Distance error with ground truth boxes (nuScenes mini)

Relative error against nuScenes depth, per range bin. Cone is scored against box center depth, barrier against its nearest face. The 95 percent interval is a bootstrap over physical objects, not frames, because a cone seen in 20 frames is one sample. Bins marked thin have under 10 objects. `size` is the size prior alone, `ground_calib` uses the calibrated camera height and pitch, `fused_calib` combines them. On cones the fused estimate is worse than `ground_calib` from 10 m on, because the size prior is biased high in these scenes and gets too much weight. On barriers, where the prior is closer, fusion is best or close to best.

<!-- BEGIN distance_gt -->
| class | range_m | estimator | boxes | objects | median_abs_err_pct | 95% CI | bias_pct |
|---|---|---|---|---|---|---|---|
| cone | 0-10 | size | 24 | 10 | 31.2 | 24.8 to 37.6 | 31.2 |
| cone | 0-10 | ground_calib | 26 | 12 | 3.6 | 2.2 to 5.0 | -3.4 |
| cone | 0-10 | fused_calib | 26 | 12 | 3.2 | 2.4 to 4.3 | -0.8 |
| cone | 10-20 | size | 117 | 48 | 41.6 | 39.0 to 45.8 | 41.6 |
| cone | 10-20 | ground_calib | 131 | 49 | 5.9 | 4.4 to 8.0 | 2.0 |
| cone | 10-20 | fused_calib | 131 | 49 | 15.3 | 12.6 to 18.3 | 14.2 |
| cone | 20-30 | size | 152 | 46 | 39.9 | 36.4 to 44.7 | 39.9 |
| cone | 20-30 | ground_calib | 156 | 46 | 9.7 | 8.0 to 12.3 | 3.6 |
| cone | 20-30 | fused_calib | 156 | 46 | 24.8 | 20.7 to 30.4 | 24.8 |
| cone | 30+ | size | 125 | 39 | 38.9 | 34.8 to 44.4 | 38.9 |
| cone | 30+ | ground_calib | 125 | 39 | 27.6 | 18.8 to 42.3 | 25.7 |
| cone | 30+ | fused_calib | 127 | 39 | 35.7 | 30.8 to 39.3 | 35.7 |
| barrier | 0-10 (thin) | size | 10 | 6 | 18.6 | 16.9 to 20.2 | -18.6 |
| barrier | 0-10 (thin) | ground_calib | 15 | 9 | 2.4 | 1.7 to 3.0 | 0.5 |
| barrier | 0-10 (thin) | fused_calib | 15 | 9 | 2.6 | 2.1 to 3.7 | -2.5 |
| barrier | 10-20 | size | 40 | 22 | 16.5 | 15.5 to 17.7 | -16.5 |
| barrier | 10-20 | ground_calib | 52 | 27 | 12.4 | 3.9 to 18.0 | 12.4 |
| barrier | 10-20 | fused_calib | 52 | 27 | 5.4 | 4.1 to 9.2 | -3.6 |
| barrier | 20-30 | size | 34 | 19 | 14.5 | 11.4 to 17.8 | -14.5 |
| barrier | 20-30 | ground_calib | 34 | 19 | 43.8 | 5.7 to 79.0 | 43.8 |
| barrier | 20-30 | fused_calib | 34 | 19 | 9.6 | 7.1 to 13.1 | -9.6 |
| barrier | 30+ | size | 243 | 25 | 12.0 | 2.9 to 18.5 | -12.0 |
| barrier | 30+ | ground_calib | 246 | 26 | 18.8 | 4.7 to 23.0 | -5.0 |
| barrier | 30+ | fused_calib | 246 | 26 | 12.3 | 1.5 to 15.5 | -12.3 |
<!-- END distance_gt -->

### Distance error with detector boxes (nuScenes mini)

Same table, with the box coming from the detector and matched to a ground truth box at IoU 0.5 and the same class. Recall of that match:

<!-- BEGIN matching -->
| class | gt_boxes | matched | recall |
|---|---|---|---|
| cone | 449 | 173 | 0.385 |
| barrier | 351 | 8 | 0.023 |
<!-- END matching -->

<!-- BEGIN distance_detected -->
| class | range_m | estimator | boxes | objects | median_abs_err_pct | 95% CI | bias_pct |
|---|---|---|---|---|---|---|---|
| cone | 0-10 (thin) | size | 22 | 9 | 49.8 | 48.3 to 54.8 | 49.8 |
| cone | 0-10 (thin) | ground_calib | 22 | 9 | 3.1 | 2.3 to 3.7 | -0.9 |
| cone | 0-10 (thin) | fused_calib | 22 | 9 | 4.7 | 3.2 to 7.4 | 4.7 |
| cone | 10-20 | size | 82 | 38 | 50.8 | 49.5 to 52.2 | 50.8 |
| cone | 10-20 | ground_calib | 83 | 38 | 7.8 | 4.9 to 10.4 | 6.3 |
| cone | 10-20 | fused_calib | 83 | 38 | 21.5 | 17.4 to 24.7 | 21.1 |
| cone | 20-30 | size | 47 | 25 | 50.5 | 49.4 to 55.3 | 50.5 |
| cone | 20-30 | ground_calib | 47 | 25 | 8.9 | 5.7 to 17.3 | 7.9 |
| cone | 20-30 | fused_calib | 47 | 25 | 32.0 | 28.2 to 35.7 | 32.0 |
| cone | 30+ (thin) | size | 21 | 9 | 52.2 | 50.3 to 56.6 | 52.2 |
| cone | 30+ (thin) | ground_calib | 21 | 9 | 17.7 | 7.3 to 21.6 | 6.0 |
| cone | 30+ (thin) | fused_calib | 21 | 9 | 39.6 | 32.9 to 46.8 | 39.6 |
| barrier | 0-10 (thin) | ground_calib | 1 | 1 | 0.7 |  | 0.7 |
| barrier | 0-10 (thin) | fused_calib | 1 | 1 | 0.7 |  | 0.7 |
| barrier | 10-20 (thin) | size | 3 | 2 | 15.5 |  | -15.5 |
| barrier | 10-20 (thin) | ground_calib | 4 | 3 | 6.6 | 1.5 to 30.6 | 6.5 |
| barrier | 10-20 (thin) | fused_calib | 4 | 3 | 1.5 | 1.1 to 23.7 | -1.5 |
| barrier | 20-30 (thin) | size | 2 | 1 | 25.3 |  | -25.3 |
| barrier | 20-30 (thin) | ground_calib | 2 | 1 | 14.8 |  | 14.8 |
| barrier | 20-30 (thin) | fused_calib | 2 | 1 | 19.2 |  | -19.2 |
<!-- END distance_detected -->

### Geometry checks

The mounted camera height and pitch come from the nuScenes calibration. A ground plane fitted to the bottoms of all vehicles, pedestrians and movable objects in each scene is kept as a diagnostic (`ground_fit` in the CSV): it disagrees with the mount in several scenes, which is why the deployed estimator uses the mount values. The second table compares the size prior with the box heights annotated in the mini scenes. The prior is a trainval median and was not tuned on the mini scenes.

<!-- BEGIN geometry -->
| scene | location | mount_height_m | mount_pitch_deg | fit_height_m | fit_pitch_deg | fit_inliers |
|---|---|---|---|---|---|---|
| scene-0061 | singapore-onenorth | 1.511 | 0.32 | 1.328 | 1.07 | 1583 |
| scene-0103 | boston-seaport | 1.495 | -0.49 | 1.544 | -0.47 | 669 |
| scene-0553 | boston-seaport | 1.495 | -0.49 | 1.378 | -0.51 | 682 |
| scene-0655 | boston-seaport | 1.495 | -0.49 | 1.515 | -0.31 | 746 |
| scene-0757 | boston-seaport | 1.495 | -0.49 | 1.754 | 1.43 | 217 |
| scene-0796 | singapore-queenstown | 1.511 | 0.32 | 1.559 | 1.15 | 92 |
| scene-0916 | singapore-queenstown | 1.511 | 0.32 | 1.754 | 1.67 | 462 |
| scene-1077 | singapore-hollandvillage | 1.511 | 0.32 | 1.457 | 0.49 | 254 |
| scene-1094 | singapore-hollandvillage | 1.511 | 0.32 | 1.533 | -0.0 | 247 |
| scene-1100 | singapore-hollandvillage | 1.511 | 0.32 | 2.085 | 2.21 | 294 |

RMS difference between fitted ground pitch and mount pitch: 1.02 deg.

| class | prior_median_m | mini_annotation_median_m | mini_implied_from_pixels_median_m | boxes | objects |
|---|---|---|---|---|---|
| cone | 1.122 | 0.754 | 0.802 | 418 | 68 |
| barrier | 0.98 | 1.091 | 1.138 | 327 | 36 |
<!-- END geometry -->

### Edge optimization

Model: YOLO26n, 640 px, batch 1, 300 ROADWork val images after 30 warm up images. Times are per image from Ultralytics (preprocess, inference, postprocess). `fps_end_to_end` uses the total, `fps_model_only` the inference time alone. mAP is on the ROADWork val set. `speedup_vs_baseline` compares CPU rows with PyTorch FP32 on CPU and GPU rows with PyTorch FP32 on GPU. All INT8 models are calibrated on 64 training images: MinMax static quantization of the convolutions for ONNX Runtime, NNCF for OpenVINO, ModelOpt for TensorRT. Ultralytics recommends 300 or more, so the INT8 numbers are probably a little pessimistic.

<!-- BEGIN benchmark -->
| name | precision | size_mb | total_ms | fps_end_to_end | inference_ms | fps_model_only | mAP50 | mAP50-95 | speedup_vs_baseline |
|---|---|---|---|---|---|---|---|---|---|
| pt_fp32_cpu | fp32 | 5.47 | 31.04 | 32.2 | 29.01 | 34.5 | 0.4836 | 0.2628 | 1.0 |
| pt_fp32_gpu | fp32 | 5.47 | 17.98 | 55.6 | 14.26 | 70.1 | 0.4836 | 0.2628 | 1.0 |
| pt_fp16_gpu | fp16 | 5.47 | 20.11 | 49.7 | 16.14 | 61.9 | 0.4802 | 0.2615 | 0.89 |
| onnx_fp32_cpu | fp32 | 9.86 | 28.03 | 35.7 | 25.47 | 39.3 | 0.4795 | 0.2592 | 1.11 |
| onnx_int8_cpu | int8 | 3.01 | 33.85 | 29.5 | 31.31 | 31.9 | 0.4528 | 0.241 | 0.92 |
| openvino_fp32_cpu | fp32 | 10.02 | 19.33 | 51.7 | 16.75 | 59.7 | 0.4794 | 0.2592 | 1.61 |
| openvino_int8_cpu | int8 | 3.32 | 12.28 | 81.4 | 9.82 | 101.8 | 0.4728 | 0.2517 | 2.53 |
| trt_fp16_gpu | fp16 | 61.56 | 4.76 | 210.1 | 1.89 | 528.9 | 0.4799 | 0.2583 | 3.78 |
| trt_int8_gpu | int8 | 38.45 | 5.51 | 181.6 | 2.31 | 433.3 | 0.4727 | 0.2533 | 3.26 |

| setting | value |
|---|---|
| cpu_model | AMD Ryzen 7 5800H with Radeon Graphics |
| logical_cpus | 12 |
| gpu | NVIDIA GeForce RTX 3050 Laptop GPU |
| ultralytics | 8.4.225 |
| onnxruntime | 1.32.0 |
| tensorrt | 11.5.0.63 |
<!-- END benchmark -->

OpenVINO INT8 is the best CPU option: 2.5x faster end to end than PyTorch, 3.3 MB, and 1.1 mAP50-95 points lower. ONNX Runtime INT8 is also small (3.0 MB, 1.8 points below ONNX FP32) but slower than its FP32 version on this CPU. On the GPU, TensorRT FP16 reaches 210 FPS end to end, 3.8x PyTorch FP32, for a 0.5 point loss. TensorRT INT8 is not faster than FP16 here, and 1.0 point below PyTorch FP32. FP16 in plain PyTorch is slower than FP32 on the GPU for a model this small. The size column for TensorRT is the engine file, which includes runtime data, so it is not comparable with the other rows.

### Extras

**Bird's-eye view.** A ground plane homography built from the camera intrinsics, height and pitch maps pixels to road coordinates and back. Error of the box-bottom position against nuScenes ground truth:

<!-- BEGIN bev -->
| class | range_m | boxes | objects | median_abs_lateral_err_m | median_abs_depth_err_m | thin |
|---|---|---|---|---|---|---|
| cone | 0-10 | 26 | 12 | 0.07 | 0.29 | False |
| cone | 10-20 | 131 | 49 | 0.27 | 0.83 | False |
| cone | 20-30 | 156 | 46 | 0.47 | 2.39 | False |
| cone | 30+ | 125 | 39 | 0.66 | 9.89 | False |
| barrier | 0-10 | 10 | 6 | 0.18 | 0.65 | True |
| barrier | 10-20 | 55 | 28 | 0.45 | 1.31 | False |
| barrier | 20-30 | 35 | 19 | 1.22 | 7.5 | False |
| barrier | 30+ | 247 | 26 | 0.69 | 13.36 | False |
<!-- END bev -->

![bev](docs/bev_example.jpg)

**Epipolar geometry.** SIFT matches between CAM_FRONT sweeps 3 frames apart, fundamental and essential matrices with RANSAC, compared with the matrices computed from the nuScenes ego poses and calibration.

<!-- BEGIN epipolar -->
| metric | value |
|---|---|
| pairs | 71.0 |
| median_baseline_m | 2.133 |
| median_inliers | 709.0 |
| median_sampson_est_px | 0.209 |
| median_sampson_gt_px | 0.843 |
| median_rotation_error_deg | 0.101 |
| median_direction_error_deg | 1.006 |
| p90_rotation_error_deg | 0.21 |
| p90_direction_error_deg | 2.271 |
<!-- END epipolar -->

![epipolar](docs/epipolar_example.jpg)

**Optical flow.** Dense Farneback flow, with the scale change of each box taken from an affine fit of the flow inside it. It is compared with the scale change computed from the ego poses for static cones and barriers, and converted to time to collision.

<!-- BEGIN flow -->
| metric | value |
|---|---|
| boxes | 315.0 |
| objects | 80.0 |
| spearman_s_hat_vs_s_gt | -0.036 |
| median_abs_rel_err_expansion | 0.759 |
| median_abs_rel_err_ttc | 0.41 |
| fraction_s_hat_positive | 0.679 |
| 0-20 m / boxes | 185.0 |
| 0-20 m / objects | 69.0 |
| 0-20 m / spearman_s_hat_vs_s_gt | -0.094 |
| 0-20 m / median_abs_rel_err_expansion | 0.899 |
| 0-20 m / median_abs_rel_err_ttc | 0.523 |
| 0-20 m / fraction_s_hat_positive | 0.605 |
| 20+ m / boxes | 130.0 |
| 20+ m / objects | 60.0 |
| 20+ m / spearman_s_hat_vs_s_gt | 0.211 |
| 20+ m / median_abs_rel_err_expansion | 0.58 |
| 20+ m / median_abs_rel_err_ttc | 0.333 |
| 20+ m / fraction_s_hat_positive | 0.785 |
<!-- END flow -->

![flow](docs/flow_example.jpg)

## Limitations

- The size prior depends on the site. Cone heights differ between regions and the mini scenes sit away from the trainval median, which shows up as a bias in the size rows.
- Ground distance degrades with range because a fixed pitch error becomes a large relative error at small depression angles. It assumes a flat road.
- Only 6 mini scenes contain cones or barriers, so far range bins rest on few objects. Thin bins are marked.
- The detector is trained on road work imagery and evaluated for distance on nuScenes without fine tuning, so the matched recall is also a domain shift measurement.
- Barriers are rarely matched on nuScenes with the detector boxes, so the barrier rows in the detector-box table rest on a handful of boxes.
- The flow-based scale change does not follow ground truth on boxes this small (rank correlation near zero), so the flow code works but is not a usable time to collision signal here.
- Not done: INT8 and TensorRT results, YOLO26s comparison (training was stopped for time), pruning, RAFT flow, stereo depth.

## Reproduce

```
pip install -r requirements.txt
python -m navdet.data.roadwork
python -m navdet.data.coco_stop_signs
python -m navdet.data.pseudo_stop_signs
python train.py --name n --batch 16 --epochs 120 --workers 4
python -m navdet.data.nuscenes_gt
bash scripts/run_all.sh
python -m navdet.report
```

Run on an image, folder or video:

```
python -m navdet.infer --weights weights/yolo26n_navdet.pt --source path/to/media --out outputs
```

Data lives under `~/data` (`roadwork`, `coco`, `navdet`, `nuscenes`). Tests: `python -m pytest -q`.

## Contact

- Name: Kartikey Tiwari
- GitHub: [kartikeyy12](https://github.com/kartikeyy12)
- Phone: +91 9236576785 (call), +91 7084051551 (WhatsApp)
- Email: kartikey120207@gmail.com
