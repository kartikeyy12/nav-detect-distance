# nav-detect-distance

Detects traffic cones, barriers and stop signs in images and video and writes the estimated distance on each box, for example `Cone, 12.4m`. Distance comes from geometry: an object size prior, calibrated on the fly from nearby objects, and the ground plane, fused in log space. The detector is YOLO26n, exported and benchmarked for edge use.

![demo](docs/demo.gif)

Demo frames are nuScenes mini scene-0061 (CAM_FRONT, left) with the estimated positions in a bird's-eye view (right). nuScenes is CC BY-NC-SA 4.0, used here for non-commercial demonstration.

## Method

- **Detector.** YOLO26n fine-tuned from COCO weights at 640 px. Seven classes are trained: cone, barrier, stop sign, and four confusers (drum, tubular marker, vertical panel, fence) that are dropped at inference. Training stopped early at epoch 93, best epoch 73.
- **Size distance.** `Z = f * H / h_px`, with `H` the per-class median height from nuScenes trainval (606 scenes, mini scenes excluded). The stop sign height is the 0.762 m (30 in) standard sign and its spread is an assumption.
- **Ground distance.** From the box bottom, camera height and pitch: `Z = h / (sin p + ((v - cy) / f) cos p)`. Not used for stop signs, whose box does not touch the ground, or for boxes cut by the image bottom.
- **Fusion.** Inverse variance weighting of the two estimates in log space. Size variance is the prior spread plus a 2 px box error. Ground variance comes from a 2 px error and a 1.0 degree pitch error. The pitch figure is the RMS difference between per-scene fitted ground pitch and the mounted camera pitch on the nuScenes mini scenes (table below).
- **Adaptive size prior.** The nuScenes height is the annotation box height, which is larger than the box the detector draws, so the fixed prior reads about 50 percent high. For cones and barriers the inference script therefore replaces `H` with the median height implied by the ground distance (`Z_ground * h_px / f`) of the other cones or barriers seen so far at 4 to 25 m: earlier frames and the rest of the current frame, never the object itself. It needs three such samples. Until then the prior keeps its value with a 50 percent spread, so the estimate follows the ground distance. `--no-calibrate` turns it off.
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

Relative error against nuScenes depth, per range bin. Cone is scored against box center depth, barrier against its nearest face. The 95 percent interval is a bootstrap over physical objects, not frames, because a cone seen in 20 frames is one sample. Bins marked thin have under 10 objects. `size` is the size prior alone, `ground_calib` uses the calibrated camera height and pitch, `fused_calib` combines them. `size_adaptive`, `fused_adaptive` and `fused_online` use the adaptive size prior from the Method section. `fused_adaptive` calibrates from the whole scene, including later frames, so it is not causal. `fused_online` only uses frames up to the current one, as the inference script does, so it is the number to read. With the fixed prior, `fused_calib` is worse than `ground_calib` for cones from 10 m on, because the prior is 30 to 60 percent too high for these boxes. `fused_online` removes most of that: for cones the median error is under 8 percent up to 30 m and 12 percent beyond, against 28 percent for ground only.

<!-- BEGIN distance_gt -->
| class | range_m | estimator | boxes | objects | median_abs_err_pct | 95% CI | bias_pct |
|---|---|---|---|---|---|---|---|
| cone | 0-10 | size | 24 | 10 | 31.2 | 24.8 to 37.6 | 31.2 |
| cone | 0-10 | ground_calib | 26 | 12 | 3.6 | 2.2 to 5.0 | -3.4 |
| cone | 0-10 | fused_calib | 26 | 12 | 3.2 | 2.4 to 4.3 | -0.8 |
| cone | 0-10 | fused_adaptive | 26 | 12 | 3.7 | 1.4 to 5.9 | -3.7 |
| cone | 0-10 | fused_online | 26 | 12 | 4.0 | 1.5 to 7.4 | -1.7 |
| cone | 10-20 | size | 117 | 48 | 41.6 | 39.4 to 45.8 | 41.6 |
| cone | 10-20 | ground_calib | 131 | 49 | 5.9 | 4.3 to 8.0 | 2.0 |
| cone | 10-20 | fused_calib | 131 | 49 | 15.3 | 12.4 to 18.3 | 14.2 |
| cone | 10-20 | fused_adaptive | 131 | 49 | 4.4 | 3.3 to 5.2 | 2.5 |
| cone | 10-20 | fused_online | 131 | 49 | 5.3 | 3.7 to 7.4 | 3.0 |
| cone | 20-30 | size | 152 | 46 | 39.9 | 36.4 to 45.4 | 39.9 |
| cone | 20-30 | ground_calib | 156 | 46 | 9.7 | 7.8 to 12.3 | 3.6 |
| cone | 20-30 | fused_calib | 156 | 46 | 24.8 | 20.8 to 30.2 | 24.8 |
| cone | 20-30 | fused_adaptive | 156 | 46 | 5.4 | 3.8 to 6.5 | 2.8 |
| cone | 20-30 | fused_online | 156 | 46 | 7.8 | 5.9 to 9.6 | 4.2 |
| cone | 30+ | size | 125 | 39 | 38.9 | 34.8 to 44.1 | 38.9 |
| cone | 30+ | ground_calib | 125 | 39 | 27.6 | 18.8 to 42.0 | 25.7 |
| cone | 30+ | fused_calib | 127 | 39 | 35.7 | 31.0 to 39.6 | 35.7 |
| cone | 30+ | fused_adaptive | 127 | 39 | 5.5 | 3.2 to 6.4 | 2.5 |
| cone | 30+ | fused_online | 127 | 39 | 12.3 | 7.8 to 21.1 | 7.9 |
| barrier | 0-10 (thin) | size | 10 | 6 | 18.6 | 16.9 to 20.4 | -18.6 |
| barrier | 0-10 (thin) | ground_calib | 15 | 9 | 2.4 | 1.7 to 3.0 | 0.5 |
| barrier | 0-10 (thin) | fused_calib | 15 | 9 | 2.6 | 2.1 to 3.7 | -2.5 |
| barrier | 0-10 (thin) | fused_adaptive | 15 | 9 | 2.1 | 1.5 to 3.1 | 0.5 |
| barrier | 0-10 (thin) | fused_online | 15 | 9 | 2.1 | 1.5 to 3.0 | 0.5 |
| barrier | 10-20 | size | 40 | 22 | 16.5 | 15.1 to 17.7 | -16.5 |
| barrier | 10-20 | ground_calib | 52 | 27 | 12.4 | 3.9 to 18.0 | 12.4 |
| barrier | 10-20 | fused_calib | 52 | 27 | 5.4 | 4.0 to 9.2 | -3.6 |
| barrier | 10-20 | fused_adaptive | 52 | 27 | 6.6 | 5.2 to 8.5 | 6.6 |
| barrier | 10-20 | fused_online | 52 | 27 | 4.4 | 3.0 to 7.0 | 4.4 |
| barrier | 20-30 | size | 34 | 19 | 14.5 | 11.4 to 17.5 | -14.5 |
| barrier | 20-30 | ground_calib | 34 | 19 | 43.8 | 5.7 to 76.5 | 43.8 |
| barrier | 20-30 | fused_calib | 34 | 19 | 9.6 | 7.1 to 13.1 | -9.6 |
| barrier | 20-30 | fused_adaptive | 34 | 19 | 9.2 | 5.0 to 13.6 | 9.2 |
| barrier | 20-30 | fused_online | 34 | 19 | 6.1 | 1.4 to 10.0 | 6.1 |
| barrier | 30+ | size | 243 | 25 | 12.0 | 1.9 to 19.6 | -12.0 |
| barrier | 30+ | ground_calib | 246 | 26 | 18.8 | 4.8 to 23.2 | -5.0 |
| barrier | 30+ | fused_calib | 246 | 26 | 12.3 | 2.2 to 14.6 | -12.3 |
| barrier | 30+ | fused_adaptive | 246 | 26 | 11.1 | 1.3 to 17.1 | -1.4 |
| barrier | 30+ | fused_online | 246 | 26 | 8.8 | 1.3 to 16.8 | -1.5 |
<!-- END distance_gt -->

### Distance error with detector boxes (nuScenes mini)

Same table, with the box coming from the detector (640 px, confidence 0.25) and matched to a ground truth box of the same class at IoU 0.3. The nuScenes box is the projection of a 3D cuboid and is looser than the object, so the usual 0.5 rejects correct detections: cone recall is 0.385 at IoU 0.5 and 0.695 at 0.3. `visible_day` leaves out ground truth boxes that a closer car or pedestrian covers by 30 percent or more, and night scenes. Running the detector at 960 px raises cone recall at IoU 0.3 to 0.773 (0.796 visible_day) with similar ground distance errors, and leaves barrier recall unchanged. Recall of that match:

<!-- BEGIN matching -->
Matching at IoU 0.3, inference size 640 px.

| class | subset | gt_boxes | matched | recall |
|---|---|---|---|---|
| cone | all | 449 | 312 | 0.695 |
| cone | visible_day | 412 | 298 | 0.723 |
| barrier | all | 351 | 14 | 0.04 |
| barrier | visible_day | 235 | 14 | 0.06 |
<!-- END matching -->

<!-- BEGIN distance_detected -->
| class | range_m | estimator | boxes | objects | median_abs_err_pct | 95% CI | bias_pct |
|---|---|---|---|---|---|---|---|
| cone | 0-10 (thin) | size | 22 | 9 | 49.8 | 48.3 to 54.8 | 49.8 |
| cone | 0-10 | ground_calib | 23 | 10 | 3.0 | 2.3 to 3.7 | -1.4 |
| cone | 0-10 | fused_calib | 23 | 10 | 4.1 | 2.9 to 7.4 | 4.1 |
| cone | 0-10 | fused_adaptive | 23 | 10 | 2.6 | 1.1 to 3.0 | -0.6 |
| cone | 0-10 | fused_online | 23 | 10 | 2.9 | 2.4 to 4.9 | 1.4 |
| cone | 10-20 | size | 110 | 45 | 52.1 | 50.8 to 54.2 | 52.1 |
| cone | 10-20 | ground_calib | 111 | 45 | 7.0 | 4.7 to 8.7 | 2.4 |
| cone | 10-20 | fused_calib | 111 | 45 | 20.1 | 17.4 to 22.8 | 19.9 |
| cone | 10-20 | fused_adaptive | 111 | 45 | 3.8 | 2.7 to 5.4 | 2.0 |
| cone | 10-20 | fused_online | 111 | 45 | 6.4 | 4.9 to 8.6 | 5.0 |
| cone | 20-30 | size | 123 | 42 | 58.6 | 55.4 to 60.5 | 58.6 |
| cone | 20-30 | ground_calib | 125 | 42 | 7.4 | 5.6 to 10.1 | 4.2 |
| cone | 20-30 | fused_calib | 125 | 42 | 31.4 | 29.7 to 36.8 | 31.4 |
| cone | 20-30 | fused_adaptive | 125 | 42 | 6.2 | 4.3 to 7.9 | 5.3 |
| cone | 20-30 | fused_online | 125 | 42 | 7.4 | 6.0 to 10.2 | 7.1 |
| cone | 30+ | size | 51 | 19 | 59.4 | 53.8 to 76.2 | 59.4 |
| cone | 30+ | ground_calib | 51 | 19 | 14.0 | 9.7 to 21.0 | 4.8 |
| cone | 30+ | fused_calib | 51 | 19 | 42.2 | 39.6 to 48.3 | 42.2 |
| cone | 30+ | fused_adaptive | 51 | 19 | 8.2 | 6.9 to 13.6 | 8.1 |
| cone | 30+ | fused_online | 51 | 19 | 18.0 | 9.2 to 22.0 | 18.0 |
| barrier | 0-10 (thin) | size | 1 | 1 | 24.0 |  | -24.0 |
| barrier | 0-10 (thin) | ground_calib | 4 | 4 | 9.5 | 0.7 to 13.3 | -3.2 |
| barrier | 0-10 (thin) | fused_calib | 4 | 4 | 4.0 | 0.7 to 13.3 | -3.9 |
| barrier | 0-10 (thin) | fused_adaptive | 4 | 4 | 10.3 | 0.7 to 14.1 | -3.2 |
| barrier | 0-10 (thin) | fused_online | 4 | 4 | 10.3 | 0.7 to 14.1 | -3.2 |
| barrier | 10-20 (thin) | size | 5 | 4 | 22.1 | 15.5 to 34.1 | -22.1 |
| barrier | 10-20 (thin) | ground_calib | 6 | 5 | 10.5 | 1.5 to 18.9 | 10.5 |
| barrier | 10-20 (thin) | fused_calib | 6 | 5 | 5.7 | 1.3 to 23.7 | -5.7 |
| barrier | 10-20 (thin) | fused_adaptive | 6 | 5 | 11.9 | 1.8 to 23.2 | 11.9 |
| barrier | 10-20 (thin) | fused_online | 6 | 5 | 14.0 | 3.5 to 23.2 | 14.0 |
| barrier | 20-30 (thin) | size | 2 | 1 | 25.3 |  | -25.3 |
| barrier | 20-30 (thin) | ground_calib | 2 | 1 | 14.8 |  | 14.8 |
| barrier | 20-30 (thin) | fused_calib | 2 | 1 | 19.2 |  | -19.2 |
| barrier | 20-30 (thin) | fused_adaptive | 2 | 1 | 10.3 |  | 10.3 |
| barrier | 20-30 (thin) | fused_online | 2 | 1 | 3.5 |  | 0.3 |
| barrier | 30+ (thin) | size | 1 | 1 | 20.9 |  | -20.9 |
| barrier | 30+ (thin) | ground_calib | 1 | 1 | 13.2 |  | 13.2 |
| barrier | 30+ (thin) | fused_calib | 1 | 1 | 17.9 |  | -17.9 |
| barrier | 30+ (thin) | fused_adaptive | 1 | 1 | 16.5 |  | 16.5 |
| barrier | 30+ (thin) | fused_online | 1 | 1 | 4.4 |  | -4.4 |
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
- Barriers are the weak class on nuScenes. Recall at IoU 0.3 is 0.04 (0.06 for visible daytime barriers) against 0.70 for cones, and the barrier distance rows rest on 14 boxes. The sheet below shows why: many ground truth barriers sit behind cars or pedestrians, some are night frames, far ones are single segments of a barrier line that the detector calls a drum, and for 160 of 235 visible daytime barriers no detection of any class overlaps the box. A larger inference size does not help. The 1,800 ROADWork training images do not cover this barrier type, so more training data is the fix, not a threshold.
- The adaptive size prior needs three cones or barriers between 4 and 25 m, and its calibration inherits the flat road and mount assumptions of the ground estimate. On detector boxes beyond 30 m, `fused_online` (18 percent) is not better than ground only (14 percent) and the intervals overlap. The 50 percent spread used before calibration was chosen after seeing that the fixed prior reads about 50 percent high on these boxes, and everything was evaluated on 6 scenes.
- The flow-based scale change does not follow ground truth on boxes this small (rank correlation near zero), so the flow code works but is not a usable time to collision signal here.
- Not done: INT8 and TensorRT results, YOLO26s comparison (training was stopped for time), pruning, RAFT flow, stereo depth.

![barrier sheet](docs/barrier_gallery.jpg)

Green is nuScenes ground truth, red is the detector at confidence 0.05 and above, for 12 barriers spread over the scenes.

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
