#!/usr/bin/env bash
cd "$(dirname "$0")/.."
mkdir -p results docs weights
: > results/run_failures.txt
step() {
  echo "== $*"
  "$@" || echo "FAILED: $*" | tee -a results/run_failures.txt
}

[ -f weights/yolo26n_navdet.pt ] || cp ~/data/runs/n/weights/best.pt weights/yolo26n_navdet.pt
[ -f results/nuscenes_mini_gt.csv ] || step python -m navdet.data.nuscenes_gt

step python -m pytest -q
step ruff check .
step python -m navdet.evaluate --weights weights/yolo26n_navdet.pt --name n
if [ -z "$SKIP_BENCH" ]; then
  step python -m navdet.optimize.benchmark --weights weights/yolo26n_navdet.pt
fi
step python -m navdet.geometry.evaluate_distance --boxes gt
step python -m navdet.geometry.evaluate_distance --boxes detected --match-iou 0.3 --weights weights/yolo26n_navdet.pt
step python -m navdet.demo --weights weights/yolo26n_navdet.pt
step python -m navdet.geometry.bev
step python -m navdet.geometry.epipolar
step python -m navdet.track.flow
step python -m navdet.report
echo "== done, failures:"
cat results/run_failures.txt
