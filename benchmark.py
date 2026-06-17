"""
Benchmark: compare detection backends (YOLO-World vs Open Images V7) on the
sample clips in assets/.

No ground-truth labels are available, so this reports PROXY metrics that map to
what the fill-detection pipeline needs:

  detection_rate  % of sampled frames where a bin was found (gaps force fallback)
  avg_conf        mean confidence of the primary bin (calibration / separability)
  avg_bins/frame  >1 hints at fragmented or false-positive boxes
  box_stability   mean IoU of the primary bin box between consecutive frames
                  (higher = steadier ROI = steadier fill reading)
  fps             inference throughput on this machine

Usage:
    python benchmark.py
    python benchmark.py --stride 2 --videos assets/v1.mp4 assets/v2.mp4
"""
import argparse
import glob
import time

import cv2
import numpy as np

import config
from detector.waste_detector import WasteDetector


def iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def primary_bin(bboxes):
    """Largest bin box (x, y, w, h), or None."""
    if not bboxes:
        return None
    return max(bboxes, key=lambda b: b[2] * b[3])


def run(model_path, video, stride):
    det = WasteDetector(model_path=model_path)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return None

    frame_idx = 0
    sampled = 0
    hits = 0
    confs = []
    bins_per_frame = []
    ious = []
    prev_box = None
    infer_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % stride != 0:
            continue
        sampled += 1

        t0 = time.perf_counter()
        detections, bboxes = det.detect_objects(frame)
        infer_time += time.perf_counter() - t0

        bins_per_frame.append(len(bboxes))
        box = primary_bin(bboxes)
        if box is not None:
            hits += 1
            # confidence of the bin detections this frame
            frame_confs = [d["confidence"] for d in detections if d["is_target_bin"]]
            if frame_confs:
                confs.append(max(frame_confs))
            if prev_box is not None:
                ious.append(iou(prev_box, box))
            prev_box = box
        # note: we only chain IoU across consecutive *detected* frames

    cap.release()

    return {
        "sampled": sampled,
        "detection_rate": hits / sampled if sampled else 0.0,
        "avg_conf": float(np.mean(confs)) if confs else 0.0,
        "avg_bins": float(np.mean(bins_per_frame)) if bins_per_frame else 0.0,
        "box_stability": float(np.mean(ious)) if ious else 0.0,
        "fps": sampled / infer_time if infer_time else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3, help="Sample every Nth frame")
    ap.add_argument("--videos", nargs="*", default=None, help="Video paths (default: assets/*.mp4)")
    args = ap.parse_args()

    videos = args.videos or sorted(glob.glob("assets/*.mp4"))
    backends = {"world": config.WORLD_MODEL, "oiv7": config.OIV7_MODEL}

    print(f"\nBenchmark — stride={args.stride}, {len(videos)} clip(s)\n")
    header = (
        f"{'video':<34} {'model':<6} {'det.rate':>9} {'avg.conf':>9} "
        f"{'bins/fr':>8} {'stability':>10} {'fps':>7}"
    )

    for video in videos:
        print("=" * len(header))
        print(f"{video}")
        print("-" * len(header))
        print(header)
        for name, path in backends.items():
            r = run(path, video, args.stride)
            if r is None:
                print(f"  could not open {video}")
                continue
            print(
                f"{'':<34} {name:<6} {r['detection_rate']*100:>8.1f}% "
                f"{r['avg_conf']:>9.3f} {r['avg_bins']:>8.2f} "
                f"{r['box_stability']:>10.3f} {r['fps']:>7.1f}"
            )
        print()


if __name__ == "__main__":
    main()
