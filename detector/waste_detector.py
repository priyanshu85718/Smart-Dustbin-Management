"""
Waste Detector — YOLOv8 object detection + image-processing-based overflow estimation.

Detection strategy:
  1. YOLOv8 detects objects in each frame (general objects from COCO dataset).
  2. We look for "waste-related" detections near/above the bin area.
  3. Image processing (edge detection + contour analysis) estimates fill level
     within a user-defined or auto-detected ROI.
  4. If fill level exceeds threshold → bin is overflowing.
"""
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics import YOLOWorld
import config
from utils.logger import setup_logger

logger = setup_logger("waste_detector")

# COCO classes that could indicate waste/clutter near bins
WASTE_RELATED_CLASSES = {
    "bottle", "cup", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "handbag", "suitcase", "sports ball", "book", "cell phone",
    "fork", "knife", "spoon",
}


class WasteDetector:
    """Detects dustbin overflow using YOLOv8 + image processing."""

    def __init__(self, model_path: str = "yolov8s-world.pt", confidence: float | None = None):
        logger.info(f"Loading YOLO model: {model_path}")
        mp = model_path.lower()

        if "world" in mp:
            # YOLO-World: zero-shot, prompt-driven vocabulary. Scores run low, so it
            # needs a low model floor / low bin threshold or it returns nothing.
            self.backend = "world"
            self.model = YOLOWorld(model_path)
            self.target_classes = config.TARGET_CLASSES
            self.bag_classes = config.WORLD_BAG_CLASSES
            self.person_classes = config.PERSON_CLASSES
            self.lid_classes = config.LID_CLASSES
            self.waste_classes = WASTE_RELATED_CLASSES
            self.model.set_classes(
                self.target_classes + self.bag_classes
                + self.person_classes + self.lid_classes + list(self.waste_classes)
            )
            default_conf = config.WORLD_CONFIDENCE
            self.bin_conf = config.WORLD_BIN_CONFIDENCE
        elif "oiv7" in mp:
            # Open Images V7: trained, calibrated scores; a real "Waste container" class.
            self.backend = "oiv7"
            self.model = YOLO(model_path)
            self.target_classes = config.OIV7_TARGET_CLASSES
            self.bag_classes = config.OIV7_BAG_CLASSES
            self.person_classes = config.OIV7_PERSON_CLASSES
            self.lid_classes = [] # OIV7 doesn't easily target 'lid' specifically without fine-tuning
            self.waste_classes = config.OIV7_WASTE_CLASSES
            default_conf = config.OIV7_CONFIDENCE
            self.bin_conf = config.OIV7_BIN_CONFIDENCE
        else:
            # Plain COCO-trained YOLO (fallback).
            self.backend = "coco"
            self.model = YOLO(model_path)
            self.target_classes = config.TARGET_CLASSES
            self.bag_classes = []
            self.person_classes = config.PERSON_CLASSES
            self.waste_classes = WASTE_RELATED_CLASSES
            default_conf = config.OIV7_CONFIDENCE
            self.bin_conf = config.OIV7_BIN_CONFIDENCE

        # Use the backend default unless an explicit floor was passed in.
        self.confidence = default_conf if confidence is None else confidence

        logger.info(
            f"Detection backend: {self.backend} | model_conf={self.confidence} | "
            f"bin_conf={self.bin_conf} | bin classes: {self.target_classes}"
        )

        self.reference_frame = None
        self.reset_reference()

    def reset_reference(self) -> None:
        """Clear the reference background. Call this before processing a new source
        so backgrounds never leak between videos/cameras."""
        self.reference_frame = None
        self._ref_accumulator = None     # running sum of grayscale frames (float64)
        self._ref_frames_seen = 0
        # Persistent-diff state (static new object above the rim).
        self._persist_map = None         # per-pixel EMA of "new vs reference AND static frame-to-frame"
        self._persist_prev_gray = None   # previous processed frame (grayscale/blurred)

    def update_persistence(self, frame: np.ndarray) -> None:
        """Update the per-pixel persistent-diff map (see PERSIST_* in config).

        A pixel scores high only when it is BOTH different from the clean reference
        (something new is there) AND static versus the previous processed frame (it
        isn't a moving person or a panning background). The EMA means a parked new
        object converges toward 1.0 while transient/moving pixels stay low. Call once
        per processed frame, after the reference is built.
        """
        if not getattr(config, "PERSIST_OVERFLOW_ENABLED", True):
            return
        if self.reference_frame is None:
            return
        gray = self._to_reference_gray(frame)
        if gray.shape != self.reference_frame.shape:
            return

        diff_ref = cv2.absdiff(self.reference_frame, gray) >= config.PERSIST_DIFF_PIXEL_DELTA
        if self._persist_prev_gray is not None and self._persist_prev_gray.shape == gray.shape:
            static_now = cv2.absdiff(gray, self._persist_prev_gray) < config.PERSIST_STATIC_PIXEL_DELTA
        else:
            static_now = np.ones(gray.shape, dtype=bool)
        self._persist_prev_gray = gray

        new_static = (diff_ref & static_now).astype(np.float32)
        decay = config.PERSIST_EMA_DECAY
        if self._persist_map is None or self._persist_map.shape != gray.shape:
            self._persist_map = np.zeros(gray.shape, dtype=np.float32)
        self._persist_map = self._persist_map * decay + (1.0 - decay) * new_static

    @staticmethod
    def _to_reference_gray(frame: np.ndarray) -> np.ndarray:
        """Grayscale + blur used consistently for the reference frame and live ROI."""
        k = config.REFERENCE_BLUR_KERNEL
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (k, k), 0)

    def build_reference(self, frame: np.ndarray, max_frames: int | None = None) -> bool:
        """
        Accumulate initial 'clean' frames into a running average reference background.
        Uses a running sum (one array) instead of storing every frame.
        Returns True once enough frames have been collected.
        """
        if max_frames is None:
            max_frames = config.REFERENCE_FRAME_COUNT

        gray = self._to_reference_gray(frame).astype(np.float64)

        if self._ref_accumulator is None:
            self._ref_accumulator = gray
        else:
            self._ref_accumulator += gray
        self._ref_frames_seen += 1

        if self._ref_frames_seen >= max_frames:
            self.reference_frame = (
                self._ref_accumulator / self._ref_frames_seen
            ).astype(np.uint8)
            self._ref_accumulator = None
            logger.info("Reference frame built from %d frames", self._ref_frames_seen)
            return True
        return False

    def detect_objects(
        self, frame: np.ndarray
    ) -> tuple[list[dict], list[tuple[int, int, int, int]]]:
        """Run YOLO on a frame.

        Returns:
            (detections, merged_dustbin_bboxes)
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        detections = []

        dustbin_bboxes = []

        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w
        min_bin_area = frame_area * config.MIN_BIN_AREA_RATIO

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_area = (x2 - x1) * (y2 - y1)

                is_target = cls_name in self.target_classes
                is_bag = cls_name in self.bag_classes

                # 1) Direct accept: a clear bin class at normal confidence + reasonable size.
                is_strong_bin = is_target and conf > self.bin_conf and box_area > min_bin_area

                # 2) Geometry-corroborated accept: a LARGE object sitting LOW in the frame
                #    that the model weakly thinks is a bin OR a bag. Strong geometry lets us
                #    trust the low confidence, while rejecting small/high bags (handbags,
                #    carried shopping bags) and small distant noise.
                geom_conf = min(self.bin_conf, config.GEOMETRY_BIN_CONFIDENCE)
                is_geometry_bin = (
                    (is_target or is_bag)
                    and conf > geom_conf
                    and box_area >= frame_area * config.BAG_MIN_AREA_RATIO
                    and y2 >= frame_h * config.BAG_MIN_BOTTOM_Y
                )

                is_bin = is_strong_bin or is_geometry_bin
                is_person = cls_name in self.person_classes and conf > config.PERSON_CONFIDENCE
                is_lid = cls_name in getattr(self, "lid_classes", []) and conf > getattr(config, "LID_CONFIDENCE", 0.15)
                is_waste = cls_name in self.waste_classes and conf > config.WASTE_CONFIDENCE

                # Collect all dustbin bounding boxes (keep conf for suppression)
                if is_bin:
                    dustbin_bboxes.append((x1, y1, x2 - x1, y2 - y1, conf))

                detections.append({
                    "class": cls_name,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                    "is_waste_related": is_waste,
                    "is_target_bin": is_bin,
                    "is_person": is_person,
                    "is_lid": is_lid,
                })

        # Suppress duplicate/overlapping boxes of the SAME bin (a bin often emits
        # several stacked YOLO boxes). Distinct adjacent bins are preserved.
        dustbin_bboxes = self._suppress_overlaps(dustbin_bboxes)
        return detections, dustbin_bboxes

    @staticmethod
    def _suppress_overlaps(
        boxes: list[tuple[int, int, int, int, float]]
    ) -> list[tuple[int, int, int, int]]:
        """Greedy NMS over (x, y, w, h, conf) bin boxes.

        Keeps the highest-confidence box and drops any later box that either
        overlaps it strongly (IoU ≥ BIN_NMS_IOU) or is largely contained within
        it (intersection ≥ BIN_NMS_CONTAIN of the smaller box's area). The
        containment test catches tall/short nested fragments that have low IoU
        but clearly mark the same physical bin. Returns (x, y, w, h) boxes.
        """
        if not boxes:
            return []

        iou_thresh = getattr(config, "BIN_NMS_IOU", 0.45)
        contain_thresh = getattr(config, "BIN_NMS_CONTAIN", 0.65)

        # Strongest first so the kept box is always the most confident.
        ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept: list[tuple[int, int, int, int]] = []

        for x, y, w, h, _conf in ordered:
            area = w * h
            duplicate = False
            for kx, ky, kw, kh in kept:
                ix1, iy1 = max(x, kx), max(y, ky)
                ix2, iy2 = min(x + w, kx + kw), min(y + h, ky + kh)
                if ix1 >= ix2 or iy1 >= iy2:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                kept_area = kw * kh
                iou = inter / (area + kept_area - inter)
                contain = inter / min(area, kept_area)
                if iou >= iou_thresh or contain >= contain_thresh:
                    duplicate = True
                    break
            if not duplicate:
                kept.append((x, y, w, h))

        return kept

    def estimate_fill_level(
        self,
        frame,
        roi = None,
        y_boundary = None,
        overflow_active = False,
        scene_drifting = False,
    ):
        """
        Estimate the fill level of a dustbin using image processing.

        The key insight: if there is significant visual activity (edges, texture,
        corners) ABOVE the physical rim of the dustbin, that means garbage is
        spilling over and the bin is 100% full.  We measure:

          1. Edge density in the overflow zone (above rim).
          2. Corner count in the overflow zone.
          3. Frame diff vs clean reference (if available).

        If ANY of these signals cross a "stuff is present above the rim"
        threshold, we clamp the fill level to 100%.

        Args:
            frame: BGR image from camera/video.
            roi: (x, y, w, h) region of interest for the dustbin.
            y_boundary: Y-offset (in ROI coords) of the physical rim.
            overflow_active: whether THIS bin is currently in the confirmed
                overflow state. Used as the Schmitt-trigger hint for the diff
                signal — an already-overflowing bin needs the diff to fall below
                a lower (clear) ratio before it stops firing, so a value hovering
                near the threshold doesn't chatter.
            scene_drifting: True when the camera has moved enough that the clean
                reference is stale (see VideoProcessor._reference_drift). In that
                case the diff-vs-reference triggers are unreliable and would
                free-fire over a closed bin, so we ignore them and judge overflow
                ONLY by the reference-independent texture above the rim.

        Returns:
            dict with fill_level, is_overflowing, boundary_crossing_detected, etc.
        """
        h, w = frame.shape[:2]

        # Extract ROI or use full frame
        if roi:
            rx, ry, rw, rh = roi
            roi_frame = frame[ry : ry + rh, rx : rx + rw]
        else:
            roi_frame = frame
            rx, ry, rw, rh = 0, 0, w, h

        roi_h, roi_w = roi_frame.shape[:2]

        # If no y_boundary is provided, default to top 1/3
        if y_boundary is None:
            y_boundary = roi_h // 3
        else:
            y_boundary = max(1, min(y_boundary, roi_h - 2))

        # Convert to grayscale
        gray = self._to_reference_gray(roi_frame)

        # ── Edge analysis ────────────────────────────────────────
        edges = cv2.Canny(gray, 50, 150)

        below_h = roi_h - y_boundary
        zones = {
            "overflow": edges[0:y_boundary, :],
            "rim":      edges[y_boundary : y_boundary + below_h // 2, :],
            "body":     edges[y_boundary + below_h // 2 :, :],
        }

        densities = {}
        for name, zone in zones.items():
            total_pixels = zone.shape[0] * zone.shape[1]
            edge_pixels = np.count_nonzero(zone)
            densities[name] = edge_pixels / total_pixels if total_pixels > 0 else 0

        # ── Frame diff (if reference exists) ─────────────────────
        diff_score = 0.0
        diff_thresh = None
        if self.reference_frame is not None:
            ref_roi = self.reference_frame[ry : ry + rh, rx : rx + rw]
            if ref_roi.shape[:2] == gray.shape[:2]:
                diff = cv2.absdiff(ref_roi, gray)
                _, diff_thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
                overflow_diff = diff_thresh[0:y_boundary, :]
                diff_pixels = np.count_nonzero(overflow_diff)
                total = overflow_diff.shape[0] * overflow_diff.shape[1]
                diff_score = diff_pixels / total if total > 0 else 0

        # ── Corner detection in overflow zone ────────────────────
        overflow_region = gray[0:y_boundary, :]
        corners = cv2.goodFeaturesToTrack(
            overflow_region, maxCorners=150, qualityLevel=0.02, minDistance=5
        )
        corner_count = len(corners) if corners is not None else 0

        # Edge density above the rim — feeds the fill-level estimate and the
        # absolute-texture fallback below. (A clear wall reads < 0.03; trash 0.06+.)
        overflow_edge_density = densities["overflow"]

        # ── Collect contours that visually cross the rim (primary factor) ──
        active_crossing_contours = []
        mask_for_contours = diff_thresh if diff_thresh is not None else edges
        edge_contours, _ = cv2.findContours(mask_for_contours, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        margin = max(10, int(roi_w * 0.10))
        for cnt in edge_contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            # Ignore contours too close to the left/right boundaries of the ROI (sides & handles)
            if cx < margin or (cx + cw) > (roi_w - margin):
                continue
            # Ensure the contour physically crosses/bridges the rim line
            # It must extend at least 4 pixels above and 4 pixels below the rim
            extends_above = (y_boundary - cy) >= 4
            extends_below = ((cy + ch) - y_boundary) >= 4
            if extends_above and extends_below and cw >= 8 and ch >= 8:
                active_crossing_contours.append(cnt)

        # ── Determine if garbage has CROSSED the rim ─────────────
        # Overflow trigger — two complementary change-based signals (both measured
        # vs the clean reference, so static bin/background texture never fires):
        #   1) a contour that physically BRIDGES the rim line (garbage poking up
        #      through the boundary), and
        #   2) a large fraction of NEW material in the zone ABOVE the rim — this
        #      catches heavy overflow where garbage sits entirely over the rim and
        #      so never "bridges" it (the false-negative case of bridging alone).
        # Without a clean reference we cannot tell new garbage from the static scene,
        # so we do not raise an alert. Per-frame only; temporal smoothing happens in
        # the video processor.
        # Schmitt band on the diff trigger: assert at OVERFLOW_DIFF_RATIO, but once
        # this bin is already overflowing only require it to stay above the lower
        # OVERFLOW_DIFF_RATIO_CLEAR. Stops a borderline bin flipping every frame.
        diff_trigger_ratio = (
            config.OVERFLOW_DIFF_RATIO_CLEAR if overflow_active else config.OVERFLOW_DIFF_RATIO
        )
        if scene_drifting:
            # Camera has moved → the clean reference is stale, so BOTH diff-vs-reference
            # triggers (the diff ratio and the diff-mask bridging contours) are
            # untrustworthy and would free-fire over a closed bin. Ignore them this frame
            # and let the reference-independent absolute-texture test below be the sole
            # judge — it still tells a cluttered overflow apart from a smooth closed lid.
            active_crossing_contours = []
            boundary_crossing_detected = False
        else:
            boundary_crossing_detected = self.reference_frame is not None and (
                len(active_crossing_contours) > 0
                or (diff_thresh is not None and diff_score >= diff_trigger_ratio)
            )

        # ── Absolute-texture fallback ────────────────────────────
        # Catches bins that START overflowing (reference already contains the
        # overflow → diff ≈ 0, bridging contours are zero).  Requires BOTH
        # strong edge density AND many corners above the rim simultaneously,
        # so a plain wall / watermark / tree canopy does not false-trigger.
        if not boundary_crossing_detected:
            if (overflow_edge_density >= config.ABS_EDGE_OVERFLOW_THRESH
                    and corner_count >= config.ABS_CORNER_OVERFLOW_THRESH):
                boundary_crossing_detected = True

        # ── Persistent-diff fallback (a STATIC new object above the rim) ─────────
        # Catches a SMOOTH overflow the texture test can't see (paper above an
        # office-bin rim) without firing on people. A pixel in the persist map is
        # high only when it has been new-vs-reference AND still for many frames, so
        # a parked overflow object lights it up while passers-by and a panning
        # background do not. Drift-independent, so it works on v9 where the drift
        # guard mis-trips on moving people.
        persist_overflow_ratio = 0.0
        if (getattr(config, "PERSIST_OVERFLOW_ENABLED", True)
                and getattr(self, "_persist_map", None) is not None):
            pm = self._persist_map[ry : ry + rh, rx : rx + rw]
            if pm.shape[:2] == gray.shape[:2]:
                pm_zone = pm[0:y_boundary, :]
                if pm_zone.size:
                    persist_overflow_ratio = (
                        np.count_nonzero(pm_zone >= config.PERSIST_CONFIRM_LEVEL) / pm_zone.size
                    )
        if persist_overflow_ratio >= config.PERSIST_OVERFLOW_RATIO:
            boundary_crossing_detected = True


        # ── Calculate raw fill level from weighted scores ────────
        corner_score = min(1.0, corner_count / config.FILL_CORNER_NORM)
        edge_score = min(1.0, overflow_edge_density / config.FILL_EDGE_NORM)

        if self.reference_frame is not None:
            w_corner, w_edge, w_diff = config.FILL_WEIGHTS_WITH_REF
            # Under camera drift the diff score is stale (inflated by the moved
            # background), so drop it from the blend and lean on corner/edge texture.
            diff_for_fill = 0.0 if scene_drifting else diff_score
            raw_fill = (
                corner_score * w_corner
                + edge_score * w_edge
                + diff_for_fill * w_diff
            ) * 100
        else:
            w_corner, w_edge = config.FILL_WEIGHTS_NO_REF
            raw_fill = (corner_score * w_corner + edge_score * w_edge) * 100

        # ── Clamp to 100% when garbage is above the rim ──────────
        if boundary_crossing_detected:
            # How strongly is each signal firing (0-1 scale)?
            edge_strength = min(1.0, overflow_edge_density / 0.12)
            corner_strength = min(1.0, corner_count / 30.0)
            diff_strength = min(1.0, diff_score / 0.20) if diff_thresh is not None else 0.0

            # Take the maximum signal strength
            signal_strength = max(edge_strength, corner_strength, diff_strength)

            # Map signal_strength to a fill level between FILL_THRESHOLD and 100
            threshold = float(config.FILL_THRESHOLD)
            overflow_fill = threshold + (100.0 - threshold) * signal_strength

            fill_level = max(raw_fill, overflow_fill)
        else:
            fill_level = raw_fill

        fill_level = min(100.0, round(fill_level, 1))

        return {
            "fill_level": fill_level,
            "is_overflowing": fill_level >= config.FILL_THRESHOLD,
            "densities": densities,
            "diff_score": round(diff_score, 4),
            "corner_count": corner_count,
            "y_boundary": y_boundary,
            "boundary_crossing_detected": boundary_crossing_detected,
            "active_crossing_contours": active_crossing_contours,
            "persist_overflow_ratio": round(persist_overflow_ratio, 4),
        }

    def annotate_frame(
        self,
        frame,
        detections,
        fill_infos,
        rois = None,
    ):
        """Draw detection results on the frame for visualization."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw ROI if defined
        if rois:
            for i, (roi, fill_info) in enumerate(zip(rois, fill_infos)):
                rx, ry, rw, rh = roi
                # Draw ROI border
                roi_color = (0, 0, 255) if fill_info["is_overflowing"] else (0, 255, 255)
                cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), roi_color, 3)

                # Get y_boundary and crossing state
                y_b = fill_info.get("y_boundary", rh // 3)
                crossed = fill_info.get("boundary_crossing_detected", False)
                boundary_color = (0, 0, 255) if crossed else (0, 255, 255)

                # Draw main physical rim boundary line
                cv2.line(annotated, (rx, ry + y_b), (rx + rw, ry + y_b), boundary_color, 3)

                # Draw division below boundary (divide rim zone and body zone)
                below_h = rh - y_b
                div_y = y_b + below_h // 2
                cv2.line(annotated, (rx, ry + div_y), (rx + rw, ry + div_y), (255, 255, 0), 1)

                # Zone labels
                cv2.putText(annotated, "OVERFLOW ZONE", (rx + 5, ry + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
                rim_label = "RIM BOUNDARY (BREACHED!)" if crossed else "RIM BOUNDARY"
                cv2.putText(annotated, rim_label, (rx + 5, ry + y_b - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, boundary_color, 1)

                cv2.putText(annotated, "RIM ZONE", (rx + 5, ry + y_b + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(annotated, "BODY ZONE", (rx + 5, ry + div_y + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                # Draw crossing contours if detected
                active_contours = fill_info.get("active_crossing_contours", [])
                if active_contours:
                    shifted_contours = []
                    for cnt in active_contours:
                        # Shift contour coordinates to match main frame
                        shifted_cnt = cnt + np.array([rx, ry])
                        shifted_contours.append(shifted_cnt)
                    # Draw shifted contours in Bright Pink / Magenta
                    cv2.drawContours(annotated, shifted_contours, -1, (180, 0, 255), 2)

                # Stack status indicator (top-right) downwards for each bin
                y_offset = 10 + (i * 70)

                if fill_info.get("status_override") == "PERSON DETECTED":
                    status_color = (255, 100, 0)     # Blue (BGR)
                    status_text = "PAUSED (PERSON)"
                    status_icon = "[||]"
                elif fill_info.get("status_override") == "LID CLOSED":
                    status_color = (255, 100, 0)     # Blue (BGR)
                    status_text = "LID CLOSED"
                    status_icon = "[||]"
                elif fill_info.get("status_override") == "CAMERA UNSTABLE":
                    status_color = (0, 165, 255)     # Amber/Orange (BGR)
                    status_text = "CAMERA UNSTABLE"
                    status_icon = "[~~]"
                elif crossed:
                    status_color = (0, 0, 255)       # Red
                    status_text = "OVERFLOW!"
                    status_icon = "[!!]"
                else:
                    status_color = (0, 200, 0)       # Green
                    status_text = "OK"
                    status_icon = "[OK]"

                # Background box for status (smaller — no fill bar)
                box_h = 55
                cv2.rectangle(annotated, (w - 230, y_offset), (w - 10, y_offset + box_h), (0, 0, 0), -1)
                cv2.rectangle(annotated, (w - 230, y_offset), (w - 10, y_offset + box_h), status_color, 2)

                if len(rois) > 1:
                    track_id = fill_info.get("track_id", i + 1)
                    title_text = f"Bin {track_id}: {status_text}"
                else:
                    title_text = f"Status: {status_text}"
                cv2.putText(
                    annotated, title_text, (w - 220, y_offset + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2,
                )

        return annotated
