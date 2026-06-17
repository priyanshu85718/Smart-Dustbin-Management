"""
Video Processor — reads video files (or camera feeds) frame-by-frame
and runs the waste detection pipeline.
"""
import cv2
import time
import numpy as np
import config
from dataclasses import dataclass
from detector.waste_detector import WasteDetector
from utils.logger import setup_logger

logger = setup_logger("video_processor")


@dataclass
class BinTrack:
    """State for a single tracked dustbin over time."""
    id: int
    bbox: tuple[int, int, int, int]
    hits: int = 1
    misses: int = 0
    
    # Hysteresis state (anti-flicker)
    last_fill_level: float = 0.0
    overflow_streak: int = 0
    clear_streak: int = 0
    overflow_confirmed: bool = False
    
    def update_ema(self, new_bbox: tuple[int, int, int, int], alpha: float):
        """Update bbox using Exponential Moving Average."""
        cx, cy, cw, ch = self.bbox
        nx, ny, nw, nh = new_bbox
        
        ex = int(alpha * nx + (1 - alpha) * cx)
        ey = int(alpha * ny + (1 - alpha) * cy)
        ew = int(alpha * nw + (1 - alpha) * cw)
        eh = int(alpha * nh + (1 - alpha) * ch)
        
        self.bbox = (ex, ey, ew, eh)


class VideoProcessor:
    """Processes a video source and yields detection results per frame."""

    def __init__(
        self,
        source: str | int,
        detector: WasteDetector,
        source_id: str = "unknown",
        source_name: str = "Unknown Camera",
        frame_skip: int = 5,
        roi: tuple[int, int, int, int] | None = None,
        annotate: bool = True,
        lock_roi: bool = True,
        rim_offset: int = 0,
        roi_shrink: float | None = None,
    ):
        self.source = source
        self.detector = detector
        self.source_id = source_id
        self.source_name = source_name
        self.frame_skip = frame_skip
        self.roi = roi
        self.annotate = annotate          # Skip drawing overlays when no one consumes them
        self.lock_roi = lock_roi
        self.rim_offset = rim_offset
        # Fraction trimmed off EACH side of the ROI width (0 = full detection width).
        self.roi_shrink = (
            getattr(config, "ROI_SHRINK_RATIO", 0.0) if roi_shrink is None else roi_shrink
        )
        self.cap = None
        self.frame_count = 0
        self.is_running = False
        
        # ── Continuous tracking state ────────────────────────────
        self.tracks: dict[int, BinTrack] = {}
        self._next_track_id = 1

        # Previous processed grayscale frame, for the scene-stability (motion) guard.
        self._prev_gray: np.ndarray | None = None

    # ── Tracking helpers ─────────────────────────────────────────

    @staticmethod
    def _iou(a, b):
        """Compute IoU between two (x, y, w, h) bounding boxes."""
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)

        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0

        inter = (ix2 - ix1) * (iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _match_tracks_iou(self, tracks: dict[int, BinTrack], detections: list[tuple[int, int, int, int]]):
        """Match current detections to existing tracks via IoU.
        
        Returns:
            matched: list of tuples (track_id, detection_index)
            unmatched_tracks: list of track_ids
            unmatched_detections: list of detection indices
        """
        iou_thresh = getattr(config, "ROI_IOU_MATCH_THRESH", 0.20)
        
        track_ids = list(tracks.keys())
        unmatched_tracks = list(track_ids)
        unmatched_detections = list(range(len(detections)))
        matched = []
        
        if not track_ids or not detections:
            return matched, unmatched_tracks, unmatched_detections

        # Compute cost matrix (1 - IoU)
        iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        for t_idx, t_id in enumerate(track_ids):
            for d_idx, d_bbox in enumerate(detections):
                iou_matrix[t_idx, d_idx] = self._iou(tracks[t_id].bbox, d_bbox)
        
        # Greedy matching
        while True:
            max_iou = np.max(iou_matrix)
            if max_iou < iou_thresh:
                break
                
            t_idx, d_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            
            matched.append((track_ids[t_idx], int(d_idx)))
            unmatched_tracks.remove(track_ids[t_idx])
            unmatched_detections.remove(int(d_idx))
            
            # Mask out these indices
            iou_matrix[t_idx, :] = -1
            iou_matrix[:, d_idx] = -1

        return matched, unmatched_tracks, unmatched_detections

    @staticmethod
    def _suppress_overlapping_tracks(tracks: list["BinTrack"]) -> list["BinTrack"]:
        """Keep one track per physical bin.

        Sorts by strength (hits, then area) and drops any weaker track that
        overlaps a kept one by IoU ≥ BIN_NMS_IOU or is largely contained within
        it (≥ BIN_NMS_CONTAIN of the smaller box). Mirrors the detection-level
        suppression so two drifting tracks can't stack ROIs on one dustbin.
        """
        if len(tracks) <= 1:
            return tracks

        iou_thresh = getattr(config, "BIN_NMS_IOU", 0.45)
        contain_thresh = getattr(config, "BIN_NMS_CONTAIN", 0.65)

        ordered = sorted(
            tracks, key=lambda t: (t.hits, t.bbox[2] * t.bbox[3]), reverse=True
        )
        kept: list["BinTrack"] = []
        for t in ordered:
            x, y, w, h = t.bbox
            area = w * h
            duplicate = False
            for k in kept:
                kx, ky, kw, kh = k.bbox
                ix1, iy1 = max(x, kx), max(y, ky)
                ix2, iy2 = min(x + w, kx + kw), min(y + h, ky + kh)
                if ix1 >= ix2 or iy1 >= iy2:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                iou = inter / (area + kw * kh - inter)
                contain = inter / min(area, kw * kh)
                if iou >= iou_thresh or contain >= contain_thresh:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(t)
        return kept

    @staticmethod
    def _drop_edge_slivers(tracks: list["BinTrack"], frame_w: int) -> list["BinTrack"]:
        """Drop narrow tracks flush against the left/right frame border.

        Such a box is a cut-off partial (fence corner, or half a bin sliced by the
        frame edge), not a real bin — tracking it spawns a phantom that free-fires
        its own overflow. Both conditions are required (touches an edge AND narrow)
        so a legitimately narrow bin sitting mid-frame survives.
        """
        if not getattr(config, "EDGE_SLIVER_SUPPRESS", True) or frame_w <= 0:
            return tracks
        margin = getattr(config, "EDGE_SLIVER_MARGIN_PX", 4)
        max_w = frame_w * getattr(config, "EDGE_SLIVER_MAX_WIDTH_RATIO", 0.12)
        kept = []
        for t in tracks:
            x, _y, w, _h = t.bbox
            touches_edge = x <= margin or (x + w) >= (frame_w - margin)
            if touches_edge and w < max_w:
                logger.info(f"Dropping edge-sliver track {t.id} at {t.bbox} (w={w}, frame_w={frame_w})")
                continue
            kept.append(t)
        return kept

    # ── Scene-stability (camera-motion) guard ────────────────────

    def _scene_unstable(self, frame: np.ndarray, rois: list[tuple[int, int, int, int]]) -> bool:
        """True when the camera/scene is moving enough that the change-vs-reference
        overflow signal can't be trusted.

        Measures how much of the frame OUTSIDE every bin ROI changed since the
        previous processed frame. On a fixed camera the background is static, so a
        high background-change ratio means the camera panned/jittered (or the whole
        scene shifted) — exactly the case that inflates the overflow-zone diff above
        a closed bin and produces stable false positives. Bin ROIs are excluded so a
        person working at the bin or garbage settling doesn't count as camera motion.
        """
        if not getattr(config, "MOTION_GUARD_ENABLED", True):
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev = self._prev_gray
        self._prev_gray = gray

        if prev is None or prev.shape != gray.shape:
            return False  # first frame — nothing to compare against yet

        diff = cv2.absdiff(gray, prev)
        moved = diff >= config.MOTION_PIXEL_DELTA

        # Background = everything not covered by a bin ROI.
        bg = np.ones(gray.shape, dtype=bool)
        fh, fw = gray.shape
        for rx, ry, rw, rh in rois:
            x1, y1 = max(0, rx), max(0, ry)
            x2, y2 = min(fw, rx + rw), min(fh, ry + rh)
            if x2 > x1 and y2 > y1:
                bg[y1:y2, x1:x2] = False

        bg_total = int(bg.sum())
        if bg_total == 0:
            return False  # bins fill the frame — no background to judge motion from

        moved_bg = int(np.count_nonzero(moved & bg))
        return (moved_bg / bg_total) >= config.MOTION_BG_RATIO_THRESH

    # ── Rim line placement ───────────────────────────────────────

    @staticmethod
    def _snap_rim_row(strip: np.ndarray, bin_h: int) -> int:
        """Locate the physical rim within a reference strip from the TOP of the bin box.

        The rim is the horizontal edge that has the SMOOTH moulded bin body directly
        beneath it. Whatever sits above the rim — a lid, the wall, or heaped garbage on
        an overflowing bin — is textured; the body below is not. So we score each row by
        (horizontal-edge strength) × (smoothness of the body window just below it) and
        return the best row. This avoids the two failure modes of a plain edge search:
        sliding DOWN onto a body label/watermark/ridge (weak edge, smooth above too) and
        jumping UP to the top of the garbage pile (textured below → not smooth).

        Returns the row index (within the strip) of the rim.
        """
        strip = strip.astype(np.float64)
        sy = np.abs(cv2.Sobel(strip, cv2.CV_64F, 0, 1, ksize=3))   # horizontal edges
        sx = np.abs(cv2.Sobel(strip, cv2.CV_64F, 1, 0, ksize=3))
        edge = sy.mean(axis=1)                       # horizontal-edge strength per row
        busy = (sx + sy).mean(axis=1)                # overall texture/busy-ness per row
        n = len(edge)

        edge_n = edge / (edge.max() + 1e-9)
        busy_n = busy / (busy.max() + 1e-9)

        # Mean busy-ness of the body window just below each row (vectorised sliding mean).
        win = max(4, int(bin_h * getattr(config, "RIM_BODY_WINDOW_RATIO", 0.15)))
        csum = np.concatenate(([0.0], np.cumsum(busy_n)))
        idx = np.arange(n)
        lo = np.minimum(idx + 1, n)
        hi = np.minimum(idx + 1 + win, n)
        cnt = hi - lo
        below = np.where(cnt > 0, (csum[hi] - csum[lo]) / np.maximum(cnt, 1), 1.0)

        # A candidate needs a real body window beneath it to be judged.
        valid = cnt >= max(3, win // 2)
        score = np.where(valid, edge_n * np.clip(1.0 - below, 0.0, 1.0), 0.0)

        if score.max() <= 0:
            return int(np.argmax(edge))              # degenerate strip — strongest edge
        return int(np.argmax(score))

    # ── Reference-drift (camera-moved) guard ─────────────────────

    def _reference_drift(self, frame: np.ndarray, rois: list[tuple[int, int, int, int]]) -> bool:
        """True when the camera has moved enough that the clean reference is stale.

        The overflow diff signal compares each frame to a startup reference, which is
        only valid on a fixed camera. A SLOW pan keeps frame-to-frame motion tiny (so
        _scene_unstable never trips) yet drifts every pixel off that reference, inflating
        the zone-above-rim diff over a CLOSED bin into a false overflow. We measure how
        much of the BACKGROUND (everything outside the bin ROIs, where nothing should
        change on a fixed camera) has drifted from the reference: ≈0.03–0.06 fixed,
        ≈0.18–0.27 once it pans. Above the threshold the reference can't be trusted, and
        the caller falls back to the reference-independent absolute-texture overflow test.
        """
        if not getattr(config, "REF_DRIFT_GUARD_ENABLED", True):
            return False

        ref = self.detector.reference_frame
        if ref is None:
            return False  # no reference yet — nothing to drift from

        gray = self.detector._to_reference_gray(frame)  # same blur/space as the reference
        if ref.shape != gray.shape:
            return False

        drifted = cv2.absdiff(ref, gray) >= config.REF_DRIFT_PIXEL_DELTA

        # Background = everything not covered by a bin ROI.
        bg = np.ones(gray.shape, dtype=bool)
        fh, fw = gray.shape
        for rx, ry, rw, rh in rois:
            x1, y1 = max(0, rx), max(0, ry)
            x2, y2 = min(fw, rx + rw), min(fh, ry + rh)
            if x2 > x1 and y2 > y1:
                bg[y1:y2, x1:x2] = False

        bg_total = int(bg.sum())
        if bg_total == 0:
            return False  # bins fill the frame — no background to judge drift from

        drifted_bg = int(np.count_nonzero(drifted & bg))
        return (drifted_bg / bg_total) >= config.REF_DRIFT_BG_RATIO

    # ── Video source management ──────────────────────────────────

    def open(self) -> bool:
        """Open the video source."""
        logger.info(f"Opening video source: {self.source}")
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            logger.error(f"Failed to open video source: {self.source}")
            return False

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            f"Video opened: {width}x{height} @ {fps:.1f} FPS, "
            f"{total} frames ({total / fps:.1f}s)"
        )

        if self.roi:
            logger.info(f"Manual static ROI provided: {self.roi}")
        else:
            logger.info("Using dynamic YOLO detection and continuous tracking for dustbins")

        self.is_running = True
        return True

    def close(self):
        """Release the video source."""
        if self.cap:
            self.cap.release()
        self.is_running = False
        logger.info("Video source closed.")

    # ── Per-frame processing ─────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> dict:
        """Run full detection pipeline on a single frame."""

        # 1. Run YOLO (every processed frame)
        detections, dustbin_bboxes = self.detector.detect_objects(frame)

        # Update the persistent-diff map once per processed frame (static new
        # object above the rim — see WasteDetector.update_persistence).
        self.detector.update_persistence(frame)
        persons_in_view = [d for d in detections if d.get("is_person")]
        lids_in_view = [d for d in detections if d.get("is_lid")]
        
        # 2. Match detections to tracks
        matched, unmatched_tracks, unmatched_detections = self._match_tracks_iou(self.tracks, dustbin_bboxes)
        
        # Determine tracking speed
        base_alpha = getattr(config, "ROI_SMOOTHING_ALPHA", 0.30)
        alpha = base_alpha * getattr(config, "ROI_LOCKED_ALPHA_SCALE", 0.35) if self.lock_roi else base_alpha
        
        # 3. Update matched tracks
        for t_id, d_idx in matched:
            track = self.tracks[t_id]
            track.update_ema(dustbin_bboxes[d_idx], alpha)
            track.hits += 1
            track.misses = 0
            
        # 4. Handle unmatched tracks (misses)
        max_misses = getattr(config, "ROI_MAX_MISS_FRAMES", 15)
        for t_id in unmatched_tracks:
            track = self.tracks[t_id]
            track.misses += 1
            if track.misses > max_misses:
                logger.info(f"Deleting track {t_id} (lost for {track.misses} frames)")
                del self.tracks[t_id]
                
        # 5. Handle unmatched detections (new bins)
        for d_idx in unmatched_detections:
            new_track = BinTrack(id=self._next_track_id, bbox=dustbin_bboxes[d_idx])
            self.tracks[self._next_track_id] = new_track
            logger.info(f"Created new track {self._next_track_id} at {dustbin_bboxes[d_idx]}")
            self._next_track_id += 1

        # 6. Filter active tracks for waste processing
        min_hits = getattr(config, "ROI_MIN_HIT_FRAMES", 2)
        
        # If a manual static ROI was provided and no dynamic tracks exist, use it
        if not self.tracks and self.roi:
            # Create a dummy track for the manual ROI just for this frame
            active_tracks = [BinTrack(id=0, bbox=self.roi, hits=min_hits)]
        else:
            # Active tracks must have enough hits, and shouldn't be missed for too long
            active_tracks = [t for t in self.tracks.values() if t.hits >= min_hits and t.misses <= max_misses]
            # Drop tracks that overlap a stronger track on the SAME bin so we never
            # render two stacked ROIs over one dustbin (detection NMS handles most of
            # this, but EMA drift can still pull two tracks together).
            active_tracks = self._suppress_overlapping_tracks(active_tracks)
            # Drop frame-edge slivers (cut-off partials) so they don't render a
            # phantom bin and free-fire their own overflow alert.
            active_tracks = self._drop_edge_slivers(active_tracks, frame.shape[1])

        # ── Pre-pass: expanded ROI geometry for every active bin ─────────
        # Built first so the scene-stability guard can mask out all bins before
        # the per-bin overflow evaluation runs.
        expanded_rois = []
        shrink = self.roi_shrink
        for track in active_tracks:
            x, y, w, h = track.bbox
            # Optionally trim the ROI width to hug the bin body (keeps it centred).
            if shrink > 0:
                dx = int(w * shrink)
                x, w = x + dx, max(1, w - 2 * dx)
            # Expand the ROI upward so the overflow zone above the rim is included.
            expansion = int(h * config.ROI_EXPANSION_RATIO)
            new_y = max(0, y - expansion)
            new_h = h + (y - new_y)
            expanded_rois.append((x, new_y, w, new_h))

        # Scene-stability guard — is the camera/background moving this frame?
        scene_unstable = self._scene_unstable(frame, expanded_rois)
        # Reference-drift guard — has the camera drifted off the clean reference enough
        # that the diff-vs-reference overflow signal is stale? If so the per-bin overflow
        # check falls back to the reference-independent absolute-texture test (so a closed
        # bin under a slow pan reads OK while a genuinely overflowing one still fires).
        scene_drifting = self._reference_drift(frame, expanded_rois)

        fill_infos = []
        for track, expanded_roi in zip(active_tracks, expanded_rois):
            x, y, w, h = track.bbox
            if shrink > 0:
                dx = int(w * shrink)
                x, w = x + dx, max(1, w - 2 * dx)

            # Check for person overlapping the bin ROI
            person_blocking = False
            rx, ry, rw, rh = expanded_roi
            for p in persons_in_view:
                px1, py1, px2, py2 = p["bbox"]
                ix1 = max(px1, rx)
                iy1 = max(py1, ry)
                ix2 = min(px2, rx + rw)
                iy2 = min(py2, ry + rh)

                if ix1 < ix2 and iy1 < iy2:
                    intersection_area = (ix2 - ix1) * (iy2 - iy1)
                    roi_area = rw * rh
                    
                    if intersection_area / roi_area > config.PERSON_OVERLAP_RATIO:
                        person_blocking = True
                        break

            # Check for lid covering the top of the bin ROI
            lid_blocking = False
            lid_roi_h = int(rh * 0.40) # Check upper 40%
            for lid in lids_in_view:
                lx1, ly1, lx2, ly2 = lid["bbox"]
                ix1 = max(lx1, rx)
                iy1 = max(ly1, ry)
                ix2 = min(lx2, rx + rw)
                iy2 = min(ly2, ry + lid_roi_h)

                if ix1 < ix2 and iy1 < iy2:
                    intersection_area = (ix2 - ix1) * (iy2 - iy1)
                    lid_roi_area = rw * lid_roi_h
                    
                    if intersection_area / lid_roi_area > config.LID_OVERLAP_RATIO:
                        lid_blocking = True
                        break

            # Rim boundary logic — snap the line onto the bin's physical rim (the strong
            # horizontal edge with the smooth bin body beneath it). See _snap_rim_row.
            rim_row = int(h * config.RIM_LINE_DROP_RATIO)
            ref = self.detector.reference_frame
            if config.RIM_AUTO_SNAP and ref is not None:
                search_h = max(6, int(h * config.RIM_SNAP_SEARCH_RATIO))
                strip = ref[y : y + search_h, x : x + w]
                if strip.shape[0] >= 6 and strip.shape[1] >= 3:
                    rim_row = self._snap_rim_row(strip, h)

            # ry / rh are this bin's expanded-ROI top / height (see pre-pass).
            y_boundary = (y - ry) + rim_row + self.rim_offset
            y_boundary = max(5, min(y_boundary, rh - 5))

            if scene_unstable:
                # Camera/scene is moving — the change-vs-reference signal is
                # untrustworthy this frame. Hold the last confirmed state and
                # freeze the hysteresis counters (handled below) so a pan can't
                # flip a closed bin to OVERFLOW.
                fill_info = {
                    "fill_level": track.last_fill_level,
                    "is_overflowing": track.overflow_confirmed,
                    "densities": {"overflow": 0, "rim": 0, "body": 0},
                    "diff_score": 0.0,
                    "corner_count": 0,
                    "status_override": "CAMERA UNSTABLE",
                    "y_boundary": y_boundary,
                    "boundary_crossing_detected": track.overflow_confirmed,
                    "active_crossing_contours": [],
                    "track_id": track.id,
                }
            elif person_blocking:
                fill_info = {
                    "fill_level": track.last_fill_level,
                    "is_overflowing": track.last_fill_level >= config.FILL_THRESHOLD,
                    "densities": {"overflow": 0, "rim": 0, "body": 0},
                    "diff_score": 0.0,
                    "corner_count": 0,
                    "status_override": "PERSON DETECTED",
                    "y_boundary": y_boundary,
                    "boundary_crossing_detected": track.overflow_confirmed,
                    "active_crossing_contours": [],
                    "track_id": track.id
                }
            elif lid_blocking:
                fill_info = {
                    "fill_level": track.last_fill_level,
                    "is_overflowing": track.last_fill_level >= config.FILL_THRESHOLD,
                    "densities": {"overflow": 0, "rim": 0, "body": 0},
                    "diff_score": 0.0,
                    "corner_count": 0,
                    "status_override": "LID CLOSED",
                    "y_boundary": y_boundary,
                    "boundary_crossing_detected": track.overflow_confirmed,
                    "active_crossing_contours": [],
                    "track_id": track.id
                }
            else:
                fill_info = self.detector.estimate_fill_level(
                    frame, expanded_roi, y_boundary,
                    overflow_active=track.overflow_confirmed,
                    scene_drifting=scene_drifting,
                )
                fill_info["track_id"] = track.id
                track.last_fill_level = fill_info["fill_level"]

            # ── Temporal hysteresis ──────────────────────────────────
            # While the scene is unstable or the bin is blocked, we DON'T advance the
            # streak counters — the decision is frozen until the view clears.
            if not scene_unstable and not person_blocking and not lid_blocking:
                raw_crossing = fill_info.get("boundary_crossing_detected", False)
                if raw_crossing:
                    track.overflow_streak += 1
                    track.clear_streak = 0
                else:
                    track.clear_streak += 1
                    track.overflow_streak = 0

            if track.overflow_streak >= config.OVERFLOW_CONFIRM_FRAMES:
                track.overflow_confirmed = True
            elif track.clear_streak >= config.OVERFLOW_CLEAR_FRAMES:
                track.overflow_confirmed = False

            # Override the raw boundary flag with our debounced hysteresis flag
            fill_info["boundary_crossing_detected"] = track.overflow_confirmed

            fill_infos.append(fill_info)

        # Create an aggregate summary for the dashboard compatibility
        overall_fill_info = {
            "fill_level": max((f["fill_level"] for f in fill_infos), default=0.0),
            "is_overflowing": any(f["is_overflowing"] for f in fill_infos),
            "densities": {"overflow": 0, "rim": 0, "body": 0},
            "diff_score": 0.0,
            "corner_count": 0,
            "boundary_crossing_detected": any(f.get("boundary_crossing_detected", False) for f in fill_infos),
        }

        # Count waste-related objects
        waste_objects = [d for d in detections if d["is_waste_related"]]

        # Bin-detection stats
        bin_dets = [d for d in detections if d["is_target_bin"]]
        top_bin_conf = max((d["confidence"] for d in bin_dets), default=0.0)

        # Annotate
        if self.annotate:
            display_frame = self.detector.annotate_frame(
                frame, detections, fill_infos, expanded_rois
            )
        else:
            display_frame = frame

        return {
            "frame": display_frame,
            "raw_frame": frame,
            "fill_info": overall_fill_info,
            "detections": detections,
            "waste_objects": len(waste_objects),
            "total_objects": len(detections),
            "backend": self.detector.backend,
            "bin_count": len(active_tracks),
            "top_bin_conf": top_bin_conf,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "frame_number": self.frame_count,
            "timestamp": time.time(),
        }

    def run(self):
        """
        Generator that yields detection results for each processed frame.
        Skips frames according to frame_skip setting.
        """
        if not self.cap or not self.cap.isOpened():
            if not self.open():
                return

        # Build reference frame from first few frames
        ref_built = False
        ref_count = 0

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                logger.info("End of video stream.")
                break

            self.frame_count += 1

            # Build reference from initial frames
            if not ref_built:
                ref_count += 1
                done = self.detector.build_reference(frame)
                if done:
                    ref_built = True
                    logger.info("Reference frame ready, starting detection.")
                continue

            # Skip frames to reduce processing load
            if self.frame_count % self.frame_skip != 0:
                continue

            # Process this frame
            result = self.process_frame(frame)
            yield result

        self.close()
