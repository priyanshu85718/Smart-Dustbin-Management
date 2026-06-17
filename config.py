"""
Smart Waste Management System — Configuration

All tuning knobs live here so behaviour can be changed without touching logic.
"""

# ============ VIDEO SOURCES ============
# Each source represents a camera/video feed monitoring a dustbin.
# For prototype: use video file paths.
# For production: use RTSP URLs (e.g., "rtsp://user:pass@192.168.1.10:554/stream")
#                 or device indices (e.g., 0 for default webcam)
VIDEO_SOURCES = [
    {
        "id": "bin_1",
        "name": "Kitchen Bin - Area 1",
        "source": "assets/v1.mp4",
    },
]

# ============ DETECTION SETTINGS ============
# Detection backend to use:
#   "world" → YOLO-World (zero-shot, prompt-driven, flexible)
#   "oiv7"  → YOLOv8 trained on Open Images V7 (fixed "Waste container" class, steadier boxes)
# Switch this to A/B the two models on the same footage.
DETECTION_BACKEND = "world"

WORLD_MODEL = "yolov8s-world.pt"   # YOLO-World Small — zero-shot detection
OIV7_MODEL = "yolov8l-oiv7.pt"     # YOLOv8-Large pretrained on Open Images V7

# Resolved model path used across the app (CLI/dashboard can override).
YOLO_MODEL = OIV7_MODEL if DETECTION_BACKEND == "oiv7" else WORLD_MODEL

# Per-backend confidence. YOLO-World is zero-shot — its scores for text prompts run
# MUCH lower than a trained model, so it needs a low floor or it returns nothing.
# OIV7 is trained and gives calibrated, higher scores.
WORLD_CONFIDENCE = 0.05            # model floor for YOLO-World (do NOT raise much)
WORLD_BIN_CONFIDENCE = 0.12       # accept a detection as a bin above this (world)
OIV7_CONFIDENCE = 0.10            # model floor for Open Images V7 (low enough to surface
                                  # large-but-weak bins for the geometry gate to judge)
OIV7_BIN_CONFIDENCE = 0.15        # accept a clear bin detection above this (oiv7)

# Default model floor for the active backend (CLI/dashboard may override).
YOLO_CONFIDENCE = OIV7_CONFIDENCE if DETECTION_BACKEND == "oiv7" else WORLD_CONFIDENCE
FRAME_SKIP = 5                     # Process every Nth frame (reduces CPU)
FILL_THRESHOLD = 65                # Fill % to mark a bin as overflowing (0-100)

# ── YOLO-World vocabulary (zero-shot text prompts; free-form, case-insensitive) ──
# STRONG bin classes — accepted directly (they already look like a bin).
TARGET_CLASSES = ["dustbin", "trash can", "garbage bin", "waste container", "wheelie bin", "trash receptacle"]
PERSON_CLASSES = ["person"]        # Classes to detect people to pause overflow logic
LID_CLASSES = ["lid", "closed lid", "dustbin lid", "bin lid"] # Detect closed lids to prevent false overflows
LID_CONFIDENCE = 0.15              # Confidence required to count a lid
LID_OVERLAP_RATIO = 0.10           # Lid only needs to cover a small top portion to be considered closed
# (PERSON_CONFIDENCE / PERSON_OVERLAP_RATIO live in the DETECTION SETTINGS block below.)

# WEAK / "bag" classes — a black trash bag is often the bin in a kitchen, BUT a handbag
WORLD_BAG_CLASSES = ["trash bag", "garbage bag", "black plastic bag", "bin liner", "plastic bag"]
OIV7_BAG_CLASSES = ["Plastic bag"]

BAG_MIN_AREA_RATIO = 0.08          # a bag must cover ≥8% of the frame to be a bin
BAG_MIN_BOTTOM_Y = 0.55            # ...and its bottom edge must sit in the lower 45% (on the floor)

# Geometry-corroborated acceptance: a LARGE bin/bag sitting LOW in the frame is trusted
# even at low confidence (strong geometry compensates). This catches weakly-scored bins
# (e.g. a bag-lined bin at ~0.2 conf) while still rejecting small/high bags & distant noise.
GEOMETRY_BIN_CONFIDENCE = 0.10     # min confidence for a large+low detection to count as a bin

# ── Open Images V7 vocabulary (FIXED model classes — must match exactly, case-sensitive) ──
OIV7_TARGET_CLASSES = ["Waste container"]
OIV7_PERSON_CLASSES = ["Person"]
OIV7_WASTE_CLASSES = {
    "Bottle", "Coffee cup", "Mug", "Tin can", "Plate", "Bowl", "Mixing bowl",
    "Food", "Fast food", "Plastic bag", "Box", "Tableware", "Spoon", "Fork",
    "Knife", "Kitchen knife", "Banana", "Apple", "Orange", "Bread", "Bagel", "Seafood",
}

# Per-class acceptance thresholds (applied after the model runs).
# (Bin threshold is per-backend above — WORLD_BIN_CONFIDENCE / OIV7_BIN_CONFIDENCE.)
PERSON_CONFIDENCE = 0.35           # Min confidence to accept a detection as a person
WASTE_CONFIDENCE = 0.15            # Min confidence to count a loose waste item
MIN_BIN_AREA_RATIO = 0.02         # A dustbin must cover at least 2% of the frame
PERSON_OVERLAP_RATIO = 0.15       # Person covering > this fraction of the ROI pauses logic
ROI_EXPANSION_RATIO = 0.40        # Expand the bin ROI upward by this fraction of its height

# ── Rim line placement ──────────────────────────────────────────────────────
# The rim line is the boundary garbage must cross to count as overflow. YOLO's
# bounding-box TOP sits ABOVE the physical rim (over the lid, or over the heaped
# garbage on an overflowing bin), so we snap the line down onto the real rim.
# The rim is the one horizontal edge that has the SMOOTH moulded bin BODY directly
# beneath it — whatever sits above (lid, wall, piled garbage) is textured, the body
# below is not. So we score every row by (horizontal-edge strength) × (smoothness of
# the body window just below it) and snap to the best. That beats the two ways a
# plain edge search fails: sliding DOWN onto a body label/watermark/ridge (those have
# a smooth region above too and only a weak edge), or jumping UP to the top of the
# garbage pile (textured below → low smoothness). rim_offset (per-camera, from the
# dashboard) still nudges it further. Snapping uses the clean reference frame.
RIM_AUTO_SNAP = True               # Snap the rim line to the bin's physical rim edge
RIM_SNAP_SEARCH_RATIO = 0.55       # Search the top N% of the bin box for the rim (must be
                                   # deep enough to include the rim PLUS a body window below
                                   # it, even on a heavily overflowing bin).
RIM_BODY_WINDOW_RATIO = 0.15       # Height (as a fraction of the bin box) of the body window
                                   # checked for smoothness just below each candidate row.
                                   # The rim is the strong edge with the smoothest body under it.
RIM_LINE_DROP_RATIO = 0.12         # Fallback drop below bbox-top when snap is unavailable

# ============ OVERFLOW DETECTION (Image Processing) ============
# Overflow fires when EITHER garbage bridges the rim line (a change-contour
# straddling it) OR enough NEW material (vs the clean reference) appears in the
# zone above the rim. The diff trigger catches heavy overflow where garbage sits
# entirely above the rim and never "bridges" it. Empty bins read ~0.03 here, real
# overflow ~0.12+, so the gap is wide. (Camera motion also inflates this — handled
# separately by the motion guard, not here.)
OVERFLOW_DIFF_RATIO = 0.12         # Fraction of NEW pixels above the rim that ASSERTS overflow
OVERFLOW_DIFF_RATIO_CLEAR = 0.06   # ...and the (lower) ratio it must fall below to clear again.
                                   # This Schmitt band stops a bin whose diff hovers near the
                                   # threshold from chattering OK↔OVERFLOW every frame; once a
                                   # bin is overflowing it stays latched until the zone is clearly
                                   # clean, so a borderline closed/near-empty bin reads one steady
                                   # state instead of flickering.
# Temporal hysteresis so the status can't flicker frame-to-frame. Asserting takes
# fewer frames than clearing, biased toward not missing a real overflow.
OVERFLOW_CONFIRM_FRAMES = 5        # Consecutive overflow frames before status flips ON
OVERFLOW_CLEAR_FRAMES = 20         # Consecutive clear frames before status flips OFF

# ── Scene-stability (camera-motion) guard ────────────────────────────────────
# The whole overflow signal is change-vs-clean-reference. When the CAMERA itself
# moves (pan/jitter/handheld), the background shifts and inflates that change
# everywhere — including the zone above a CLOSED bin — which fires a false
# overflow and makes the status flip as the motion comes and goes. We measure
# motion in the part of the frame OUTSIDE every bin ROI (where nothing should be
# changing on a fixed camera); when it's high the scene isn't trustworthy, so we
# FREEZE each bin's overflow decision (no new assert/clear) and show the bin as
# "CAMERA UNSTABLE" until the view settles. Set MOTION_GUARD_ENABLED = False to
# disable on a known-rock-steady mounted camera.
MOTION_GUARD_ENABLED = False
MOTION_PIXEL_DELTA = 40            # Per-pixel grayscale delta (vs previous frame) that counts
                                   # as "this pixel moved".
MOTION_BG_RATIO_THRESH = 0.15     # If more than this fraction of BACKGROUND pixels moved, the
                                   # camera/scene is considered unstable for that frame.

# ── Reference-drift (camera-moved) guard ─────────────────────────────────────
# The overflow diff signal compares every frame to a "clean reference" captured at
# startup — valid ONLY while the camera holds still. On a SLOWLY PANNING / drifting
# camera the per-frame motion stays tiny (so the frame-to-frame MOTION guard above
# never trips), yet every pixel creeps away from that startup reference, so the zone
# above a CLOSED bin reads a huge diff and free-fires overflow. We catch this by how
# much of the BACKGROUND (everything outside every bin ROI) has drifted from the
# reference: near-zero on a fixed camera (≈0.03–0.06), large once it pans (≈0.18–0.27).
# When it's high the reference is stale, so for that frame we DROP the diff-vs-reference
# triggers (diff-ratio + diff-mask bridging contours) and judge overflow ONLY by the
# reference-INDEPENDENT texture above the rim — piled garbage is cluttered (edge density
# ≈0.07), a closed lid is smooth (≈0.03), so real overflow still fires on a moving
# camera while a closed bin no longer false-fires. Fixed-camera behaviour is unchanged
# (drift stays below the threshold → full signal set, exactly as before). This is
# DISTINCT from the freeze-everything MOTION guard above, which targets violent shake.
REF_DRIFT_GUARD_ENABLED = True
REF_DRIFT_PIXEL_DELTA = 30         # Per-pixel grayscale delta vs the reference that counts
                                   # as "this background pixel drifted" (matches the diff
                                   # threshold used by the overflow signal itself).
REF_DRIFT_BG_RATIO = 0.10          # Background-drift fraction above which the reference is
                                   # treated as stale (camera moved). v6 fixed-cam tops out
                                   # ≈0.057; v7/v8 moving sit ≈0.18–0.27 — wide margin.

# ── Persistent-diff overflow (a STATIC new object above the rim) ──────────────
# Texture/diff signals can't see a SMOOTH overflow — a sheet of paper poking above
# a small office-bin rim has almost no edges/corners (v9), and the plain diff fires
# on anyone walking past. On a FIXED camera the one thing that separates a real
# overflow from a passer-by is TIME: the overflow sits above the rim persistently
# and STILL, a person is transient and MOVING. We accumulate, per pixel, an EMA of
# "different from the clean reference AND static frame-to-frame": a parked new
# object converges toward 1.0, while a moving person OR a panning background (whose
# changing pixels are exactly the moving ones) never does — so this also doesn't
# false-fire on v8's pan. It ADDS an OR-trigger on top of the texture/diff signals,
# leaving the outdoor clips' behaviour intact (their garbage is persistent+static
# too, so it only corroborates). Drift-independent by design, which is what v9
# needs (there the drift guard mis-reads moving people as a panning camera).
PERSIST_OVERFLOW_ENABLED = True
PERSIST_DIFF_PIXEL_DELTA = 30      # per-pixel delta vs the clean reference that counts as "new"
PERSIST_STATIC_PIXEL_DELTA = 25    # per-pixel delta vs the PREVIOUS processed frame below which
                                   # a pixel is "still" (a person/pan exceeds this and is excluded)
PERSIST_EMA_DECAY = 0.9            # EMA memory: a steady new+static pixel → 1.0, a transient one stays low
PERSIST_CONFIRM_LEVEL = 0.55       # a pixel counts as "persistently occupied" once its EMA exceeds this
PERSIST_OVERFLOW_RATIO = 0.10      # fraction of the above-rim zone that must be persistently occupied to fire

OVERFLOW_ZONE_RATIO = 0.30         # Top 30% of bin ROI = overflow zone
REFERENCE_FRAME_COUNT = 10         # Avg first N frames as "clean" reference
REFERENCE_BLUR_KERNEL = 7          # Gaussian blur kernel (odd) used for BOTH the reference
                                   # frame and the live ROI so frame-diff compares like-for-like

# Absolute-texture overflow fallback.  Catches bins that START overflowing
# (where the reference already contains the overflow, so diff ≈ 0) AND is the
# SOLE overflow judge under camera drift (when the diff-vs-reference signal is
# dropped). BOTH thresholds must fire simultaneously to avoid false positives
# from a textured wall / watermark above the rim.
# Threshold set from measured edge-density above the rim across clips: a SMOOTH
# overflow (e.g. v4's cardboard middle bin) bottoms out ≈0.044 (p10) while a
# closed lid under a pan (v8) tops out ≈0.032 (p90). 0.045 sits in that gap and,
# crucially, does NOT raise v8's false-overflow rate above its baseline (measured
# 10% at both 0.05 and 0.045 under dashboard settings) while still lowering the
# bar enough to pull in the smooth cardboard pile. Dropping to 0.04 fires the
# middle bin a touch more but regresses v8 to 17%, so we hold at 0.045.
ABS_EDGE_OVERFLOW_THRESH = 0.045   # edge density above rim (absolute)
ABS_CORNER_OVERFLOW_THRESH = 12    # corner count above rim (absolute)

# Fill-score model. Final fill level is a weighted blend of:
#   corner_score (clutter), edge_score (texture), diff_score (vs clean reference)
FILL_CORNER_NORM = 40.0            # corner count that maps to a 100% corner score
FILL_EDGE_NORM = 0.15             # edge density that maps to a 100% edge score
FILL_WEIGHTS_WITH_REF = (0.4, 0.4, 0.2)   # (corner, edge, diff) when a reference exists
FILL_WEIGHTS_NO_REF = (0.6, 0.4)          # (corner, edge) when no reference exists yet

# ============ ROI TRACKING ============
# Continuous bin tracking with EMA-smoothed positions.  Every processed
# frame runs YOLO detection; IoU matching links detections to persistent
# tracks; EMA smoothing keeps ROIs stable but still following the physical
# bin if the camera moves.
ROI_SMOOTHING_ALPHA = 0.30         # EMA factor (0=frozen, 1=instant snap to new detection)
ROI_LOCKED_ALPHA_SCALE = 0.35      # When "Lock ROI" is checked, alpha *= this (slower tracking)
ROI_IOU_MATCH_THRESH = 0.20        # Min IoU to match a new detection to an existing track
ROI_MIN_HIT_FRAMES = 2             # Consecutive detections before a track becomes active
ROI_MAX_MISS_FRAMES = 60           # Keep a track alive N frames after the bin is no longer detected

# ── Overlap suppression (de-duplicate ROIs) ──────────────────────────────────
# A single bin often produces several overlapping/nested YOLO boxes; without
# suppression each spawns its own track and you get stacked, oversized ROIs.
# We suppress the weaker box when two boxes overlap heavily (IoU) OR when one is
# largely swallowed by another (containment), so adjacent DISTINCT bins survive
# but same-bin fragments collapse to one.
BIN_NMS_IOU = 0.45                 # IoU above this = same bin → drop the weaker box
BIN_NMS_CONTAIN = 0.65             # If this fraction of the smaller box sits inside
                                   # a larger one, treat them as the same bin
ROI_SHRINK_RATIO = 0.0             # Trim this fraction off each side of the ROI width
                                   # to hug the bin body (0 = use full detection width)

# ── Frame-edge sliver suppression ────────────────────────────────────────────
# A narrow box flush against the LEFT/RIGHT frame border is almost always a
# cut-off partial — the fence corner, or half of a bin sliced by the frame edge —
# not a real, separately-monitorable dustbin. Tracking it spawns a phantom bin
# that free-fires its own overflow alert (seen on v4: an x=0, 80px-wide sliver).
# We drop a track only when it BOTH touches a frame edge AND is narrow, so a
# legitimately narrow bin sitting mid-frame is never removed.
EDGE_SLIVER_SUPPRESS = True
EDGE_SLIVER_MARGIN_PX = 4          # A box within this many px of the L/R frame edge "touches" it
EDGE_SLIVER_MAX_WIDTH_RATIO = 0.12 # ...and narrower than this fraction of frame width → drop it


# ============ ALERT SETTINGS ============
ALERT_COOLDOWN_SECONDS = 300       # 5 min between alerts for same bin
SAVE_SNAPSHOTS = False             # Whether to save snapshots of overflowing bins to disk

