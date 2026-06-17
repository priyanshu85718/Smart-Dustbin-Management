"""
Smart Waste Management System — CLI Entry Point

Usage:
    python main.py                          # Run with default config
    python main.py --source video.mp4       # Run on a specific video
    python main.py --threshold 70           # Custom fill threshold
    python main.py --show                   # Show live annotated video window
"""
import argparse
import cv2

import config
from detector.waste_detector import WasteDetector
from detector.video_processor import VideoProcessor
from alerts.alert_manager import AlertManager
from utils.logger import setup_logger

logger = setup_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Waste Management — Overflow Detection System"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Video file path or camera index (overrides config)"
    )
    parser.add_argument(
        "--threshold", type=float, default=config.FILL_THRESHOLD,
        help=f"Fill level threshold to trigger alert (default: {config.FILL_THRESHOLD}%%)"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show live annotated video in a window"
    )
    parser.add_argument(
        "--frame-skip", type=int, default=config.FRAME_SKIP,
        help=f"Process every Nth frame (default: {config.FRAME_SKIP})"
    )
    parser.add_argument(
        "--backend", type=str, default=config.DETECTION_BACKEND,
        choices=["world", "oiv7"],
        help=f"Detection model: 'world' (YOLO-World) or 'oiv7' (Open Images V7). "
             f"Default: {config.DETECTION_BACKEND}"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(r"""
    ╔══════════════════════════════════════════════════════════════╗
    ║          🗑️  Smart Waste Management System  🗑️              ║
    ║          ─────────────────────────────────────               ║
    ║          Overflow Detection & Alert System                   ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    # Initialize detector (backend selects the model and its confidence defaults)
    model_path = config.OIV7_MODEL if args.backend == "oiv7" else config.WORLD_MODEL
    logger.info(f"Detection backend: {args.backend} → {model_path}")
    detector = WasteDetector(model_path=model_path)

    # Initialize alert manager
    alert_mgr = AlertManager(cooldown_seconds=config.ALERT_COOLDOWN_SECONDS)


    # Determine video sources
    if args.source:
        sources = [{
            "id": "cli_source",
            "name": f"CLI Source: {args.source}",
            "source": args.source,
        }]
    else:
        sources = config.VIDEO_SOURCES

    # Process each video source
    for src in sources:
        logger.info(f"Processing: {src['name']} ({src['source']})")

        # Reset the reference background so it never leaks between sources.
        detector.reset_reference()

        processor = VideoProcessor(
            source=src["source"],
            detector=detector,
            source_id=src["id"],
            source_name=src["name"],
            frame_skip=args.frame_skip,
            annotate=args.show,
        )

        if not processor.open():
            logger.error(f"Could not open source: {src['source']}")
            continue

        try:
            for result in processor.run():
                is_overflow = result["fill_info"].get("boundary_crossing_detected", False)
                fill = result["fill_info"]["fill_level"]
                frame_num = result["frame_number"]

                # Log status
                status = "🔴 OVERFLOW" if is_overflow else "🟢 OK"
                logger.info(
                    f"Frame {frame_num:>6d} │ "
                    f"Objects: {result['total_objects']} │ "
                    f"Waste: {result['waste_objects']} │ {status}"
                )

                # Trigger alert if overflowing (garbage crossed boundary)
                if is_overflow:
                    alert_mgr.trigger_alert(
                        source_id=src["id"],
                        source_name=src["name"],
                        fill_level=fill,
                        frame=result.get("frame"),
                    )

                # Show video window if requested
                if args.show:
                    cv2.imshow(f"Waste Monitor - {src['name']}", result["frame"])
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        logger.info("User pressed 'q' — stopping.")
                        processor.is_running = False
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            processor.close()
            if args.show:
                cv2.destroyAllWindows()

    # Summary
    print("\n" + "=" * 60)
    print("📊 Session Summary")
    print("=" * 60)
    history = alert_mgr.alert_history
    if history:
        print(f"Total alerts triggered: {len(history)}")
        for alert in history[-5:]:
            print(
                f"  {alert['timestamp']} │ {alert['source_name']} │ "
                f"OVERFLOW │ {alert['channel']} │ "
                f"{'✅' if alert['success'] else '❌'}"
            )
    else:
        print("No overflow alerts triggered during this session.")
    print("=" * 60)


if __name__ == "__main__":
    main()
