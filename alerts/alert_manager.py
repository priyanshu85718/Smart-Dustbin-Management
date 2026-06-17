"""
Alert Manager — central dispatcher that handles cooldown logic
and routes alerts to configured channels.
"""
import time
import threading
import cv2
import os
import numpy as np
from datetime import datetime
import config
from utils.logger import setup_logger

logger = setup_logger("alert_manager")


class AlertManager:
    """Manages alerts with cooldown to prevent alert spam."""

    def __init__(self, cooldown_seconds: int = 300):
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time: dict[str, float] = {}
        self._alert_history: list[dict] = []
        self._lock = threading.Lock()

        # Snapshot directory
        self.save_snapshots = getattr(config, "SAVE_SNAPSHOTS", False)
        self.snapshot_dir = "snapshots"
        if self.save_snapshots:
            os.makedirs(self.snapshot_dir, exist_ok=True)

    @property
    def alert_history(self) -> list[dict]:
        """Get a copy of alert history."""
        with self._lock:
            return list(self._alert_history)

    def _can_alert(self, source_id: str) -> bool:
        """Check if enough time has passed since last alert for this source."""
        now = time.time()
        last = self._last_alert_time.get(source_id, 0)
        return (now - last) >= self.cooldown_seconds

    def _record_alert(self, source_id: str, source_name: str, fill_level: float, channel: str, success: bool):
        """Record an alert in history."""
        with self._lock:
            self._last_alert_time[source_id] = time.time()
            self._alert_history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source_id": source_id,
                "source_name": source_name,
                "fill_level": fill_level,
                "channel": channel,
                "success": success,
            })
            # Keep last 100 alerts
            if len(self._alert_history) > 100:
                self._alert_history = self._alert_history[-100:]

    def save_snapshot(self, frame: np.ndarray, source_id: str) -> str:
        """Save a snapshot of the overflowing bin."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{source_id}_{timestamp}.jpg"
        filepath = os.path.join(self.snapshot_dir, filename)
        cv2.imwrite(filepath, frame)
        logger.info(f"Snapshot saved: {filepath}")
        return filepath

    def trigger_alert(
        self,
        source_id: str,
        source_name: str,
        fill_level: float,
        frame: np.ndarray | None = None,
    ):
        """
        Trigger an alert if cooldown has passed.

        Args:
            source_id: Unique ID of the camera/bin source.
            source_name: Human-readable name of the source.
            fill_level: Current fill level percentage.
            frame: Optional frame for snapshot.
        """
        if not self._can_alert(source_id):
            remaining = self.cooldown_seconds - (time.time() - self._last_alert_time.get(source_id, 0))
            logger.debug(
                f"Alert cooldown active for {source_id}. "
                f"Next alert in {remaining:.0f}s"
            )
            return

        logger.warning(
            f"🚨 OVERFLOW DETECTED at '{source_name}' ({source_id}) — "
            f"Garbage crossed rim boundary!"
        )

        # Save snapshot
        if self.save_snapshots and frame is not None:
            self.save_snapshot(frame, source_id)

        # Console alert (always active)
        self._record_alert(source_id, source_name, fill_level, "console", True)
        print(f"\n{'='*60}")
        print(f"🚨 WASTE OVERFLOW ALERT")
        print(f"   Location : {source_name}")
        print(f"   Status   : OVERFLOW (Boundary Breached)")
        print(f"   Time     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")



    def reset_cooldown(self, source_id: str):
        """Reset cooldown for a specific source (e.g., after bin is emptied)."""
        with self._lock:
            if source_id in self._last_alert_time:
                del self._last_alert_time[source_id]
                logger.info(f"Cooldown reset for {source_id}")
