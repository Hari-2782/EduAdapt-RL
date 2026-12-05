"""Lightweight operational monitoring and Prometheus-compatible metrics for the API."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass

from app.api.schemas import DIFFICULTY_LABELS
from app.rl.environment import OBSERVATION_FEATURES

logger = logging.getLogger("eduadapt.api")


@dataclass(frozen=True)
class MetricsSnapshot:
    """Point-in-time operational summary of API inference traffic."""

    total_requests: int
    error_requests: int
    mean_latency_ms: float
    max_latency_ms: float
    action_counts: dict[str, int]
    feature_means: dict[str, float]


class InferenceMonitor:
    """Thread-safe tracker for request counts, latency, action distribution, and feature means."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_requests = 0
        self._error_requests = 0
        self._sum_latency_ms = 0.0
        self._max_latency_ms = 0.0
        self._action_counts = {label: 0 for label in DIFFICULTY_LABELS}
        self._feature_sums = {name: 0.0 for name in OBSERVATION_FEATURES}

    def record_success(
        self,
        action_label: str,
        latency_ms: float,
        features: list[float],
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._sum_latency_ms += latency_ms
            self._max_latency_ms = max(self._max_latency_ms, latency_ms)
            if action_label in self._action_counts:
                self._action_counts[action_label] += 1
            for name, val in zip(OBSERVATION_FEATURES, features, strict=True):
                self._feature_sums[name] += float(val)

        logger.info(
            json.dumps(
                {
                    "event": "recommend_success",
                    "action_label": action_label,
                    "latency_ms": round(latency_ms, 3),
                }
            )
        )

    def record_error(self, reason: str, latency_ms: float) -> None:
        with self._lock:
            self._total_requests += 1
            self._error_requests += 1
            self._sum_latency_ms += latency_ms
            self._max_latency_ms = max(self._max_latency_ms, latency_ms)

        logger.warning(
            json.dumps(
                {
                    "event": "recommend_error",
                    "reason": reason,
                    "latency_ms": round(latency_ms, 3),
                }
            )
        )

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            ok_count = self._total_requests - self._error_requests
            mean_lat = (
                (self._sum_latency_ms / self._total_requests) if self._total_requests else 0.0
            )
            means = {
                name: (self._feature_sums[name] / ok_count if ok_count > 0 else 0.0)
                for name in OBSERVATION_FEATURES
            }
            return MetricsSnapshot(
                total_requests=self._total_requests,
                error_requests=self._error_requests,
                mean_latency_ms=round(mean_lat, 4),
                max_latency_ms=round(self._max_latency_ms, 4),
                action_counts=dict(self._action_counts),
                feature_means=means,
            )

    def to_prometheus_text(self) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP eduadapt_requests_total Total /recommend requests",
            "# TYPE eduadapt_requests_total counter",
            f"eduadapt_requests_total {snap.total_requests}",
            "# HELP eduadapt_errors_total Failed /recommend requests",
            "# TYPE eduadapt_errors_total counter",
            f"eduadapt_errors_total {snap.error_requests}",
            "# HELP eduadapt_latency_ms_avg Mean /recommend latency in milliseconds",
            "# TYPE eduadapt_latency_ms_avg gauge",
            f"eduadapt_latency_ms_avg {snap.mean_latency_ms}",
            "# HELP eduadapt_action_count Recommended difficulty counts",
            "# TYPE eduadapt_action_count counter",
        ]
        for label, count in snap.action_counts.items():
            lines.append(f'eduadapt_action_count{{difficulty="{label}"}} {count}')
        return "\n".join(lines) + "\n"
