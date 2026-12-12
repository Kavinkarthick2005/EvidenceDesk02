"""Lightweight, zero-dependency, process-local Prometheus metrics registry.

Design invariants:
- Thread-safe (`threading.Lock`) with finite enumerated label enforcement.
- Strictly process-local aggregation (multi-process deployments would expose per-worker metrics).
- Zero sensitive content, UUIDs, raw paths, or secret tokens in metric labels.
- Optional bounded cached snapshot for PostgreSQL queue counts and storage usage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import shutil
import threading
import time
from typing import Iterable

DEFAULT_HISTOGRAM_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)
BATCH_SIZE_BUCKETS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
EVIDENCE_COUNT_BUCKETS: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0)

_MAX_SERIES_PER_METRIC = 256


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")


def _format_labels(label_names: tuple[str, ...], label_values: tuple[str, ...]) -> str:
    if not label_names:
        return ""
    parts = [f'{k}="{_escape_label(v)}"' for k, v in zip(label_names, label_values, strict=True)]
    return "{" + ",".join(parts) + "}"


class _Counter:
    def __init__(self, name: str, help_text: str, label_names: tuple[str, ...] = ()) -> None:
        self.name = name
        self.help_text = help_text
        self.label_names = label_names
        self._lock = threading.Lock()
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            if key not in self._values and len(self._values) >= _MAX_SERIES_PER_METRIC:
                return
            self._values[key] = self._values.get(key, 0.0) + amount

    def get(self, **labels: str) -> float:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            return self._values.get(key, 0.0)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    def render(self) -> list[str]:
        with self._lock:
            items = sorted(self._values.items(), key=lambda x: x[0])
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} counter"]
        if not items and not self.label_names:
            lines.append(f"{self.name} 0")
        for key, val in items:
            lbl = _format_labels(self.label_names, key)
            lines.append(f"{self.name}{lbl} {val:g}")
        return lines


class _Gauge:
    def __init__(self, name: str, help_text: str, label_names: tuple[str, ...] = ()) -> None:
        self.name = name
        self.help_text = help_text
        self.label_names = label_names
        self._lock = threading.Lock()
        self._values: dict[tuple[str, ...], float] = {}

    def set(self, value: float, **labels: str) -> None:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            if key not in self._values and len(self._values) >= _MAX_SERIES_PER_METRIC:
                return
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            if key not in self._values and len(self._values) >= _MAX_SERIES_PER_METRIC:
                return
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels: str) -> None:
        self.inc(-amount, **labels)

    def get(self, **labels: str) -> float:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            return self._values.get(key, 0.0)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    def render(self) -> list[str]:
        with self._lock:
            items = sorted(self._values.items(), key=lambda x: x[0])
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} gauge"]
        if not items and not self.label_names:
            lines.append(f"{self.name} 0")
        for key, val in items:
            lbl = _format_labels(self.label_names, key)
            lines.append(f"{self.name}{lbl} {val:g}")
        return lines


@dataclass
class _HistState:
    counts: list[int]
    total_count: int = 0
    total_sum: float = 0.0


class _Histogram:
    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: tuple[str, ...] = (),
        buckets: tuple[float, ...] = DEFAULT_HISTOGRAM_BUCKETS,
    ) -> None:
        self.name = name
        self.help_text = help_text
        self.label_names = label_names
        self.buckets = tuple(sorted(buckets))
        self._lock = threading.Lock()
        self._series: dict[tuple[str, ...], _HistState] = {}

    def observe(self, value: float, **labels: str) -> None:
        if math.isnan(value) or value < 0:
            return
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            st = self._series.get(key)
            if st is None:
                if len(self._series) >= _MAX_SERIES_PER_METRIC:
                    return
                st = _HistState(counts=[0] * len(self.buckets))
                self._series[key] = st
            st.total_count += 1
            st.total_sum += float(value)
            for idx, bound in enumerate(self.buckets):
                if value <= bound:
                    st.counts[idx] += 1

    def get_count(self, **labels: str) -> int:
        key = tuple(str(labels[k]) for k in self.label_names)
        with self._lock:
            st = self._series.get(key)
            return st.total_count if st else 0

    def clear(self) -> None:
        with self._lock:
            self._series.clear()

    def render(self) -> list[str]:
        with self._lock:
            items = [
                (key, list(st.counts), st.total_count, st.total_sum)
                for key, st in sorted(self._series.items(), key=lambda x: x[0])
            ]
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} histogram"]
        for key, counts, total_count, total_sum in items:
            base = dict(zip(self.label_names, key, strict=True))
            for bound, cnt in zip(self.buckets, counts, strict=True):
                b_labels = {**base, "le": f"{bound:g}"}
                b_names = (*self.label_names, "le")
                b_vals = tuple(b_labels[k] for k in b_names)
                lines.append(f"{self.name}_bucket{_format_labels(b_names, b_vals)} {cnt}")
            inf_names = (*self.label_names, "le")
            inf_vals = (*key, "+Inf")
            lines.append(f"{self.name}_bucket{_format_labels(inf_names, inf_vals)} {total_count}")
            lbl = _format_labels(self.label_names, key)
            lines.append(f"{self.name}_sum{lbl} {total_sum:.6f}")
            lines.append(f"{self.name}_count{lbl} {total_count}")
        return lines


class MetricsRegistry:
    """Central process-local operational metrics registry for EvidenceDesk."""

    def __init__(self) -> None:
        self._snapshot_lock = threading.Lock()
        self._last_snapshot_ts: float = 0.0

        # HTTP metrics
        self.http_requests_total = _Counter(
            "evidencedesk_http_requests_total",
            "Total HTTP requests completed.",
            ("method", "route", "status_class"),
        )
        self.http_request_duration_seconds = _Histogram(
            "evidencedesk_http_request_duration_seconds",
            "HTTP request latency in seconds.",
            ("method", "route", "status_class"),
        )
        self.http_requests_in_flight = _Gauge(
            "evidencedesk_http_requests_in_flight",
            "HTTP requests currently in flight.",
        )
        self.http_errors_total = _Counter(
            "evidencedesk_http_errors_total",
            "Total sanitized HTTP error responses.",
            ("error_code", "status_class"),
        )
        self.auth_failures_total = _Counter(
            "evidencedesk_auth_failures_total",
            "Total authentication failures.",
            ("reason",),
        )
        self.authz_denials_total = _Counter(
            "evidencedesk_authz_denials_total",
            "Total authorization denials.",
            ("scope",),
        )

        # Durable ingestion metrics
        self.ingestion_queue_jobs = _Gauge(
            "evidencedesk_ingestion_queue_jobs",
            "Current durable ingestion job counts by status from PostgreSQL snapshot.",
            ("status",),
        )
        self.ingestion_queue_wait_seconds = _Histogram(
            "evidencedesk_ingestion_queue_wait_seconds",
            "Time spent queued before worker claim in seconds.",
        )
        self.ingestion_processing_duration_seconds = _Histogram(
            "evidencedesk_ingestion_processing_duration_seconds",
            "Total durable ingestion processing attempt duration in seconds.",
        )
        self.ingestion_attempts_total = _Counter(
            "evidencedesk_ingestion_attempts_total",
            "Total ingestion execution attempts by outcome.",
            ("outcome",),
        )
        self.ingestion_retries_scheduled_total = _Counter(
            "evidencedesk_ingestion_retries_scheduled_total",
            "Total ingestion retries scheduled.",
        )
        self.ingestion_jobs_terminal_total = _Counter(
            "evidencedesk_ingestion_jobs_terminal_total",
            "Total durable ingestion jobs reaching a terminal state.",
            ("outcome",),
        )
        self.ingestion_leases_expired_total = _Counter(
            "evidencedesk_ingestion_leases_expired_total",
            "Total expired ingestion leases detected by recovery.",
        )
        self.ingestion_jobs_recovered_total = _Counter(
            "evidencedesk_ingestion_jobs_recovered_total",
            "Total expired or orphan ingestion jobs recovered.",
        )
        self.ingestion_active_workers = _Gauge(
            "evidencedesk_ingestion_active_workers",
            "In-process ingestion worker attempts currently executing.",
        )
        self.ingestion_heartbeat_failures_total = _Counter(
            "evidencedesk_ingestion_heartbeat_failures_total",
            "Total worker lease heartbeat renewal failures.",
            ("reason",),
        )
        self.ingestion_stale_rejections_total = _Counter(
            "evidencedesk_ingestion_stale_rejections_total",
            "Total stale worker persistence/completion rejections.",
        )

        # RAG pipeline metrics
        self.rag_stage_duration_seconds = _Histogram(
            "evidencedesk_rag_stage_duration_seconds",
            "Elapsed duration of RAG pipeline stages in seconds.",
            ("stage",),
        )
        self.rag_embedding_batch_size = _Histogram(
            "evidencedesk_rag_embedding_batch_size",
            "Number of text chunks embedded per batch.",
            buckets=BATCH_SIZE_BUCKETS,
        )
        self.rag_retrieved_evidence_count = _Histogram(
            "evidencedesk_rag_retrieved_evidence_count",
            "Number of evidence chunks returned to QA orchestration.",
            buckets=EVIDENCE_COUNT_BUCKETS,
        )
        self.qa_requests_total = _Counter(
            "evidencedesk_qa_requests_total",
            "Total QA orchestration requests by outcome and bounded abstention reason.",
            ("outcome", "abstention_reason"),
        )
        self.generation_failures_total = _Counter(
            "evidencedesk_generation_failures_total",
            "Total generation provider timeouts and operational failures.",
            ("reason",),
        )

        # Database & storage metrics
        self.db_pool_size = _Gauge(
            "evidencedesk_db_pool_size",
            "Configured SQLAlchemy connection pool size.",
        )
        self.db_pool_checked_out = _Gauge(
            "evidencedesk_db_pool_checked_out",
            "Currently checked-out SQLAlchemy connections.",
        )
        self.db_pool_overflow = _Gauge(
            "evidencedesk_db_pool_overflow",
            "Current SQLAlchemy overflow connections.",
        )
        self.db_pool_checkout_duration_seconds = _Histogram(
            "evidencedesk_db_pool_checkout_duration_seconds",
            "SQLAlchemy pool connection checkout latency in seconds.",
        )
        self.db_pool_checkout_failures_total = _Counter(
            "evidencedesk_db_pool_checkout_failures_total",
            "Total SQLAlchemy pool checkout failures.",
        )
        self.db_readiness_status = _Gauge(
            "evidencedesk_db_readiness_status",
            "Database readiness indicator (1=ready, 0=unready).",
        )
        self.storage_bytes_used = _Gauge(
            "evidencedesk_storage_bytes_used",
            "Bytes occupied by managed document files.",
        )
        self.storage_disk_available_bytes = _Gauge(
            "evidencedesk_storage_disk_available_bytes",
            "Free disk bytes available on document storage volume.",
        )

        # Queue snapshot health & Stage 9.3D.2 resource-protection metrics
        self.ingestion_queue_snapshot_ok = _Gauge(
            "evidencedesk_ingestion_queue_snapshot_ok",
            "Whether the latest PostgreSQL queue snapshot succeeded (1=ok, 0=stale/failed).",
        )
        self.ingestion_queue_snapshot_failures_total = _Counter(
            "evidencedesk_ingestion_queue_snapshot_failures_total",
            "Total failed PostgreSQL queue snapshot refreshes.",
        )
        self.rate_limit_decisions_total = _Counter(
            "evidencedesk_rate_limit_decisions_total",
            "Total rate-limiter admission decisions by tier and outcome.",
            ("tier", "outcome"),
        )
        self.generation_admissions_total = _Counter(
            "evidencedesk_generation_admissions_total",
            "Total QA generation concurrency admissions by outcome.",
            ("outcome",),
        )
        self.generation_active = _Gauge(
            "evidencedesk_generation_active",
            "Currently executing generation calls.",
        )
        self.generation_pending = _Gauge(
            "evidencedesk_generation_pending",
            "Currently queued generation calls waiting for a slot.",
        )
        self.storage_reservations_rejected_total = _Counter(
            "evidencedesk_storage_reservations_rejected_total",
            "Total storage disk capacity reservation rejections.",
            ("reason",),
        )
        self.orphan_reconcile_runs_total = _Counter(
            "evidencedesk_orphan_reconcile_runs_total",
            "Total periodic orphan-file reconciliation runs by outcome.",
            ("outcome",),
        )
        self.orphan_reconcile_deleted_total = _Counter(
            "evidencedesk_orphan_reconcile_deleted_total",
            "Total orphan files removed by periodic reconciliation.",
        )

    def _all_metrics(self) -> Iterable[_Counter | _Gauge | _Histogram]:
        return (
            self.http_requests_total,
            self.http_request_duration_seconds,
            self.http_requests_in_flight,
            self.http_errors_total,
            self.auth_failures_total,
            self.authz_denials_total,
            self.ingestion_queue_jobs,
            self.ingestion_queue_wait_seconds,
            self.ingestion_processing_duration_seconds,
            self.ingestion_attempts_total,
            self.ingestion_retries_scheduled_total,
            self.ingestion_jobs_terminal_total,
            self.ingestion_leases_expired_total,
            self.ingestion_jobs_recovered_total,
            self.ingestion_active_workers,
            self.ingestion_heartbeat_failures_total,
            self.ingestion_stale_rejections_total,
            self.rag_stage_duration_seconds,
            self.rag_embedding_batch_size,
            self.rag_retrieved_evidence_count,
            self.qa_requests_total,
            self.generation_failures_total,
            self.db_pool_size,
            self.db_pool_checked_out,
            self.db_pool_overflow,
            self.db_pool_checkout_duration_seconds,
            self.db_pool_checkout_failures_total,
            self.db_readiness_status,
            self.storage_bytes_used,
            self.storage_disk_available_bytes,
            self.ingestion_queue_snapshot_ok,
            self.ingestion_queue_snapshot_failures_total,
            self.rate_limit_decisions_total,
            self.generation_admissions_total,
            self.generation_active,
            self.generation_pending,
            self.storage_reservations_rejected_total,
            self.orphan_reconcile_runs_total,
            self.orphan_reconcile_deleted_total,
        )

    def reset(self) -> None:
        with self._snapshot_lock:
            self._last_snapshot_ts = 0.0
        for metric in self._all_metrics():
            metric.clear()

    def refresh_cached_snapshots(self, settings, db_session=None) -> None:
        """Refresh bounded queue depth, pool gauges, and storage gauges at most once per TTL."""
        now = time.monotonic()
        ttl = float(getattr(settings, "METRICS_QUEUE_CACHE_TTL_SECONDS", 5.0))
        with self._snapshot_lock:
            if (now - self._last_snapshot_ts) < ttl:
                return
            self._last_snapshot_ts = now

        # 1. Storage usage (single flat directory scan + disk_usage, no recursive walk)
        try:
            storage_root = settings.resolved_document_storage_path
            if storage_root.exists():
                used = sum(
                    entry.stat().st_size
                    for entry in storage_root.iterdir()
                    if entry.is_file() and not entry.is_symlink()
                )
                self.storage_bytes_used.set(float(used))
                self.storage_disk_available_bytes.set(float(shutil.disk_usage(storage_root).free))
        except Exception:
            pass

        # 2. Pool metrics & PostgreSQL durable queue depth
        try:
            if db_session is not None:
                import sqlalchemy as sa
                from sqlalchemy.pool import QueuePool

                bind = db_session.get_bind()
                pool = getattr(bind, "pool", None)
                if isinstance(pool, QueuePool):
                    self.db_pool_size.set(float(pool.size()))
                    self.db_pool_checked_out.set(float(pool.checkedout()))
                    self.db_pool_overflow.set(float(max(0, pool.overflow())))

                if sa.inspect(bind).has_table("ingestion_jobs"):
                    rows = db_session.execute(
                        sa.text(
                            "SELECT status, COUNT(*) FROM ingestion_jobs "
                            "WHERE status IN ('queued', 'retry_wait', 'running') "
                            "GROUP BY status"
                        )
                    ).all()
                    counts = {"queued": 0, "retry_wait": 0, "running": 0}
                    for st, cnt in rows:
                        if st in counts:
                            counts[st] = int(cnt)
                    for st, cnt in counts.items():
                        self.ingestion_queue_jobs.set(float(cnt), status=st)
                self.db_readiness_status.set(1.0)
                self.ingestion_queue_snapshot_ok.set(1.0)
        except Exception:
            self.db_readiness_status.set(0.0)
            self.ingestion_queue_snapshot_ok.set(0.0)
            self.ingestion_queue_snapshot_failures_total.inc()

    def render_prometheus(self) -> str:
        lines: list[str] = []
        for metric in self._all_metrics():
            lines.extend(metric.render())
        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
