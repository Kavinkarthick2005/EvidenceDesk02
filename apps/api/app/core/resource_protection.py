"""Process-local resource protection primitives for single-process EvidenceDesk deployments.

Provides:
- Trusted proxy-chain client IP extraction & IPv4/IPv6 normalization.
- Thread-safe bounded token-bucket rate limiter with atomic multi-key admission
  and active-bucket eviction bypass prevention.
- Bounded QA/generation concurrency executor that holds slots until underlying
  threads finish (never releasing on caller cancellation or HTTP timeout).
- Process-local disk capacity reservation manager preventing check-then-write races.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import ipaddress
import math
import shutil
import threading
import time
from typing import Any, Callable, Sequence, TypeVar

from app.core.metrics import metrics_registry

T = TypeVar("T")

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def parse_trusted_proxy_cidrs(cidrs: Sequence[str]) -> tuple[_Network, ...]:
    """Validate and parse configured trusted proxy IP/CIDR entries."""
    parsed: list[_Network] = []
    for raw in cidrs:
        clean = (raw or "").strip()
        if not clean:
            continue
        parsed.append(ipaddress.ip_network(clean, strict=False))
    return tuple(parsed)


def _normalize_ip(raw_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        addr = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_trusted_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    trusted_nets: Sequence[_Network],
) -> bool:
    return any(addr in net for net in trusted_nets)


def extract_client_ip(
    peer_host: str | None,
    x_forwarded_for: str | None,
    trusted_proxies: Sequence[_Network] = (),
) -> str:
    """Resolve normalized client IP, honoring X-Forwarded-For only from trusted proxy chains."""
    peer_addr = _normalize_ip(peer_host or "")
    if peer_addr is None:
        return "unknown"

    if not trusted_proxies or not _is_trusted_ip(peer_addr, trusted_proxies):
        return str(peer_addr)

    if not x_forwarded_for or not x_forwarded_for.strip():
        return str(peer_addr)

    hops = [h.strip() for h in x_forwarded_for.split(",") if h.strip()]
    if not hops:
        return str(peer_addr)

    parsed_hops: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for hop in hops:
        addr = _normalize_ip(hop)
        if addr is None:
            # Malformed X-Forwarded-For header -> fail safely to socket peer IP
            return str(peer_addr)
        parsed_hops.append(addr)

    # Walk right-to-left across the forwarding chain, skipping trusted proxies
    for addr in reversed(parsed_hops):
        if not _is_trusted_ip(addr, trusted_proxies):
            return str(addr)
    return str(parsed_hops[0])


@dataclass
class _Bucket:
    tokens: float
    capacity: float
    refill_per_sec: float
    last_refill: float
    last_seen: float


class BoundedTokenBucketLimiter:
    """Thread-safe, bounded-memory token-bucket rate limiter."""

    def __init__(
        self,
        *,
        max_buckets: int = 10000,
        idle_ttl_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_buckets = max(1, int(max_buckets))
        self._idle_ttl = max(1.0, float(idle_ttl_seconds))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            k
            for k, b in self._buckets.items()
            if (now - b.last_seen) >= self._idle_ttl and b.tokens >= (b.capacity - 1e-6)
        ]
        for k in expired:
            self._buckets.pop(k, None)
        if len(self._buckets) >= self._max_buckets:
            # Also reclaim idle buckets even if partially used after 2x idle TTL
            stale = [k for k, b in self._buckets.items() if (now - b.last_seen) >= (self._idle_ttl * 2.0)]
            for k in stale:
                self._buckets.pop(k, None)

    def _get_or_create_locked(self, key: str, rpm: int, now: float) -> _Bucket | None:
        b = self._buckets.get(key)
        cap = float(max(1, rpm))
        rate = cap / 60.0
        if b is not None:
            elapsed = max(0.0, now - b.last_refill)
            b.tokens = min(cap, b.tokens + elapsed * rate)
            b.capacity = cap
            b.refill_per_sec = rate
            b.last_refill = now
            b.last_seen = now
            return b

        if len(self._buckets) >= self._max_buckets:
            self._evict_expired_locked(now)
            if len(self._buckets) >= self._max_buckets:
                # Refuse creating untracked buckets when full instead of evicting active drained buckets
                return None

        b = _Bucket(tokens=cap, capacity=cap, refill_per_sec=rate, last_refill=now, last_seen=now)
        self._buckets[key] = b
        return b

    def consume_many(
        self,
        entries: Sequence[tuple[str, int]],
        *,
        tier: str = "api",
    ) -> tuple[bool, int]:
        """Atomically check and consume 1 token from all `(bucket_key, rpm)` entries.

        Returns `(allowed, retry_after_seconds)`.
        """
        now = self._clock()
        with self._lock:
            resolved: list[_Bucket] = []
            for key, rpm in entries:
                b = self._get_or_create_locked(key, rpm, now)
                if b is None:
                    metrics_registry.rate_limit_decisions_total.inc(tier=tier, outcome="capacity_rejected")
                    return False, 5
                resolved.append(b)

            max_wait = 0.0
            for b in resolved:
                if b.tokens < 1.0:
                    needed = 1.0 - b.tokens
                    max_wait = max(max_wait, needed / max(1e-6, b.refill_per_sec))

            if max_wait > 0.0:
                metrics_registry.rate_limit_decisions_total.inc(tier=tier, outcome="rejected")
                return False, max(1, int(math.ceil(max_wait)))

            for b in resolved:
                b.tokens -= 1.0

            metrics_registry.rate_limit_decisions_total.inc(tier=tier, outcome="allowed")
            return True, 0

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


class GenerationSaturationError(RuntimeError):
    """Raised when generation concurrency queue or wait timeout is exhausted."""


class GenerationExecutionTimeoutError(RuntimeError):
    """Raised when generation execution exceeds overall deadline."""


class GenerationConcurrencyLimiter:
    """Bounded per-process generation executor with cancellation-safe slot accounting.

    Slots remain held until the underlying worker future completes, even if the
    awaiting HTTP request is cancelled or times out.
    """

    def __init__(self, *, max_concurrent: int = 2, max_pending: int = 8) -> None:
        self._max_concurrent = max(1, int(max_concurrent))
        self._max_pending = max(0, int(max_pending))
        self._cond = threading.Condition()
        self._active = 0
        self._pending = 0
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_concurrent,
            thread_name_prefix="ed-gen",
        )

    @property
    def active_count(self) -> int:
        with self._cond:
            return self._active

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._pending

    def _acquire_slot_blocking(self, wait_timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, wait_timeout)
        with self._cond:
            if self._closed:
                return False
            if self._pending >= self._max_pending and self._active >= self._max_concurrent:
                return False
            self._pending += 1
            metrics_registry.generation_pending.set(float(self._pending))
            try:
                while self._active >= self._max_concurrent and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
                if self._closed:
                    return False
                self._active += 1
                metrics_registry.generation_active.set(float(self._active))
                return True
            finally:
                self._pending -= 1
                metrics_registry.generation_pending.set(float(self._pending))

    def _release_slot(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            metrics_registry.generation_active.set(float(self._active))
            self._cond.notify_all()

    async def run(
        self,
        fn: Callable[..., T],
        *args: Any,
        wait_timeout: float = 5.0,
        exec_timeout: float = 75.0,
        **kwargs: Any,
    ) -> T:
        loop = asyncio.get_running_loop()
        acquired = await loop.run_in_executor(None, self._acquire_slot_blocking, wait_timeout)
        if not acquired:
            metrics_registry.generation_admissions_total.inc(outcome="rejected_saturated")
            raise GenerationSaturationError(
                "Generation service is currently at capacity. Please retry shortly."
            )

        metrics_registry.generation_admissions_total.inc(outcome="admitted")
        fut: Future[T] = self._executor.submit(fn, *args, **kwargs)
        fut.add_done_callback(lambda _f: self._release_slot())

        wrapped = asyncio.wrap_future(fut)
        try:
            return await asyncio.wait_for(asyncio.shield(wrapped), timeout=exec_timeout)
        except asyncio.TimeoutError as exc:
            metrics_registry.generation_admissions_total.inc(outcome="timed_out")
            raise GenerationExecutionTimeoutError(
                f"QA generation exceeded overall deadline of {exec_timeout:.1f}s."
            ) from exc

    def shutdown(self, *, wait: bool = False) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._executor.shutdown(wait=wait, cancel_futures=True)


class InsufficientDiskHeadroomError(RuntimeError):
    """Raised when managed storage volume lacks configured minimum free disk headroom."""


class DiskReservationManager:
    """Thread-safe process-local byte reservation manager for concurrent uploads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reserved_bytes = 0

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved_bytes

    def reserve(
        self,
        bytes_needed: int,
        *,
        storage_root: Any,
        min_free_mb: int,
    ) -> int:
        """Atomically reserve `bytes_needed` if free space minus reservations stays >= `min_free_mb`."""
        needed = max(0, int(bytes_needed))
        min_free_bytes = max(0, int(min_free_mb)) * 1024 * 1024
        storage_root.mkdir(parents=True, exist_ok=True)

        with self._lock:
            free_bytes = shutil.disk_usage(storage_root).free
            effective_free = free_bytes - self._reserved_bytes - needed
            if effective_free < min_free_bytes:
                metrics_registry.storage_reservations_rejected_total.inc(reason="low_disk_headroom")
                raise InsufficientDiskHeadroomError(
                    "Insufficient storage capacity available to accept upload."
                )
            self._reserved_bytes += needed
            return needed

    def release(self, reserved_amount: int) -> None:
        if reserved_amount <= 0:
            return
        with self._lock:
            self._reserved_bytes = max(0, self._reserved_bytes - int(reserved_amount))
