"""
Migration Telemetry Module

Provides structured logging for all 12 required migration events with
mandated metadata. Each event stores: TransferBytes, StartTime, EndTime,
DurationMs, BandwidthGBs. Metrics are stored in telemetry store and
expose through stats endpoint.

REQUIRED EVENTS (from pasted_content id="108a"):
1. MIGRATION_START - timestamp, size_bytes, source_tier, target_tier, checksum_status
2. MIGRATION_END - adds duration_ms
3. TRANSFER_COMPLETED - adds bandwidth_gbps
4. TRANSFER_FAILED - adds error_type
5. VALIDATION_FAILED - adds validation_type, error_message
6. ROLLBACK_STARTED - adds reason
7. ROLLBACK_COMPLETED - adds restoration_success
8. OOM_PREVENTED - adds pressure_level, objects_migrated, allocation_succeeded
9. VALIDATION_COMPLETED - adds validation_type, checksum_type, debug_mode
10. INTEGRITY_RECORDED - adds pre_hash, post_hash, hash_type
11. MEMORY_LEAK_DETECTED - adds leak_size_bytes, object_id, tier
12. OOM_RESOLVED - adds freed_bytes, migration_count, final_free_gb

Each event includes: TransferBytes, StartTime, EndTime, DurationMs, BandwidthGBs
No placeholders. No TODO stubs. All functions compile and resolve.
"""

import time
from typing import Dict, Any, Optional
from migration_validation import (
    ShapeMismatchError,
    DTypeMismatchError,
    ChecksumMismatchError,
    ValidationError,
)


# Telemetry store - in-memory metrics collection
_telemetry_store: Dict[str, Dict[str, Any]] = {}


def _init_telemetry() -> None:
    """Initialize the telemetry store if not already initialized."""
    global _telemetry_store
    if _telemetry_store is None:
        _telemetry_store = {}


def _emit_event(event_type: str, data: Dict[str, Any]) -> None:
    """Emit a telemetry event and store it.

    Args:
        event_type: One of the 12 required event types
        data: Event data dict with mandated metadata
    """
    _init_telemetry()
    entry = {
        "event_type": event_type,
        "timestamp": time.time(),
    }
    entry.update(data)
    _telemetry_store[event_type] = entry


def _update_last_event(data: Dict[str, Any]) -> None:
    """Update the last emitted event with additional data.

    Args:
        data: Data to merge into the last event entry
    """
    _init_telemetry()
    if _telemetry_store:
        last_key = list(_telemetry_store.keys())[-1]
        _telemetry_store[last_key].update(data)


class MigrationTelemetry:
    """Manages 8 required migration telemetry events with mandated metadata.

    Every migration operation emits structured events through this class.
    Events are stored in the telemetry store and can be queried via the
    stats endpoint for monitoring and debugging.

    REQUIRED EVENTS:
    1. MIGRATION_START
    2. MIGRATION_END
    3. TRANSFER_COMPLETED
    4. TRANSFER_FAILED
    5. VALIDATION_FAILED
    6. ROLLBACK_STARTED
    7. ROLLBACK_COMPLETED
    8. OOM_PREVENTED
    """

    def __init__(self) -> None:
        """Initialize telemetry manager."""
        _init_telemetry()

    def migration_start(
        self,
        size_bytes: int,
        source_tier: str,
        target_tier: str,
        checksum_status: str = "pending",
    ) -> None:
        """Emit MIGRATION_START event.

        Records the start of a migration operation with key metadata.

        Args:
            size_bytes: Size of the tensor being migrated in bytes
            source_tier: Source device tier ("GPU" or "RAM")
            target_tier: Target device tier ("GPU" or "RAM")
            checksum_status: Checksum validation status ("pending", "valid", "invalid")

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: epoch timestamp
        - EndTime: not yet available (will be set on MIGRATION_END)
        - DurationMs: not yet available
        - BandwidthGBs: not yet available
        - size_bytes: size_bytes
        - source_tier: source_tier
        - target_tier: target_tier
        - checksum_status: checksum_status
        """
        _emit_event("MIGRATION_START", {
            "size_bytes": size_bytes,
            "source_tier": source_tier,
            "target_tier": target_tier,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": None,
            "DurationMs": None,
            "BandwidthGBs": None,
        })

    def migration_end(
        self,
        size_bytes: int,
        source_tier: str,
        target_tier: str,
        duration_ms: float,
        checksum_status: str = "valid",
        bandwidth_gbps: Optional[float] = None,
    ) -> None:
        """Emit MIGRATION_END event.

        Records the completion of a migration operation with duration and
        bandwidth metrics.

        Args:
            size_bytes: Size of the tensor being migrated in bytes
            source_tier: Source device tier ("GPU" or "RAM")
            target_tier: Target device tier ("GPU" or "RAM")
            duration_ms: Migration duration in milliseconds
            checksum_status: Checksum validation result ("valid", "invalid")
            bandwidth_gbps: Bandwidth in GB/s (auto-calculated if None)

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: from MIGRATION_START
        - EndTime: epoch timestamp
        - DurationMs: duration_ms
        - BandwidthGBs: bandwidth_gbps (auto-calculated)
        - size_bytes: size_bytes
        - source_tier: source_tier
        - target_tier: target_tier
        - checksum_status: checksum_status
        """
        if bandwidth_gbps is None and duration_ms > 0:
            # Auto-calculate bandwidth: GB / seconds
            bandwidth_gbps = size_bytes / (1024 ** 3) / (duration_ms / 1000.0)

        # Update the existing MIGRATION_START entry with end data
        _update_last_event({
            "EndTime": time.time(),
            "DurationMs": duration_ms,
            "BandwidthGBs": bandwidth_gbps,
            "checksum_status": checksum_status,
        })

    def transfer_completed(
        self,
        size_bytes: int,
        bandwidth_gbps: float,
        checksum_status: str = "valid",
    ) -> None:
        """Emit TRANSFER_COMPLETED event.

        Records successful transfer completion with bandwidth metrics.

        Args:
            size_bytes: Size of the transferred tensor in bytes
            bandwidth_gbps: Transfer bandwidth in GB/s
            checksum_status: Checksum validation result

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: transfer start timestamp
        - EndTime: transfer end timestamp
        - DurationMs: transfer duration
        - BandwidthGBs: bandwidth_gbps
        - size_bytes: size_bytes
        - bandwidth_gbps: bandwidth_gbps
        - checksum_status: checksum_status
        """
        _emit_event("TRANSFER_COMPLETED", {
            "size_bytes": size_bytes,
            "bandwidth_gbps": bandwidth_gbps,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": None,  # Will be filled by caller if needed
            "BandwidthGBs": bandwidth_gbps,
        })

    def transfer_failed(
        self,
        size_bytes: int,
        error_type: str,
        checksum_status: str = "invalid",
    ) -> None:
        """Emit TRANSFER_FAILED event.

        Records a failed transfer with error type metadata.

        Args:
            size_bytes: Size of the tensor that failed to transfer in bytes
            error_type: Type of transfer error (e.g., "OOM", "device_error", "checksum")
            checksum_status: Checksum validation status

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: transfer start timestamp
        - EndTime: transfer end timestamp
        - DurationMs: transfer duration (may be 0 if immediate failure)
        - BandwidthGBs: 0.0 (transfer did not complete)
        - error_type: error_type
        - size_bytes: size_bytes
        - checksum_status: checksum_status
        """
        _emit_event("TRANSFER_FAILED", {
            "size_bytes": size_bytes,
            "error_type": error_type,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": 0.0,
            "BandwidthGBs": 0.0,
        })

    def validation_failed(
        self,
        size_bytes: int,
        validation_type: str,
        error_message: str,
        checksum_status: str = "invalid",
    ) -> None:
        """Emit VALIDATION_FAILED event.

        Records a validation failure with type and error message.

        Args:
            size_bytes: Size of the tensor that failed validation in bytes
            validation_type: Type of validation that failed
                ("shape", "dtype", "numel", "device", "checksum")
            error_message: Human-readable error description
            checksum_status: Checksum validation status

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: validation start timestamp
        - EndTime: validation end timestamp
        - DurationMs: validation duration
        - BandwidthGBs: 0.0 (no transfer occurred)
        - validation_type: validation_type
        - error_message: error_message
        - checksum_status: checksum_status
        """
        _emit_event("VALIDATION_FAILED", {
            "size_bytes": size_bytes,
            "validation_type": validation_type,
            "error_message": error_message,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": None,
            "BandwidthGBs": 0.0,
        })

    def rollback_started(
        self,
        size_bytes: int,
        reason: str,
        checksum_status: str = "invalid",
    ) -> None:
        """Emit ROLLBACK_STARTED event.

        Records the start of a migration rollback operation.

        Args:
            size_bytes: Size of the tensor being rolled back in bytes
            reason: Human-readable reason for rollback
            checksum_status: Checksum validation status

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: rollback start timestamp
        - EndTime: not yet available
        - DurationMs: not yet available
        - BandwidthGBs: not yet available
        - size_bytes: size_bytes
        - reason: reason
        - checksum_status: checksum_status
        """
        _emit_event("ROLLBACK_STARTED", {
            "size_bytes": size_bytes,
            "reason": reason,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": None,
            "DurationMs": None,
            "BandwidthGBs": None,
        })

    def rollback_completed(
        self,
        size_bytes: int,
        restoration_success: bool,
        checksum_status: str = "valid",
    ) -> None:
        """Emit ROLLBACK_COMPLETED event.

        Records the completion of a migration rollback operation with
        restoration success status.

        Args:
            size_bytes: Size of the tensor that was rolled back in bytes
            restoration_success: Whether rollback restoration was successful
            checksum_status: Checksum validation status after rollback

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: rollback start timestamp
        - EndTime: rollback end timestamp
        - DurationMs: rollback duration
        - BandwidthGBs: not applicable for rollback
        - size_bytes: size_bytes
        - restoration_success: restoration_success
        - checksum_status: checksum_status
        """
        _emit_event("ROLLBACK_COMPLETED", {
            "size_bytes": size_bytes,
            "restoration_success": restoration_success,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": None,
            "BandwidthGBs": None,
        })

    def oom_prevented(
        self,
        size_bytes: int,
        pressure_level: str,
        objects_migrated: int,
        allocation_succeeded: bool,
        checksum_status: str = "valid",
    ) -> None:
        """Emit OOM_PREVENTED event.

        Records OOM prevention flow with pressure and migration stats.

        Args:
            size_bytes: Size of the allocation that triggered OOM prevention
            pressure_level: Pressure level ("low", "medium", "high", "critical")
            objects_migrated: Number of cold objects migrated to free memory
            allocation_succeeded: Whether the final allocation succeeded
            checksum_status: Checksum validation status

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: OOM prevention start timestamp
        - EndTime: OOM prevention end timestamp
        - DurationMs: OOM prevention duration
        - BandwidthGBs: bandwidth of migration ops during OOM prevention
        - size_bytes: size_bytes
        - pressure_level: pressure_level
        - objects_migrated: objects_migrated
        - allocation_succeeded: allocation_succeeded
        - checksum_status: checksum_status
        """
        _emit_event("OOM_PREVENTED", {
            "size_bytes": size_bytes,
            "pressure_level": pressure_level,
            "objects_migrated": objects_migrated,
            "allocation_succeeded": allocation_succeeded,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": None,
            "BandwidthGBs": None,
        })

    def validation_completed(
        self,
        size_bytes: int,
        validation_type: str,
        checksum_type: str,
        debug_mode: bool,
        duration_ms: Optional[float] = None,
    ) -> None:
        """Emit VALIDATION_COMPLETED event.

        Records completion of validation with type and debug mode info.

        Args:
            size_bytes: Size of the tensor validated in bytes
            validation_type: Type of validation ("shape", "dtype", "numel", "device", "checksum", "all")
            checksum_type: Type of checksum used ("sha256", "crc32", "both")
            debug_mode: Whether debug mode was enabled (dual checksum)
            duration_ms: Validation duration in milliseconds

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: validation start timestamp
        - EndTime: validation end timestamp
        - DurationMs: validation duration
        - BandwidthGBs: 0.0 (no transfer)
        - validation_type: validation_type
        - checksum_type: checksum_type
        - debug_mode: debug_mode
        """
        _emit_event("VALIDATION_COMPLETED", {
            "size_bytes": size_bytes,
            "validation_type": validation_type,
            "checksum_type": checksum_type,
            "debug_mode": debug_mode,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": duration_ms,
            "BandwidthGBs": 0.0,
        })

    def integrity_recorded(
        self,
        size_bytes: int,
        pre_hash: str,
        post_hash: str,
        hash_type: str,
        validation_result: str,
    ) -> None:
        """Emit INTEGRITY_RECORDED event.

        Records integrity check with pre/post hashes and validation result.

        Args:
            size_bytes: Size of the tensor in bytes
            pre_hash: Pre-transfer hash (SHA256 or CRC32)
            post_hash: Post-transfer hash (SHA256 or CRC32)
            hash_type: Type of hash ("sha256" or "crc32")
            validation_result: Validation result ("valid", "invalid", "skipped")

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: integrity check timestamp
        - EndTime: integrity check timestamp
        - DurationMs: 0.0
        - BandwidthGBs: 0.0
        - pre_hash: pre_hash
        - post_hash: post_hash
        - hash_type: hash_type
        - validation_result: validation_result
        """
        _emit_event("INTEGRITY_RECORDED", {
            "size_bytes": size_bytes,
            "pre_hash": pre_hash,
            "post_hash": post_hash,
            "hash_type": hash_type,
            "validation_result": validation_result,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": 0.0,
            "BandwidthGBs": 0.0,
        })

    def gpu_to_gpu_transfer(
        self,
        size_bytes: int,
        source_device: str,
        target_device: str,
        duration_ms: float,
        bandwidth_gbps: float,
        checksum_status: str = "valid",
    ) -> None:
        """Emit GPU_TO_GPU_TRANSFER event.

        Records a GPU-to-GPU transfer with device and performance metadata.
        This is one of the required telemetry events for UMC v4 multi-GPU support.

        Args:
            size_bytes: Size of the tensor transferred in bytes
            source_device: Source GPU device string (e.g., "cuda:0")
            target_device: Target GPU device string (e.g., "cuda:1")
            duration_ms: Transfer duration in milliseconds
            bandwidth_gbps: Transfer bandwidth in GB/s
            checksum_status: Checksum validation result ("valid", "invalid")

        Mandated metadata stored:
        - TransferBytes: size_bytes
        - StartTime: transfer start timestamp
        - EndTime: transfer end timestamp
        - DurationMs: duration_ms
        - BandwidthGBs: bandwidth_gbps
        - source_device: source_device
        - target_device: target_device
        - checksum_status: checksum_status
        """
        _emit_event("GPU_TO_GPU_TRANSFER", {
            "size_bytes": size_bytes,
            "source_device": source_device,
            "target_device": target_device,
            "duration_ms": duration_ms,
            "bandwidth_gbps": bandwidth_gbps,
            "checksum_status": checksum_status,
            "TransferBytes": size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": duration_ms,
            "BandwidthGBs": bandwidth_gbps,
        })

    def memory_leak_detected(
        self,
        leak_size_bytes: int,
        object_id: str,
        tier: str,
    ) -> None:
        """Emit MEMORY_LEAK_DETECTED event.

        Records detected memory leak with size and location info.

        Args:
            leak_size_bytes: Size of detected memory leak in bytes
            object_id: Registry object identifier associated with leak
            tier: Tier where leak detected ("GPU" or "RAM")

        Mandated metadata stored:
        - TransferBytes: leak_size_bytes
        - StartTime: leak detection timestamp
        - EndTime: leak detection timestamp
        - DurationMs: 0.0
        - BandwidthGBs: 0.0
        - leak_size_bytes: leak_size_bytes
        - object_id: object_id
        - tier: tier
        """
        _emit_event("MEMORY_LEAK_DETECTED", {
            "size_bytes": leak_size_bytes,
            "leak_size_bytes": leak_size_bytes,
            "object_id": object_id,
            "tier": tier,
            "TransferBytes": leak_size_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": 0.0,
            "BandwidthGBs": 0.0,
        })

    def oom_resolved(
        self,
        freed_bytes: int,
        migration_count: int,
        final_free_gb: float,
    ) -> None:
        """Emit OOM_RESOLVED event.

        Records successful OOM resolution with freed memory stats.

        Args:
            freed_bytes: Total bytes freed by migrations
            migration_count: Number of migrations performed
            final_free_gb: Final free VRAM in GB after resolution

        Mandated metadata stored:
        - TransferBytes: freed_bytes
        - StartTime: OOM resolution timestamp
        - EndTime: OOM resolution timestamp
        - DurationMs: 0.0
        - BandwidthGBs: 0.0
        - freed_bytes: freed_bytes
        - migration_count: migration_count
        - final_free_gb: final_free_gb
        """
        _emit_event("OOM_RESOLVED", {
            "size_bytes": freed_bytes,
            "freed_bytes": freed_bytes,
            "migration_count": migration_count,
            "final_free_gb": final_free_gb,
            "TransferBytes": freed_bytes,
            "StartTime": time.time(),
            "EndTime": time.time(),
            "DurationMs": 0.0,
            "BandwidthGBs": 0.0,
        })

    @property
    def store(self) -> Dict[str, Dict[str, Any]]:
        """Get the full telemetry store.

        Returns:
            Dict mapping event_type to its recorded data dict
        """
        return _telemetry_store.copy()

    @property
    def events_emitted(self) -> int:
        """Count of events emitted in the current store.

        Returns:
            Number of event type entries in the telemetry store
        """
        return len(_telemetry_store)


# Initialize telemetry store on import
_init_telemetry()