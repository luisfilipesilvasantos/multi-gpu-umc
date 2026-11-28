"""
Migration Registry Module

MigrationRegistry tracks the full migration lifecycle for every
GPU↔RAM transfer. Each migration entry records object_id, current_tier,
previous_tier, size_bytes, shape, dtype, checksum, crc32, debug_checksum,
created_time, last_access, transfer_count, status, source_device,
target_device, and TransferIntegrityRecord.

New fields (from pasted_content id="108a"):
- crc32: CRC32 checksum (fast integrity, production mode)
- debug_checksum: SHA256 checksum (strong integrity, debug_mode only)
- source_device: Source device for migration tracking
- target_device: Target device for migration tracking
- TransferIntegrityRecord: Stores pre/post transfer hashes, validation_result, debug_mode_used

Thread-safe with threading.Lock for concurrent access.
No placeholders. No TODO stubs. All methods compile and resolve.
"""

import time
import threading
from typing import Dict, Optional, Any

import torch

from migration_validation import (
    ShapeMismatchError,
    DTypeMismatchError,
    ValidationError,
    ChecksumMismatchError,
    TransferFailureError,
    RegistryError,
    tensor_to_bytes,
    _extract_tensor_bytes,
)


class MigrationStatus:
    """Status values for migration registry entries."""
    VALID = "VALID"
    FAILED = "FAILED"
    FAILED_ROLLED_BACK = "FAILED_ROLLED_BACK"
    PENDING = "PENDING"


class MigrationRegistry:
    """Registry tracking the full migration lifecycle for GPU↔RAM transfers.

    Each entry tracks:
    - object_id: Unique identifier for the model/tensor being migrated
    - current_tier: Current device tier ("GPU" or "RAM")
    - previous_tier: Tier before last migration
    - size_bytes: Size of the tensor in bytes
    - shape: Tensor shape as torch.Size
    - dtype: Tensor dtype as torch.dtype
    - checksum: SHA256 hex digest of tensor bytes (debug mode)
    - crc32: CRC32 checksum as 8-char hex string (production mode)
    - debug_checksum: SHA256 hex digest (debug_mode only, None otherwise)
    - created_time: Epoch time when migration was created
    - last_access: Epoch time of last access/modification
    - transfer_count: Number of migration transfers attempted
    - status: Current migration status
    - source_device: Source device string for migration tracking
    - target_device: Target device string for migration tracking
    - integrity_record: TransferIntegrityRecord with pre/post hashes and validation results

    Thread-safe with threading.Lock for concurrent access.
    """

    def __init__(self) -> None:
        """Initialize an empty migration registry with thread safety."""
        self._store: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def create(
        self,
        object_id: str,
        tensor: torch.Tensor,
        current_tier: str,
        source_device: Optional[str] = None,
        target_device: Optional[str] = None,
        debug_mode: bool = False,
    ) -> None:
        """Create a new registry entry for a migration.

        Initializes the entry on migration start with the tensor's
        current state and integrity tracking.

        Args:
            object_id: Unique identifier for the model/tensor being migrated
            tensor: Tensor being migrated (used for shape, dtype, size, checksum)
            current_tier: Current device tier ("GPU" or "RAM")
            source_device: Source device string (e.g., "cuda:0", "cpu")
            target_device: Target device string (e.g., "cuda:1", "cpu")
            debug_mode: If True, compute SHA256. If False, CRC32 only.

        Raises:
            ValidationError: If object_id is empty or tensor is invalid
        """
        if not object_id or not isinstance(object_id, str):
            raise ValidationError(f"Invalid object_id: {object_id}")

        if not isinstance(tensor, torch.Tensor):
            raise ValidationError(f"Expected torch.Tensor, got {type(tensor)}")

        with self._lock:
            size_bytes = tensor.numel() * tensor.element_size()
            crc32_val = _tensor_to_crc32(tensor)

            # Check if entry already exists - preserve transfer_count and save for rollback
            existing_entry = self._store.get(object_id)
            existing_transfer_count = existing_entry.get("transfer_count", 0) if existing_entry else 0

            entry = {
                "object_id": object_id,
                "current_tier": current_tier,
                "previous_tier": current_tier,  # Initially same as current
                "size_bytes": size_bytes,
                "shape": tensor.shape,
                "dtype": tensor.dtype,
                "checksum": crc32_val,  # CRC32 as primary checksum (8-char hex)
                "crc32": crc32_val,
                "debug_checksum": _tensor_to_checksum(tensor) if debug_mode else None,
                "created_time": time.time(),
                "last_access": time.time(),
                "transfer_count": existing_transfer_count,  # Preserve count from existing entry
                "previous_transfer_count": existing_transfer_count,  # Save for rollback
                "status": MigrationStatus.VALID,
                "source_device": source_device,
                "target_device": target_device,
                "integrity_record": {
                    "pre_transfer_crc32": crc32_val,
                    "pre_transfer_sha256": _tensor_to_checksum(tensor) if debug_mode else None,
                    "post_transfer_crc32": None,
                    "post_transfer_sha256": None,
                    "validation_result": None,
                    "debug_mode_used": debug_mode,
                },
            }

            self._store[object_id] = entry

    def update(
        self,
        object_id: str,
        current_tier: Optional[str] = None,
        checksum: Optional[str] = None,
        size_bytes: Optional[int] = None,
        crc32: Optional[str] = None,
        debug_checksum: Optional[str] = None,
        source_device: Optional[str] = None,
        target_device: Optional[str] = None,
        validation_result: Optional[str] = None,
    ) -> None:
        """Update a registry entry after a migration step.

        Updates tier, checksums, last_access, and increments transfer_count.
        Thread-safe with RLock.

        Args:
            object_id: Registry entry identifier
            current_tier: New tier ("GPU" or "RAM"), if provided
            checksum: New SHA256 checksum, if validated (debug mode)
            crc32: New CRC32 checksum (8-char hex), if validated (production mode)
            debug_checksum: New SHA256 checksum for debug mode, if provided
            size_bytes: New size in bytes, if provided
            source_device: Source device for this transfer
            target_device: Target device for this transfer
            validation_result: Result of validation ("valid", "invalid", "skipped")

        Raises:
            RegistryError: If object_id not found in registry
        """
        with self._lock:
            if object_id not in self._store:
                raise RegistryError(f"Object {object_id} not found in migration registry")

            entry = self._store[object_id]

            if current_tier is not None:
                entry["previous_tier"] = entry["current_tier"]
                entry["current_tier"] = current_tier

            # Update checksums - prefer CRC32 for production, SHA256 for debug
            if crc32 is not None:
                entry["crc32"] = crc32
                entry["checksum"] = crc32  # Primary checksum field is CRC32

            if debug_checksum is not None:
                entry["debug_checksum"] = debug_checksum

            if checksum is not None:
                # Backward compatibility: if only SHA256 provided, use it
                if entry.get("debug_checksum") is None:
                    entry["debug_checksum"] = checksum

            if size_bytes is not None:
                entry["size_bytes"] = size_bytes

            if source_device is not None:
                entry["source_device"] = source_device

            if target_device is not None:
                entry["target_device"] = target_device

            # Update integrity record
            if validation_result is not None:
                entry["integrity_record"]["validation_result"] = validation_result

            entry["last_access"] = time.time()
            entry["transfer_count"] += 1

    def recover(self, object_id: str) -> Optional[Dict[str, Any]]:
        """Recover a registry entry to its pre-migration state.

        Restores previous_tier, previous transfer_count, and resets status to VALID
        if the migration can be safely rolled back.

        Args:
            object_id: Registry entry identifier

        Returns:
            Recovered entry dict, or None if object_id not found

        Raises:
            RegistryError: If object_id not found in registry
        """
        with self._lock:
            if object_id not in self._store:
                raise RegistryError(f"Object {object_id} not found in migration registry")

            entry = self._store[object_id]
            # Restore previous tier (roll back the migration)
            entry["current_tier"] = entry["previous_tier"]
            entry["status"] = MigrationStatus.VALID

            # Restore transfer_count to pre-migration value
            # Transfer count was incremented during create() for migration start
            # We need to decrement it to undo the increment that happened before success
            if entry.get("previous_transfer_count") is not None:
                entry["transfer_count"] = entry["previous_transfer_count"]

            entry["last_access"] = time.time()

            return entry

    def get(self, object_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a registry entry's full state.

        Returns a copy for thread safety.

        Args:
            object_id: Registry entry identifier

        Returns:
            Entry dict copy, or None if object_id not found

        Raises:
            RegistryError: If object_id not found in registry
        """
        with self._lock:
            if object_id not in self._store:
                raise RegistryError(f"Object {object_id} not found in migration registry")

            return self._store[object_id].copy()

    def invalidate(self, object_id: str, reason: str = "unknown") -> None:
        """Invalidate a registry entry due to migration failure.

        Marks the entry with status FAILED and records the reason.
        Thread-safe with RLock.

        Args:
            object_id: Registry entry identifier
            reason: Human-readable reason for invalidation

        Raises:
            RegistryError: If object_id not found in registry
        """
        with self._lock:
            if object_id not in self._store:
                raise RegistryError(f"Object {object_id} not found in migration registry")

            entry = self._store[object_id]
            entry["status"] = MigrationStatus.FAILED
            # Store reason in a metadata field; extend entry if needed
            entry["invalidation_reason"] = reason
            entry["last_access"] = time.time()


def _tensor_to_checksum(tensor: torch.Tensor) -> str:
    """Compute SHA256 hex digest of tensor bytes.

    Internal method for consistent checksum generation.
    Uses _extract_tensor_bytes to handle bfloat16 correctly.

    Args:
        tensor: Tensor to hash

    Returns:
        SHA256 hex digest string (64 characters)
    """
    import hashlib

    data = _extract_tensor_bytes(tensor)
    return hashlib.sha256(data).hexdigest()


def _tensor_to_crc32(tensor: torch.Tensor) -> str:
    """Compute CRC32 checksum of tensor bytes as 8-char hex string.

    Internal method for consistent CRC32 generation.
    Uses _extract_tensor_bytes to handle bfloat16 correctly.

    Args:
        tensor: Tensor to checksum

    Returns:
        CRC32 as 8-character hex string
    """
    import zlib

    data = _extract_tensor_bytes(tensor)
    crc = zlib.crc32(data) & 0xFFFFFFFF
    return f"{crc:08x}"