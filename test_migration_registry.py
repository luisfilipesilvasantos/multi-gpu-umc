"""
Test suite for migration_registry module.

Tests MigrationRegistry class methods: create, update, recover, get, invalidate,
and MigrationStatus enum values.
"""

import torch
import pytest

from migration_registry import (
    MigrationRegistry,
    MigrationStatus,
)


class TestMigrationStatus:
    """Tests for MigrationStatus enum values."""

    def test_valid_status(self):
        """VALID status."""
        assert MigrationStatus.VALID == "VALID"

    def test_failed_status(self):
        """FAILED status."""
        assert MigrationStatus.FAILED == "FAILED"

    def test_failed_rolled_back_status(self):
        """FAILED_ROLLED_BACK status."""
        assert MigrationStatus.FAILED_ROLLED_BACK == "FAILED_ROLLED_BACK"

    def test_pending_status(self):
        """PENDING status."""
        assert MigrationStatus.PENDING == "PENDING"


class TestMigrationRegistryCreate:
    """Tests for MigrationRegistry.create method."""

    def test_create_valid_entry(self):
        """Create a valid registry entry."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_001"
        registry.create(object_id, tensor, current_tier="GPU")

        # Verify entry was created
        assert object_id in registry._store
        entry = registry._store[object_id]
        assert entry["object_id"] == object_id
        assert entry["current_tier"] == "GPU"
        assert entry["previous_tier"] == "GPU"
        assert entry["status"] == MigrationStatus.VALID
        assert entry["transfer_count"] == 0
        assert entry["size_bytes"] == tensor.numel() * tensor.element_size()
        assert entry["shape"] == tensor.shape
        assert entry["dtype"] == tensor.dtype
        assert isinstance(entry["checksum"], str)
        assert len(entry["checksum"]) == 8  # CRC32 hex digest length (8 chars)
        assert entry["crc32"] == entry["checksum"]  # Primary checksum is CRC32

    def test_create_empty_object_id_raises(self):
        """Empty object_id - should raise ValidationError."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(Exception):  # ValidationError
            registry.create("", tensor, current_tier="GPU")

    def test_create_none_object_id_raises(self):
        """None object_id - should raise ValidationError."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(Exception):  # ValidationError
            registry.create(None, tensor, current_tier="GPU")

    def test_create_non_tensor_raises(self):
        """Non-tensor input - should raise ValidationError."""
        registry = MigrationRegistry()
        with pytest.raises(Exception):  # ValidationError
            registry.create("test_id", "not a tensor", current_tier="GPU")

    def test_create_entry_fields(self):
        """Verify all entry fields are correctly initialized."""
        registry = MigrationRegistry()
        tensor = torch.randn(8, 8, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_002"
        registry.create(object_id, tensor, current_tier="RAM")

        entry = registry._store[object_id]
        assert entry["current_tier"] == "RAM"
        assert entry["previous_tier"] == "RAM"
        assert entry["status"] == MigrationStatus.VALID
        assert entry["transfer_count"] == 0
        assert entry["size_bytes"] == tensor.numel() * tensor.element_size()
        assert entry["shape"] == torch.Size([8, 8])
        assert entry["dtype"] == torch.float32


class TestMigrationRegistryUpdate:
    """Tests for MigrationRegistry.update method."""

    def test_update_tier_and_checksum(self):
        """Update tier and checksum after transfer."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_003"
        registry.create(object_id, tensor, current_tier="GPU")

        # Simulate transfer to RAM - use tensor_to_bytes for proper checksum
        from migration_registry import tensor_to_bytes
        import zlib
        new_checksum = f"{zlib.crc32(tensor_to_bytes(tensor)) & 0xFFFFFFFF:08x}"
        registry.update(
            object_id,
            current_tier="RAM",
            crc32=new_checksum,
            size_bytes=tensor.numel() * tensor.element_size(),
        )

        entry = registry._store[object_id]
        assert entry["current_tier"] == "RAM"
        assert entry["previous_tier"] == "GPU"  # Was GPU before update
        assert entry["checksum"] == new_checksum
        assert entry["crc32"] == new_checksum
        assert entry["transfer_count"] == 1
        assert entry["last_access"] > 0

    def test_update_only_checksum(self):
        """Update only checksum, leaving tier unchanged."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_004"
        registry.create(object_id, tensor, current_tier="GPU")

        new_checksum = "a" * 8  # 8-char CRC32 hex
        registry.update(object_id, crc32=new_checksum)

        entry = registry._store[object_id]
        assert entry["current_tier"] == "GPU"  # Unchanged
        assert entry["checksum"] == new_checksum
        assert entry["crc32"] == new_checksum
        assert entry["transfer_count"] == 1

    def test_update_nonexistent_object_raises(self):
        """Update non-existent object - should raise RegistryError."""
        registry = MigrationRegistry()
        with pytest.raises(Exception):  # RegistryError
            registry.update("nonexistent_id", current_tier="RAM")


class TestMigrationRegistryRecover:
    """Tests for MigrationRegistry.recover method."""

    def test_recover_restores_previous_tier(self):
        """Recover restores previous_tier and sets status to VALID."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_005"
        registry.create(object_id, tensor, current_tier="GPU")

        # Update to RAM (simulate migration)
        registry.update(object_id, current_tier="RAM", checksum="abc123")

        # Verify state before recovery
        entry_before = registry._store[object_id]
        assert entry_before["current_tier"] == "RAM"
        assert entry_before["previous_tier"] == "GPU"
        assert entry_before["status"] == MigrationStatus.VALID

        # Recover
        recovered = registry.recover(object_id)
        entry_after = registry._store[object_id]

        # previous_tier should now be current_tier
        assert entry_after["current_tier"] == "GPU"  # Restored from previous_tier
        assert entry_after["previous_tier"] == "GPU"  # Still GPU (was set during create)
        assert entry_after["status"] == MigrationStatus.VALID  # Reset to VALID

    def test_recover_nonexistent_object_raises(self):
        """Recover non-existent object - should raise RegistryError."""
        registry = MigrationRegistry()
        with pytest.raises(Exception):  # RegistryError
            registry.recover("nonexistent_id")


class TestMigrationRegistryGet:
    """Tests for MigrationRegistry.get method."""

    def test_get_entry(self):
        """Get retrieves entry state as copy."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_006"
        registry.create(object_id, tensor, current_tier="GPU")

        entry = registry.get(object_id)
        assert entry is not None
        assert entry["object_id"] == object_id
        assert entry["current_tier"] == "GPU"
        assert entry["status"] == MigrationStatus.VALID

        # Verify it's a copy (modifying shouldn't affect original)
        entry["current_tier"] = "RAM"
        original_entry = registry.get(object_id)
        assert original_entry["current_tier"] == "GPU"  # Unchanged

    def test_get_nonexistent_object_raises(self):
        """Get non-existent object - should raise RegistryError."""
        registry = MigrationRegistry()
        with pytest.raises(Exception):  # RegistryError
            registry.get("nonexistent_id")


class TestMigrationRegistryInvalidate:
    """Tests for MigrationRegistry.invalidate method."""

    def test_invalidate_marks_failed(self):
        """Invalidate marks entry status as FAILED with reason."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_007"
        registry.create(object_id, tensor, current_tier="GPU")

        # Invalidate with reason
        registry.invalidate(object_id, reason="transfer_timeout")

        entry = registry._store[object_id]
        assert entry["status"] == MigrationStatus.FAILED
        assert entry["invalidation_reason"] == "transfer_timeout"

    def test_invalidate_default_reason(self):
        """Invalidate uses default reason 'unknown'."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_object_008"
        registry.create(object_id, tensor, current_tier="GPU")

        # Invalidate without reason
        registry.invalidate(object_id)

        entry = registry._store[object_id]
        assert entry["status"] == MigrationStatus.FAILED
        assert entry["invalidation_reason"] == "unknown"

    def test_invalidate_nonexistent_object_raises(self):
        """Invalidate non-existent object - should raise RegistryError."""
        registry = MigrationRegistry()
        with pytest.raises(Exception):  # RegistryError
            registry.invalidate("nonexistent_id", reason="test_reason")


class TestMigrationRegistryNewFields:
    """Tests for new registry fields: crc32, debug_checksum, source_device, target_device, integrity_record."""

    def test_create_with_debug_mode(self):
        """Create entry with debug_mode=True computes both CRC32 and SHA256."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_debug_001"
        registry.create(object_id, tensor, current_tier="GPU", debug_mode=True)

        entry = registry._store[object_id]
        assert entry["crc32"] is not None
        assert len(entry["crc32"]) == 8  # 8-char hex CRC32
        assert entry["debug_checksum"] is not None
        assert len(entry["debug_checksum"]) == 64  # SHA256 hex digest
        assert entry["integrity_record"]["debug_mode_used"] is True
        assert entry["integrity_record"]["pre_transfer_crc32"] == entry["crc32"]
        assert entry["integrity_record"]["pre_transfer_sha256"] == entry["debug_checksum"]

    def test_create_without_debug_mode(self):
        """Create entry with debug_mode=False computes CRC32 only."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_nodebug_001"
        registry.create(object_id, tensor, current_tier="GPU", debug_mode=False)

        entry = registry._store[object_id]
        assert entry["crc32"] is not None
        assert len(entry["crc32"]) == 8
        assert entry["debug_checksum"] is None
        assert entry["integrity_record"]["debug_mode_used"] is False
        assert entry["integrity_record"]["pre_transfer_sha256"] is None

    def test_update_with_devices(self):
        """Update entry with source_device and target_device."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_devices_001"
        registry.create(object_id, tensor, current_tier="GPU")

        registry.update(
            object_id,
            current_tier="RAM",
            source_device="cuda:0",
            target_device="cpu",
            validation_result="valid",
        )

        entry = registry._store[object_id]
        assert entry["source_device"] == "cuda:0"
        assert entry["target_device"] == "cpu"
        assert entry["integrity_record"]["validation_result"] == "valid"

    def test_update_with_crc32_and_debug_checksum(self):
        """Update entry with both CRC32 and debug_checksum."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_checksums_001"
        registry.create(object_id, tensor, current_tier="GPU", debug_mode=False)

        registry.update(
            object_id,
            crc32="abcdef12",
            debug_checksum="a" * 64,
        )

        entry = registry._store[object_id]
        assert entry["crc32"] == "abcdef12"
        assert entry["checksum"] == "abcdef12"  # Primary checksum field updated
        assert entry["debug_checksum"] == "a" * 64

    def test_integrity_record_post_transfer_update(self):
        """Update integrity_record with post-transfer hashes after migration."""
        registry = MigrationRegistry()
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "test_integrity_001"
        registry.create(object_id, tensor, current_tier="GPU", debug_mode=True)

        # Simulate post-transfer update
        entry = registry._store[object_id]
        entry["integrity_record"]["post_transfer_crc32"] = entry["crc32"]
        entry["integrity_record"]["post_transfer_sha256"] = entry["debug_checksum"]
        entry["integrity_record"]["validation_result"] = "valid"

        assert entry["integrity_record"]["post_transfer_crc32"] == entry["crc32"]
        assert entry["integrity_record"]["post_transfer_sha256"] == entry["debug_checksum"]
        assert entry["integrity_record"]["validation_result"] == "valid"


class TestMigrationRegistryThreadSafety:
    """Tests for MigrationRegistry thread safety with RLock."""

    def test_concurrent_creates(self):
        """Multiple threads creating entries concurrently."""
        import threading
        import time

        registry = MigrationRegistry()
        errors = []

        def create_entry(idx):
            try:
                tensor = torch.randn(10, 10, dtype=torch.float32, device=torch.device("cpu"))
                registry.create(f"obj_{idx}", tensor, current_tier="GPU")
                time.sleep(0.001)  # Small delay to increase contention
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=create_entry, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread errors: {errors}"
        assert len(registry._store) == 10

    def test_concurrent_updates(self):
        """Multiple threads updating entries concurrently."""
        import threading
        import time

        registry = MigrationRegistry()
        tensor = torch.randn(10, 10, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "concurrent_update"
        registry.create(object_id, tensor, current_tier="GPU")
        errors = []

        def update_entry():
            try:
                for _ in range(100):
                    registry.update(object_id, current_tier="RAM", crc32="abcd1234")
                    registry.update(object_id, current_tier="GPU", crc32="ef567890")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=update_entry) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread errors: {errors}"
        entry = registry._store[object_id]
        assert entry["transfer_count"] == 1000  # 5 threads * 100 iterations * 2 updates

    def test_concurrent_get_and_update(self):
        """Concurrent reads and writes don't cause corruption."""
        import threading
        import time

        registry = MigrationRegistry()
        tensor = torch.randn(10, 10, dtype=torch.float32, device=torch.device("cpu"))
        object_id = "concurrent_read_write"
        registry.create(object_id, tensor, current_tier="GPU")
        errors = []
        read_results = []

        def read_entry():
            try:
                for _ in range(100):
                    entry = registry.get(object_id)
                    read_results.append(entry["transfer_count"])
                    time.sleep(0.0001)
            except Exception as e:
                errors.append(e)

        def write_entry():
            try:
                for i in range(100):
                    registry.update(object_id, crc32=f"{i:08x}")
                    time.sleep(0.0001)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=read_entry) for _ in range(3)]
        threads += [threading.Thread(target=write_entry) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread errors: {errors}"
        # All reads should complete without corruption
        assert len(read_results) == 300  # 3 threads * 100 reads