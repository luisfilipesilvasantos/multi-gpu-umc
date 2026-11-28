"""
Test suite for GPU→GPU migration layer.

Tests the MigrationEngine.gpu_to_gpu method with P2P transfers,
fallback paths, rollback guarantees, and telemetry validation.
Target: LEVEL 5 certification (GPU↔GPU Migration Layer).
"""

import torch
import pytest
from unittest.mock import patch, MagicMock

from migration_engine import MigrationEngine
from migration_registry import MigrationRegistry, MigrationStatus
from migration_telemetry import MigrationTelemetry
from migration_validation import (
    validate_transfer,
    ShapeMismatchError,
    DTypeMismatchError,
    ChecksumMismatchError,
    ValidationError,
    TransferFailureError,
    RegistryError,
)


class TestGpuToGpuBasic:
    """Tests for basic GPU→GPU transfer functionality."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        # Check CUDA availability
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_same_device(self):
        """GPU→GPU transfer to same device should work (no-op)."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_same_device_001"

        migrated_tensor, metrics = engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, object_id=object_id
        )

        assert migrated_tensor is not None
        assert migrated_tensor.device == device
        assert metrics["transfer_success"] is True
        assert metrics["size_bytes"] > 0
        assert metrics["source_tier"] == "GPU"
        assert metrics["target_tier"] == "GPU"
        assert metrics["object_id"] == object_id

    def test_gpu_to_gpu_crc32_validation(self):
        """GPU→GPU transfer validates CRC32 checksum (production mode)."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_crc32_001"

        migrated_tensor, metrics = engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, debug_mode=False, object_id=object_id
        )

        assert migrated_tensor is not None
        assert metrics["transfer_success"] is True
        assert "pre_transfer_crc32" in metrics
        assert "post_transfer_crc32" in metrics
        assert metrics["pre_transfer_crc32"] == metrics["post_transfer_crc32"]
        assert "pre_transfer_sha256" not in metrics
        assert "post_transfer_sha256" not in metrics

        # Verify registry has CRC32
        entry = engine.registry.get(object_id)
        assert entry["integrity_record"]["debug_mode_used"] is False
        assert entry["integrity_record"]["pre_transfer_crc32"] == entry["crc32"]
        assert entry["integrity_record"]["pre_transfer_sha256"] is None

    def test_gpu_to_gpu_sha256_debug_mode(self):
        """GPU→GPU transfer validates SHA256 + CRC32 in debug mode."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_sha256_001"

        migrated_tensor, metrics = engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, debug_mode=True, object_id=object_id
        )

        assert migrated_tensor is not None
        assert metrics["transfer_success"] is True
        assert "pre_transfer_crc32" in metrics
        assert "post_transfer_crc32" in metrics
        assert "pre_transfer_sha256" in metrics
        assert "post_transfer_sha256" in metrics
        assert metrics["pre_transfer_crc32"] == metrics["post_transfer_crc32"]
        assert metrics["pre_transfer_sha256"] == metrics["post_transfer_sha256"]

        # Verify registry has both hashes
        entry = engine.registry.get(object_id)
        assert entry["integrity_record"]["debug_mode_used"] is True
        assert entry["integrity_record"]["pre_transfer_sha256"] is not None
        assert entry["integrity_record"]["pre_transfer_crc32"] is not None


class TestGpuToGpuMultiGpu:
    """Tests for GPU→GPU transfer between different GPUs."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_different_devices_p2p(self):
        """GPU→GPU transfer between different GPUs with P2P support."""
        if not self.cuda_available or self.gpu_count < 2:
            pytest.skip("Need at least 2 GPUs for multi-GPU test")

        src_device = torch.device("cuda:0")
        dst_device = torch.device("cuda:1")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=src_device)
        engine = MigrationEngine()
        object_id = "test_p2p_001"

        migrated_tensor, metrics = engine.gpu_to_gpu(
            tensor, target_device=dst_device, source_device=src_device, object_id=object_id
        )

        assert migrated_tensor is not None
        assert migrated_tensor.device == dst_device
        assert metrics["transfer_success"] is True
        assert metrics["source_device"] == "cuda:0"
        assert metrics["target_device"] == "cuda:1"
        assert metrics["pre_transfer_crc32"] == metrics["post_transfer_crc32"]

        # Verify registry
        entry = engine.registry.get(object_id)
        assert entry["source_device"] == "cuda:0"
        assert entry["target_device"] == "cuda:1"
        assert entry["current_tier"] == "GPU"

    def test_gpu_to_gpu_fallback_to_ram_when_p2p_unavailable(self):
        """GPU→GPU falls back to GPU→RAM→GPU when P2P unavailable."""
        if not self.cuda_available or self.gpu_count < 2:
            pytest.skip("Need at least 2 GPUs for multi-GPU test")

        src_device = torch.device("cuda:0")
        dst_device = torch.device("cuda:1")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=src_device)
        engine = MigrationEngine()
        object_id = "test_fallback_001"

        # Mock _detect_p2p_capable to return False to force fallback
        with patch('migration_engine._detect_p2p_capable', return_value=False):
            migrated_tensor, metrics = engine.gpu_to_gpu(
                tensor, target_device=dst_device, source_device=src_device, object_id=object_id
            )

        assert migrated_tensor is not None
        assert migrated_tensor.device == dst_device
        assert metrics["transfer_success"] is True
        assert metrics["pre_transfer_crc32"] == metrics["post_transfer_crc32"]

        # Verify registry
        entry = engine.registry.get(object_id)
        assert entry["source_device"] == "cuda:0"
        assert entry["target_device"] == "cuda:1"


class TestGpuToGpuRollback:
    """Tests for rollback guarantees in GPU→GPU transfer."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_rollback_on_shape_mismatch(self):
        """GPU→GPU rollback when post-transfer validation fails (shape)."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_rollback_shape_001"

        # Mock validate_transfer to simulate shape mismatch
        with patch('migration_engine.validate_transfer') as mock_validate:
            # First call (pre-validation) succeeds, second (post) fails
            mock_validate.side_effect = [None, ShapeMismatchError("Shape mismatch")]

            with pytest.raises(TransferFailureError):
                engine.gpu_to_gpu(
                    tensor, target_device=device, source_device=device, object_id=object_id
                )

        # Verify registry state is FAILED_ROLLED_BACK
        entry = engine.registry.get(object_id)
        assert entry["status"] == MigrationStatus.FAILED_ROLLED_BACK
        assert entry["current_tier"] == "GPU"  # Restored to original tier

    def test_gpu_to_gpu_rollback_on_checksum_mismatch(self):
        """GPU→GPU rollback when post-transfer checksum validation fails."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_rollback_checksum_001"

        # Mock validate_transfer to simulate checksum mismatch
        with patch('migration_engine.validate_transfer') as mock_validate:
            # First call succeeds, second fails with checksum error
            mock_validate.side_effect = [None, ChecksumMismatchError("Checksum mismatch")]

            with pytest.raises(TransferFailureError):
                engine.gpu_to_gpu(
                    tensor, target_device=device, source_device=device, object_id=object_id
                )

        # Verify registry state is FAILED_ROLLED_BACK
        entry = engine.registry.get(object_id)
        assert entry["status"] == MigrationStatus.FAILED_ROLLED_BACK
        assert entry["current_tier"] == "GPU"

    def test_gpu_to_gpu_original_tensor_preserved_on_failure(self):
        """Original tensor reference preserved when transfer fails."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        original_tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        # Keep a reference to verify it's still valid
        original_checksum = _tensor_to_crc32(original_tensor)
        engine = MigrationEngine()
        object_id = "test_preserve_001"

        # Mock transfer to fail
        with patch('migration_engine._detect_p2p_capable', return_value=True):
            with patch.object(torch.Tensor, 'to', side_effect=RuntimeError("CUDA error")):
                with pytest.raises(TransferFailureError):
                    engine.gpu_to_gpu(
                        original_tensor, target_device=device, source_device=device, object_id=object_id
                    )

        # Verify original tensor is still valid and unchanged
        assert original_tensor.device == device
        assert _tensor_to_crc32(original_tensor) == original_checksum


class TestGpuToGpuRecovery:
    """Tests for recovery functionality in GPU→GPU transfer."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_recovery_via_registry_recover(self):
        """Registry recover() restores pre-migration state."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_recovery_001"

        # Successful transfer first
        migrated_tensor, metrics = engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, object_id=object_id
        )

        entry_before = engine.registry.get(object_id)
        assert entry_before["status"] == MigrationStatus.VALID
        assert entry_before["transfer_count"] == 1

        # Simulate failure by manually corrupting entry and calling recover
        with engine.registry._lock:
            engine.registry._store[object_id]["status"] = MigrationStatus.FAILED
            engine.registry._store[object_id]["current_tier"] = "RAM"  # Wrong tier

        # Call recover
        recovered = engine.registry.recover(object_id)

        entry_after = engine.registry.get(object_id)
        assert entry_after["status"] == MigrationStatus.VALID
        assert entry_after["current_tier"] == "GPU"  # Restored
        assert entry_after["previous_tier"] == "GPU"


class TestGpuToGpuTransferCount:
    """Tests for transfer_count validation."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_increments_transfer_count_on_success(self):
        """transfer_count increments on successful GPU→GPU transfer."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_count_001"

        # First transfer
        engine.gpu_to_gpu(tensor, target_device=device, source_device=device, object_id=object_id)
        entry = engine.registry.get(object_id)
        assert entry["transfer_count"] == 1

        # Second transfer
        engine.gpu_to_gpu(tensor, target_device=device, source_device=device, object_id=object_id)
        entry = engine.registry.get(object_id)
        assert entry["transfer_count"] == 2

    def test_gpu_to_gpu_does_not_increment_on_rollback(self):
        """transfer_count does NOT increment when rollback occurs."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_count_rollback_001"

        # Setup pre-existing count
        engine.registry.create(
            object_id, tensor, current_tier="GPU", source_device="cuda:0",
            target_device="cuda:0", debug_mode=False
        )
        with engine.registry._lock:
            engine.registry._store[object_id]["transfer_count"] = 5
            engine.registry._store[object_id]["status"] = MigrationStatus.VALID

        # Mock validation to fail on post-transfer
        with patch('migration_engine.validate_transfer') as mock_validate:
            mock_validate.side_effect = [None, ChecksumMismatchError("Checksum mismatch")]
            with pytest.raises(TransferFailureError):
                engine.gpu_to_gpu(
                    tensor, target_device=device, source_device=device, object_id=object_id
                )

        # transfer_count should remain 5 (not become 6)
        entry = engine.registry.get(object_id)
        assert entry["transfer_count"] == 5, (
            f"transfer_count should remain 5 after rollback, got {entry['transfer_count']}"
        )


class TestGpuToGpuRegistryConsistency:
    """Tests for registry consistency in GPU→GPU transfers."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_registry_source_target_devices(self):
        """Registry correctly records source_device and target_device."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_registry_devices_001"

        engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, object_id=object_id
        )

        entry = engine.registry.get(object_id)
        assert entry["source_device"] == "cuda:0"
        assert entry["target_device"] == "cuda:0"
        assert entry["integrity_record"]["validation_result"] == "valid"

    def test_gpu_to_gpu_registry_integrity_record_complete(self):
        """Registry integrity record contains all required fields."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_integrity_001"

        engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, debug_mode=True, object_id=object_id
        )

        entry = engine.registry.get(object_id)
        ir = entry["integrity_record"]
        assert "pre_transfer_crc32" in ir
        assert "pre_transfer_sha256" in ir
        assert "post_transfer_crc32" in ir
        assert "post_transfer_sha256" in ir
        assert "validation_result" in ir
        assert "debug_mode_used" in ir
        assert ir["validation_result"] == "valid"
        assert ir["debug_mode_used"] is True
        assert ir["pre_transfer_crc32"] == ir["post_transfer_crc32"]
        assert ir["pre_transfer_sha256"] == ir["post_transfer_sha256"]


class TestGpuToGpuTelemetry:
    """Tests for GPU→GPU telemetry events."""

    @pytest.fixture(autouse=True)
    def setup_environment(self):
        """Setup test environment."""
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def test_gpu_to_gpu_telemetry_event_emitted(self):
        """GPU_TO_GPU_TRANSFER telemetry event is emitted."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_telemetry_001"

        # Clear telemetry store
        import migration_telemetry
        migration_telemetry._telemetry_store.clear()

        engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, object_id=object_id
        )

        store = engine.telemetry.store
        assert "GPU_TO_GPU_TRANSFER" in store
        event = store["GPU_TO_GPU_TRANSFER"]
        assert event["size_bytes"] > 0
        assert event["source_device"] == "cuda:0"
        assert event["target_device"] == "cuda:0"
        assert event["duration_ms"] >= 0
        assert event["bandwidth_gbps"] >= 0
        assert event["checksum_status"] == "valid"
        assert "TransferBytes" in event
        assert "DurationMs" in event
        assert "BandwidthGBs" in event

    def test_gpu_to_gpu_telemetry_full_pipeline(self):
        """Full telemetry pipeline for GPU→GPU: START -> COMPLETED -> END."""
        if not self.cuda_available or self.gpu_count < 1:
            pytest.skip("CUDA not available or insufficient GPUs")

        device = torch.device("cuda:0")
        tensor = torch.randn(3, 4, dtype=torch.float32, device=device)
        engine = MigrationEngine()
        object_id = "test_telemetry_pipeline_001"

        # Clear telemetry store
        import migration_telemetry
        migration_telemetry._telemetry_store.clear()

        engine.gpu_to_gpu(
            tensor, target_device=device, source_device=device, object_id=object_id
        )

        store = engine.telemetry.store
        # Should have MIGRATION_START (with END data merged), TRANSFER_COMPLETED,
        # VALIDATION_COMPLETED, INTEGRITY_RECORDED, GPU_TO_GPU_TRANSFER
        assert "MIGRATION_START" in store
        assert store["MIGRATION_START"].get("EndTime") is not None
        assert "TRANSFER_COMPLETED" in store
        assert "VALIDATION_COMPLETED" in store
        assert "INTEGRITY_RECORDED" in store
        assert "GPU_TO_GPU_TRANSFER" in store

        # Validate MIGRATION_START has correct tiers
        start_event = store["MIGRATION_START"]
        assert start_event["source_tier"] == "GPU"
        assert start_event["target_tier"] == "GPU"
        assert start_event["checksum_status"] == "valid"


# Helper function for CRC32 checksum (copied from migration_registry for test independence)
def _tensor_to_crc32(tensor: torch.Tensor) -> str:
    """Compute CRC32 checksum of tensor bytes as 8-char hex string."""
    import zlib
    from migration_validation import _extract_tensor_bytes

    data = _extract_tensor_bytes(tensor)
    crc = zlib.crc32(data) & 0xFFFFFFFF
    return f"{crc:08x}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])