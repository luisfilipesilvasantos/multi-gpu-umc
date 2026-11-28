"""
Test suite for migration_validation module.

Tests all five validation functions: validate_shape, validate_dtype,
validate_numel, validate_device, validate_checksum, and validate_transfer.
"""

import torch
import pytest

from migration_validation import (
    validate_shape,
    validate_dtype,
    validate_numel,
    validate_device,
    validate_checksum,
    validate_transfer,
    ShapeMismatchError,
    DTypeMismatchError,
    ValidationError,
    ChecksumMismatchError,
    TransferFailureError,
)


class TestValidateShape:
    """Tests for validate_shape function."""

    def test_shape_matches(self):
        """Shape matches expected - should return True."""
        tensor = torch.randn(3, 4, 5)
        assert validate_shape(tensor, torch.Size([3, 4, 5])) is True

    def test_shape_mismatch_raises(self):
        """Shape mismatch - should raise ShapeMismatchError."""
        tensor = torch.randn(3, 4, 5)
        with pytest.raises(ShapeMismatchError):
            validate_shape(tensor, torch.Size([3, 4]))

    def test_shape_mismatch_raises_different_rank(self):
        """Different rank mismatch - should raise ShapeMismatchError."""
        tensor = torch.randn(3, 4, 5)
        with pytest.raises(ShapeMismatchError):
            validate_shape(tensor, torch.Size([3, 4, 5, 1]))

    def test_non_tensor_raises_validation_error(self):
        """Non-tensor input - should raise ValidationError."""
        with pytest.raises(ValidationError):
            validate_shape("not a tensor", torch.Size([3, 4, 5]))


class TestValidateDtype:
    """Tests for validate_dtype function."""

    def test_dtype_matches(self):
        """Dtype matches expected - should return True."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        assert validate_dtype(tensor, torch.float32) is True

    def test_dtype_mismatch_raises(self):
        """Dtype mismatch - should raise DTypeMismatchError."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        with pytest.raises(DTypeMismatchError):
            validate_dtype(tensor, torch.int64)

    def test_non_tensor_raises_validation_error(self):
        """Non-tensor input - should raise ValidationError."""
        with pytest.raises(ValidationError):
            validate_dtype("not a tensor", torch.float32)


class TestValidateNumel:
    """Tests for validate_numel function."""

    def test_numel_matches(self):
        """Numel matches expected - should return True."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        assert validate_numel(tensor, tensor.numel()) is True

    def test_numel_mismatch_raises(self):
        """Numel mismatch - should raise ValidationError."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        with pytest.raises(ValidationError):
            validate_numel(tensor, 100)  # 12 vs 100 elements

    def test_non_tensor_raises_validation_error(self):
        """Non-tensor input - should raise ValidationError."""
        with pytest.raises(ValidationError):
            validate_numel("not a tensor", 100)


class TestValidateDevice:
    """Tests for validate_device function."""

    def test_device_matches(self):
        """Device matches expected - should return True."""
        tensor = torch.randn(3, 4, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        expected_device = tensor.device
        assert validate_device(tensor, expected_device) is True

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for device mismatch test")
    def test_device_mismatch_raises(self):
        """Device mismatch - should raise ValidationError."""
        tensor = torch.randn(3, 4, device=torch.device("cuda:0"))
        with pytest.raises(ValidationError):
            # Use cuda:1 even if it doesn't exist - we just need a mismatch
            other_device = torch.device("cuda:1")
            validate_device(tensor, other_device)

    def test_non_tensor_raises_validation_error(self):
        """Non-tensor input - should raise ValidationError."""
        with pytest.raises(ValidationError):
            validate_device("not a tensor", torch.device("cpu"))


class TestValidateChecksum:
    """Tests for validate_checksum function."""

    def test_checksum_matches(self):
        """Checksum matches expected - should return True."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        checksum = tensor.cpu().numpy().tobytes()
        import hashlib
        expected_checksum = hashlib.sha256(checksum).hexdigest()
        assert validate_checksum(tensor, expected_checksum) is True

    def test_checksum_mismatch_raises(self):
        """Checksum mismatch - should raise ChecksumMismatchError."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        wrong_checksum = "0" * 64  # Invalid 64-char hex string
        with pytest.raises(ChecksumMismatchError):
            validate_checksum(tensor, wrong_checksum)

    def test_invalid_checksum_format_raises(self):
        """Invalid checksum format - should raise ValidationError."""
        tensor = torch.randn(3, 4, dtype=torch.float32)
        with pytest.raises(ValidationError):
            validate_checksum(tensor, "not-a-hex-string")

    def test_non_tensor_raises_validation_error(self):
        """Non-tensor input - should raise ValidationError."""
        with pytest.raises(ValidationError):
            validate_checksum("not a tensor", "0" * 64)


class TestValidateTransfer:
    """Tests for validate_transfer function - runs all five validations."""

    def test_all_validations_pass(self):
        """All five validations pass - should return True."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        import hashlib
        # Compute SHA256 checksum for debug mode validation
        checksum_bytes = tensor.cpu().numpy().tobytes()
        expected_checksum = hashlib.sha256(checksum_bytes).hexdigest()
        assert validate_transfer(
            tensor,
            expected_shape=tensor.shape,
            expected_dtype=tensor.dtype,
            expected_numel=tensor.numel(),
            expected_device=tensor.device,
            expected_checksum=expected_checksum,
            debug_mode=True,
        )

    def test_transfer_shape_failure(self):
        """Shape validation failure within validate_transfer."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        wrong_shape_tensor = torch.randn(5, 6, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(ShapeMismatchError):
            validate_transfer(
                wrong_shape_tensor,
                expected_shape=tensor.shape,
                expected_dtype=tensor.dtype,
                expected_numel=tensor.numel(),
                expected_device=tensor.device,
                expected_checksum="placeholder",  # won't be checked if shape fails first
            )

    def test_transfer_dtype_failure(self):
        """Dtype validation failure within validate_transfer."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        wrong_dtype_tensor = torch.randint(0, 10, (3, 4), dtype=torch.int64, device=torch.device("cpu"))
        with pytest.raises(DTypeMismatchError):
            validate_transfer(
                wrong_dtype_tensor,
                expected_shape=tensor.shape,
                expected_dtype=tensor.dtype,
                expected_numel=tensor.numel(),
                expected_device=tensor.device,
                expected_checksum="placeholder",
            )

    def test_transfer_numel_failure(self):
        """Numel validation failure within validate_transfer."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        wrong_numel_tensor = torch.randn(5, 6, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(ValidationError):
            validate_transfer(
                wrong_numel_tensor,
                expected_shape=tensor.shape,
                expected_dtype=tensor.dtype,
                expected_numel=tensor.numel(),
                expected_device=tensor.device,
                expected_checksum="placeholder",
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for device transfer test")
    def test_transfer_device_failure(self):
        """Device validation failure within validate_transfer."""
        tensor_on_cuda = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cuda:0"))
        cpu_tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(ValidationError):
            validate_transfer(
                cpu_tensor,
                expected_shape=tensor_on_cuda.shape,
                expected_dtype=tensor_on_cuda.dtype,
                expected_numel=tensor_on_cuda.numel(),
                expected_device=tensor_on_cuda.device,
                expected_checksum="placeholder",
            )

    def test_transfer_checksum_failure(self):
        """Checksum validation failure within validate_transfer."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        # Create tensor with different data that has different checksum
        wrong_data_tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(ChecksumMismatchError):
            validate_transfer(
                wrong_data_tensor,
                expected_shape=tensor.shape,
                expected_dtype=tensor.dtype,
                expected_numel=tensor.numel(),
                expected_device=tensor.device,
                expected_checksum="0" * 64,  # Will definitely mismatch
            )

    def test_transfer_debug_mode_crc32(self):
        """Transfer validation with debug_mode=False uses CRC32."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        from migration_validation import _crc32_tensor
        crc32_hex = f"{_crc32_tensor(tensor):08x}"

        # Should pass with CRC32 in production mode
        assert validate_transfer(
            tensor,
            expected_shape=tensor.shape,
            expected_dtype=tensor.dtype,
            expected_numel=tensor.numel(),
            expected_device=tensor.device,
            expected_checksum=crc32_hex,
            debug_mode=False,
        ) is True

    def test_transfer_debug_mode_sha256(self):
        """Transfer validation with debug_mode=True uses SHA256."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        import hashlib
        sha256_hex = hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()

        # Should pass with SHA256 in debug mode
        assert validate_transfer(
            tensor,
            expected_shape=tensor.shape,
            expected_dtype=tensor.dtype,
            expected_numel=tensor.numel(),
            expected_device=tensor.device,
            expected_checksum=sha256_hex,
            debug_mode=True,
        ) is True

    def test_transfer_crc32_mismatch_raises(self):
        """CRC32 mismatch in production mode raises ChecksumMismatchError."""
        tensor = torch.randn(3, 4, dtype=torch.float32, device=torch.device("cpu"))
        with pytest.raises(ChecksumMismatchError):
            validate_transfer(
                tensor,
                expected_shape=tensor.shape,
                expected_dtype=tensor.dtype,
                expected_numel=tensor.numel(),
                expected_device=tensor.device,
                expected_checksum="deadbeef",  # Wrong CRC32
                debug_mode=False,
            )

    def test_bfloat16_validation(self):
        """Validate bfloat16 tensor works correctly with .view(torch.uint8)."""
        tensor = torch.randn(3, 4, dtype=torch.bfloat16, device=torch.device("cpu"))
        from migration_validation import _crc32_tensor, compute_crc32, validate_crc32

        # Should be able to compute CRC32 on bfloat16 without error
        crc32_val = compute_crc32(tensor)
        assert isinstance(crc32_val, int)
        assert 0 <= crc32_val <= 0xFFFFFFFF

        # Should be able to validate it
        assert validate_crc32(tensor, crc32_val) is True

    def test_bfloat16_transfer_validation(self):
        """Full transfer validation works with bfloat16 tensors."""
        tensor = torch.randn(3, 4, dtype=torch.bfloat16, device=torch.device("cpu"))
        from migration_validation import _crc32_tensor
        crc32_hex = f"{_crc32_tensor(tensor):08x}"

        # Should pass all validations including CRC32 checksum
        assert validate_transfer(
            tensor,
            expected_shape=tensor.shape,
            expected_dtype=tensor.dtype,
            expected_numel=tensor.numel(),
            expected_device=tensor.device,
            expected_checksum=crc32_hex,
            debug_mode=False,
        ) is True