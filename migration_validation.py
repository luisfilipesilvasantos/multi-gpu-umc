"""
Migration Validation Module

Provides deterministic validation for all GPU↔RAM tensor transfers.
Every migration must pass these five validation checks before success
is returned. Any validation failure must abort migration, trigger rollback,
emit telemetry, and update registry state.

VALIDATION RULES (from pasted_content id="108a"):
- Every transfer MUST validate: 1. Shape 2. Dtype 3. Numel 4. Device 5. Checksum
- Validation failure MUST abort migration
- SHA256: SourceHash == DestinationHash required, recorded in registry
- CRC32: Fast integrity check, optional when debug_mode=True also computes SHA256
- bfloat16: Extract bytes via .view(torch.uint8) to avoid .numpy() failures
- debug_mode: When True, compute both CRC32 and SHA256; when False, CRC32 only
- Specific exceptions (NOT generic except): ChecksumMismatchError, ShapeMismatchError,
  DTypeMismatchError, TransferFailureError, RegistryError, ValidationError
"""

import hashlib
import zlib
import torch
from typing import Optional, Dict, Any


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Extract raw bytes from tensor for checksum computation.

    Unified helper for all tensor hashing logic.
    Works for CPU/CUDA tensors, float16, bfloat16, int8, etc.
    Operates on raw tensor bytes.

    Implementation:
    tensor → detach() → cpu() → contiguous() → view(torch.uint8) → numpy() → tobytes()

    Args:
        tensor: PyTorch tensor (any dtype including bfloat16)

    Returns:
        Raw bytes of tensor data
    """
    # Detach from computation graph, move to CPU, ensure contiguous memory
    t = tensor.detach().cpu().contiguous()
    # View as uint8 to get raw bytes regardless of dtype
    t = t.view(torch.uint8)
    # Convert to numpy and get bytes
    return t.numpy().tobytes()


def _extract_tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Extract raw bytes from tensor for checksum computation (legacy alias).

    Delegates to unified tensor_to_bytes() helper.

    Args:
        tensor: PyTorch tensor (any dtype including bfloat16)

    Returns:
        Raw bytes of tensor data
    """
    return tensor_to_bytes(tensor)


class ValidationError(Exception):
    """Raised when tensor validation fails for any reason.

    Base class for every validation failure. Callers that need to abort a
    migration on *any* validation problem can catch this single type; callers
    that care about a specific check catch the subclass. This mirrors the
    requirement that any validation failure aborts the transfer.
    """
    pass


class ShapeMismatchError(ValidationError):
    """Raised when tensor shape does not match expected shape."""
    pass


class DTypeMismatchError(ValidationError):
    """Raised when tensor dtype does not match expected dtype."""
    pass


class ChecksumMismatchError(ValidationError):
    """Raised when SHA256 or CRC32 checksum validation fails."""
    pass


class TransferFailureError(ValidationError):
    """Raised when tensor transfer fails."""
    pass


class RegistryError(Exception):
    """Raised when registry operation fails."""
    pass


def _sha256_bytes(data: bytes) -> str:
    """Compute SHA256 hex digest of bytes data.

    Args:
        data: Byte data to hash

    Returns:
        SHA256 hex digest string (64 characters)
    """
    return hashlib.sha256(data).hexdigest()


def _sha256_tensor(tensor: torch.Tensor) -> str:
    """Compute SHA256 hex digest of tensor bytes.

    Uses _extract_tensor_bytes to handle bfloat16 correctly.

    Args:
        tensor: PyTorch tensor to hash

    Returns:
        SHA256 hex digest string (64 characters)
    """
    data = _extract_tensor_bytes(tensor)
    return _sha256_bytes(data)


def _crc32_bytes(data: bytes) -> int:
    """Compute CRC32 checksum of bytes data.

    Args:
        data: Byte data to checksum

    Returns:
        CRC32 checksum as unsigned 32-bit integer
    """
    return zlib.crc32(data) & 0xFFFFFFFF


def _crc32_tensor(tensor: torch.Tensor) -> int:
    """Compute CRC32 checksum of tensor bytes.

    Uses _extract_tensor_bytes to handle bfloat16 correctly.

    Args:
        tensor: PyTorch tensor to checksum

    Returns:
        CRC32 checksum as unsigned 32-bit integer
    """
    data = _extract_tensor_bytes(tensor)
    return _crc32_bytes(data)


def compute_crc32(tensor: torch.Tensor) -> int:
    """Compute CRC32 checksum for a tensor.

    Fast integrity check for migration validation.

    Args:
        tensor: Tensor to compute CRC32 for

    Returns:
        CRC32 checksum as unsigned 32-bit integer

    Raises:
        ValidationError: If tensor is invalid
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")
    return _crc32_tensor(tensor)


def validate_crc32(tensor: torch.Tensor, expected_crc32: int) -> bool:
    """Validate tensor CRC32 checksum matches expected.

    Args:
        tensor: Tensor to validate
        expected_crc32: Expected CRC32 checksum (unsigned 32-bit integer)

    Returns:
        True if CRC32 matches

    Raises:
        ChecksumMismatchError: If CRC32 does not match
        ValidationError: If tensor or expected_crc32 is invalid
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if not isinstance(expected_crc32, int) or expected_crc32 < 0 or expected_crc32 > 0xFFFFFFFF:
        raise ValidationError(
            f"Expected CRC32 to be 32-bit unsigned int, got {expected_crc32}"
        )

    actual_crc32 = _crc32_tensor(tensor)

    if actual_crc32 != expected_crc32:
        raise ChecksumMismatchError(
            f"Tensor CRC32 {actual_crc32:08x} does not match expected CRC32 {expected_crc32:08x}"
        )

    return True


def _compute_checksums(tensor: torch.Tensor, debug_mode: bool = False) -> Dict[str, Any]:
    """Compute checksums based on debug_mode.

    Args:
        tensor: Tensor to compute checksums for
        debug_mode: If True, compute both CRC32 and SHA256. If False, CRC32 only.

    Returns:
        Dict with 'crc32' (int) and optionally 'sha256' (str)
    """
    result = {"crc32": _crc32_tensor(tensor)}
    if debug_mode:
        result["sha256"] = _sha256_tensor(tensor)
    return result


def validate_shape(tensor: torch.Tensor, expected_shape: torch.Size) -> bool:
    """Validate that tensor shape matches expected shape.

    Args:
        tensor: Tensor to validate
        expected_shape: Expected torch.Size shape

    Returns:
        True if shape matches

    Raises:
        ShapeMismatchError: If tensor shape does not match expected shape
        ValidationError: If tensor or expected_shape is invalid
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if tensor.shape != expected_shape:
        raise ShapeMismatchError(
            f"Tensor shape {tensor.shape} does not match expected shape {expected_shape}"
        )

    return True


def validate_dtype(tensor: torch.Tensor, expected_dtype: torch.dtype) -> bool:
    """Validate that tensor dtype matches expected dtype.

    Args:
        tensor: Tensor to validate
        expected_dtype: Expected torch.dtype

    Returns:
        True if dtype matches

    Raises:
        DTypeMismatchError: If tensor dtype does not match expected dtype
        ValidationError: If tensor or expected_dtype is invalid
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if tensor.dtype != expected_dtype:
        raise DTypeMismatchError(
            f"Tensor dtype {tensor.dtype} does not match expected dtype {expected_dtype}"
        )

    return True


def validate_numel(tensor: torch.Tensor, expected_numel: int) -> bool:
    """Validate that tensor numel (number of elements) matches expected.

    Args:
        tensor: Tensor to validate
        expected_numel: Expected number of elements

    Returns:
        True if numel matches

    Raises:
        ValidationError: If tensor numel does not match expected_numel
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if tensor.numel() != expected_numel:
        raise ValidationError(
            f"Tensor numel {tensor.numel()} does not match expected numel {expected_numel}"
        )

    return True


def validate_device(tensor: torch.Tensor, expected_device: torch.device) -> bool:
    """Validate that tensor is on expected device.

    Args:
        tensor: Tensor to validate
        expected_device: Expected torch.device

    Returns:
        True if device matches

    Raises:
        ValidationError: If tensor device does not match expected device
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if tensor.device != expected_device:
        raise ValidationError(
            f"Tensor device {tensor.device} does not match expected device {expected_device}"
        )

    return True


def validate_checksum(
    tensor: torch.Tensor, expected_checksum: str,
) -> bool:
    """Validate that tensor SHA256 checksum matches expected checksum.

    Computes SHA256 of tensor bytes and compares against expected_checksum.

    Args:
        tensor: Tensor to validate
        expected_checksum: Expected SHA256 hex digest (64 characters)

    Returns:
        True if checksum matches

    Raises:
        ChecksumMismatchError: If tensor checksum does not match expected checksum
        ValidationError: If tensor or expected_checksum is invalid
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError("Expected torch.Tensor, got non-tensor type")

    if not isinstance(expected_checksum, str) or len(expected_checksum) != 64:
        raise ValidationError(
            f"Expected checksum to be 64-char hex string, got {type(expected_checksum)}"
        )

    actual_checksum = _sha256_tensor(tensor)

    if actual_checksum != expected_checksum:
        raise ChecksumMismatchError(
            f"Tensor checksum {actual_checksum} does not match expected checksum {expected_checksum}"
        )

    return True


def validate_transfer(
    tensor: torch.Tensor,
    expected_shape: torch.Size,
    expected_dtype: torch.dtype,
    expected_numel: int,
    expected_device: torch.device,
    expected_checksum: str,
    debug_mode: bool = False,
) -> bool:
    """Run all five validations on a tensor transfer.

    Validates: shape, dtype, numel, device, checksum (SHA256 or CRC32 based on debug_mode).
    Any failure aborts the transfer and raises the specific exception.

    Args:
        tensor: Tensor to validate (post-transfer)
        expected_shape: Expected torch.Size
        expected_dtype: Expected torch.dtype
        expected_numel: Expected number of elements
        expected_device: Expected torch.device
        expected_checksum: Expected SHA256 hex digest (64 chars) or CRC32 hex (8 chars)
        debug_mode: If True, validate SHA256. If False, validate CRC32 only.

    Returns:
        True if all validations pass

    Raises:
        ShapeMismatchError: Shape validation failed
        DTypeMismatchError: Dtype validation failed
        ValidationError: Numel, device, or checksum validation failed
        ChecksumMismatchError: Checksum validation failed
    """
    validate_shape(tensor, expected_shape)
    validate_dtype(tensor, expected_dtype)
    validate_numel(tensor, expected_numel)
    validate_device(tensor, expected_device)

    if debug_mode:
        # Full SHA256 validation in debug mode
        validate_checksum(tensor, expected_checksum)
    else:
        # Fast CRC32 validation in production mode. A 64-char hex string is
        # treated as SHA256 (accepted by callers that passed a full digest);
        # an 8-char hex string is CRC32. Anything else is a format error.
        if not isinstance(expected_checksum, str):
            raise ValidationError(
                f"Expected checksum string, got {type(expected_checksum)}"
            )
        if len(expected_checksum) == 64:
            validate_checksum(tensor, expected_checksum)
        elif len(expected_checksum) == 8:
            expected_crc32 = int(expected_checksum, 16)
            validate_crc32(tensor, expected_crc32)
        else:
            raise ValidationError(
                f"Expected CRC32 to be 8-char hex string or SHA256 to be "
                f"64-char hex string in production mode, got {expected_checksum}"
            )

    return True