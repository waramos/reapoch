"""The compute backend interface. See ARCHITECTURE.md §8.

A backend is the one place that knows how a particular torch build reaches
the hardware. Training code and the tracker core see only this interface, so
swapping ROCm for DirectML, or a nightly for an official build, changes
nothing else.

Rules for implementations:
- Importing the module must be free: no torch import at module load.
- `available()` must never raise.
"""

from __future__ import annotations

from typing import Any


class Backend:
    name: str = ""
    # True if `synchronize` uses a real device primitive rather than a workaround.
    has_sync: bool = False

    def available(self) -> bool:
        """True if this backend can run in the current environment."""
        return False

    def device(self, index: int = 0) -> Any:
        """The object to pass to `.to()`."""
        raise NotImplementedError

    def describe(self, device: Any) -> dict[str, Any]:
        """`device_name`, `driver`, `vram_total_mb`, and anything backend-specific."""
        return {}

    def bfloat16_support(self, device: Any) -> tuple[bool | None, str | None]:
        """Declare native bfloat16 and compute capability without running device work."""
        return None, None

    def synchronize(self, device: Any) -> None:
        """Block until work queued on the device has completed."""

    def memory_stats(self, device: Any) -> dict[str, float] | None:
        """Framework memory counters in MB, or None if the backend cannot report them."""
        return None

    def autocast_device_type(self, device: Any) -> str | None:
        """The `device_type` to give `torch.autocast`, or None if unsupported."""
        return None
