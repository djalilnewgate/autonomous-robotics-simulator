
from dataclasses import dataclass, field
import math
import random


@dataclass
class Encoder:
    """Incremental encoder with quantization and optional measurement noise."""

    counts_per_revolution: int = 600
    noise_std: float = 0.0
    random_seed: int | None = None

    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self):
        if (
            not isinstance(self.counts_per_revolution, int)
            or isinstance(self.counts_per_revolution, bool)
            or self.counts_per_revolution <= 0
        ):
            raise ValueError(
                "Counts per revolution must be a positive integer."
            )

        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError(
                "Noise standard deviation must be finite and non-negative."
            )

        self._random = random.Random(self.random_seed)

    @property
    def angular_resolution(self) -> float:
        """Angular distance represented by one encoder count."""
        return 2.0 * math.pi / self.counts_per_revolution

    def count_from_angle(self, angle: float) -> int:
        """Convert angular position into encoder counts."""
        return round(angle / self.angular_resolution)

    def measure_angle(self, angle: float) -> float:
        """Return quantized angular position with optional Gaussian noise."""
        measured = (
            self.count_from_angle(angle) * self.angular_resolution
        )

        if self.noise_std > 0:
            measured += self._random.gauss(0.0, self.noise_std)

        return measured
