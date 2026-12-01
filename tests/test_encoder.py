
import math
import pytest

from robot_sim.encoder import Encoder


def test_encoder_angular_resolution():
    encoder = Encoder(counts_per_revolution=360)

    assert encoder.angular_resolution == pytest.approx(
        math.radians(1)
    )


def test_encoder_counts_one_full_revolution():
    encoder = Encoder(counts_per_revolution=360)

    assert encoder.count_from_angle(2 * math.pi) == 360


def test_encoder_counts_half_revolution():
    encoder = Encoder(counts_per_revolution=360)

    assert encoder.count_from_angle(math.pi) == 180


def test_encoder_measures_quantized_angle():
    encoder = Encoder(counts_per_revolution=360)

    measured = encoder.measure_angle(math.radians(10.4))

    assert measured == pytest.approx(math.radians(10))


def test_encoder_supports_negative_rotation():
    encoder = Encoder(counts_per_revolution=360)

    assert encoder.count_from_angle(-math.pi) == -180
    assert encoder.measure_angle(-math.pi) == pytest.approx(-math.pi)


def test_encoder_quantization_error_is_bounded():
    encoder = Encoder(counts_per_revolution=360)

    actual = math.radians(10.4)
    measured = encoder.measure_angle(actual)

    assert abs(actual - measured) <= encoder.angular_resolution / 2


@pytest.mark.parametrize(
    "counts",
    [0, -1, 1.5, True],
)
def test_encoder_rejects_invalid_resolution(counts):
    with pytest.raises(ValueError):
        Encoder(counts_per_revolution=counts)

def test_encoder_noise_is_disabled_by_default():
    encoder = Encoder()

    assert encoder.noise_std == 0.0


def test_encoder_noise_changes_measurement():
    encoder = Encoder(
        counts_per_revolution=600,
        noise_std=0.01,
        random_seed=42,
    )

    actual = 1.0
    quantized = encoder.measure_angle(actual)
    ideal = Encoder(600).measure_angle(actual)

    assert quantized != ideal


def test_encoder_noise_is_reproducible():
    encoder_a = Encoder(600, noise_std=0.01, random_seed=42)
    encoder_b = Encoder(600, noise_std=0.01, random_seed=42)

    measurements_a = [encoder_a.measure_angle(1.0) for _ in range(10)]
    measurements_b = [encoder_b.measure_angle(1.0) for _ in range(10)]

    assert measurements_a == measurements_b


@pytest.mark.parametrize("noise", [-0.1, float("inf"), float("nan")])
def test_encoder_rejects_invalid_noise(noise):
    with pytest.raises(ValueError):
        Encoder(noise_std=noise)
