import math

import pytest

from tools.report_collision_comparison import pooled_psnr


def test_psnr_pools_error_and_channel_counts_before_logarithm():
    # One value has squared error .01; three others have squared error .09 each.
    squared_error = .01 + 3*.09
    actual = pooled_psnr(squared_error, 4)
    assert actual == pytest.approx(-10*math.log10(.07))
    mean_image_psnr = (-10*math.log10(.01) - 10*math.log10(.09))/2
    assert actual != pytest.approx(mean_image_psnr)


def test_no_collision_is_missing_and_identical_inputs_have_infinite_psnr():
    assert pooled_psnr(0, 0) is None
    assert pooled_psnr(0, 256) == math.inf
