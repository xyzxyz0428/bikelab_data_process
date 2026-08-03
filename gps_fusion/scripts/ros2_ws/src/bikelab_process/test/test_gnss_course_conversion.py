# Copyright 2026 BikeLab
# Licensed under the MIT License.
"""Unit tests for the u-blox course to ROS ENU yaw convention."""

import math

from bikelab_process.gnss_course_to_imu import (
    GnssCourseToImu,
    heading_deg_to_enu_yaw,
)

import pytest


def angular_error(left, right):
    """Return the wrapped signed difference between two angles."""
    return math.atan2(math.sin(left - right), math.cos(left - right))


@pytest.mark.parametrize(
    'heading_deg,expected_yaw',
    [
        (0.0, math.pi / 2.0),
        (90.0, 0.0),
        (180.0, -math.pi / 2.0),
        (270.0, -math.pi),
        (360.0, math.pi / 2.0),
    ],
)
def test_cardinal_heading_conversion(heading_deg, expected_yaw):
    """Map clockwise-from-North cardinal courses into ROS ENU yaw."""
    actual = heading_deg_to_enu_yaw(heading_deg)
    assert abs(angular_error(actual, expected_yaw)) < 1.0e-12


def test_ubx_heading_integer_scale():
    """Apply the NAV-VELNED 1e-5 degree scale before ENU conversion."""
    raw_heading = 9_000_000
    heading_deg = raw_heading * GnssCourseToImu.HEADING_SCALE_DEG
    assert abs(heading_deg_to_enu_yaw(heading_deg)) < 1.0e-12


@pytest.mark.parametrize('heading_deg', [-810.25, -1.0, 37.5, 721.75])
def test_conversion_matches_wrapped_formula(heading_deg):
    """Implement yaw=wrap(pi/2-heading) for arbitrary input revolutions."""
    expected = math.pi / 2.0 - math.radians(heading_deg)
    expected = math.atan2(math.sin(expected), math.cos(expected))
    actual = heading_deg_to_enu_yaw(heading_deg)
    assert -math.pi <= actual <= math.pi
    assert abs(angular_error(actual, expected)) < 1.0e-12
