# Copyright 2026 BikeLab
# Licensed under the MIT License.
"""Regression tests for the reproducible offline fusion configuration."""

import ast
import math
from pathlib import Path

import pytest

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PACKAGE_ROOT / 'config'
STATE_SIZE = 15
PROCESS_DIAGONAL = (
    0.05, 0.05, 0.06, 0.03, 0.03, 0.06, 0.025, 0.025,
    0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015,
)
INITIAL_DIAGONAL = (1.0e-9,) * STATE_SIZE

EKF_NODES = {
    'offline_gps_imu_fusion.yaml': (
        'ekf_local_node',
        'ekf_global_node',
    ),
    'offline_four_way_compare.yaml': (
        'reference_local_ekf',
        'reference_global_ekf',
        'compare_gps_course',
        'compare_gps_course_raw_gyro',
        'compare_gps_course_ahrs_rate',
    ),
}

X_Y = (True, True) + (False,) * 13
YAW = (False,) * 5 + (True,) + (False,) * 9
VX_VY = (False,) * 6 + (True, True) + (False,) * 7
VYAW = (False,) * 11 + (True,) + (False,) * 3

EXPECTED_SENSOR_MASKS = {
    'offline_gps_imu_fusion.yaml': {
        'ekf_local_node': {
            'imu0_config': VYAW,
            'imu1_config': YAW,
            'twist0_config': VX_VY,
        },
        'ekf_global_node': {
            'odom0_config': X_Y,
            'imu0_config': VYAW,
            'imu1_config': YAW,
            'twist0_config': VX_VY,
        },
    },
    'offline_four_way_compare.yaml': {
        'reference_local_ekf': {
            'imu0_config': YAW,
            'twist0_config': VX_VY,
        },
        'reference_global_ekf': {
            'odom0_config': X_Y,
            'imu0_config': YAW,
            'twist0_config': VX_VY,
        },
        'compare_gps_course': {
            'odom0_config': X_Y,
            'imu0_config': YAW,
        },
        'compare_gps_course_raw_gyro': {
            'odom0_config': X_Y,
            'imu0_config': YAW,
            'imu1_config': VYAW,
        },
        'compare_gps_course_ahrs_rate': {
            'odom0_config': X_Y,
            'imu0_config': YAW,
            'imu1_config': VYAW,
        },
    },
}

EXPECTED_COMPARISON_TOPICS = {
    'compare_gps_course': {
        'odom0': '/compare_input/gps',
        'imu0': '/compare_input/course',
    },
    'compare_gps_course_raw_gyro': {
        'odom0': '/compare_input/gps',
        'imu0': '/compare_input/course',
        'imu1': '/compare_input/raw_gyro_rate',
    },
    'compare_gps_course_ahrs_rate': {
        'odom0': '/compare_input/gps',
        'imu0': '/compare_input/course',
        'imu1': '/compare_input/ahrs_heading_rate',
    },
}


def load_config(filename):
    """Load one ROS parameter YAML file."""
    with (CONFIG_ROOT / filename).open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def assert_covariance(flat, expected_diagonal):
    """Check one row-major covariance and its pinned diagonal values."""
    assert len(flat) == STATE_SIZE * STATE_SIZE
    values = tuple(float(value) for value in flat)
    assert all(math.isfinite(value) for value in values)
    rows = tuple(
        values[index:index + STATE_SIZE]
        for index in range(0, len(values), STATE_SIZE)
    )

    for row in range(STATE_SIZE):
        assert rows[row][row] > 0.0
        assert rows[row][row] == expected_diagonal[row]
        for column in range(STATE_SIZE):
            assert rows[row][column] == rows[column][row]
            if row != column:
                assert rows[row][column] == 0.0


@pytest.mark.parametrize(
    'filename,node_name',
    [
        (filename, node_name)
        for filename, node_names in EKF_NODES.items()
        for node_name in node_names
    ],
)
def test_ekf_covariances_are_complete_and_pinned(filename, node_name):
    """Require every offline EKF to carry the 3.5.4 default matrices."""
    parameters = load_config(filename)[node_name]['ros__parameters']
    assert_covariance(
        parameters['process_noise_covariance'],
        PROCESS_DIAGONAL,
    )
    assert_covariance(
        parameters['initial_estimate_covariance'],
        INITIAL_DIAGONAL,
    )


@pytest.mark.parametrize(
    'filename,node_name,expected',
    [
        (filename, node_name, expected)
        for filename, nodes in EXPECTED_SENSOR_MASKS.items()
        for node_name, expected in nodes.items()
    ],
)
def test_ekf_sensor_masks(filename, node_name, expected):
    """Prevent accidental changes to each ablation input selection mask."""
    parameters = load_config(filename)[node_name]['ros__parameters']
    actual = {
        key: tuple(value)
        for key, value in parameters.items()
        if key.endswith('_config')
    }
    assert actual == expected
    assert all(len(mask) == STATE_SIZE for mask in actual.values())


@pytest.mark.parametrize(
    'node_name,expected', EXPECTED_COMPARISON_TOPICS.items()
)
def test_comparison_sensor_topics(node_name, expected):
    """Keep rate-source ablation topics distinct while sharing GPS/course."""
    parameters = load_config(
        'offline_four_way_compare.yaml'
    )[node_name]['ros__parameters']
    actual = {
        key: value
        for key, value in parameters.items()
        if key in {'odom0', 'imu0', 'imu1'}
    }
    assert actual == expected


def test_four_group_output_contract():
    """Keep G1 as position-only and G2--G4 as the three EKF outputs."""
    evaluator = (
        PACKAGE_ROOT / 'bikelab_process' / 'four_way_compare_evaluate.py'
    )
    tree = ast.parse(evaluator.read_text(encoding='utf-8'))
    group_topics = None
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == 'GROUP_TOPICS'
            for target in statement.targets
        ):
            group_topics = ast.literal_eval(statement.value)
            break

    assert group_topics == {
        'gps_position': '/odometry/gps_common',
        'gps_course': '/compare/g02_gps_course',
        'gps_course_raw_gyro': '/compare/g03_gps_course_raw_gyro',
        'gps_course_ahrs_rate': '/compare/g04_gps_course_ahrs_rate',
    }


def test_production_default_uses_raw_gyro():
    """Pin the production replay default to the selected raw gyro source."""
    launch_file = (
        PACKAGE_ROOT / 'launch' / 'offline_gps_imu_fusion.launch.py'
    )
    source = launch_file.read_text(encoding='utf-8')
    declaration = (
        '"yaw_rate_source",\n'
        '            default_value="raw_gyro_z",'
    )
    assert declaration in source
