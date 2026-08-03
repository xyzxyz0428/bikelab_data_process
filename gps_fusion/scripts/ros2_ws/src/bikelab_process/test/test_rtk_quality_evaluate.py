"""Unit tests for RTK quality stratification without reading bags."""

from bikelab_process.rtk_quality_evaluate import (
    annotate_state_runs,
    build_stratified_courses,
    estimate_translation,
    interval_weighted_quality_time,
    nearest_pairs,
    output_paths_are_new,
    position_consistency,
    quality_passes,
)

import pytest


def quality(status='fixed', h_acc=0.05, residence=6.0):
    """Build one minimal quality epoch for selector tests."""
    return {
        'carrier_status': status,
        'hp_horizontal_valid': True,
        'h_acc_m': h_acc,
        'fixed_residence_s': residence if status == 'fixed' else None,
    }


def test_state_runs_split_on_status_and_large_gap():
    """Status transitions and missing-data gaps create separate runs."""
    epochs = [
        {'t_s': 0.0, 'carrier_status_code': 2,
         'carrier_status': 'fixed'},
        {'t_s': 1.0, 'carrier_status_code': 2,
         'carrier_status': 'fixed'},
        {'t_s': 2.0, 'carrier_status_code': 1,
         'carrier_status': 'float'},
        {'t_s': 5.1, 'carrier_status_code': 1,
         'carrier_status': 'float'},
    ]
    runs = annotate_state_runs(epochs, maximum_gap_s=2.0)

    assert len(runs) == 3
    assert runs[0]['duration_s'] == pytest.approx(1.0)
    assert epochs[1]['status_residence_s'] == pytest.approx(1.0)
    assert epochs[2]['status_residence_s'] == pytest.approx(0.0)
    assert epochs[3]['run_id'] != epochs[2]['run_id']


def test_quality_selectors_are_nested_and_include_boundaries():
    """Each stricter selector adds the declared hAcc/residence condition."""
    epoch = quality(h_acc=0.1, residence=5.0)
    assert quality_passes(epoch, 'all', 0.1, 5.0)
    assert quality_passes(epoch, 'fixed', 0.1, 5.0)
    assert quality_passes(epoch, 'fixed_hacc', 0.1, 5.0)
    assert quality_passes(epoch, 'stable_fixed', 0.1, 5.0)
    assert not quality_passes(
        quality(h_acc=0.1001), 'fixed_hacc', 0.1, 5.0
    )
    assert not quality_passes(
        quality(residence=4.999), 'stable_fixed', 0.1, 5.0
    )
    assert not quality_passes(
        quality(status='float'), 'fixed', 0.1, 5.0
    )


def test_course_requires_the_complete_window_to_pass_quality():
    """A float endpoint rejects an otherwise valid fixed course window."""
    points = [
        {'t': 0.0, 'x': 0.0, 'y': 0.0, 'quality': quality()},
        {'t': 1.0, 'x': 3.0, 'y': 0.0, 'quality': quality()},
        {'t': 2.0, 'x': 6.0, 'y': 0.0, 'quality': quality()},
    ]
    assert len(build_stratified_courses(
        points, 'fixed', 1, 2.0, 0.1, 5.0
    )) == 1
    points[0]['quality'] = quality(status='float')
    assert not build_stratified_courses(
        points, 'fixed', 1, 2.0, 0.1, 5.0
    )
    # The all stratum deliberately ignores absent or poor quality labels.
    assert len(build_stratified_courses(
        points, 'all', 1, 2.0, 0.1, 5.0
    )) == 1


def test_position_alignment_is_translation_only_and_reusable():
    """Known map translation is removed without fitting a rotation."""
    reference = [
        {'t': 0.0, 'x': 0.0, 'y': 0.0},
        {'t': 1.0, 'x': 1.0, 'y': 2.0},
    ]
    odometry = [
        {'t': 0.0, 'x': 10.0, 'y': -5.0},
        {'t': 1.0, 'x': 11.0, 'y': -3.0},
    ]
    pairs = [
        (reference[index], odometry[index], index) for index in range(2)
    ]
    translation = estimate_translation(pairs, sample_count=2)
    result = position_consistency(pairs, 2, translation)

    assert translation['offset_x_m'] == pytest.approx(10.0)
    assert translation['offset_y_m'] == pytest.approx(-5.0)
    assert result['planar_error']['max_m'] == pytest.approx(0.0)
    assert result['alignment']['rotation_applied'] is False


def test_nearest_pairing_preserves_an_exact_match_without_reuse():
    """Global assignment does not let an earlier epoch steal an exact pair."""
    references = [{'t': 0.0}, {'t': 0.2}]
    odometry = [{'t': 0.2}]
    pairs, unique = nearest_pairs(references, odometry, tolerance_s=0.25)
    assert len(pairs) == 1
    assert unique == 1
    assert pairs[0][0]['t'] == pytest.approx(0.2)


def test_quality_time_clips_to_the_requested_interval():
    """Coverage time is clipped instead of extrapolated past observations."""
    timeline = [
        {'t_s': 0.0, **quality()},
        {'t_s': 1.0, **quality()},
        {'t_s': 2.0, **quality(status='float')},
    ]
    durations = interval_weighted_quality_time(
        timeline, 0.1, 5.0, 2.0, start_s=0.5, end_s=1.5
    )
    assert durations['all'] == pytest.approx(1.0)
    assert durations['stable_fixed'] == pytest.approx(1.0)


def test_output_guard_rejects_existing_and_duplicate_paths(tmp_path):
    """Reports are never silently overwritten or aliased to one path."""
    json_path = tmp_path / 'report.json'
    csv_path = tmp_path / 'timeline.csv'
    output_paths_are_new(json_path, csv_path)
    json_path.write_text('{}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Refusing to overwrite'):
        output_paths_are_new(json_path, csv_path)
    duplicate = tmp_path / 'same'
    with pytest.raises(RuntimeError, match='different paths'):
        output_paths_are_new(duplicate, duplicate)
