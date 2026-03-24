import pytest
from schemas.detection import BoundingBox, PersonDetection
from tools.analyzer import analyze_queue, compute_capacity_status, SCENARIO_PRESETS

# Finding 16: use shared helper from helpers.py (removed local duplicate)
from helpers import make_detections


def test_zero_count():
    result = analyze_queue([])
    assert result.count == 0
    assert result.wait_minutes == 0.0
    assert "Short wait" in result.recommendation or "✅" in result.recommendation


def test_wait_time_math():
    dets = make_detections(6)
    result = analyze_queue(dets, scenario="Coffee shop")
    expected = 6 * 90 / 60
    assert result.wait_minutes == pytest.approx(expected, abs=0.1)


def test_short_wait_tier():
    # 2 people × 90s = 3 min < 5
    result = analyze_queue(make_detections(2), scenario="Coffee shop")
    assert "✅" in result.recommendation
    assert result.wait_minutes < 5


def test_moderate_wait_tier():
    # 5 people × 90s = 7.5 min (5–15)
    result = analyze_queue(make_detections(5), scenario="Coffee shop")
    assert "⚠️" in result.recommendation
    assert 5 <= result.wait_minutes <= 15


def test_long_wait_tier():
    # 7 people × 180s = 21 min > 15
    result = analyze_queue(make_detections(7), scenario="Supermarket checkout")
    assert "❌" in result.recommendation
    assert result.wait_minutes > 15


def test_supermarket_preset():
    result = analyze_queue(make_detections(1), scenario="Supermarket checkout")
    assert result.avg_service_seconds == 180


def test_fast_food_preset():
    result = analyze_queue(make_detections(1), scenario="Fast food")
    assert result.avg_service_seconds == 60


def test_dmv_preset():
    result = analyze_queue(make_detections(1), scenario="DMV / Government")
    assert result.avg_service_seconds == 300


def test_custom_scenario():
    result = analyze_queue(make_detections(4), scenario="Custom", custom_service_seconds=45)
    assert result.avg_service_seconds == 45
    assert result.wait_minutes == pytest.approx(4 * 45 / 60, abs=0.1)


def test_custom_scenario_zero_seconds_raises():
    """Finding 14: custom_service_seconds must be positive."""
    with pytest.raises(ValueError, match="positive"):
        analyze_queue(make_detections(2), scenario="Custom", custom_service_seconds=0)


def test_custom_scenario_negative_seconds_raises():
    with pytest.raises(ValueError, match="positive"):
        analyze_queue(make_detections(2), scenario="Custom", custom_service_seconds=-10)


def test_detections_preserved():
    dets = make_detections(3)
    result = analyze_queue(dets)
    assert len(result.detections) == 3


def test_scenario_field_set():
    result = analyze_queue(make_detections(1), scenario="Fast food")
    assert result.scenario == "Fast food"


# Finding 17: renamed from test_boundary_exactly_5_min (misleading — tests 4.5 min, not 5)
def test_boundary_below_5_min():
    # 3 people × 90s = 4.5 min < 5 → short wait
    result = analyze_queue(make_detections(3), scenario="Coffee shop")
    assert "✅" in result.recommendation


def test_boundary_exactly_15_min():
    # exactly 10 people × 90s = 15 min → moderate (<=15)
    result = analyze_queue(make_detections(10), scenario="Coffee shop")
    assert result.wait_minutes == pytest.approx(15.0, abs=0.1)
    assert "⚠️" in result.recommendation


# --- compute_capacity_status tests ---

def test_capacity_ok_tier():
    result = compute_capacity_status(5, 100)
    assert result.tier == "OK"
    assert result.utilisation_pct == pytest.approx(5.0)


def test_capacity_warning_tier():
    result = compute_capacity_status(75, 100)
    assert result.tier == "WARNING"
    assert result.utilisation_pct == pytest.approx(75.0)


def test_capacity_critical_tier():
    result = compute_capacity_status(95, 100)
    assert result.tier == "CRITICAL"
    assert result.utilisation_pct == pytest.approx(95.0)


def test_capacity_boundary_70_pct():
    # exactly 70% → WARNING
    result = compute_capacity_status(70, 100)
    assert result.tier == "WARNING"
    assert result.utilisation_pct == pytest.approx(70.0)


def test_capacity_boundary_90_pct():
    # exactly 90% → CRITICAL
    result = compute_capacity_status(90, 100)
    assert result.tier == "CRITICAL"
    assert result.utilisation_pct == pytest.approx(90.0)


def test_capacity_zero_max():
    # max_capacity=0 → utilisation_pct=0.0, tier="OK"
    result = compute_capacity_status(10, 0)
    assert result.utilisation_pct == pytest.approx(0.0)
    assert result.tier == "OK"
