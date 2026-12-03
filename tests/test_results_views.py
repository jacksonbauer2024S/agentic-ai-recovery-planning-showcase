"""Tests for the derived results metrics and charts (ui/results_views.py). No Streamlit and no simulation needed."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui import results_views as rv  # noqa: E402

H = 20


def _trace(lost, refused=None):
    demand = [100.0] * H
    return {"demand": demand, "lost": lost, "received": [90.0] * H, "inventory": [500.0] * H,
            "refused": refused or [0.0] * H}


def sample_result() -> dict:
    normal_lost = [1.0] * H
    no_replan_lost = [1.0 if t <= 5 else (10.0 if t <= 12 else 1.0) for t in range(H)]
    replan_lost = [1.0 if t <= 5 else (10.0 if t <= 7 else 1.0) for t in range(H)]
    refused = [0.0] * H
    for t in range(6, 13):
        refused[t] = 5.0
    scenarios = {
        "nominal": {
            "runs": 10, "seed": 42,
            "overall_cost_mean": 1000.0, "overall_cost_p5_p95": [950.0, 1050.0],
            "purchase_cost_mean": 800.0, "holding_cost_mean": 100.0, "lost_demand_cost_mean": 100.0,
            "lost_demand_units_mean": 20.0, "demand_units_mean": 2000.0, "refused_units_mean": 0.0,
            "fill_rate_mean": 0.99, "units_received_by_supplier": {"S1": 1000.0, "S2": 500.0},
            "fill_rate_by_product": {"P1": 0.995, "P2": 0.985},
            "fill_rate_by_warehouse": {"W1": 0.99, "W2": 0.99},
            "per_period_mean": _trace(normal_lost),
        },
        "do_nothing": {
            "runs": 10, "seed": 42,
            "overall_cost_mean": 2000.0, "overall_cost_p5_p95": [1900.0, 2100.0],
            "purchase_cost_mean": 900.0, "holding_cost_mean": 100.0, "lost_demand_cost_mean": 1000.0,
            "lost_demand_units_mean": 200.0, "demand_units_mean": 2000.0, "refused_units_mean": 35.0,
            "fill_rate_mean": 0.80, "units_received_by_supplier": {"S1": 1000.0, "S2": 200.0},
            "fill_rate_by_product": {"P1": 0.70, "P2": 0.90},
            "fill_rate_by_warehouse": {"W1": 0.75, "W2": 0.85},
            "per_period_mean": _trace(no_replan_lost, refused),
        },
        "recovery": {
            "runs": 10, "seed": 42,
            "overall_cost_mean": 1500.0, "overall_cost_p5_p95": [1450.0, 1550.0],
            "purchase_cost_mean": 900.0, "holding_cost_mean": 100.0, "lost_demand_cost_mean": 500.0,
            "lost_demand_units_mean": 100.0, "demand_units_mean": 2000.0, "refused_units_mean": 0.0,
            "fill_rate_mean": 0.90, "units_received_by_supplier": {"S1": 1000.0, "S2": 600.0},
            "fill_rate_by_product": {"P1": 0.85, "P2": 0.95},
            "fill_rate_by_warehouse": {"W1": 0.88, "W2": 0.92},
            "per_period_mean": _trace(replan_lost),
        },
    }
    return {
        "dataset": "demo", "size": {"products": 2, "suppliers": 2, "warehouses": 2, "routes": 4,
                                    "periods": H, "period_length_days": 1.0},
        "disruption_name": "Demo outage",
        "disruption_template": {"disruption_name": "Demo outage", "start_period": 3, "end_period": 5},
        "model_changes": {"world_parameters": ["offer_capacity[S2,P1] periods 3-5: 10 -> 0"],
                          "planner_parameters": ["supplier_capacity[S2] periods 3-5: 10 -> 0"]},
        "scenarios": scenarios,
        "comparison": {"lost_demand_units_avoided_vs_do_nothing": 100.0,
                       "overall_cost_change_vs_do_nothing": -500.0,
                       "overall_cost_change_vs_nominal": 500.0,
                       "fill_rate_change_vs_do_nothing": 0.10},
        "orders_first_run": {
            "nominal": {"S1|0": 10.0, "S2|0": 2.0, "S2|1": 3.0},
            "do_nothing": {"S1|0": 10.0, "S2|0": 2.0},
            "recovery": {"S1|0": 12.0, "S2|0": 0.0},
        },
    }


def test_changed_suppliers_from_model_changes():
    assert rv.changed_suppliers(sample_result()) == ["S2"]


def test_recovery_kpis_time_to_normal():
    kpi = rv.recovery_kpis(sample_result())
    assert kpi["threshold"] == pytest.approx(1.0)
    assert kpi["time_to_normal"]["recovery"] == 3
    assert kpi["time_to_normal"]["do_nothing"] == 8
    assert kpi["peak_lost"]["recovery"] == pytest.approx(10.0)
    assert kpi["lost_after_end"]["recovery"] == pytest.approx(32.0)


def test_cost_ranges_overlap():
    res = sample_result()
    assert not rv.cost_ranges_overlap(res)
    res["scenarios"]["recovery"]["overall_cost_p5_p95"] = [1950.0, 2050.0]
    assert rv.cost_ranges_overlap(res)


def test_fill_rate_frames_and_chart():
    frame = rv.fill_rate_frame(sample_result(), "product")
    assert len(frame) == 6 and set(frame["scenario"]) == set(rv.SCENARIO_ORDER)
    table = rv.fill_rate_table(sample_result(), "product")
    assert "Re-plan vs no re-plan (pts)" in table.columns
    row = table[table["Product"] == "P1"].iloc[0]
    assert row["Re-plan vs no re-plan (pts)"] == pytest.approx(15.0)
    rv.fill_rate_chart(frame, "Demand served by product").to_dict()

    houses = rv.fill_rate_frame(sample_result(), "warehouse")
    rv.fill_rate_chart(houses, "By customer").to_dict()


def test_flow_frame_splits_demand_and_builds_chart():
    frame = rv.flow_frame(sample_result(), "recovery")
    assert ((frame["Served"] + frame["Lost"]) - frame["Demand"]).abs().max() < 1e-9
    rv.flow_chart(frame, 3, 5, "day").to_dict()


def test_refused_frame_only_nonzero_scenarios_and_chart():
    frame = rv.refused_frame(sample_result())
    assert set(frame["scenario"]) == {"do_nothing"}
    assert frame["refused"].sum() == pytest.approx(35.0)
    rv.refused_chart(frame, 3, 5, "day").to_dict()
    assert rv.refused_frame({"scenarios": {k: {"per_period_mean": {"refused": [0.0] * H}}
                                           for k in rv.SCENARIO_ORDER}}).empty


def test_cost_frame_and_chart():
    frame = rv.cost_frame(sample_result())
    assert list(frame["scenario"]) == list(rv.SCENARIO_ORDER)
    assert frame.loc[frame.scenario == "recovery", "lo"].iloc[0] == pytest.approx(1450.0)
    rv.cost_chart(frame).to_dict()


def test_supplier_mix_shares_and_chart():
    frame, order, changed = rv.supplier_mix_frame(sample_result(), top=10)
    assert changed == ["S2"] and "S2 *" in order
    for scenario in rv.SCENARIO_ORDER:
        total = frame[frame.scenario == scenario]["share"].sum()
        assert total == pytest.approx(100.0)
    rv.supplier_mix_chart(frame, order).to_dict()


def test_supplier_mix_groups_small_suppliers():
    res = sample_result()
    res["scenarios"]["recovery"]["units_received_by_supplier"] = {f"S{i}": float(100 - i) for i in range(15)}
    frame, order, _ = rv.supplier_mix_frame(res, top=5)
    assert "Other suppliers" in order
    assert frame[frame.scenario == "recovery"]["share"].sum() == pytest.approx(100.0)


def test_orders_and_ordered_vs_received():
    frame = rv.orders_frame(sample_result(), "S2")
    recovery = frame[frame.scenario == "recovery"]
    assert recovery["units"].sum() == pytest.approx(0.0)
    nominal = frame[frame.scenario == "nominal"]
    assert nominal["units"].sum() == pytest.approx(5.0)
    rv.orders_chart(frame, 3, 5, "day").to_dict()

    table = rv.ordered_vs_received_frame(sample_result())
    assert {"Supplier", "Changed by disruption", "Received · Re-planned",
            "Ordered · Normal (run 1)"} <= set(table.columns)
    assert table.set_index("Supplier").loc["S2", "Changed by disruption"]
