"""Integration tests for all FastAPI endpoints and validation edge cases."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["dataset_records"] == 10000
    assert 0.0 < data["decision_threshold"] < 1.0


def test_dashboard_endpoint():
    resp = client.get("/api/dashboard")
    assert resp.status_code == 200
    data = resp.json()
    assert data["dataset_info"]["total_records"] == 10000
    assert data["dataset_info"]["normal_machines"] == 9661
    assert data["dataset_info"]["failed_machines"] == 339
    assert len(data["failure_by_type"]) == 3
    assert len(data["correlation_matrix"]["matrix"]) == 6


def test_single_prediction_normal_and_high_risk():
    normal_payload = {
        "type": "M",
        "air_temperature": 298.2,
        "process_temperature": 308.7,
        "rotational_speed": 1550,
        "torque": 38.0,
        "tool_wear": 25,
    }
    resp_norm = client.post("/api/predict", json=normal_payload)
    assert resp_norm.status_code == 200
    norm_data = resp_norm.json()
    assert norm_data["prediction"] == "Normal"
    assert norm_data["risk_level"] == "Low"
    assert len(norm_data["shap_contributions"]) == 6

    risk_payload = {
        "Type": "L",
        "Air temperature [K]": 303.5,
        "Process temperature [K]": 311.2,
        "Rotational speed [rpm]": 1290,
        "Torque [Nm]": 64.5,
        "Tool wear [min]": 215,
    }
    resp_risk = client.post("/api/predict", json=risk_payload)
    assert resp_risk.status_code == 200
    risk_data = resp_risk.json()
    assert risk_data["prediction"] == "Failure"
    assert risk_data["failure_probability"] >= risk_data["threshold_used"]
    assert risk_data["risk_level"] in {"High", "Critical"}
    assert len(risk_data["shap_contributions"]) == 6


def test_single_prediction_rejects_invalid_inputs():
    invalid_type = {
        "type": "X",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": 50,
    }
    assert client.post("/api/predict", json=invalid_type).status_code == 422

    invalid_torque = {
        "type": "L",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 750,
        "tool_wear": 50,
    }
    assert client.post("/api/predict", json=invalid_torque).status_code == 422

    negative_wear = {
        "type": "L",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": -5,
    }
    assert client.post("/api/predict", json=negative_wear).status_code == 422


def test_bulk_prediction_valid_and_invalid_csv():
    valid_csv = (
        "Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        "M,298.2,308.7,1550,38.0,25\n"
        "L,303.5,311.2,1290,64.5,215\n"
        "H,299.1,309.4,1480,45.2,110\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/predict/bulk",
        files={"file": ("sample.csv", valid_csv, "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid_rows_count"] == 3
    assert data["invalid_rows_count"] == 0
    assert data["normal_predictions"] + data["failure_predictions"] == 3
    assert data["failure_predictions"] >= 1

    # Missing required column -> 422
    bad_cols_csv = b"Type,Torque [Nm]\nL,40.0\n"
    assert (
        client.post(
            "/api/predict/bulk",
            files={"file": ("bad.csv", bad_cols_csv, "text/csv")},
        ).status_code
        == 422
    )

    # All invalid rows -> 422
    bad_vals_csv = (
        "Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        "Z,298.2,308.7,1550,999.0,-5\n"
    ).encode("utf-8")
    assert (
        client.post(
            "/api/predict/bulk",
            files={"file": ("bad_vals.csv", bad_vals_csv, "text/csv")},
        ).status_code
        == 422
    )


def test_model_performance_and_explainability_endpoints():
    perf_resp = client.get("/api/model-performance")
    assert perf_resp.status_code == 200
    perf = perf_resp.json()
    assert "plots" not in perf
    assert len(perf["model_comparison"]) == 9
    assert perf["test_metrics"]["accuracy"] > 0.90
    assert len(perf["roc_curve"]) > 10
    assert len(perf["pr_curve"]) > 10
    assert len(perf["threshold_sweep"]) > 20

    exp_resp = client.get("/api/explainability")
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert len(exp["global_importance"]) == 6
    assert len(exp["sample_cases"]) == 3
    assert len(exp["feature_guides"]) == 6
