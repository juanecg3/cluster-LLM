"""SLO and COP economic calculations (standard library only)."""

from typing import Any


def evaluate_slo(metrics: dict[str, Any], p95_limit_ms: float | None, p99_limit_ms: float | None) -> dict[str, Any]:
    """Compare measured latencies with user-supplied thresholds; None means unspecified."""
    checks = {}
    if p95_limit_ms is not None:
        checks["p95_ms"] = metrics["latency_ms"]["p95"] <= p95_limit_ms
    if p99_limit_ms is not None:
        checks["p99_ms"] = metrics["latency_ms"]["p99"] <= p99_limit_ms
    return {"configured_checks": checks, "status": "NOT CONFIGURED" if not checks else ("PASS" if all(checks.values()) else "FAIL")}


def calculate_tco_cop(
    *, capex_cop: float, useful_life_months: int, power_kwh_month: float,
    power_cost_cop_kwh: float, internet_cop_month: float,
    maintenance_cop_month: float, staffing_cop_month: float,
    other_cop_month: float, requests_month: float,
    cloud_cost_cop_month: float, cloud_cost_cop_request: float,
    local_variable_cop_request: float = 0,
) -> dict[str, float | str | None]:
    """Monthly TCO, cloud comparison, and monthly request-volume break-even."""
    numeric = [capex_cop, power_kwh_month, power_cost_cop_kwh, internet_cop_month,
               maintenance_cop_month, staffing_cop_month, other_cop_month,
               requests_month, cloud_cost_cop_month, cloud_cost_cop_request,
               local_variable_cop_request]
    if any(value < 0 for value in numeric) or useful_life_months <= 0:
        raise ValueError("All costs and volumes must be non-negative; useful life must be positive")
    depreciation = capex_cop / useful_life_months
    fixed = (depreciation + power_kwh_month * power_cost_cop_kwh + internet_cop_month
             + maintenance_cop_month + staffing_cop_month + other_cop_month)
    local_total = fixed + requests_month * local_variable_cop_request
    per_request_savings = cloud_cost_cop_request - local_variable_cop_request
    fixed_gap = fixed - cloud_cost_cop_month
    if fixed_gap <= 0:
        break_even = 0.0
        break_even_status = "LOCAL FIXED COST IS AT OR BELOW CLOUD FIXED COST"
    elif per_request_savings > 0:
        break_even = fixed_gap / per_request_savings
        break_even_status = "DEFINED"
    else:
        break_even = None
        break_even_status = "NO BREAK-EVEN: cloud variable price must exceed local variable cost"
    return {
        "depreciation_cop_month": depreciation,
        "fixed_local_tco_cop_month": fixed,
        "local_tco_cop_month": local_total,
        "cloud_cost_cop_month": cloud_cost_cop_month + requests_month * cloud_cost_cop_request,
        "net_saving_vs_cloud_cop_month": cloud_cost_cop_month + requests_month * cloud_cost_cop_request - local_total,
        "break_even_requests_month": break_even,
        "break_even_status": break_even_status,
    }
