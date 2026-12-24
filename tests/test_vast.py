"""Spending-guard logic only: no real network calls."""

import io
import json
import time
import urllib.error

import pytest

from lightmt.tools import vast

OFFER = {"id": 1, "gpu_name": "RTX 3090", "num_gpus": 1, "dph_total": 0.17,
         "storage_cost": 0.867, "inet_down_cost": 0.0156, "cpu_cores_effective": 16,
         "reliability2": 0.99, "disk_space": 200, "cuda_max_good": 13.0, "inet_down": 800}


def test_hourly_cost_adds_storage():
    # 40 GB at $0.867 per GB-month adds about $0.048 per hour
    assert vast.hourly_cost(OFFER, 40) == pytest.approx(0.17 + 40 * 0.867 / 730)


def test_estimate_adds_traffic_both_ways():
    offer = {**OFFER, "inet_up_cost": 0.02}
    est = vast.estimate_cost(offer, hours=10, disk_gb=40)
    assert est == pytest.approx(vast.hourly_cost(offer, 40) * 10 + vast.DOWNLOAD_GB * 0.0156
                                + vast.UPLOAD_GB * 0.02)


def test_missing_fields_are_errors_not_zero_or_empty(monkeypatch):
    monkeypatch.setattr(vast, "request", lambda *a, **k: {})
    with pytest.raises(vast.VastError):
        vast.get_credit()
    with pytest.raises(vast.VastError):
        vast.list_instances()


def test_budget_guard():
    assert vast.budget_problems(3.0, budget=5.0, credit=29.4, reserve=5.0) == []
    over_budget = vast.budget_problems(6.0, budget=5.0, credit=29.4, reserve=5.0)
    assert len(over_budget) == 1 and "run budget" in over_budget[0]
    eats_reserve = vast.budget_problems(26.0, budget=30.0, credit=29.4, reserve=5.0)
    assert len(eats_reserve) == 1 and "credit" in eats_reserve[0]


def test_offer_filter_rechecks_every_field():
    f = vast.OfferFilter()
    assert vast.offer_passes(OFFER, f)
    for key, bad in [("gpu_name", "RTX 4090"), ("num_gpus", 2), ("dph_total", 0.34),
                     ("disk_space", 20), ("cpu_cores_effective", 4), ("reliability2", 0.9),
                     ("cuda_max_good", 12.2), ("inet_down", 50)]:
        assert not vast.offer_passes({**OFFER, key: bad}, f), key


def test_accrued_cost():
    inst = {"start_date": 1000.0, "dph_total": 0.36}
    assert vast.accrued_cost(inst, now=1000.0 + 3600 * 2) == pytest.approx(0.72)
    assert vast.accrued_cost({"dph_total": 0.36}, now=5000.0) == 0.0


def test_deprecated_endpoint_falls_back_to_v1(monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", "test")
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req.full_url)
        if "/v0/" in req.full_url:
            body = io.BytesIO(b'{"error":"deprecated_endpoint"}')
            raise urllib.error.HTTPError(req.full_url, 410, "Gone", None, body)
        return io.BytesIO(json.dumps({"instances": []}).encode())

    monkeypatch.setattr(vast.urllib.request, "urlopen", fake_urlopen)
    assert vast.list_instances() == []
    assert seen == ["https://console.vast.ai/api/v0/instances/",
                    "https://console.vast.ai/api/v1/instances/"]


def test_create_is_a_dry_run_without_yes(monkeypatch, capsys):
    monkeypatch.setattr(vast, "get_offer", lambda i, gpu: OFFER)
    monkeypatch.setattr(vast, "get_credit", lambda: 29.4)

    def must_not_rent(*a, **k):
        raise AssertionError("rented without --yes")

    monkeypatch.setattr(vast, "create_instance", must_not_rent)
    vast.main(["create", "1", "--image", "img", "--hours", "5", "--budget", "2"])
    assert "dry run only" in capsys.readouterr().out


def test_create_refuses_over_budget(monkeypatch):
    monkeypatch.setattr(vast, "get_offer", lambda i, gpu: OFFER)
    monkeypatch.setattr(vast, "get_credit", lambda: 29.4)
    with pytest.raises(SystemExit) as exc:
        vast.main(["create", "1", "--image", "img", "--hours", "20", "--budget", "2", "--yes"])
    assert exc.value.code == 2


def test_destroy_needs_yes(monkeypatch, capsys):
    def must_not_destroy(i):
        raise AssertionError("destroyed without --yes")

    monkeypatch.setattr(vast, "destroy_instance", must_not_destroy)
    vast.main(["destroy", "42"])
    assert "add --yes" in capsys.readouterr().out


def test_watch_destroys_at_the_deadline_even_when_credit_lookup_fails(monkeypatch):
    destroyed = []
    monkeypatch.setattr(vast, "list_instances", lambda: [] if destroyed else
                        [{"id": 42, "start_date": time.time() - 10 * 3600}])
    monkeypatch.setattr(vast, "destroy_instance", destroyed.append)

    def no_credit():
        raise vast.VastError("no credit field")

    monkeypatch.setattr(vast, "get_credit", no_credit)
    sleeps = []

    def sleep(seconds):  # fail instead of looping forever if the deadline is never acted on
        sleeps.append(seconds)
        assert len(sleeps) < 10, "watchdog kept looping without destroying"

    monkeypatch.setattr(vast.time, "sleep", sleep)
    vast.main(["watch", "42", "--hours", "1"])
    assert destroyed == [42]
