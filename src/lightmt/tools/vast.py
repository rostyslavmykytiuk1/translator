"""vast.ai helper with spending guards.

  balance   remaining credit
  offers    single-GPU offers, cheapest total cost per hour first
  create    rent an offer: refuses over budget, rents only with --yes, then starts a watchdog
  list      your instances and what each has cost so far
  destroy   destroy an instance (only with --yes)
  watch     destroy an instance at its deadline, or when credit drops below the reserve

The API key comes from the VAST_API_KEY environment variable and is never stored.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

API = "https://console.vast.ai/api"
HOURS_PER_MONTH = 730.0
DOWNLOAD_GB = 10.0  # assumed traffic into the instance: dataset, packages
UPLOAD_GB = 10.0  # assumed traffic out of it: checkpoints, samples, bundle


class VastError(RuntimeError):
    pass


def request(method: str, path: str, params: dict | None = None, body: dict | None = None,
            version: str = "v0") -> dict:
    key = os.environ.get("VAST_API_KEY", "").strip()
    if not key:
        raise VastError("set the VAST_API_KEY environment variable first")
    url = f"{API}/{version}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:300]
        if err.code == 410 and version == "v0" and "deprecated" in detail:
            return request(method, path, params, body, version="v1")
        raise VastError(f"{method} {path}: HTTP {err.code} {detail}") from err
    except urllib.error.URLError as err:
        raise VastError(f"{method} {path}: {err.reason}") from err
    except (OSError, http.client.HTTPException) as err:  # dropped connections, timeouts
        raise VastError(f"{method} {path}: {err!r}") from err
    try:
        return json.loads(raw) if raw else {}
    except ValueError as err:
        raise VastError(f"{method} {path}: response is not JSON") from err


# ------------------------------------------------------------ cost logic


@dataclass
class OfferFilter:
    gpu_name: str = "RTX 3090"
    max_dph: float = 0.35  # total $ per hour, storage included
    disk_gb: float = 40
    limit: int = 10
    min_cpu_cores: float = 8
    min_reliability: float = 0.98
    min_cuda: float = 12.6  # the cu126 PyTorch build needs a driver for CUDA 12.6
    min_inet_down_mbps: float = 200


def hourly_cost(offer: dict, disk_gb: float) -> float:
    """Listed hourly price plus disk storage, which some hosts charge heavily."""
    storage = disk_gb * (offer.get("storage_cost") or 0.0) / HOURS_PER_MONTH
    return (offer.get("dph_total") or 0.0) + storage


def estimate_cost(offer: dict, hours: float, disk_gb: float) -> float:
    """Upper bound for one rental: hourly cost over its length, plus traffic both ways."""
    return (hourly_cost(offer, disk_gb) * hours
            + DOWNLOAD_GB * (offer.get("inet_down_cost") or 0.0)
            + UPLOAD_GB * (offer.get("inet_up_cost") or 0.0))


def budget_problems(estimate: float, budget: float, credit: float, reserve: float) -> list[str]:
    problems = []
    if estimate > budget:
        problems.append(f"estimate ${estimate:.2f} exceeds the run budget ${budget:.2f}")
    if estimate > credit - reserve:
        problems.append(
            f"estimate ${estimate:.2f} would leave less than ${reserve:.2f} of ${credit:.2f} credit"
        )
    return problems


def build_offer_query(f: OfferFilter) -> dict:
    return {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": 1},
        "gpu_name": {"eq": f.gpu_name},
        "dph_total": {"lte": f.max_dph},
        "disk_space": {"gte": f.disk_gb},
        "type": "on-demand",
        "order": [["dph_total", "asc"]],
        "limit": 200,
    }


def offer_passes(o: dict, f: OfferFilter) -> bool:
    return (
        o.get("gpu_name") == f.gpu_name
        and o.get("num_gpus", 1) == 1
        and hourly_cost(o, f.disk_gb) <= f.max_dph
        and (o.get("disk_space") or 0) >= f.disk_gb
        and (o.get("cpu_cores_effective") or 0) >= f.min_cpu_cores
        and (o.get("reliability2") or 0) >= f.min_reliability
        and (o.get("cuda_max_good") or 0) >= f.min_cuda
        and (o.get("inet_down") or 0) >= f.min_inet_down_mbps
    )


def accrued_cost(instance: dict, now: float) -> float:
    start = instance.get("start_date")
    if not start:
        return 0.0
    return (instance.get("dph_total") or 0.0) * max(0.0, now - float(start)) / 3600.0


# ----------------------------------------------------------- API calls


def get_credit() -> float:
    data = request("GET", "/users/current/")
    if "credit" not in data:  # never read a missing value as zero credit
        raise VastError("account response has no credit field")
    return float(data["credit"])


def search_offers(f: OfferFilter) -> list[dict]:
    data = request("GET", "/bundles/", params={"q": json.dumps(build_offer_query(f))})
    offers = [o for o in data.get("offers", []) if offer_passes(o, f)]
    offers.sort(key=lambda o: hourly_cost(o, f.disk_gb))
    return offers[: f.limit]


def get_offer(offer_id: int, gpu_name: str) -> dict:
    # The API ignores a filter on the offer id, so search the GPU's listings instead.
    q = build_offer_query(OfferFilter(gpu_name=gpu_name, max_dph=10.0, disk_gb=0))
    for o in request("GET", "/bundles/", params={"q": json.dumps(q)}).get("offers", []):
        if int(o.get("id", -1)) == offer_id:
            return o
    raise VastError(f"offer {offer_id} is no longer available")


def create_instance(offer_id: int, image: str, disk_gb: float) -> int:
    body = {"client_id": "me", "image": image, "disk": disk_gb, "label": "lightmt",
            "runtype": "ssh_direc ssh_proxy"}
    data = request("PUT", f"/asks/{offer_id}/", body=body)
    if not data.get("success") or "new_contract" not in data:
        raise VastError(f"create failed: {data}")
    return int(data["new_contract"])


def list_instances() -> list[dict]:
    data = request("GET", "/instances/")
    if not isinstance(data.get("instances"), list):  # an error is not "no instances"
        raise VastError("instance list response has no instances field")
    return data["instances"]


def destroy_instance(instance_id: int) -> None:
    data = request("DELETE", f"/instances/{instance_id}/")
    if data and data.get("success") is False:
        raise VastError(f"destroy {instance_id} failed: {data}")


# ------------------------------------------------------------ commands


def cmd_balance(args) -> None:
    print(f"credit: ${get_credit():.2f}")


def cmd_offers(args) -> None:
    f = OfferFilter(gpu_name=args.gpu, max_dph=args.max_dph, disk_gb=args.disk, limit=args.limit)
    offers = search_offers(f)
    if not offers:
        print("no offers match the filters")
        return
    print(f"total $/h includes {f.disk_gb:g} GB of disk storage")
    print(f"{'offer':>10} {'total':>6} {'gpu':>6} {'cpu':>4} {'ram':>4} {'down':>6} "
          f"{'rel':>5} {'cuda':>5}  location")
    for o in offers:
        print(f"{o['id']:>10} {hourly_cost(o, f.disk_gb):>6.3f} {o.get('dph_total', 0):>6.3f} "
              f"{o.get('cpu_cores_effective', 0):>4.0f} {(o.get('cpu_ram') or 0) / 1024:>4.0f} "
              f"{o.get('inet_down', 0):>6.0f} {o.get('reliability2', 0):>5.3f} "
              f"{o.get('cuda_max_good', 0):>5.1f}  {o.get('geolocation', '')}")


def cmd_create(args) -> None:
    offer = get_offer(args.offer_id, args.gpu)
    credit = get_credit()
    est = estimate_cost(offer, args.hours, args.disk)
    print(f"offer {args.offer_id}: {offer.get('gpu_name')} at "
          f"${hourly_cost(offer, args.disk):.3f}/h with {args.disk:g} GB disk, {args.hours:g} h "
          f"-> estimate ${est:.2f} (budget ${args.budget:.2f}, credit ${credit:.2f})")
    problems = budget_problems(est, args.budget, credit, args.reserve)
    if problems:
        for p in problems:
            print(f"refused: {p}")
        sys.exit(2)
    if not args.yes:
        print("dry run only: add --yes to rent")
        return
    instance_id = create_instance(args.offer_id, args.image, args.disk)
    print(f"created instance {instance_id}")
    log = Path(f"runs/vast_watch_{instance_id}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        subprocess.Popen(
            [sys.executable, "-m", "lightmt.tools.vast", "watch", str(instance_id),
             "--hours", str(args.hours), "--reserve", str(args.reserve)],
            stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
        )
    print(f"watchdog started: destroys it after {args.hours:g} h; log in {log}")


def cmd_list(args) -> None:
    now = time.time()
    instances = list_instances()
    if not instances:
        print("no instances")
    for i in instances:
        up = max(0.0, now - float(i.get("start_date") or now)) / 3600
        print(f"{i['id']:>10} {i.get('actual_status') or '?':<10} {i.get('gpu_name', '?'):<10} "
              f"${i.get('dph_total', 0):.3f}/h, up {up:.2f} h, about "
              f"${accrued_cost(i, now):.2f} so far, ssh -p {i.get('ssh_port')} "
              f"root@{i.get('ssh_host')}")


def cmd_destroy(args) -> None:
    if not args.yes:
        print(f"would destroy instance {args.instance_id}: add --yes to do it")
        return
    destroy_instance(args.instance_id)
    print(f"destroyed instance {args.instance_id}")


def cmd_watch(args) -> None:
    """Runs until the instance is confirmed gone; any error only delays the next check."""
    started = time.time()
    destroying = False
    while True:
        try:
            match = [i for i in list_instances() if int(i["id"]) == args.instance_id]
            if not match:
                print(f"{time.ctime()} instance {args.instance_id} is gone; exiting", flush=True)
                return
            if destroying:  # destroy was sent but the instance is still listed: send again
                destroy_instance(args.instance_id)
                time.sleep(60)
                continue
            deadline = float(match[0].get("start_date") or started) + args.hours * 3600
            reason = None
            if time.time() >= deadline:  # checked first: a failing credit lookup must not stop it
                reason = f"deadline of {args.hours:g} h reached"
            else:
                credit = get_credit()
                print(f"{time.ctime()} status={match[0].get('actual_status')} credit=${credit:.2f} "
                      f"left={(deadline - time.time()) / 3600:.2f} h", flush=True)
                if credit < args.reserve:
                    reason = f"credit ${credit:.2f} below reserve ${args.reserve:.2f}"
            if reason:
                destroying = True
                destroy_instance(args.instance_id)
                print(f"{time.ctime()} destroy sent: {reason}; waiting until it is gone",
                      flush=True)
        except Exception as err:  # noqa: BLE001 - the watchdog must never die
            print(f"{time.ctime()} error, retrying in 60 s: {err!r}", flush=True)
        time.sleep(60)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lightmt.tools.vast", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = OfferFilter()

    sub.add_parser("balance").set_defaults(func=cmd_balance)

    s = sub.add_parser("offers")
    s.add_argument("--gpu", default=d.gpu_name)
    s.add_argument("--max-dph", type=float, default=d.max_dph)
    s.add_argument("--disk", type=float, default=d.disk_gb)
    s.add_argument("--limit", type=int, default=d.limit)
    s.set_defaults(func=cmd_offers)

    s = sub.add_parser("create")
    s.add_argument("offer_id", type=int)
    s.add_argument("--gpu", default=d.gpu_name)
    s.add_argument("--image", required=True)
    s.add_argument("--hours", type=float, required=True, help="the watchdog destroys after this")
    s.add_argument("--budget", type=float, required=True, help="refuse if the estimate is higher")
    s.add_argument("--disk", type=float, default=d.disk_gb)
    s.add_argument("--reserve", type=float, default=5.0, help="credit that must stay untouched")
    s.add_argument("--yes", action="store_true", help="actually rent; otherwise a dry run")
    s.set_defaults(func=cmd_create)

    sub.add_parser("list").set_defaults(func=cmd_list)

    s = sub.add_parser("destroy")
    s.add_argument("instance_id", type=int)
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_destroy)

    s = sub.add_parser("watch")
    s.add_argument("instance_id", type=int)
    s.add_argument("--hours", type=float, required=True)
    s.add_argument("--reserve", type=float, default=5.0)
    s.set_defaults(func=cmd_watch)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except VastError as err:
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
