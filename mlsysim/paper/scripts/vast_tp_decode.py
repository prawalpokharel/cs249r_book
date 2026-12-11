"""Run measure_tp_decode.py on Vast.ai: one instance per (device, model, repeat), all on one machine.

The measurement is the one ``runpod_tp_decode.py`` makes on a RunPod pod. An instance
gets the same image and files, builds the same environment, downloads and checks the
same weights and starts the same runner, through that script's ``pod-run`` command.
Only the cloud differs. Vast.ai rents machines that hosts list, so every run of a GPU
type goes to one machine, named by its Vast.ai machine id (``--machine-id``). Each run
gets a new instance on that machine: a new container with its own disk, deleted after
the run. This launcher needs the standard library, ``ssh``, a Vast.ai API key
(``VAST_API_KEY``, or else the file ``~/.vast-api-key`` or the one
``VAST_API_KEY_FILE`` names) and an SSH key pair (``--ssh-key``, with the ``.pub`` file
next to it). The public key is added to each instance. The account's keys are not
changed.

    python paper/scripts/vast_tp_decode.py plan --machine-id 160176 --devices H100
    python paper/scripts/vast_tp_decode.py run --spend --rehearse --machine-id M --devices H100 --workloads llama31_8b
    python paper/scripts/vast_tp_decode.py run --spend --pilot --machine-id 160176 --devices H100
    python paper/scripts/vast_tp_decode.py run --spend --machine-id 160176 --devices H100
    python paper/scripts/vast_tp_decode.py sweep                    # instances this launcher left behind
    python paper/scripts/vast_tp_decode.py collect INSTANCE RUN     # a finished run, after a lost connection

Nothing is created without ``--spend``. Instances run one after another, primary cell
first, with the run names, orders and placements of ``runpod_tp_decode.py``. The
launcher stops at the first instance it cannot get and at the first run that does not
finish cleanly. Before each instance it checks that the account's credit covers the
instance's whole time limit and the data it downloads.

An instance is stopped the way a pod is. The launcher deletes it once the run's files
are local, after ``--max-minutes``, and when it is interrupted. A guard on the
instance deletes it a few minutes after that limit, or half an hour after the run
finished when nobody came for its files. The guard uses the key Vast.ai gives each
instance (``CONTAINER_API_KEY``). When deleting is refused, it stops the instance,
which ends the GPU charge, and ``sweep --delete`` deletes it later. Runs, logs and raw
traces go where ``runpod_tp_decode.py`` puts them. The launcher's record of an
instance is ``<run>.vast.json`` next to the run folder.

``--rehearse`` checks the path on a one-GPU instance, so ``--machine-id`` then names a
machine with a one-GPU offer. It shows the image, SSH, the environment, the download,
a short vLLM generation, the energy counter and the instance deleting itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import sys
import urllib.parse
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpod_tp_decode as pods  # noqa: E402  (the pod-side run, the job list and the copy are shared)

API = "https://console.vast.ai"
REMOTE, WORK, PREFIX, IMAGE = pods.REMOTE, pods.WORK, pods.PREFIX, pods.IMAGE
# Direct SSH to the machine's published port, with Vast.ai's SSH proxy when no port is published.
RUNTYPE = "ssh_direc ssh_proxy"
# More than the image, the environment and the largest model's weights, for the download charge.
TRANSFER_GB = 200
GONE = "GONE"
GUARD_STARTED = "tp-decode-guard-started"
# The image keeps uv in /usr/local/bin. An SSH session's PATH may lack it.
EXTRA_PATH = "/usr/local/bin:/root/.local/bin"
OFFER_FIELDS = ("id", "machine_id", "host_id", "num_gpus", "gpu_name", "dph_total", "storage_total_cost",
                "inet_down_cost", "inet_up_cost", "inet_down", "inet_up", "driver_version", "cuda_max_good",
                "cpu_name", "cpu_cores_effective", "cpu_ram", "disk_space", "geolocation", "reliability2",
                "verification", "static_ip", "direct_port_count")
INSTANCE_FIELDS = ("id", "machine_id", "host_id", "num_gpus", "gpu_name", "dph_total", "driver_version",
                   "cuda_max_good", "cpu_name", "cpu_cores_effective", "cpu_ram", "disk_space", "geolocation",
                   "public_ipaddr", "image_uuid", "actual_status", "status_msg", "start_date")
say, _utc, PodError = pods.say, pods._utc, pods.PodError


class Api(pods.Api):
    """Vast.ai's REST API (https://docs.vast.ai/api-reference). Returns (HTTP status, decoded body)."""

    def __init__(self, key: str, base: str = ""):
        super().__init__(key, base or API)


def key_file() -> Path:
    return Path(os.environ.get("VAST_API_KEY_FILE", "~/.vast-api-key")).expanduser()


def api_key() -> str:
    """The key from VAST_API_KEY, or else from the key file. It is never printed."""
    key = os.environ.get("VAST_API_KEY", "").strip()
    if not key:
        try:
            key = key_file().read_text().strip()
        except OSError:
            key = ""
    if not key:
        raise SystemExit(f"no Vast.ai API key: set VAST_API_KEY or save the key in {key_file()}")
    return key


# --------------------------------------------------------------------------- Vast.ai API


def offer(api, machine_id: int, count: int, disk_gb: int) -> dict | None:
    """The machine's on-demand offer of ``count`` GPUs, priced with ``disk_gb`` of disk.

    {} when the machine has no such offer now, None when Vast.ai could not be asked.
    """
    query = {"machine_id": {"eq": machine_id}, "num_gpus": {"eq": count}, "rentable": {"eq": True},
             "rented": {"eq": False}, "type": "on-demand", "allocated_storage": disk_gb, "limit": 20}
    status, answer = pods.ask(api, "POST", "/api/v0/bundles/", query)
    if status != 200 or not isinstance(answer, dict):
        return None
    found = [o for o in answer.get("offers") or [] if o.get("machine_id") == machine_id and o.get("num_gpus") == count]
    return found[0] if found else {}


def instance(api, instance_id: int) -> tuple[str | None, dict]:
    """(state, row) of an instance: its actual_status, GONE once it is deleted, None when Vast.ai could not be asked."""
    status, answer = pods.ask(api, "GET", f"/api/v0/instances/{instance_id}/?owner=me")
    if status == 404:
        return GONE, {}
    if status != 200 or not isinstance(answer, dict):
        return None, {}
    row = answer.get("instances")
    if not row:
        return GONE, {}
    return str(row.get("actual_status") or "unknown"), row


def destroy(api, instance_id: int, tries: int = 20) -> bool:
    """Delete an instance and confirm it is gone, trying for about five minutes. False means it may still run."""
    for attempt in range(tries):
        status, _answer = pods.ask(api, "DELETE", f"/api/v0/instances/{instance_id}/", {})
        state, _row = instance(api, instance_id)
        if state == GONE:
            return True
        if attempt + 1 < tries:
            say(f"deleting instance {instance_id}: Vast.ai answered {status} and the instance is {state}. "
                "Trying again.")
            sleep(15)
    return False


def instances_labelled(api, label: str) -> list[int] | None:
    """Ids of the instances with this label, or None when Vast.ai could not be asked.

    For a create request whose answer never arrived, because the instance may exist all the same.
    """
    found = None
    for _ in range(6):  # for a minute, because Vast.ai may list a new instance a little after it made it
        rows = list_instances(api)
        if rows is not None:
            found = [row["id"] for row in rows if row.get("label") == label and row.get("id")]
            if found:
                break
        sleep(10)
    return found


def list_instances(api) -> list[dict] | None:
    """Every instance of the account, page by page, or None when Vast.ai could not be asked."""
    rows, token = [], None
    for _ in range(40):
        query = {"limit": "100", **({"after_token": token} if token else {})}
        status, answer = pods.ask(api, "GET", "/api/v1/instances/?" + urllib.parse.urlencode(query))
        if status != 200 or not isinstance(answer, dict):
            return None
        rows += answer.get("instances") or []
        token = answer.get("next_token")
        if not token:
            break
    return rows


def instance_body(name: str, disk_gb: int) -> dict:
    """The create request: the pod's image, SSH, and a local disk for the environment and the weights."""
    return {"client_id": "me", "image": IMAGE, "disk": disk_gb, "label": PREFIX + name, "runtype": RUNTYPE,
            "env": {}}


def create(api, offer_id: int, body: dict) -> int:
    """Rent the offer and return the new instance's id. Raises PodError otherwise.

    ``refused`` on the error is True for a clear no. Without it the instance may exist,
    and the caller looks for it by label.
    """
    status, answer = pods.ask(api, "PUT", f"/api/v0/asks/{offer_id}/", body)
    if status == 200 and isinstance(answer, dict) and answer.get("success") and answer.get("new_contract"):
        return int(answer["new_contract"])
    error = PodError(f"Vast.ai did not create the instance ({status}): {json.dumps(answer)[:400]}" if status
                     else f"no answer from Vast.ai when creating the instance ({answer})")
    error.refused = 400 <= status < 500 or (status == 200 and isinstance(answer, dict)
                                            and answer.get("success") is False)
    raise error


def attach_key(api, instance_id: int, public_key: str) -> bool:
    status, answer = pods.ask(api, "POST", f"/api/v0/instances/{instance_id}/ssh/", {"ssh_key": public_key})
    return status == 200 and not (isinstance(answer, dict) and answer.get("success") is False)


def ssh_target(row: dict, key: str) -> dict | None:
    """The instance's SSH address: its machine's published port 22, or else Vast.ai's SSH proxy."""
    ports = row.get("ports") if isinstance(row.get("ports"), dict) else {}
    mapped = ((ports.get("22/tcp") or [{}])[0] or {}).get("HostPort")
    if mapped and row.get("public_ipaddr"):
        return {"host": str(row["public_ipaddr"]).strip(), "port": int(mapped), "user": "root", "key": key,
                "via": "direct"}
    if row.get("ssh_host") and row.get("ssh_port"):
        return {"host": row["ssh_host"], "port": int(row["ssh_port"]), "user": "root", "key": key, "via": "proxy"}
    return None


def wait_for_ssh(api, instance_id: int, key: str, public_key: str, minutes: float) -> tuple[dict, dict]:
    """Add the public key, then poll until the instance answers a command over SSH. Returns (target, row)."""
    deadline, refused, attached, gone, shown = monotonic() + minutes * 60, 0, False, 0, ""
    while monotonic() < deadline:
        state, row = instance(api, instance_id)
        gone = gone + 1 if state == GONE else 0
        if gone >= 3 or state == "exited":
            raise PodError(f"instance {instance_id} stopped before SSH was up ({row.get('status_msg') or state})")
        message = str(row.get("status_msg") or "").strip()
        if message and message != shown:
            say(f"  instance {instance_id} is {state}: {message[-160:]}")
            shown = message
        if state not in (None, GONE) and not attached:
            attached = attach_key(api, instance_id, public_key)
        target = ssh_target(row, key) if state == "running" and attached else None
        if target:
            result = pods.ssh(target, "true", timeout=40)
            if result.returncode == 0:
                return target, row
            refused = refused + 1 if b"Permission denied" in result.stderr else 0
            if refused >= 6:  # a minute of refusals: sshd is up and does not accept this key
                raise PodError("the instance refused the SSH key")
        sleep(10)
    raise PodError(f"instance {instance_id} did not answer SSH within {minutes:g} minutes")


def credit(api) -> float | None:
    status, user = pods.ask(api, "GET", "/api/v0/users/current")
    if status == 200 and isinstance(user, dict) and isinstance(user.get("credit"), (int, float)):
        return float(user["credit"])
    return None


def instance_cost(found: dict, minutes: float) -> float:
    """What one instance costs at most: its hourly price for the whole time limit, plus the download charge."""
    return float(found["dph_total"]) * minutes / 60 + float(found.get("inet_down_cost") or 0) * TRANSFER_GB


def funds_problem(api, found: dict, minutes: float) -> str:
    """Why an instance must not be created for lack of credit, or "" when the credit covers it."""
    have = credit(api)
    if have is None:
        return "the account's credit could not be read"
    need = instance_cost(found, minutes)
    if have < need:
        return (f"the credit of ${have:.2f} does not cover this instance's {minutes:g}-minute limit and "
                f"downloads (${need:.2f}). Add credit or lower --max-minutes.")
    return ""


# --------------------------------------------------------------------------- the instance


def guard_command(name: str, minutes: float, idle_minutes: float) -> str:
    """The shell line that starts the guard detached from the SSH session and prints GUARD_STARTED once it runs."""
    argv = ["python3", f"{REMOTE}/{Path(__file__).name}", "pod-guard", "--minutes", f"{minutes:g}",
            "--idle-minutes", f"{idle_minutes:g}", "--marker", f"{WORK}/results/{name}.exit_code",
            "--pid-file", f"{WORK}/guard.pid"]
    work, log, pid = (shlex.quote(path) for path in (WORK, f"{WORK}/guard.log", f"{WORK}/guard.pid"))
    return (f"mkdir -p {work} || exit 1; rm -f {pid}; "
            f"nohup {shlex.join(argv)} >> {log} 2>&1 < /dev/null & "
            f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do test -s {pid} && break; sleep 1; done; "
            f"{pods._alive(pid)} && echo {GUARD_STARTED}")


def start_guard(target: dict, name: str, minutes: float, idle_minutes: float) -> None:
    result = pods.ssh(target, guard_command(name, minutes, idle_minutes), timeout=90)
    if result.returncode or GUARD_STARTED.encode() not in result.stdout:
        raise PodError("could not start the guard on the instance: "
                       + (result.stderr.decode("utf-8", "replace")[-300:] or "it ended at once"))


def start_run(target: dict, job: tuple, plan_name: str, smoke: bool) -> None:
    """Start ``runpod_tp_decode.py pod-run`` with no guard of its own, since this launcher's guard already runs."""
    command = f"export PATH={EXTRA_PATH}:\"$PATH\"; " + pods.start_command(job, plan_name, 0, 0, smoke)
    result = pods.ssh(target, command, timeout=90)
    if result.returncode or pods.STARTED.encode() not in result.stdout:
        raise PodError("could not start the run on the instance: "
                       + (result.stderr.decode("utf-8", "replace")[-300:] or "it ended at once"))


def wait_done(api, instance_id: int, target: dict, name: str, minutes: float) -> tuple[int | None, str]:
    """(exit code, "") once the run has written its code, or (None, why) when it will not or did not in time."""
    poll = pods.poll_command(name)
    deadline, misses, shown = monotonic() + minutes * 60, 0, None
    while True:
        result = pods.ssh(target, poll, timeout=60)
        text = result.stdout.decode("utf-8", "replace")
        tag = re.search(r"^tp-decode-(exit=(-?\d+)|alive|dead)[ \t]*$", text, re.M) if result.returncode == 0 else None
        if tag and tag.group(2):
            return int(tag.group(2)), ""
        if tag and tag.group(1) == "dead":
            return None, "the run on the instance ended without an exit code"
        if tag:
            misses, line = 0, text[tag.end():].strip()
            if line and line != shown:
                say(f"  {name}: {line[-160:]}")
                shown = line
        else:
            misses += 1
            if misses % 10 == 0 and instance(api, instance_id)[0] in (GONE, "exited"):
                return None, "the instance is gone"
        if monotonic() >= deadline:
            return None, f"the run was not finished after {minutes:g} minutes"
        sleep(pods.POLL_SECONDS)


# --------------------------------------------------------------------------- jobs


def run_job(api, args, plan_name: str, plan: dict, job: tuple, runs_root: Path, files: dict[str, bytes],
            public_key: str, state: dict) -> dict:
    """Run one instance from creation to deletion and return its record, which is also written next to the run.

    Raises PodError only if no create request was sent. ``state`` is what ``clean_up``
    needs, kept by the caller so that it can finish a cleanup a signal cut short.
    """
    device, _workload, _order, _placement, name = job
    count = 1 if args.rehearse else plan["devices"][device]["gpus"]
    waited = 0
    while True:
        found = offer(api, args.machine_id, count, args.disk_gb)
        if found:
            break
        if waited >= args.wait_minutes:
            raise PodError(f"machine {args.machine_id} has no on-demand offer of {count} GPU(s)"
                           + (" (Vast.ai could not be asked)" if found is None else ""))
        say(f"{name}: waiting for machine {args.machine_id} ({waited} of {args.wait_minutes} minutes)")
        sleep(120)
        waited += 2
    short = funds_problem(api, found, args.boot_minutes + args.max_minutes + args.fetch_minutes)
    if short:
        raise PodError(short)
    body = instance_body(name, args.disk_gb)
    raw_dir = pods.DATA / "raw" / name
    record = {"run": name, "platform": "Vast.ai", "instance_id": None, "machine_id": args.machine_id,
              "offer": {key: found.get(key) for key in OFFER_FIELDS}, "request": body,
              "files_sha256": {file_name: hashlib.sha256(data).hexdigest() for file_name, data in files.items()},
              "create_sent_utc": _utc(), "exit_code": None}
    # "answer" is "none" until Vast.ai answers the create request, because the instance may exist all the same.
    state.update({"record": record, "path": runs_root / f"{name}.vast.json", "instance_id": None, "answer": "none",
                  "keep": False, "cleaned": False})
    try:
        try:
            instance_id = create(api, found["id"], body)
        except PodError as exc:
            state["answer"] = "refused" if exc.refused else "none"
            raise
        state.update({"instance_id": instance_id, "answer": "created"})
        record.update({"instance_id": instance_id, "created_utc": _utc()})
        say(f"{name}: instance {instance_id} created on machine {args.machine_id}")
        target, row = wait_for_ssh(api, instance_id, args.ssh_key, public_key, args.boot_minutes)
        record.update({"ssh_ready_utc": _utc(), "ssh": target["via"],
                       "instance": {key: row.get(key) for key in INSTANCE_FIELDS}})
        say(f"{name}: SSH is up ({target['via']}) in {row.get('geolocation')} at ${row.get('dph_total')} per hour")
        if row.get("machine_id") != args.machine_id:
            raise PodError(f"the instance is on machine {row.get('machine_id')}, and machine {args.machine_id} "
                           "was asked for")
        pods.upload(target, files, REMOTE)
        try:
            start_guard(target, name, args.max_minutes + args.fetch_minutes + pods.GUARD_MARGIN_MINUTES,
                        args.fetch_minutes + pods.IDLE_MARGIN_MINUTES)
            start_run(target, job, plan_name, args.rehearse)
        except PodError:  # keep the instance's log, which has the reason
            record["fetched"] = pods.fetch(target, name, raw_dir / "partial", raw_dir, 2, required=False)
            raise
        record["started_utc"] = _utc()
        code, why = wait_done(api, instance_id, target, name, args.max_minutes)
        record.update({"finished_utc": _utc(), "exit_code": code})
        if code is None:  # keep the log and whatever the run wrote, for the reason
            record["error"] = why
            say(f"{name}: {why}")
            record["fetched"] = pods.fetch(target, name, raw_dir / "partial", raw_dir, min(args.fetch_minutes, 3),
                                           required=False)
        else:
            state["keep"] = code == 0 and not args.rehearse  # a clean run's only copy is on the instance until fetched
            record["fetched"] = pods.fetch(target, name, runs_root / name, raw_dir, args.fetch_minutes)
            state["keep"] = False
        side = raw_dir / "pod-side.json"
        record["pod_side"] = json.loads(side.read_text()) if side.exists() else None
        if code is not None and args.rehearse:
            record["self_delete"] = rehearse_self_delete(api, instance_id, target)
    except PodError as exc:
        record["error"] = str(exc)
        say(f"{name}: {exc}")
    except BaseException:  # Ctrl-C, SIGTERM, a closed terminal: the instance goes, whatever it was doing
        state["keep"] = False
        raise
    finally:
        clean_up(api, state)
    return record


def clean_up(api, state: dict) -> None:
    """Delete the job's instance, or find it by label when Vast.ai never answered, and write the record.

    Runs once per job. Signals are held back while it runs.
    """
    if not state or state["cleaned"]:
        return
    with pods.held_signals():
        record, label = state["record"], state["record"]["request"]["label"]
        instance_id = state["instance_id"]
        if instance_id is not None and state["keep"]:
            record.update({"deleted": False, "left_for_collect": True})
            say(f"INSTANCE {instance_id} WAS LEFT RUNNING. Its run finished and the files could not be copied, so "
                f"deleting it would lose them. Run `python {Path(__file__).name} collect {instance_id} "
                f"{record['run']}` once the connection is back. The instance deletes itself half an hour after its "
                "run finished.")
        elif instance_id is not None:
            record["deleted"] = destroy(api, instance_id)
        elif state["answer"] == "none":
            orphans = instances_labelled(api, label)
            record["found_by_label"] = orphans
            record["deleted"] = bool(orphans) and all([destroy(api, orphan) for orphan in orphans])
            if orphans == []:
                say(f"Vast.ai gave no clear answer to the create request, and no instance labelled {label} is "
                    f"listed. One may still appear. Run `python {Path(__file__).name} sweep` in a few minutes.")
        else:
            record["deleted"] = True
        record["cleaned_utc"] = _utc()
        try:
            state["path"].parent.mkdir(parents=True, exist_ok=True)
            state["path"].write_text(json.dumps(record, indent=1) + "\n")
        except (OSError, ValueError) as exc:
            say(f"{record['run']}: the instance's record was not written ({exc!r})")
        if not record["deleted"] and not record.get("left_for_collect") and record.get("found_by_label") != []:
            say(f"AN INSTANCE LABELLED {label} MAY STILL BE RUNNING ({instance_id or 'id unknown'}). Delete it in "
                f"the Vast.ai console, or run `python {Path(__file__).name} sweep --delete`.")
        state["cleaned"] = True


def rehearse_self_delete(api, instance_id: int, target: dict) -> dict:
    """Ask the instance to delete itself the way its guard would, and watch whether it goes."""
    command = (f"python3 {REMOTE}/{Path(__file__).name} pod-guard --minutes 0 --once "
               f"--pid-file {WORK}/guard-once.pid")
    result = pods.ssh(target, command, timeout=200)
    said = (result.stdout + result.stderr).decode("utf-8", "replace").strip()[-400:]
    state = None
    for _ in range(18):
        state, _row = instance(api, instance_id)
        if state == GONE:
            return {"worked": True, "said": said}
        sleep(10)
    return {"worked": False, "said": said, "state": state}


# --------------------------------------------------------------------------- local commands


def _machine(args) -> int:
    if not args.machine_id:
        raise SystemExit("--machine-id is required: the Vast.ai machine every run of this launch goes to")
    return args.machine_id


def cmd_plan(args, api=None) -> int:
    _machine(args)
    plan_name, plan, runs_root, jobs = pods.select(args)
    print(f"{plan_name}: {len(jobs)} instance(s), one after another, on machine {args.machine_id}, into "
          f"{runs_root.relative_to(pods.DATA)}/")
    for device, workload, order, placement, name in jobs:
        print(f"  {name}: {device} {workload} order={order} placement={placement}")
    try:
        api = api or Api(api_key())
    except SystemExit as exc:
        print(f"the offer and the credit were not checked ({exc})")
        return 0
    limit = args.boot_minutes + args.max_minutes + args.fetch_minutes
    counts = {1 if args.rehearse else plan["devices"][job[0]]["gpus"] for job in jobs}
    for count in sorted(counts):
        found = offer(api, args.machine_id, count, args.disk_gb)
        if not found:
            print(f"machine {args.machine_id}: no on-demand offer of {count} GPU(s) right now"
                  + (" (Vast.ai could not be asked)" if found is None else ""))
            continue
        print(f"machine {args.machine_id}: {count} x {found.get('gpu_name')} in {found.get('geolocation')} at "
              f"${found['dph_total']:.2f} per hour with {args.disk_gb} GB of disk, downloads at "
              f"${float(found.get('inet_down_cost') or 0) * 1024:.2f} per TB, driver {found.get('driver_version')}, "
              f"{found.get('cpu_name')}")
        print(f"Cost bound: ${instance_cost(found, limit) * len(jobs):.2f} if every instance ran its whole "
              f"{limit:g}-minute limit (boot, run and fetch) and downloaded {TRANSFER_GB} GB.")
    have = credit(api)
    print("Account credit: " + ("could not be read" if have is None else f"${have:.2f}"))
    return 0


def cmd_run(args, api=None) -> int:
    _machine(args)
    plan_name, plan, runs_root, jobs = pods.select(args)
    if not args.spend:
        print(f"{len(jobs)} instance(s) would be created. Nothing was created. Add --spend to create them, and see "
              "`plan` for the cost bound.")
        return 0
    try:
        public_key = Path(args.ssh_key + ".pub").expanduser().read_text().strip()
    except OSError as exc:
        raise SystemExit(f"the public key {args.ssh_key}.pub could not be read ({exc})") from exc
    api = api or Api(api_key())
    files = pods.pod_files()
    files[Path(__file__).name] = Path(__file__).resolve().read_bytes()
    pods.keep_awake()
    for number in pods.SIGNALS:  # an instance is still deleted after any of these
        if signal.getsignal(number) is not signal.SIG_IGN:  # a signal nohup turned off is left off
            signal.signal(number, pods._stop)
    for index, job in enumerate(jobs):
        name, state = job[-1], {}
        try:
            record = run_job(api, args, plan_name, plan, job, runs_root, files, public_key, state)
        except PodError as exc:
            say(f"{name}: {exc}")
            record = {"exit_code": None, "deleted": True}
        except BaseException:  # a signal that cut run_job's own cleanup short
            clean_up(api, state)
            raise
        if args.rehearse:
            say(f"{name}: rehearsal, runner exit code {record['exit_code']}")
            if pods.rehearsal_passed(record):
                continue
        elif pods.run_finished(record):
            missed = (record.get("fetched") or {}).get("problems", [])
            say(f"{(runs_root / name).relative_to(pods.DATA)}: finished (runner exit code 0)")
            if not missed:
                continue
            say(f"The run's own files are complete, but {', '.join(missed)}.")
        else:
            say(f"{name}: not finished cleanly (runner exit code {record['exit_code']})")
        say(f"Stopping with {len(jobs) - index - 1} instance(s) not started.")
        return 1
    return 0


def cmd_sweep(args, api=None) -> int:
    api = api or Api(api_key())
    rows = list_instances(api)
    if rows is None:
        raise SystemExit("Vast.ai could not list the account's instances")
    mine = [row for row in rows if str(row.get("label") or "").startswith(PREFIX)]
    if not mine:
        print(f"no instance labelled {PREFIX}* exists")
        return 0
    left = 0
    for row in mine:
        print(f"{row['id']} {row['label']} {row.get('actual_status')} ${row.get('dph_total')}/h "
              f"machine {row.get('machine_id')}")
        if args.delete:
            gone = destroy(api, row["id"])
            print("  deleted" if gone else "  NOT deleted")
            left += not gone
    if not args.delete:
        print("add --delete to delete them")
    return 1 if left or not args.delete else 0


def cmd_collect(args, api=None) -> int:
    api = api or Api(api_key())
    state, row = instance(api, args.instance)
    target = ssh_target(row, args.ssh_key) if state not in (None, GONE) else None
    if not target:
        raise SystemExit(f"instance {args.instance} has no SSH address (it is {state})")
    runs_root = pods.DATA / ("rehearsal-runs" if args.rehearse else "pilot-runs" if args.pilot else "runs")
    code, why = wait_done(api, args.instance, target, args.run, 0)
    if code is None:
        print(f"{why}. The instance was left as it is.")
        return 1
    record = {"run": args.run, "platform": "Vast.ai", "instance_id": args.instance, "collected_utc": _utc(),
              "exit_code": code, "instance": {key: row.get(key) for key in INSTANCE_FIELDS}}
    try:
        record["fetched"] = pods.fetch(target, args.run, runs_root / args.run, pods.DATA / "raw" / args.run,
                                       args.fetch_minutes)
    except PodError as exc:
        print(f"{exc}. The instance was left as it is.")
        return 1
    print(f"{args.run}: runner exit code {code}, fetched {record['fetched']}")
    if not args.keep:
        record["deleted"] = destroy(api, args.instance)
        print("instance deleted" if record["deleted"] else f"INSTANCE {args.instance} MAY STILL BE RUNNING")
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / f"{args.run}.collect.json").write_text(json.dumps(record, indent=1) + "\n")
    return 0 if record.get("deleted", True) else 1


# --------------------------------------------------------------------------- on the instance


def container_env() -> dict:
    """This process's environment and the container's. An SSH session does not inherit the container's own."""
    env = dict(os.environ)
    try:
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            name, found, value = item.decode("utf-8", "replace").partition("=")
            if found:
                env.setdefault(name, value)
    except OSError:
        pass
    return env


def delete_self() -> int:
    """Delete the instance this process runs in with the instance's own key, or else stop it. Used by the guard."""
    env = container_env()
    instance_id, key = env.get("CONTAINER_ID"), env.get("CONTAINER_API_KEY")
    if not instance_id or not key:
        print("this instance has no CONTAINER_ID or CONTAINER_API_KEY, so it cannot delete itself", flush=True)
        return 1
    api = Api(key)
    for method, body, what in (("DELETE", {}, "delete"), ("PUT", {"state": "stopped"}, "stop")):
        status, answer = pods.ask(api, method, f"/api/v0/instances/{instance_id}/", body)
        print(f"{_utc()} asked Vast.ai to {what} instance {instance_id}: HTTP {status} {json.dumps(answer)[:200]}",
              flush=True)
        if status == 404 or (status == 200 and not (isinstance(answer, dict) and answer.get("success") is False)):
            return 0
    return 1


def pod_guard(args) -> int:
    """The RunPod guard's timing, with Vast.ai's delete. It runs in its own session, so it outlives SSH."""
    try:
        os.setsid()
    except OSError:
        pass
    if args.pid_file:
        Path(args.pid_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.pid_file).write_text(f"{os.getpid()}\n")
    pods.delete_self = delete_self
    return pods.pod_guard(args)


# --------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def chosen(sub):
        sub.add_argument("--machine-id", type=int, default=0, help="the Vast.ai machine every instance goes to")
        sub.add_argument("--pilot", action="store_true", help="pilot-plan.json, into pilot-runs/")
        sub.add_argument("--rehearse", action="store_true",
                         help="one GPU per instance, into rehearsal-runs/: checks the path, measures nothing")
        sub.add_argument("--devices", default="", help="comma-separated plan devices (default: all)")
        sub.add_argument("--workloads", default="", help="comma-separated plan workloads (default: all)")
        sub.add_argument("--repeats", type=int, default=0, help="instances per (device, model) (default: the plan's)")
        sub.add_argument("--only", default="", help="comma-separated repeat numbers to run")
        sub.add_argument("--label", default="")
        sub.add_argument("--boot-minutes", type=int, default=30,
                         help="wait this long for a new instance's SSH, which includes pulling the image")
        sub.add_argument("--max-minutes", type=int, default=None,
                         help="delete an instance this long after its run starts, finished or not (default: 150, "
                              "and 45 for a rehearsal)")
        sub.add_argument("--fetch-minutes", type=int, default=10, help="spend at most this long copying a run")
        sub.add_argument("--disk-gb", type=int, default=300, help="instance disk, for the environment and the weights")

    chosen(commands.add_parser("plan", help="list the instances, the machine's offer and a cost bound"))
    run = commands.add_parser("run", help="create the instances and measure (needs --spend)")
    chosen(run)
    run.add_argument("--spend", action="store_true", help="really create instances, which costs money")
    run.add_argument("--wait-minutes", type=int, default=30, help="wait this long for the machine's offer")
    run.add_argument("--ssh-key", default=str(Path("~/.ssh/id_ed25519").expanduser()),
                     help="private key file, with its .pub next to it")
    sweep = commands.add_parser("sweep", help=f"list instances labelled {PREFIX}*")
    sweep.add_argument("--delete", action="store_true",
                       help="delete every listed instance, including one that is still measuring")
    collect = commands.add_parser("collect", help="fetch a finished run from an instance that is still up")
    collect.add_argument("instance", type=int)
    collect.add_argument("run")
    collect.add_argument("--pilot", action="store_true")
    collect.add_argument("--rehearse", action="store_true")
    collect.add_argument("--keep", action="store_true",
                         help="do not delete the instance (it deletes itself half an hour after its run finished)")
    collect.add_argument("--fetch-minutes", type=int, default=10)
    collect.add_argument("--ssh-key", default=str(Path("~/.ssh/id_ed25519").expanduser()))
    guard = commands.add_parser("pod-guard")  # runs on the instance
    guard.add_argument("--minutes", type=float, required=True)
    guard.add_argument("--idle-minutes", type=float, default=0.0)
    guard.add_argument("--marker", default="")
    guard.add_argument("--once", action="store_true")
    guard.add_argument("--pid-file", default="")

    args = parser.parse_args(argv)
    if args.command in ("plan", "run") and args.max_minutes is None:
        args.max_minutes = 45 if args.rehearse else 150
    handlers = {"plan": cmd_plan, "run": cmd_run, "sweep": cmd_sweep, "collect": cmd_collect, "pod-guard": pod_guard}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
