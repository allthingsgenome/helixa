#!/usr/bin/env python3
"""Google Colab A100 orchestration wrapper for Helixa's full K562 training benchmark.

Wraps ``scripts/benchmark_k562_training.py`` to run end-to-end on a remote Google Colab A100
runtime via the ``google-colab-cli`` Apptainer container while integrating ``colab_budget.py``:

- **Infinite A100 auto-acquisition (until acquired or Ctrl+C):** Retries ``colab new --gpu A100``
  with bounded exponential backoff, verifies an actual A100 via ``nvidia-smi``, fails fast on
  broken auth (401/403), and cleans up partial allocations on error so zero orphans leak CCUs.
- **Timeout safety:** Uses ``--timeout 0`` on long-running ``colab exec`` (avoiding client-side
  idle-output aborts) paired with an outer host wall-clock cap (``--wall-timeout-sec``, default
  11h for Google AI Pro's 12h cap; set e.g. ``82800`` for Ultra 24h plans).
- **Live tracking & upkeep:** Streams unbuffered training logs live to stdout + local log file,
  emits in-VM flushed GPU/fold heartbeats every 45s across quiet phases so Jupyter IOPub never
  idles out, probes live CCU burn rate via ``colab_budget.py log-probe``, and incrementally
  downloads each finished fold checkpoint to local disk as soon as it completes.
- **Preemption & disconnect recovery:** Automatically recovers from WebSocket drops (kernel
  restart + 15s wait + ``--resume``) or VM reclamation (re-enters infinite A100 acquisition,
  re-uploads locally synced folds, and resumes cleanly).
- **Guaranteed teardown:** On completion, timeout, or Ctrl+C, downloads completed artifacts,
  stops the Colab VM (unless ``--keep-session``), and runs ``colab_budget.py log-stop``.

Stdlib-only (Python >= 3.12): runs with host ``python3`` or ``pixi run python``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_COLAB_SIF_PREFERRED = Path(
    "/home/carlos/containers/apptainer/google-colab-cli_0.8.0+0e97e4e.sif"
)
DEFAULT_COLAB_SIF_FALLBACK = Path("/home/carlos/containers/apptainer/google-colab-cli_0.8.0.sif")
DEFAULT_BUDGET_SCRIPT = Path("/home/carlos/dev/skills/google-colab-cli/scripts/colab_budget.py")

REMOTE_ROOT = "/content/helixa_bench"
REMOTE_DATA_DIR = "/content/k562_data"
REMOTE_OUT_DIR = "/content/k562_out"
REMOTE_PGID_FILE = f"{REMOTE_OUT_DIR}/runner.pgid"

FOLD_DONE_RE = re.compile(r"^\[Fold (\d+)\] Done in ")
AUTH_ERROR_RE = re.compile(
    r"(HTTP\s*(?:401|403)\b|401\s+Unauthorized|403\s+Forbidden|RefreshError|"
    r"DefaultCredentialsError|invalid_grant|missing scope|Reauthentication is needed|"
    r"Could not automatically determine credentials)",
    re.IGNORECASE,
)
DISCONNECT_ERROR_RE = re.compile(
    r"(Connection was lost|WebSocket|RemoteDisconnected|ConnectionResetError|"
    r"BrokenPipeError|HTTP\s*(?:502|503|504)\b|ReadTimeout|TransportError|"
    r"Session not found|Runtime disconnected|kernel died)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# In-VM runner template (executed via `colab exec --timeout 0 -f runner.py`)
# ---------------------------------------------------------------------------

_REMOTE_RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""In-VM runner with PGID cleanup, unbuffered streaming, and GPU/fold heartbeat."""
import datetime as dt
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

CMD = __CMD_JSON__
OUT_DIR = Path(__OUT_DIR_JSON__)
PGID_FILE = Path(__PGID_FILE_JSON__)
LOG_FILE = OUT_DIR / "train.log"
HEARTBEAT_SEC = float(__HEARTBEAT_SEC__)
TOTAL_FOLDS = int(__TOTAL_FOLDS__)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_elapsed(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_i = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec_i:02d}"


def _cleanup_stale_pgid() -> None:
    if not PGID_FILE.exists():
        return
    try:
        old_pgid = int(PGID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        PGID_FILE.unlink(missing_ok=True)
        return
    if old_pgid <= 1 or old_pgid == os.getpgrp():
        PGID_FILE.unlink(missing_ok=True)
        return
    try:
        os.killpg(old_pgid, signal.SIGTERM)
        print(f"[vm-runner {_utc_now()}] Sent SIGTERM to stale PGID {old_pgid}", flush=True)
        time.sleep(3.0)
        os.killpg(old_pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        print(f"[vm-runner {_utc_now()}] Stale PGID cleanup note: {exc}", flush=True)
    PGID_FILE.unlink(missing_ok=True)


def _gpu_stats() -> str:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return f"gpu_util={parts[0]}% vram={parts[1]}/{parts[2]}MiB temp={parts[3]}C"
    except Exception:
        pass
    return "gpu=unavailable"


def _completed_folds() -> int:
    fdir = OUT_DIR / "folds"
    if not fdir.is_dir():
        return 0
    return sum(
        1 for p in fdir.iterdir()
        if p.is_dir() and (p / "config.json").exists() and (p / "history.json").exists()
    )


_cleanup_stale_pgid()
print(f"[vm-runner {_utc_now()}] Starting command: {' '.join(CMD)}", flush=True)

t0 = time.monotonic()
state = {"last_out": t0, "done": False}
lock = threading.Lock()

env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("MPLCONFIGDIR", "/tmp/helixa_mpl_cache")

proc = subprocess.Popen(
    CMD,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=env,
    start_new_session=True,
)
child_pgid = os.getpgid(proc.pid)
PGID_FILE.write_text(f"{child_pgid}\n", encoding="utf-8")


def _heartbeat_loop() -> None:
    while not state["done"]:
        time.sleep(min(5.0, max(1.0, HEARTBEAT_SEC / 5.0)))
        with lock:
            if state["done"]:
                break
            idle = time.monotonic() - state["last_out"]
        if idle >= HEARTBEAT_SEC:
            msg = (
                f"[heartbeat {_utc_now()}] elapsed={_fmt_elapsed(time.monotonic() - t0)} "
                f"folds_done={_completed_folds()}/{TOTAL_FOLDS} {_gpu_stats()}"
            )
            print(msg, flush=True)
            with lock:
                state["last_out"] = time.monotonic()


hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
hb_thread.start()

rc = 1
try:
    assert proc.stdout is not None
    with LOG_FILE.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n=== VM RUN START {_utc_now()} ===\n")
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_fh.write(line)
            log_fh.flush()
            with lock:
                state["last_out"] = time.monotonic()
    rc = proc.wait()
except KeyboardInterrupt:
    try:
        os.killpg(child_pgid, signal.SIGTERM)
    except OSError:
        pass
    rc = 130
finally:
    with lock:
        state["done"] = True
    PGID_FILE.unlink(missing_ok=True)
    print(
        f"[vm-runner {_utc_now()}] Finished exit_code={rc} "
        f"elapsed={_fmt_elapsed(time.monotonic() - t0)}",
        flush=True,
    )

raise SystemExit(rc)
'''


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_duration(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_i = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec_i:02d}"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_ref_helixa_dir(repo_root: Path) -> Path | None:
    candidates = [repo_root / "hf_release" / "helixa-k562"]
    if repo_root.parent.name == ".worktrees":
        candidates.append(repo_root.parents[1] / "hf_release" / "helixa-k562")
    for cand in candidates:
        if (cand / "config.json").exists():
            return cand
    return None


def resolve_colab_sif(override: Path | None) -> Path | None:
    if override is not None:
        return override.expanduser().resolve()
    if DEFAULT_COLAB_SIF_PREFERRED.exists():
        return DEFAULT_COLAB_SIF_PREFERRED
    if DEFAULT_COLAB_SIF_FALLBACK.exists():
        return DEFAULT_COLAB_SIF_FALLBACK
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_fatal_auth_error(text: str) -> bool:
    return bool(AUTH_ERROR_RE.search(text))


def is_disconnect_error(text: str) -> bool:
    return bool(DISCONNECT_ERROR_RE.search(text))


def compute_retry_backoff(attempt: int, initial_sec: float, max_sec: float) -> float:
    """Bounded exponential backoff for infinite A100 acquisition retries."""
    base = initial_sec * (1.5 ** min(max(0, attempt - 1), 6))
    return min(float(max_sec), float(base))


def package_worktree_tarball(
    repo_root: Path,
    dest_tar_gz: Path,
    reference_helixa_dir: Path | None = None,
) -> dict[str, Any]:
    """Pack optimized Helixa source, benchmark script, and optional reference weights."""
    included: list[str] = []

    def _skip(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(tarinfo.name).parts
        if any(
            p in {"__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
            for p in parts
        ):
            return None
        if tarinfo.name.endswith((".pyc", ".pyo")):
            return None
        return tarinfo

    with tarfile.open(dest_tar_gz, "w:gz", compresslevel=1) as tf:
        for rel in ("src", "pyproject.toml", "scripts/benchmark_k562_training.py"):
            src_p = repo_root / rel
            if not src_p.exists():
                raise FileNotFoundError(f"Required worktree file missing: {src_p}")
            tf.add(src_p, arcname=rel, filter=_skip)
            included.append(rel)

        if reference_helixa_dir is not None and (reference_helixa_dir / "config.json").exists():
            tf.add(reference_helixa_dir, arcname="hf_release/helixa-k562", filter=_skip)
            included.append("hf_release/helixa-k562")

    return {
        "tarball": str(dest_tar_gz),
        "size_bytes": dest_tar_gz.stat().st_size,
        "included": included,
    }


def build_remote_benchmark_cmd(
    args: argparse.Namespace,
    remote_data_flags: list[str],
    has_reference_helixa: bool,
) -> list[str]:
    """Construct the ``benchmark_k562_training.py`` command executed inside the Colab VM."""
    cmd: list[str] = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/scripts/benchmark_k562_training.py",
        "--helixa-src",
        f"{REMOTE_ROOT}/src",
        "--output-dir",
        REMOTE_OUT_DIR,
        "--n-total-folds",
        str(args.n_total_folds),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--lr-max",
        str(args.lr_max),
        "--lr-min",
        str(args.lr_min),
        "--weight-decay",
        str(args.weight_decay),
        "--grad-clip",
        str(args.grad_clip),
        "--patience",
        str(args.patience),
        "--corr-weight",
        str(args.corr_weight),
        "--ema-decay-max",
        str(args.ema_decay_max),
        "--bn-resync-batches",
        str(args.bn_resync_batches),
        "--final-bn-batches",
        str(args.final_bn_batches),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--log-interval-sec",
        str(args.log_interval_sec),
        "--seq-len",
        str(args.seq_len),
        "--cell-type",
        str(args.cell_type),
        "--device",
        "cuda",
        "--bootstrap-resamples",
        str(args.bootstrap_resamples),
        "--max-helixa-drop",
        str(args.max_helixa_drop),
        "--cleanroom-parm-margin",
        str(args.cleanroom_parm_margin),
        "--fold-prefix",
        str(args.fold_prefix),
        "--test-split",
        str(args.test_split),
        "--target-col",
        str(args.target_col),
        "--seq-col",
        str(args.seq_col),
        "--feat-col",
        str(args.feat_col),
        "--sense-col",
        str(args.sense_col),
        "--feat-type-col",
        str(args.feat_type_col),
        "--resume",
    ]
    if args.folds is not None:
        cmd.extend(["--folds", *[str(k) for k in args.folds]])
    if args.max_rows is not None:
        cmd.extend(["--max-rows", str(args.max_rows)])
    if args.remote_cache_csr_dir:
        cmd.extend(["--cache-csr-dir", str(args.remote_cache_csr_dir)])
    if has_reference_helixa and not args.no_reference_helixa:
        cmd.extend(["--reference-helixa-dir", f"{REMOTE_ROOT}/hf_release/helixa-k562"])
    else:
        cmd.append("--no-reference-helixa")
    if args.skip_gates:
        cmd.append("--skip-gates")
    cmd.extend(remote_data_flags)
    return cmd


def render_remote_runner_script(
    remote_cmd: Sequence[str],
    heartbeat_sec: float,
    total_folds: int,
) -> str:
    return (
        _REMOTE_RUNNER_TEMPLATE.replace("__CMD_JSON__", json.dumps(list(remote_cmd)))
        .replace("__OUT_DIR_JSON__", json.dumps(REMOTE_OUT_DIR))
        .replace("__PGID_FILE_JSON__", json.dumps(REMOTE_PGID_FILE))
        .replace("__HEARTBEAT_SEC__", str(float(heartbeat_sec)))
        .replace("__TOTAL_FOLDS__", str(int(total_folds)))
    )


# ---------------------------------------------------------------------------
# Apptainer + google-colab-cli + colab_budget.py client wrapper
# ---------------------------------------------------------------------------


class ColabClient:
    """Thin, testable wrapper around Apptainer ``colab`` CLI and ``colab_budget.py``."""

    def __init__(
        self,
        *,
        auth: str = "adc",
        colab_sif: Path | None = None,
        use_apptainer: bool = True,
        budget_script: Path | None = None,
        colab_config: Path | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.auth = auth
        self.colab_sif = resolve_colab_sif(colab_sif) if use_apptainer else None
        self.use_apptainer = use_apptainer and self.colab_sif is not None
        self.budget_script = (
            budget_script.expanduser().resolve()
            if budget_script is not None
            else (DEFAULT_BUDGET_SCRIPT if DEFAULT_BUDGET_SCRIPT.exists() else None)
        )
        self.colab_config = colab_config.expanduser().resolve() if colab_config else None
        self.state_dir = state_dir.expanduser().resolve() if state_dir else None

    def _apptainer_prefix(self) -> list[str]:
        if not self.use_apptainer:
            return []
        assert self.colab_sif is not None
        cmd = ["apptainer", "exec"]
        if self.auth == "oauth2":
            run_user = f"/run/user/{os.getuid()}"
            if Path(run_user).exists():
                cmd.extend(["-B", f"{run_user}:{run_user}"])
        cmd.append(str(self.colab_sif))
        return cmd

    def colab_cmd(self, subargs: Sequence[str]) -> list[str]:
        # Global flags MUST precede the subcommand (per google-colab-cli SKILL.md)
        cmd = self._apptainer_prefix() + ["colab", f"--auth={self.auth}"]
        if self.colab_config is not None:
            cmd.extend(["--config", str(self.colab_config)])
        cmd.extend(subargs)
        return cmd

    def budget_cmd(self, subargs: Sequence[str]) -> list[str] | None:
        if self.budget_script is None or not self.budget_script.exists():
            return None
        prefix = self._apptainer_prefix()
        py = "python3" if prefix else sys.executable
        cmd = prefix + [py, str(self.budget_script), "--auth", self.auth]
        if self.colab_config is not None:
            cmd.extend(["--colab-config", str(self.colab_config)])
        if self.state_dir is not None:
            cmd.extend(["--state-dir", str(self.state_dir)])
        cmd.extend(subargs)
        return cmd

    def run_colab(
        self,
        subargs: Sequence[str],
        *,
        timeout: float | None = 120.0,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self.colab_cmd(subargs)
        return subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def run_budget(
        self, subargs: Sequence[str], *, timeout: float = 60.0
    ) -> subprocess.CompletedProcess[str] | None:
        cmd = self.budget_cmd(subargs)
        if cmd is None:
            return None
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def exec_python(
        self,
        session: str,
        code: str,
        *,
        timeout_flag: int = 120,
        host_timeout: float = 180.0,
    ) -> subprocess.CompletedProcess[str]:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="colab_probe_", encoding="utf-8", delete=False
        ) as tf:
            tf.write(code)
            tmp_p = Path(tf.name)
        try:
            return self.run_colab(
                ["exec", "-s", session, "--timeout", str(timeout_flag), "-f", str(tmp_p)],
                timeout=host_timeout,
            )
        finally:
            tmp_p.unlink(missing_ok=True)

    def stop_session(self, session: str, *, timeout: float = 90.0) -> bool:
        try:
            res = self.run_colab(["stop", "-s", session], timeout=timeout)
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def budget_status_json(self) -> dict[str, Any] | None:
        try:
            res = self.run_budget(["status", "--json"], timeout=45.0)
        except subprocess.TimeoutExpired:
            return None
        if res is None or res.returncode != 0 or not res.stdout.strip():
            return None
        try:
            return dict(json.loads(res.stdout))
        except json.JSONDecodeError:
            return None

    def budget_log_start(self, session: str, high_mem: bool) -> None:
        flags = ["log-start", "--session", session, "--gpu", "A100"]
        if high_mem:
            flags.append("--high-mem")
        try:
            self.run_budget(flags, timeout=45.0)
        except subprocess.TimeoutExpired:
            pass

    def budget_log_probe(self, session: str, high_mem: bool) -> None:
        flags = ["log-probe", "--session", session, "--gpu", "A100"]
        if high_mem:
            flags.append("--high-mem")
        try:
            self.run_budget(flags, timeout=45.0)
        except subprocess.TimeoutExpired:
            pass

    def budget_log_stop(self, session: str) -> str:
        try:
            res = self.run_budget(["log-stop", "--session", session], timeout=60.0)
        except subprocess.TimeoutExpired:
            return "[budget] log-stop timed out"
        if res is None:
            return ""
        return (res.stdout or "") + (res.stderr or "")


# ---------------------------------------------------------------------------
# A100 infinite acquisition loop (interruptible by Ctrl+C)
# ---------------------------------------------------------------------------


def acquire_a100_session(
    client: ColabClient,
    *,
    session: str,
    high_mem: bool,
    retry_initial_sec: float,
    retry_max_sec: float,
    attempt_timeout_sec: float,
    probe_timeout_sec: float,
    max_attempts: int,
    allow_any_gpu: bool,
    stop_event: threading.Event,
) -> str:
    """Infinitely retry ``colab new --gpu A100`` until an A100 is verified or Ctrl+C."""
    attempt = 0
    new_args = ["new", "-s", session, "--gpu", "A100"]
    if high_mem:
        new_args.append("--high-mem")
    tier_label = "A100 80GB (--high-mem)" if high_mem else "A100 40GB"

    while not stop_event.is_set():
        attempt += 1
        if max_attempts > 0 and attempt > max_attempts:
            raise TimeoutError(
                f"Reached --max-acquire-attempts={max_attempts} without obtaining an A100."
            )

        print(
            f"[{_utc_now()}] [acquire #{attempt}] Requesting Colab {tier_label} "
            f"session '{session}' (press Ctrl+C to cancel)...",
            flush=True,
        )
        try:
            res = client.run_colab(new_args, timeout=attempt_timeout_sec)
            combined = f"{res.stdout}\n{res.stderr}".strip()
        except subprocess.TimeoutExpired:
            if stop_event.is_set():
                client.stop_session(session)
                raise KeyboardInterrupt("User interrupted A100 acquisition loop.") from None
            print(
                f"[{_utc_now()}] [acquire #{attempt}] Allocation timed out after "
                f"{attempt_timeout_sec:.0f}s; cleaning up any partial session...",
                flush=True,
            )
            client.stop_session(session)
            _interruptible_wait(
                compute_retry_backoff(attempt, retry_initial_sec, retry_max_sec),
                stop_event,
                attempt,
            )
            continue

        if stop_event.is_set():
            client.stop_session(session)
            raise KeyboardInterrupt("User interrupted A100 acquisition loop.")

        if res.returncode != 0:
            if is_fatal_auth_error(combined):
                raise RuntimeError(
                    f"Fatal Colab authentication error during A100 acquisition:\n{combined}\n"
                    f"Run `colab --auth={client.auth} whoami` or re-run 4-scope "
                    "`gcloud auth application-default login`."
                )
            short_err = combined.splitlines()[-1] if combined else f"exit={res.returncode}"
            print(
                f"[{_utc_now()}] [acquire #{attempt}] A100 unavailable ({short_err}); "
                "ensuring no leaked session...",
                flush=True,
            )
            client.stop_session(session)
            _interruptible_wait(
                compute_retry_backoff(attempt, retry_initial_sec, retry_max_sec),
                stop_event,
                attempt,
            )
            continue

        # Verify actual GPU hardware attached via nvidia-smi
        gpu_line = verify_session_gpu(client, session, timeout_sec=probe_timeout_sec)
        if stop_event.is_set():
            client.stop_session(session)
            raise KeyboardInterrupt("User interrupted A100 acquisition loop.")
        if gpu_line is None or (not allow_any_gpu and "A100" not in gpu_line.upper()):
            print(
                f"[{_utc_now()}] [acquire #{attempt}] Attached GPU '{gpu_line}' is NOT an A100; "
                f"releasing session '{session}' and retrying...",
                flush=True,
            )
            client.stop_session(session)
            _interruptible_wait(
                compute_retry_backoff(attempt, retry_initial_sec, retry_max_sec),
                stop_event,
                attempt,
            )
            continue

        print(
            f"[{_utc_now()}] [acquire #{attempt}] Acquired verified GPU: {gpu_line} "
            f"(session '{session}')",
            flush=True,
        )
        client.budget_log_start(session, high_mem=high_mem)
        return gpu_line

    raise KeyboardInterrupt("User interrupted A100 acquisition loop.")


def _interruptible_wait(delay_sec: float, stop_event: threading.Event, attempt: int) -> None:
    if delay_sec <= 0:
        return
    next_utc = (
        dt.datetime.now(dt.UTC) + dt.timedelta(seconds=delay_sec)
    ).strftime("%H:%M:%S UTC")
    print(
        f"[{_utc_now()}] [acquire #{attempt}] Sleeping {delay_sec:.0f}s "
        f"(next attempt ~{next_utc}; Ctrl+C to stop)...",
        flush=True,
    )
    end_t = time.monotonic() + delay_sec
    while not stop_event.is_set():
        rem = end_t - time.monotonic()
        if rem <= 0:
            break
        stop_event.wait(min(0.5, rem))


def verify_session_gpu(
    client: ColabClient, session: str, *, timeout_sec: float = 120.0
) -> str | None:
    code = (
        "import subprocess, sys\n"
        "r = subprocess.run(\n"
        "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],\n"
        "    capture_output=True, text=True, check=False\n"
        ")\n"
        "print('GPU_PROBE:' + (r.stdout.strip().splitlines()[0] if r.stdout.strip() else 'NONE'))\n"
    )
    try:
        res = client.exec_python(
            session, code, timeout_flag=int(timeout_sec), host_timeout=timeout_sec + 30.0
        )
    except subprocess.TimeoutExpired:
        return None
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        if line.startswith("GPU_PROBE:"):
            val = line.split("GPU_PROBE:", 1)[1].strip()
            return None if val == "NONE" else val
    return None


# ---------------------------------------------------------------------------
# File staging (chunked uploads for large data files + incremental fold sync)
# ---------------------------------------------------------------------------


def upload_file_resilient(
    client: ColabClient,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 64,
    sync_timeout_sec: float = 300.0,
) -> None:
    """Upload a local file to Colab; splits files > ``chunk_mb`` and verifies SHA-256."""
    local_p = local_path.resolve()
    size_bytes = local_p.stat().st_size
    local_sha = _sha256_file(local_p)

    # Skip upload if identical file already exists on the VM
    check_code = (
        "import hashlib, os\n"
        f"p = {remote_path!r}\n"
        "if os.path.isfile(p) and os.path.getsize(p) == "
        f"{size_bytes}:\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as fh:\n"
        "        while c := fh.read(4*1024*1024): h.update(c)\n"
        "    print('MATCH' if h.hexdigest() == "
        f"{local_sha!r} else 'DIFF')\n"
        "else:\n"
        "    print('MISSING')\n"
    )
    chk = client.exec_python(session, check_code, timeout_flag=120, host_timeout=150.0)
    if chk.returncode == 0 and "MATCH" in chk.stdout.splitlines():
        print(f"  [upload] Skipping {local_p.name} (already matches on VM)", flush=True)
        return

    parent_dir = str(Path(remote_path).parent)
    client.exec_python(
        session,
        f"import pathlib; pathlib.Path({parent_dir!r}).mkdir(parents=True, exist_ok=True)\n",
        timeout_flag=60,
        host_timeout=90.0,
    )

    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    if size_bytes <= chunk_bytes:
        print(
            f"  [upload] {local_p.name} ({size_bytes / (1024 * 1024):.1f} MB) -> {remote_path}",
            flush=True,
        )
        res = client.run_colab(
            ["upload", "-s", session, str(local_p), remote_path], timeout=sync_timeout_sec
        )
        if res.returncode != 0:
            raise RuntimeError(f"Upload failed for {local_p}: {res.stderr}\n{res.stdout}")
        return

    n_parts = (size_bytes + chunk_bytes - 1) // chunk_bytes
    print(
        f"  [upload] {local_p.name} ({size_bytes / (1024 * 1024):.1f} MB) "
        f"in {n_parts} parts ({chunk_mb} MB each)...",
        flush=True,
    )
    part_remote_paths: list[str] = []
    with tempfile.TemporaryDirectory(prefix="colab_chunk_") as tmp_s:
        tmp_dir = Path(tmp_s)
        with local_p.open("rb") as src_fh:
            for idx in range(n_parts):
                data = src_fh.read(chunk_bytes)
                part_local = tmp_dir / f"{local_p.name}.part{idx:04d}"
                part_local.write_bytes(data)
                part_remote = f"{remote_path}.part{idx:04d}"
                part_remote_paths.append(part_remote)
                print(
                    f"    [upload] {local_p.name} part {idx + 1}/{n_parts} "
                    f"({len(data) / (1024 * 1024):.1f} MB)...",
                    flush=True,
                )
                res = client.run_colab(
                    ["upload", "-s", session, str(part_local), part_remote],
                    timeout=sync_timeout_sec,
                )
                part_local.unlink(missing_ok=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"Chunk upload failed for {local_p} part {idx}: {res.stderr}\n{res.stdout}"
                    )

    reassemble_code = (
        "import hashlib, os\n"
        f"parts = {part_remote_paths!r}\n"
        f"dest = {remote_path!r}\n"
        "h = hashlib.sha256()\n"
        "with open(dest, 'wb') as out:\n"
        "    for p in parts:\n"
        "        with open(p, 'rb') as inp:\n"
        "            while c := inp.read(4*1024*1024):\n"
        "                out.write(c); h.update(c)\n"
        "        os.remove(p)\n"
        f"assert h.hexdigest() == {local_sha!r}, f'SHA mismatch: {{h.hexdigest()}}'\n"
        "print('REASSEMBLE_OK')\n"
    )
    reasm = client.exec_python(
        session, reassemble_code, timeout_flag=300, host_timeout=max(330.0, sync_timeout_sec)
    )
    if reasm.returncode != 0 or "REASSEMBLE_OK" not in reasm.stdout:
        raise RuntimeError(f"Reassemble/SHA check failed for {remote_path}: {reasm.stderr}")


def stage_workspace_and_deps(
    client: ColabClient,
    session: str,
    repo_root: Path,
    local_output_dir: Path,
    *,
    reference_helixa_dir: Path | None,
    sync_timeout_sec: float,
) -> None:
    """Upload worktree tarball, unpack, install lightweight deps, and sync local checkpoints."""
    with tempfile.TemporaryDirectory(prefix="helixa_pkg_") as tmp_s:
        tar_path = Path(tmp_s) / "helixa_worktree.tar.gz"
        pkg_info = package_worktree_tarball(
            repo_root, tar_path, reference_helixa_dir=reference_helixa_dir
        )
        print(
            f"[{_utc_now()}] Staging Helixa worktree "
            f"({pkg_info['size_bytes'] / (1024 * 1024):.2f} MB: {pkg_info['included']})...",
            flush=True,
        )
        upload_file_resilient(
            client,
            session,
            tar_path,
            "/content/helixa_worktree.tar.gz",
            sync_timeout_sec=sync_timeout_sec,
        )

    setup_code = (
        "import importlib, pathlib, shutil, subprocess, sys, tarfile\n"
        f"root = pathlib.Path({REMOTE_ROOT!r})\n"
        "if root.exists():\n"
        "    shutil.rmtree(root)\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/helixa_worktree.tar.gz', 'r:gz') as tf:\n"
        "    tf.extractall(root)\n"
        "missing = []\n"
        "for mod, pkg in (\n"
        "    ('pydantic', 'pydantic>=2.0'),\n"
        "    ('safetensors', 'safetensors>=0.4'),\n"
        "    ('typer', 'typer>=0.12'),\n"
        "    ('rich', 'rich>=13.0'),\n"
        "    ('h5py', 'h5py>=3.10'),\n"
        "):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        missing.append(pkg)\n"
        "if missing:\n"
        "    print('Installing missing lightweight deps:', missing, flush=True)\n"
        "    installer = ['uv', 'pip', 'install', '--system', '-q'] if shutil.which('uv') else "
        "[sys.executable, '-m', 'pip', 'install', '-q']\n"
        "    subprocess.run(installer + missing, check=True)\n"
        f"sys.path.insert(0, {f'{REMOTE_ROOT}/src'!r})\n"
        "import torch, helixa\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable on Colab VM!'\n"
        "print('STAGE_OK', helixa.__file__, torch.cuda.get_device_name(0), flush=True)\n"
    )
    res = client.exec_python(session, setup_code, timeout_flag=300, host_timeout=360.0)
    if res.returncode != 0 or "STAGE_OK" not in res.stdout:
        raise RuntimeError(f"Remote environment setup failed:\n{res.stdout}\n{res.stderr}")
    for line in res.stdout.splitlines():
        if line.startswith("STAGE_OK"):
            print(f"[{_utc_now()}] {line}", flush=True)

    # Re-upload any locally saved fold checkpoints so --resume continues seamlessly
    local_folds_dir = local_output_dir / "folds"
    if local_folds_dir.is_dir():
        saved_folds = sorted(
            p.name
            for p in local_folds_dir.iterdir()
            if p.is_dir() and (p / "config.json").exists() and (p / "history.json").exists()
        )
        if saved_folds:
            print(
                f"[{_utc_now()}] Uploading existing local checkpoints for --resume: {saved_folds}",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix="helixa_resume_") as tmp_s:
                ckpt_tar = Path(tmp_s) / "resume_folds.tar"
                with tarfile.open(ckpt_tar, "w") as tf:
                    tf.add(local_folds_dir, arcname="folds")
                upload_file_resilient(
                    client,
                    session,
                    ckpt_tar,
                    f"{REMOTE_OUT_DIR}/resume_folds.tar",
                    sync_timeout_sec=sync_timeout_sec,
                )
            unpack_code = (
                "import pathlib, tarfile\n"
                f"out = pathlib.Path({REMOTE_OUT_DIR!r})\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                f"with tarfile.open({f'{REMOTE_OUT_DIR}/resume_folds.tar'!r}, 'r') as tf:\n"
                "    tf.extractall(out)\n"
                f"pathlib.Path({f'{REMOTE_OUT_DIR}/resume_folds.tar'!r}).unlink(missing_ok=True)\n"
                "print('RESUME_UNPACK_OK')\n"
            )
            ures = client.exec_python(session, unpack_code, timeout_flag=120, host_timeout=150.0)
            if ures.returncode != 0 or "RESUME_UNPACK_OK" not in ures.stdout:
                raise RuntimeError(f"Failed unpacking resume checkpoints: {ures.stderr}")


_GSE301246_DOWNLOAD_SCRIPT = """
import pathlib, shutil, time, urllib.request

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE301nnn/GSE301246/suppl"
FILES = [
    (
        f"{GEO}/GSE301246_PARM_Training_Library_v2_MH4_normalized_fold{k}.bed.gz",
        f"GSE301246_v2_MH4_fold{k}.bed.gz",
    )
    for k in range(5)
] + [
    (
        f"{GEO}/GSE301246_PARM_Training_Library_v2_MH4_normalized_test.bed.gz",
        "GSE301246_v2_MH4_test.bed.gz",
    ),
    ("https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz", "hg19.fa.gz"),
    (
        f"{GEO}/GSE301246_Saturated_Mutagenesis_Validation_Library_Data.txt.gz",
        "GSE301246_ISM_validation.txt.gz",
    ),
    (
        f"{GEO}/GSE301246_Motif_Insertion_Validation_Library_Data.txt.gz",
        "GSE301246_Motif_Insertion_Validation_Library_Data.txt.gz",
    ),
    (
        f"{GEO}/GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz",
        "GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz",
    ),
]
root = pathlib.Path("/content/k562_data/gse301246")
root.mkdir(parents=True, exist_ok=True)
for url, name in FILES:
    dst = root / name
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"  [gse-skip] {name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        continue
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 4):
        t0 = time.perf_counter()
        try:
            print(f"  [gse-dl {attempt}/3] {name} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "helixa-bench/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp.replace(dst)
            mb = dst.stat().st_size / 1e6
            dt = max(time.perf_counter() - t0, 1e-3)
            print(f"  [gse-ok] {name}: {mb:.1f} MB in {dt:.1f}s ({mb / dt:.1f} MB/s)", flush=True)
            break
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"  [gse-warn] attempt {attempt} failed for {name}: {exc}", flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * attempt)
print("GSE_DOWNLOAD_OK", flush=True)
"""


def stage_data_inputs(
    client: ColabClient,
    session: str,
    args: argparse.Namespace,
) -> list[str]:
    """Upload any ``--local-*`` datasets and return remote CLI flags for benchmark script."""
    flags: list[str] = []

    if args.download_gse301246:
        print(
            f"[{_utc_now()}] Downloading GSE301246 v2_MH4 + hg19 + validation libraries "
            "directly on Colab VM (~1.5 GB over datacenter fiber)...",
            flush=True,
        )
        res = client.exec_python(
            session,
            _GSE301246_DOWNLOAD_SCRIPT,
            timeout_flag=0,
            host_timeout=float(args.setup_timeout_sec),
        )
        if res.returncode != 0 or "GSE_DOWNLOAD_OK" not in res.stdout:
            raise RuntimeError(
                f"GSE301246 download failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        gse_dir = f"{REMOTE_DATA_DIR}/gse301246"
        flags.extend(
            [
                "--bed-dir",
                gse_dir,
                "--reference-fasta",
                f"{gse_dir}/hg19.fa.gz",
                "--gse-ism-tsv",
                f"{gse_dir}/GSE301246_ISM_validation.txt.gz",
                "--gse-motif-tsv",
                f"{gse_dir}/GSE301246_Motif_Insertion_Validation_Library_Data.txt.gz",
                "--gse-synth-tsv",
                f"{gse_dir}/GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz",
            ]
        )

    # Optional remote setup command (e.g. gsutil / hf download / wget) runs with --timeout 0
    if args.remote_setup_cmd:
        print(f"[{_utc_now()}] Running --remote-setup-cmd on Colab VM...", flush=True)
        setup_runner = (
            "import subprocess, sys, threading, time\n"
            f"cmd = {args.remote_setup_cmd!r}\n"
            "done = {'v': False}\n"
            "def _hb():\n"
            "    t0 = time.monotonic()\n"
            "    while not done['v']:\n"
            "        time.sleep(30)\n"
            "        if not done['v']:\n"
            "            el = int(time.monotonic() - t0)\n"
            "            print(f'[setup-heartbeat] elapsed={el}s', flush=True)\n"
            "threading.Thread(target=_hb, daemon=True).start()\n"
            "try:\n"
            "    r = subprocess.run(cmd, shell=True, check=False)\n"
            "    raise SystemExit(r.returncode)\n"
            "finally:\n"
            "    done['v'] = True\n"
        )
        res = client.exec_python(
            session,
            setup_runner,
            timeout_flag=0,
            host_timeout=float(args.setup_timeout_sec),
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"--remote-setup-cmd failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )

    def _upload_dir(
        local_dir: Path,
        remote_subdir: str,
        *,
        allowed_suffixes: tuple[str, ...] | None = None,
    ) -> str:
        ldir = local_dir.resolve()
        if not ldir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {ldir}")
        rdir = f"{REMOTE_DATA_DIR}/{remote_subdir}"
        for f in sorted(ldir.iterdir()):
            if not f.is_file():
                continue
            if allowed_suffixes is not None and not f.name.lower().endswith(allowed_suffixes):
                continue
            upload_file_resilient(
                client,
                session,
                f,
                f"{rdir}/{f.name}",
                chunk_mb=args.upload_chunk_mb,
                sync_timeout_sec=args.sync_timeout_sec,
            )
        return rdir

    def _upload_single(local_file: Path, remote_subdir: str) -> str:
        lf = local_file.resolve()
        if not lf.is_file():
            raise FileNotFoundError(f"Local file not found: {lf}")
        rpath = f"{REMOTE_DATA_DIR}/{remote_subdir}/{lf.name}"
        upload_file_resilient(
            client,
            session,
            lf,
            rpath,
            chunk_mb=args.upload_chunk_mb,
            sync_timeout_sec=args.sync_timeout_sec,
        )
        return rpath

    if args.local_csr_dir:
        flags.extend(
            [
                "--csr-dir",
                _upload_dir(args.local_csr_dir, "csr", allowed_suffixes=(".npy", ".json")),
            ]
        )
    elif args.remote_csr_dir:
        flags.extend(["--csr-dir", str(args.remote_csr_dir)])

    if args.local_bed_dir:
        flags.extend(
            [
                "--bed-dir",
                _upload_dir(args.local_bed_dir, "bed", allowed_suffixes=(".bed", ".bed.gz")),
            ]
        )
    elif args.remote_bed_dir:
        flags.extend(["--bed-dir", str(args.remote_bed_dir)])

    if args.local_reference_fasta:
        flags.extend(["--reference-fasta", _upload_single(args.local_reference_fasta, "ref")])
    elif args.remote_reference_fasta:
        flags.extend(["--reference-fasta", str(args.remote_reference_fasta)])

    if args.local_train_tsv:
        flags.extend(["--train-tsv", _upload_single(args.local_train_tsv, "tsv")])
    elif args.remote_train_tsv:
        flags.extend(["--train-tsv", str(args.remote_train_tsv)])

    if args.local_test_tsv:
        flags.extend(["--test-tsv", _upload_single(args.local_test_tsv, "tsv")])
    elif args.remote_test_tsv:
        flags.extend(["--test-tsv", str(args.remote_test_tsv)])

    for local_attr, remote_attr, flag_name, sub in (
        ("local_parm_preds", "remote_parm_preds", "--parm-preds", "extra"),
        ("local_gse_ism_tsv", "remote_gse_ism_tsv", "--gse-ism-tsv", "extra"),
        ("local_gse_motif_tsv", "remote_gse_motif_tsv", "--gse-motif-tsv", "extra"),
        ("local_gse_synth_tsv", "remote_gse_synth_tsv", "--gse-synth-tsv", "extra"),
    ):
        lv = getattr(args, local_attr)
        rv = getattr(args, remote_attr)
        if lv is not None:
            flags.extend([flag_name, _upload_single(lv, sub)])
        elif rv is not None:
            flags.extend([flag_name, str(rv)])

    if args.parm_preds_key:
        flags.extend(["--parm-preds-key", str(args.parm_preds_key)])

    return flags


def sync_fold_checkpoint(
    client: ColabClient,
    session: str,
    fold_id: int,
    local_output_dir: Path,
    *,
    timeout_sec: float = 180.0,
) -> bool:
    """Download a completed fold via Jupyter Contents API (safe while kernel is busy).

    Downloads weights/metadata first and ``config.json`` last so local
    ``folds/fold<k>/config.json`` acts as an atomic completion marker for ``--resume``.
    """
    fold_dir = local_output_dir / "folds" / f"fold{fold_id}"
    perf_dir = local_output_dir / "performance_stats"
    fold_dir.mkdir(parents=True, exist_ok=True)
    perf_dir.mkdir(parents=True, exist_ok=True)

    # Required fold files (config.json LAST for atomic local resume completeness)
    f_remote = f"{REMOTE_OUT_DIR}/folds/fold{fold_id}"
    required_files = [
        (f"{f_remote}/fold{fold_id}.safetensors", fold_dir / f"fold{fold_id}.safetensors"),
        (f"{f_remote}/checksums.sha256", fold_dir / "checksums.sha256"),
        (f"{f_remote}/history.json", fold_dir / "history.json"),
        (f"{f_remote}/config.json", fold_dir / "config.json"),
    ]
    optional_files = [
        (
            f"{REMOTE_OUT_DIR}/history_fold{fold_id}.json",
            local_output_dir / f"history_fold{fold_id}.json",
        ),
        (
            f"{REMOTE_OUT_DIR}/performance_stats/fold{fold_id}_loss_per_epoch.png",
            perf_dir / f"fold{fold_id}_loss_per_epoch.png",
        ),
        (
            f"{REMOTE_OUT_DIR}/performance_stats/fold{fold_id}_validation_scatter.png",
            perf_dir / f"fold{fold_id}_validation_scatter.png",
        ),
    ]
    try:
        for remote_p, local_p in required_files:
            tmp_p = local_p.with_suffix(local_p.suffix + ".part")
            dl = client.run_colab(
                ["download", "-s", session, remote_p, str(tmp_p)], timeout=timeout_sec
            )
            if dl.returncode != 0 or not tmp_p.exists():
                tmp_p.unlink(missing_ok=True)
                return False
            tmp_p.replace(local_p)
        for remote_p, local_p in optional_files:
            tmp_p = local_p.with_suffix(local_p.suffix + ".part")
            dl = client.run_colab(
                ["download", "-s", session, remote_p, str(tmp_p)], timeout=timeout_sec
            )
            if dl.returncode == 0 and tmp_p.exists():
                tmp_p.replace(local_p)
            else:
                tmp_p.unlink(missing_ok=True)
        print(
            f"[{_utc_now()}] [sync] Downloaded Fold {fold_id} checkpoint -> {fold_dir}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[{_utc_now()}] [sync] Fold {fold_id} sync note: {exc}", flush=True)
        return False


def download_all_outputs(
    client: ColabClient,
    session: str,
    local_output_dir: Path,
    *,
    timeout_sec: float = 300.0,
) -> bool:
    """Download the complete ``/content/k562_out`` directory into ``local_output_dir``."""
    remote_tar = "/content/k562_out_final.tar"
    pack_code = (
        "import pathlib, tarfile\n"
        f"out = pathlib.Path({REMOTE_OUT_DIR!r})\n"
        "if not out.is_dir():\n"
        "    print('OUT_MISSING')\n"
        "else:\n"
        f"    with tarfile.open({remote_tar!r}, 'w') as tf:\n"
        "        for p in sorted(out.iterdir()):\n"
        "            if p.name.endswith('.tar') or p.name == 'runner.pgid':\n"
        "                continue\n"
        "            tf.add(p, arcname=p.name)\n"
        "    print('OUT_PACKED')\n"
    )
    try:
        res = client.exec_python(session, pack_code, timeout_flag=120, host_timeout=180.0)
        if res.returncode != 0 or "OUT_PACKED" not in res.stdout:
            return False
        with tempfile.TemporaryDirectory(prefix="colab_dl_out_") as tmp_s:
            local_tar = Path(tmp_s) / "k562_out_final.tar"
            dl = client.run_colab(
                ["download", "-s", session, remote_tar, str(local_tar)], timeout=timeout_sec
            )
            if dl.returncode != 0 or not local_tar.exists():
                return False
            local_output_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r") as tf:
                tf.extractall(local_output_dir, filter="data")
        print(
            f"[{_utc_now()}] [sync] Downloaded final benchmark outputs -> {local_output_dir}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[{_utc_now()}] [sync] Final output download note: {exc}", flush=True)
        return False


# ---------------------------------------------------------------------------
# Streaming execution + host upkeep thread (CCU probes, fold sync, wall cap)
# ---------------------------------------------------------------------------


def execute_remote_with_upkeep(
    client: ColabClient,
    session: str,
    runner_script_text: str,
    local_output_dir: Path,
    *,
    high_mem: bool,
    wall_deadline: float,
    probe_interval_sec: float,
    stop_below_ccu: float,
    stop_event: threading.Event,
) -> tuple[int, str, bool]:
    """Stream ``colab exec --timeout 0`` while running live CCU upkeep & fold sync.

    Returns ``(returncode, tail_output, wall_or_ccu_triggered)``.
    """
    local_log = local_output_dir / "colab_run.log"
    synced_folds: set[int] = set()
    pending_folds: list[int] = []
    pending_lock = threading.Lock()
    exec_done = threading.Event()
    triggered_stop = {"reason": ""}
    tail_lines: list[str] = []

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix="helixa_vm_runner_", encoding="utf-8", delete=False
    ) as tf:
        tf.write(runner_script_text)
        runner_local = Path(tf.name)

    cmd = client.colab_cmd(["exec", "-s", session, "--timeout", "0", "-f", str(runner_local)])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _upkeep_loop() -> None:
        t_start = time.monotonic()
        next_probe_t = t_start + min(45.0, probe_interval_sec)
        while not exec_done.is_set():
            now = time.monotonic()
            if stop_event.is_set():
                triggered_stop["reason"] = "user_interrupt"
                proc.terminate()
                break
            if now >= wall_deadline:
                triggered_stop["reason"] = "wall_timeout"
                print(
                    f"\n[{_utc_now()}] [upkeep] Outer wall-clock timeout reached; "
                    "stopping gracefully to preserve checkpoints...",
                    flush=True,
                )
                proc.terminate()
                break

            # Sync any newly finished folds right away
            to_sync: list[int] = []
            with pending_lock:
                while pending_folds:
                    fid = pending_folds.pop(0)
                    if fid not in synced_folds:
                        to_sync.append(fid)
            for fid in to_sync:
                if sync_fold_checkpoint(client, session, fid, local_output_dir):
                    synced_folds.add(fid)

            # Periodic CCU calibration probe & budget status printout
            if now >= next_probe_t:
                next_probe_t = now + max(30.0, probe_interval_sec)
                client.budget_log_probe(session, high_mem=high_mem)
                st = client.budget_status_json()
                if st and "live" in st:
                    live = st["live"]
                    bal = float(live.get("balance_cu", 0.0))
                    rate = float(live.get("rate_cu_hr", 0.0))
                    rem_h = live.get("est_hours_at_current_rate")
                    rem_s = f"{rem_h:.2f}h" if isinstance(rem_h, (int, float)) else "n/a"
                    wall_rem = max(0.0, wall_deadline - now)
                    print(
                        f"[{_utc_now()}] [upkeep] CCU={bal:.2f} | burn={rate:.2f}/hr "
                        f"| est_rem={rem_s} | wall_rem={_fmt_duration(wall_rem)} "
                        f"| synced_folds={sorted(synced_folds)}",
                        flush=True,
                    )
                    if stop_below_ccu > 0.0 and bal <= stop_below_ccu:
                        triggered_stop["reason"] = f"low_ccu({bal:.2f}<={stop_below_ccu:.2f})"
                        print(
                            f"\n[{_utc_now()}] [upkeep] CCU balance ({bal:.2f}) reached "
                            f"--stop-below-ccu ({stop_below_ccu:.2f}); syncing & stopping...",
                            flush=True,
                        )
                        proc.terminate()
                        break

            exec_done.wait(2.0)

    upkeep_thread = threading.Thread(target=_upkeep_loop, daemon=True)
    upkeep_thread.start()

    rc = 1
    try:
        assert proc.stdout is not None
        with local_log.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n=== COLAB EXEC START {_utc_now()} (session={session}) ===\n")
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()
                tail_lines.append(line)
                if len(tail_lines) > 80:
                    tail_lines.pop(0)
                m = FOLD_DONE_RE.match(line.strip())
                if m is not None:
                    with pending_lock:
                        pending_folds.append(int(m.group(1)))
        rc = proc.wait()
    finally:
        exec_done.set()
        upkeep_thread.join(timeout=15.0)
        runner_local.unlink(missing_ok=True)

    return rc, "".join(tail_lines), bool(triggered_stop["reason"])


# ---------------------------------------------------------------------------
# CLI & main orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = _default_repo_root()
    default_ref = _default_ref_helixa_dir(repo_root)

    parser = argparse.ArgumentParser(
        description=(
            "Run Helixa's full K562 5-fold training & PARM comparison benchmark on a Google "
            "Colab A100 runtime with infinite A100 retry (Ctrl+C to stop), live CCU tracking, "
            "45s anti-idle heartbeats, incremental fold syncing, and guaranteed VM teardown."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Colab runtime & acquisition controls
    colab_grp = parser.add_argument_group("Colab A100 acquisition, timeouts & upkeep")
    colab_grp.add_argument(
        "--session",
        type=str,
        default="helixa-k562-a100",
        help="Named Colab session (`-s`). Always set explicitly for tracking & teardown.",
    )
    colab_grp.add_argument(
        "--auth",
        choices=("adc", "oauth2"),
        default="adc",
        help="Colab CLI auth provider (placed BEFORE subcommand).",
    )
    colab_grp.add_argument(
        "--high-mem",
        action="store_true",
        help="Request A100 80 GB (~7.15 CCU/hr) instead of A100 40 GB (~5.35 CCU/hr).",
    )
    colab_grp.add_argument(
        "--max-acquire-attempts",
        type=int,
        default=0,
        help="Max A100 acquisition attempts (0 = retry INFINITELY until acquired or Ctrl+C).",
    )
    colab_grp.add_argument(
        "--retry-initial-sec",
        type=float,
        default=15.0,
        help="Initial backoff seconds between A100 acquisition attempts.",
    )
    colab_grp.add_argument(
        "--retry-max-sec",
        type=float,
        default=60.0,
        help="Maximum backoff seconds between A100 acquisition attempts.",
    )
    colab_grp.add_argument(
        "--acquire-attempt-timeout",
        type=float,
        default=180.0,
        help="Per-attempt HTTP allocation timeout in seconds.",
    )
    colab_grp.add_argument(
        "--wall-timeout-sec",
        type=float,
        default=39_600.0,
        help=(
            "Outer host wall-clock cap in seconds (default 39600 = 11h for AI Pro 12h cap; "
            "use e.g. 82800 = 23h on AI Ultra 5x/20x)."
        ),
    )
    colab_grp.add_argument(
        "--heartbeat-sec",
        type=float,
        default=45.0,
        help="In-VM flushed GPU/fold heartbeat interval during quiet phases (prevents idle drop).",
    )
    colab_grp.add_argument(
        "--probe-interval-sec",
        type=float,
        default=300.0,
        help="Host-side live CCU burn-rate probe & status upkeep interval (seconds).",
    )
    colab_grp.add_argument(
        "--setup-timeout-sec",
        type=float,
        default=3600.0,
        help="Wall timeout for optional --remote-setup-cmd data staging command.",
    )
    colab_grp.add_argument(
        "--sync-timeout-sec",
        type=float,
        default=300.0,
        help="Per-file upload/download timeout in seconds.",
    )
    colab_grp.add_argument(
        "--upload-chunk-mb",
        type=int,
        default=64,
        help="Split local uploaded files larger than this size (MB) with SHA-256 verification.",
    )
    colab_grp.add_argument(
        "--stop-below-ccu",
        type=float,
        default=0.0,
        help="Optional CCU floor: gracefully download checkpoints & stop if balance <= floor.",
    )
    colab_grp.add_argument(
        "--no-auto-reacquire",
        action="store_true",
        help="Disable automatic re-acquisition if the A100 VM is preempted mid-run.",
    )
    colab_grp.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep the Colab VM running on exit (WARNING: continues burning CCUs!).",
    )
    colab_grp.add_argument(
        "--allow-any-gpu",
        action="store_true",
        help="Do not reject non-A100 GPUs if Colab attaches another accelerator.",
    )
    colab_grp.add_argument("--colab-sif", type=Path, default=None)
    colab_grp.add_argument("--no-apptainer", action="store_true")
    colab_grp.add_argument("--budget-script", type=Path, default=None)
    colab_grp.add_argument("--colab-config", type=Path, default=None)
    colab_grp.add_argument("--state-dir", type=Path, default=None)
    colab_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan, commands, and budget status without allocating any Colab VM.",
    )

    # Local & remote paths
    io_grp = parser.add_argument_group("Output & Dataset staging (local upload or remote VM paths)")
    io_grp.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Local output directory for synced checkpoints, reports, and colab_run.log.",
    )
    io_grp.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root,
        help="Helixa repo/worktree root to upload (defaults to this script's worktree).",
    )
    io_grp.add_argument(
        "--reference-helixa-dir",
        type=Path,
        default=default_ref,
        help="Local hf_release/helixa-k562 directory to upload (~10 MB) for live bootstrap parity.",
    )
    io_grp.add_argument("--no-reference-helixa", action="store_true")
    io_grp.add_argument(
        "--download-gse301246",
        action="store_true",
        help=(
            "Download GSE301246 v2_MH4 fold0..4 + test + hg19.fa.gz + ISM/Motif/Synthetic "
            "validation files directly on Colab (~1.5 GB in <60s over datacenter fiber)."
        ),
    )
    io_grp.add_argument(
        "--remote-setup-cmd",
        type=str,
        default=None,
        help=(
            "Optional shell command run inside Colab before training (e.g. gsutil/wget/hf "
            "download of GSE301246 into /content/k562_data)."
        ),
    )
    io_grp.add_argument("--local-csr-dir", type=Path, default=None)
    io_grp.add_argument("--remote-csr-dir", type=str, default=None)
    io_grp.add_argument("--local-bed-dir", type=Path, default=None)
    io_grp.add_argument("--remote-bed-dir", type=str, default=None)
    io_grp.add_argument("--local-reference-fasta", type=Path, default=None)
    io_grp.add_argument("--remote-reference-fasta", type=str, default=None)
    io_grp.add_argument("--local-train-tsv", type=Path, default=None)
    io_grp.add_argument("--remote-train-tsv", type=str, default=None)
    io_grp.add_argument("--local-test-tsv", type=Path, default=None)
    io_grp.add_argument("--remote-test-tsv", type=str, default=None)
    io_grp.add_argument("--local-parm-preds", type=Path, default=None)
    io_grp.add_argument("--remote-parm-preds", type=str, default=None)
    io_grp.add_argument("--parm-preds-key", type=str, default=None)
    io_grp.add_argument("--local-gse-ism-tsv", type=Path, default=None)
    io_grp.add_argument("--remote-gse-ism-tsv", type=str, default=None)
    io_grp.add_argument("--local-gse-motif-tsv", type=Path, default=None)
    io_grp.add_argument("--remote-gse-motif-tsv", type=str, default=None)
    io_grp.add_argument("--local-gse-synth-tsv", type=Path, default=None)
    io_grp.add_argument("--remote-gse-synth-tsv", type=str, default=None)
    io_grp.add_argument(
        "--remote-cache-csr-dir",
        type=str,
        default="/content/k562_csr_cache",
        help="In-VM CSR cache directory when loading from BED+FASTA.",
    )
    io_grp.add_argument("--fold-prefix", type=str, default="fold")
    io_grp.add_argument("--test-split", type=str, default="test")
    io_grp.add_argument("--target-col", type=str, default="Log2RPM_K562")
    io_grp.add_argument("--seq-col", type=str, default="sequence")
    io_grp.add_argument("--feat-col", type=str, default="FEAT")
    io_grp.add_argument("--sense-col", type=str, default="FEATsense")
    io_grp.add_argument("--feat-type-col", type=str, default="FEATtype")
    io_grp.add_argument("--max-rows", type=int, default=None)

    # Forwarded K562 training & benchmark options
    tr_grp = parser.add_argument_group(
        "K562 benchmark options (forwarded to benchmark_k562_training)"
    )
    tr_grp.add_argument("--n-total-folds", type=int, default=5)
    tr_grp.add_argument("--folds", type=int, nargs="+", default=None)
    tr_grp.add_argument("--epochs", type=int, default=12)
    tr_grp.add_argument("--batch-size", type=int, default=512)
    tr_grp.add_argument("--eval-batch-size", type=int, default=1024)
    tr_grp.add_argument("--lr-max", type=float, default=2e-3)
    tr_grp.add_argument("--lr-min", type=float, default=2e-5)
    tr_grp.add_argument("--weight-decay", type=float, default=0.02)
    tr_grp.add_argument("--grad-clip", type=float, default=2.0)
    tr_grp.add_argument("--patience", type=int, default=4)
    tr_grp.add_argument("--corr-weight", type=float, default=0.15)
    tr_grp.add_argument("--ema-decay-max", type=float, default=0.998)
    tr_grp.add_argument("--bn-resync-batches", type=int, default=32)
    tr_grp.add_argument("--final-bn-batches", type=int, default=64)
    tr_grp.add_argument("--num-workers", type=int, default=4)
    tr_grp.add_argument("--seed", type=int, default=42)
    tr_grp.add_argument("--log-interval-sec", type=float, default=30.0)
    tr_grp.add_argument("--seq-len", type=int, default=600)
    tr_grp.add_argument("--cell-type", type=str, default="K562")
    tr_grp.add_argument("--bootstrap-resamples", type=int, default=5000)
    tr_grp.add_argument("--max-helixa-drop", type=float, default=0.005)
    tr_grp.add_argument("--cleanroom-parm-margin", type=float, default=0.0)
    tr_grp.add_argument("--skip-gates", action="store_true")

    return parser


def _validate_dataset_args(args: argparse.Namespace) -> None:
    has_any = any(
        [
            args.download_gse301246,
            args.local_csr_dir,
            args.remote_csr_dir,
            args.local_bed_dir,
            args.remote_bed_dir,
            args.local_train_tsv,
            args.remote_train_tsv,
        ]
    )
    if not has_any:
        raise ValueError(
            "Provide a dataset source: --download-gse301246, --local-csr-dir / --remote-csr-dir, "
            "--local-bed-dir / --remote-bed-dir (+ reference FASTA), or "
            "--local-train-tsv / --remote-train-tsv."
        )
    if (args.local_bed_dir or args.remote_bed_dir) and not (
        args.local_reference_fasta or args.remote_reference_fasta
    ):
        raise ValueError(
            "BED inputs require --local-reference-fasta or --remote-reference-fasta."
        )


def _preview_remote_data_flags(args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    if args.download_gse301246:
        gse_dir = f"{REMOTE_DATA_DIR}/gse301246"
        flags.extend(
            [
                "--bed-dir",
                gse_dir,
                "--reference-fasta",
                f"{gse_dir}/hg19.fa.gz",
                "--gse-ism-tsv",
                f"{gse_dir}/GSE301246_ISM_validation.txt.gz",
                "--gse-motif-tsv",
                f"{gse_dir}/GSE301246_Motif_Insertion_Validation_Library_Data.txt.gz",
                "--gse-synth-tsv",
                f"{gse_dir}/GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz",
            ]
        )
    if args.local_csr_dir:
        flags.extend(["--csr-dir", f"{REMOTE_DATA_DIR}/csr"])
    elif args.remote_csr_dir:
        flags.extend(["--csr-dir", str(args.remote_csr_dir)])
    if args.local_bed_dir:
        flags.extend(["--bed-dir", f"{REMOTE_DATA_DIR}/bed"])
    elif args.remote_bed_dir:
        flags.extend(["--bed-dir", str(args.remote_bed_dir)])
    if args.local_reference_fasta:
        flags.extend(
            ["--reference-fasta", f"{REMOTE_DATA_DIR}/ref/{args.local_reference_fasta.name}"]
        )
    elif args.remote_reference_fasta:
        flags.extend(["--reference-fasta", str(args.remote_reference_fasta)])
    if args.local_train_tsv:
        flags.extend(["--train-tsv", f"{REMOTE_DATA_DIR}/tsv/{args.local_train_tsv.name}"])
    elif args.remote_train_tsv:
        flags.extend(["--train-tsv", str(args.remote_train_tsv)])
    if args.local_test_tsv:
        flags.extend(["--test-tsv", f"{REMOTE_DATA_DIR}/tsv/{args.local_test_tsv.name}"])
    elif args.remote_test_tsv:
        flags.extend(["--test-tsv", str(args.remote_test_tsv)])
    if args.local_parm_preds:
        flags.extend(["--parm-preds", f"{REMOTE_DATA_DIR}/extra/{args.local_parm_preds.name}"])
    elif args.remote_parm_preds:
        flags.extend(["--parm-preds", str(args.remote_parm_preds)])
    if args.parm_preds_key:
        flags.extend(["--parm-preds-key", str(args.parm_preds_key)])
    return flags


def run_colab_orchestrator(
    args: argparse.Namespace, client: ColabClient | None = None
) -> int:
    _validate_dataset_args(args)
    repo_root = Path(args.repo_root).resolve()
    local_out = Path(args.output_dir).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    ref_dir = (
        Path(args.reference_helixa_dir).resolve()
        if (args.reference_helixa_dir is not None and not args.no_reference_helixa)
        else None
    )
    has_ref = bool(ref_dir is not None and (ref_dir / "config.json").exists())

    cli = client or ColabClient(
        auth=args.auth,
        colab_sif=args.colab_sif,
        use_apptainer=not args.no_apptainer,
        budget_script=args.budget_script,
        colab_config=args.colab_config,
        state_dir=args.state_dir,
    )

    if args.dry_run:
        preview_cmd = build_remote_benchmark_cmd(
            args, _preview_remote_data_flags(args), has_reference_helixa=has_ref
        )
        print("=== DRY RUN (no Colab VM will be allocated) ===")
        print(f"  Apptainer SIF:    {cli.colab_sif or '(direct PATH colab)'}")
        print(f"  Budget script:    {cli.budget_script or '(none)'}")
        print(f"  Auth / Session:   --auth={args.auth} -s {args.session}")
        print(f"  Target GPU:       A100 {'80GB (--high-mem)' if args.high_mem else '40GB'}")
        retry_desc = (
            "INFINITE (Ctrl+C to stop)"
            if args.max_acquire_attempts == 0
            else str(args.max_acquire_attempts)
        )
        print(f"  A100 retries:     {retry_desc}")
        print(
            f"  Timeouts:         colab exec --timeout 0 | "
            f"wall cap={_fmt_duration(args.wall_timeout_sec)} | "
            f"heartbeat={args.heartbeat_sec:.0f}s | probe={args.probe_interval_sec:.0f}s"
        )
        print(f"  Local worktree:   {repo_root}")
        print(f"  Reference K562:   {ref_dir if has_ref else '(disabled)'}")
        print(f"  Local output dir: {local_out}")
        print(f"  Remote command:   {shlex.join(preview_cmd)}")
        return 0

    if cli.use_apptainer and (cli.colab_sif is None or not cli.colab_sif.exists()):
        raise FileNotFoundError(
            f"Colab Apptainer container not found: {cli.colab_sif}. "
            "Pass --colab-sif <path> or --no-apptainer."
        )
    if not cli.use_apptainer and shutil.which("colab") is None:
        raise FileNotFoundError("`colab` binary not found on PATH and Apptainer is disabled.")

    # Pre-flight auth verification (fail fast before entering infinite A100 loop)
    print(f"[{_utc_now()}] Pre-flight auth check (colab --auth={args.auth} whoami)...", flush=True)
    who = cli.run_colab(["whoami"], timeout=60.0)
    if who.returncode != 0:
        raise RuntimeError(
            f"Colab auth pre-flight failed (rc={who.returncode}):\n{who.stdout}\n{who.stderr}"
        )
    print(who.stdout.strip(), flush=True)

    # Display live CCU balance & estimated A100 hours before allocating
    st_res = cli.run_budget(["status"], timeout=60.0)
    if st_res is not None and st_res.stdout.strip():
        print(st_res.stdout.strip(), flush=True)

    stop_event = threading.Event()
    ctrl_c_count = {"n": 0}

    def _on_signal(signum: int, _frame: Any) -> None:
        ctrl_c_count["n"] += 1
        stop_event.set()
        if ctrl_c_count["n"] == 1:
            print(
                f"\n[{_utc_now()}] Received signal {signum} (Ctrl+C): stopping cleanly, "
                "syncing completed artifacts, and releasing Colab VM "
                "(press Ctrl+C again to skip download)...",
                flush=True,
            )
        else:
            print(
                f"\n[{_utc_now()}] Second Ctrl+C received: skipping download and forcing teardown.",
                flush=True,
            )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    wall_deadline = time.monotonic() + float(args.wall_timeout_sec)
    session_active = False
    final_rc = 130
    total_folds = len(args.folds) if args.folds is not None else int(args.n_total_folds)

    try:
        while not stop_event.is_set():
            if time.monotonic() >= wall_deadline:
                print(
                    f"[{_utc_now()}] Outer wall-clock timeout reached before starting cycle.",
                    flush=True,
                )
                final_rc = 124
                break

            # 1. Infinitely try to acquire a verified A100 until acquired or Ctrl+C
            if not session_active:
                acquire_a100_session(
                    cli,
                    session=args.session,
                    high_mem=args.high_mem,
                    retry_initial_sec=args.retry_initial_sec,
                    retry_max_sec=args.retry_max_sec,
                    attempt_timeout_sec=args.acquire_attempt_timeout,
                    probe_timeout_sec=120.0,
                    max_attempts=args.max_acquire_attempts,
                    allow_any_gpu=args.allow_any_gpu,
                    stop_event=stop_event,
                )
                session_active = True

            # 2. Stage code, deps, resume checkpoints, and dataset inputs
            stage_workspace_and_deps(
                cli,
                args.session,
                repo_root,
                local_out,
                reference_helixa_dir=ref_dir if has_ref else None,
                sync_timeout_sec=args.sync_timeout_sec,
            )
            remote_data_flags = stage_data_inputs(cli, args.session, args)
            remote_cmd = build_remote_benchmark_cmd(
                args, remote_data_flags, has_reference_helixa=has_ref
            )
            runner_text = render_remote_runner_script(
                remote_cmd,
                heartbeat_sec=args.heartbeat_sec,
                total_folds=total_folds,
            )

            # 3. Execute benchmark with --timeout 0 + live tracking + upkeep thread
            cycle_start_epoch = time.time()
            print(
                f"[{_utc_now()}] Launching K562 benchmark on Colab A100 (session='{args.session}', "
                f"wall_cap={_fmt_duration(wall_deadline - time.monotonic())})...",
                flush=True,
            )
            rc, tail_out, upkeep_stopped = execute_remote_with_upkeep(
                cli,
                args.session,
                runner_text,
                local_out,
                high_mem=args.high_mem,
                wall_deadline=wall_deadline,
                probe_interval_sec=args.probe_interval_sec,
                stop_below_ccu=args.stop_below_ccu,
                stop_event=stop_event,
            )

            # Always pull outputs before deciding next step (unless user pressed Ctrl+C twice)
            if ctrl_c_count["n"] < 2:
                download_all_outputs(
                    cli, args.session, local_out, timeout_sec=args.sync_timeout_sec
                )

            if stop_event.is_set():
                final_rc = 130
                break
            if upkeep_stopped:
                final_rc = 124
                break

            # Benchmark ran to completion (exit 0 = gates passed, fresh report = gate failure)
            report_json = local_out / "benchmark_report.json"
            fresh_report = (
                report_json.exists() and report_json.stat().st_mtime >= cycle_start_epoch - 5.0
            )
            if rc == 0 or fresh_report:
                final_rc = rc
                break

            # Otherwise check if disconnect / preemption occurred
            if is_disconnect_error(tail_out) or not args.no_auto_reacquire:
                gpu_alive = verify_session_gpu(cli, args.session, timeout_sec=60.0)
                if gpu_alive is not None:
                    print(
                        f"[{_utc_now()}] [recover] Session '{args.session}' still alive "
                        f"({gpu_alive}); restarting kernel and waiting 15s before --resume...",
                        flush=True,
                    )
                    cli.run_colab(["restart-kernel", "-s", args.session], timeout=90.0)
                    _interruptible_wait(15.0, stop_event, attempt=0)
                    continue

                print(
                    f"[{_utc_now()}] [recover] Session '{args.session}' was preempted/lost.",
                    flush=True,
                )
                cli.stop_session(args.session)
                print(cli.budget_log_stop(args.session).strip(), flush=True)
                session_active = False
                if args.no_auto_reacquire:
                    final_rc = rc
                    break
                print(
                    f"[{_utc_now()}] [recover] Re-entering infinite A100 acquisition loop "
                    "to resume remaining folds...",
                    flush=True,
                )
                continue

            final_rc = rc
            break

    except KeyboardInterrupt:
        final_rc = 130
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if session_active:
            if ctrl_c_count["n"] < 2 and not (local_out / "benchmark_report.json").exists():
                download_all_outputs(
                    cli, args.session, local_out, timeout_sec=min(120.0, args.sync_timeout_sec)
                )
            if args.keep_session:
                print(
                    f"[{_utc_now()}] Keeping Colab session '{args.session}' alive "
                    "(--keep-session). Remember to stop it to halt CCU burn!",
                    flush=True,
                )
            else:
                print(
                    f"[{_utc_now()}] Stopping Colab session '{args.session}'...",
                    flush=True,
                )
                cli.stop_session(args.session)
                stop_out = cli.budget_log_stop(args.session).strip()
                if stop_out:
                    print(stop_out, flush=True)

    report_md = local_out / "benchmark_report.md"
    if report_md.exists():
        print(f"\n[{_utc_now()}] Final report saved to: {report_md}", flush=True)
    return final_rc


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_colab_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
