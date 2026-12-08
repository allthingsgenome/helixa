"""Unit & integration tests for scripts/run_k562_benchmark_colab.py (no live VMs)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any

import pytest


def _load_wrapper_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_k562_benchmark_colab.py"
    spec = importlib.util.spec_from_file_location("run_k562_benchmark_colab", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_colab_client_command_shapes_and_global_flag_placement(tmp_path: Path) -> None:
    mod = _load_wrapper_module()
    fake_sif = tmp_path / "google-colab-cli.sif"
    fake_sif.write_bytes(b"sif")
    fake_budget = tmp_path / "colab_budget.py"
    fake_budget.write_text("# budget\n", encoding="utf-8")
    fake_cfg = tmp_path / "agent.json"
    fake_state = tmp_path / "state"

    cli_adc = mod.ColabClient(
        auth="adc",
        colab_sif=fake_sif,
        use_apptainer=True,
        budget_script=fake_budget,
        colab_config=fake_cfg,
        state_dir=fake_state,
    )
    c_cmd = cli_adc.colab_cmd(["new", "-s", "k562", "--gpu", "A100"])
    # Global flags (--auth, --config) MUST precede subcommand ("new")
    assert c_cmd[:3] == ["apptainer", "exec", str(fake_sif)]
    assert c_cmd.index("--auth=adc") < c_cmd.index("new")
    assert c_cmd.index("--config") < c_cmd.index("new")

    b_cmd = cli_adc.budget_cmd(["log-start", "--session", "k562", "--gpu", "A100"])
    assert b_cmd is not None
    assert b_cmd.index("--auth") < b_cmd.index("log-start")
    assert b_cmd.index("--colab-config") < b_cmd.index("log-start")
    assert b_cmd.index("--state-dir") < b_cmd.index("log-start")

    # Direct PATH mode (no apptainer)
    cli_direct = mod.ColabClient(auth="adc", use_apptainer=False, budget_script=fake_budget)
    assert cli_direct.colab_cmd(["whoami"]) == ["colab", "--auth=adc", "whoami"]


def test_acquire_a100_retries_503_timeout_non_a100_and_stops_on_ctrl_c_or_auth() -> None:
    mod = _load_wrapper_module()

    class _FakeClient:
        auth = "adc"

        def __init__(self, new_outcomes: list[Any], gpu_outcomes: list[str | None]) -> None:
            self.new_outcomes = list(new_outcomes)
            self.gpu_outcomes = list(gpu_outcomes)
            self.stops: list[str] = []
            self.log_starts: list[tuple[str, bool]] = []
            self.new_calls = 0

        def run_colab(
            self,
            subargs: list[str],
            *,
            timeout: float | None = None,
            extra_env: dict[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            assert subargs[0] == "new"
            assert extra_env == {"COLAB_CLI_ASSIGN_RETRIES": "1"}
            self.new_calls += 1
            out = self.new_outcomes.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

        def exec_python(
            self, session: str, code: str, *, timeout_flag: int = 120, host_timeout: float = 180.0
        ) -> subprocess.CompletedProcess[str]:
            gpu = self.gpu_outcomes.pop(0)
            txt = f"GPU_PROBE:{gpu or 'NONE'}\n"
            return subprocess.CompletedProcess(["colab"], 0, stdout=txt, stderr="")

        def stop_session(self, session: str, *, timeout: float = 90.0) -> bool:
            self.stops.append(session)
            return True

        def budget_log_start(self, session: str, high_mem: bool) -> None:
            self.log_starts.append((session, high_mem))

    # Scenario 1: 503 -> TimeoutExpired -> T4 downgrade -> verified A100 succeeds on attempt 4
    fake1 = _FakeClient(
        new_outcomes=[
            subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="HTTP 503 capacity"),
            subprocess.TimeoutExpired(["colab"], 180.0),
            subprocess.CompletedProcess(["colab"], 0, stdout="assigned", stderr=""),
            subprocess.CompletedProcess(["colab"], 0, stdout="assigned", stderr=""),
        ],
        gpu_outcomes=[
            "Tesla T4, 15360 MiB",
            "NVIDIA A100-SXM4-40GB, 40960 MiB",
        ],
    )
    recorded_waits: list[float] = []
    orig_wait = mod._interruptible_wait

    def _spy_wait(delay_sec: float, stop_event: threading.Event, attempt: int) -> None:
        recorded_waits.append(delay_sec)

    mod._interruptible_wait = _spy_wait
    try:
        gpu = mod.acquire_a100_session(
            fake1,
            session="s1",
            high_mem=False,
            retry_interval_sec=30.0,
            attempt_timeout_sec=5.0,
            probe_timeout_sec=5.0,
            max_attempts=0,  # infinite mode
            allow_any_gpu=False,
            stop_event=threading.Event(),
        )
    finally:
        mod._interruptible_wait = orig_wait
    assert "A100" in gpu
    assert fake1.new_calls == 4
    assert len(fake1.stops) == 3  # 503 cleanup + timeout cleanup + T4 release
    assert recorded_waits == [30.0, 30.0, 30.0]  # fixed 30s, never increases
    assert fake1.log_starts == [("s1", False)]

    # Scenario 2: Fatal 401 auth error must fail fast on attempt 1 (never spin infinitely)
    fake_auth = _FakeClient(
        new_outcomes=[
            subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="HTTP 401 Unauthorized"),
        ],
        gpu_outcomes=[],
    )
    with pytest.raises(RuntimeError, match="Fatal Colab authentication error"):
        mod.acquire_a100_session(
            fake_auth,
            session="s_auth",
            high_mem=False,
            retry_interval_sec=0.0,
            attempt_timeout_sec=5.0,
            probe_timeout_sec=5.0,
            max_attempts=0,
            allow_any_gpu=False,
            stop_event=threading.Event(),
        )
    assert fake_auth.new_calls == 1

    # Scenario 3: Ctrl+C (stop_event set) interrupts infinite retry immediately
    stop_ev = threading.Event()
    calls_before_stop = {"n": 0}

    class _Infinite503Client(_FakeClient):
        def run_colab(
            self,
            subargs: list[str],
            *,
            timeout: float | None = None,
            extra_env: dict[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            calls_before_stop["n"] += 1
            if calls_before_stop["n"] >= 2:
                stop_ev.set()
            return subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="HTTP 503 busy")

    fake_inf = _Infinite503Client([], [])
    with pytest.raises(KeyboardInterrupt):
        mod.acquire_a100_session(
            fake_inf,
            session="s_inf",
            high_mem=False,
            retry_interval_sec=0.01,
            attempt_timeout_sec=5.0,
            probe_timeout_sec=5.0,
            max_attempts=0,
            allow_any_gpu=False,
            stop_event=stop_ev,
        )
    assert calls_before_stop["n"] == 2


def test_package_worktree_and_in_vm_heartbeat_runner_execution(tmp_path: Path) -> None:
    mod = _load_wrapper_module()
    repo_root = Path(__file__).resolve().parents[1]
    tar_p = tmp_path / "pkg.tar.gz"
    info = mod.package_worktree_tarball(repo_root, tar_p, reference_helixa_dir=None)
    assert info["size_bytes"] > 1000
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    assert "pyproject.toml" in names
    assert "scripts/benchmark_k562_training.py" in names
    assert any(n.startswith("src/helixa/") for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    # Execute the rendered in-VM runner locally against a quiet child to prove heartbeats fire
    out_dir = tmp_path / "vm_out"
    pgid_file = out_dir / "runner.pgid"
    child_cmd = [
        sys.executable,
        "-u",
        "-c",
        "import time; print('START', flush=True); time.sleep(1.3); print('DONE', flush=True)",
    ]
    runner_src = (
        mod._REMOTE_RUNNER_TEMPLATE.replace("__CMD_JSON__", json.dumps(child_cmd))
        .replace("__OUT_DIR_JSON__", json.dumps(str(out_dir)))
        .replace("__PGID_FILE_JSON__", json.dumps(str(pgid_file)))
        .replace("__HEARTBEAT_SEC__", "0.4")
        .replace("__TOTAL_FOLDS__", "5")
    )
    runner_py = tmp_path / "runner.py"
    runner_py.write_text(runner_src, encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(runner_py)],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "START" in res.stdout and "DONE" in res.stdout
    assert "[heartbeat " in res.stdout
    assert "folds_done=0/5" in res.stdout
    assert not pgid_file.exists()
    assert (out_dir / "train.log").exists()


def test_sync_fold_checkpoint_uses_contents_api_only_and_atomic_order(tmp_path: Path) -> None:
    mod = _load_wrapper_module()
    downloaded: list[str] = []

    class _DownloadOnlyClient:
        def exec_python(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("sync_fold_checkpoint must NEVER call exec_python on busy kernel")

        def run_colab(
            self, subargs: list[str], *, timeout: float | None = None
        ) -> subprocess.CompletedProcess[str]:
            assert subargs[0] == "download"
            remote_p = subargs[3]
            local_p = Path(subargs[4])
            downloaded.append(Path(remote_p).name)
            local_p.write_text("ok", encoding="utf-8")
            return subprocess.CompletedProcess(["colab"], 0, stdout="", stderr="")

    ok = mod.sync_fold_checkpoint(
        _DownloadOnlyClient(), "sess", fold_id=2, local_output_dir=tmp_path
    )
    assert ok is True
    # config.json must be downloaded AFTER fold2.safetensors & history.json (atomic resume marker)
    assert downloaded.index("fold2.safetensors") < downloaded.index("config.json")
    assert downloaded.index("history.json") < downloaded.index("config.json")
    assert (tmp_path / "folds" / "fold2" / "config.json").exists()
    assert not list((tmp_path / "folds" / "fold2").glob("*.part"))


def test_colab_wrapper_dry_run_and_validation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "run_k562_benchmark_colab.py"

    # Dry-run succeeds with exit 0 and prints infinite retry + timeout 0 details
    res = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out"),
            "--remote-csr-dir",
            "/content/k562_csr",
            "--session",
            "test-k562",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "DRY RUN" in res.stdout
    assert "INFINITE every 30s (Ctrl+C to stop)" in res.stdout
    assert "colab exec --timeout 0" in res.stdout
    assert "--csr-dir /content/k562_csr" in res.stdout
    assert "--resume" in res.stdout

    # Validation rejects missing dataset input
    mod = _load_wrapper_module()
    parser = mod.build_arg_parser()
    bad_args = parser.parse_args(["--output-dir", str(tmp_path / "out"), "--dry-run"])
    with pytest.raises(ValueError, match="Provide a dataset source"):
        mod.run_colab_orchestrator(bad_args)

    # --download-gse301246 + .npz PARM preds dry-run
    fake_npz = tmp_path / "test_predictions.npz"
    fake_npz.write_bytes(b"npz")
    res2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry-run",
            "--download-gse301246",
            "--local-parm-preds",
            str(fake_npz),
            "--output-dir",
            str(tmp_path / "out_gse"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    assert "--bed-dir /content/k562_data/gse301246" in res2.stdout
    assert "--parm-preds /content/k562_data/extra/test_predictions.npz" in res2.stdout
