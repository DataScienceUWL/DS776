"""Submit a GPU job from a machine that has no GPU.

    from ds776_jobs import submit
    submit("train.py", gpu="6gb", smoke=True)          # local, seconds, free
    job = submit("train.py", gpu="6gb", max_minutes=25, assignment="a09")
    job.wait(); print(job.metrics())

WHY THIS EXISTS. Weeks 1-6 of this course run on any laptop. From week 7 the work
needs a GPU for minutes at a time, and buying one, renting one by the hour, or
installing CUDA are all worse than borrowing one for exactly as long as the job
takes. You develop on your own machine, submit, and the result comes back.

WHAT YOU SUBMIT. A plain Python script with its dependencies declared at the top
(PEP 723, the `# /// script` block). It is the same script whether it runs on your
laptop or on a rented L4, which is the point: `smoke=True` runs it right here on a
mini-batch, free, and only when that works do you spend anything.

TWO THINGS THIS DELIBERATELY DOES NOT DO. It does not hide the cost -- every
submission prints the worst case before it asks for anything. And it does not
retry: a job that failed has usually failed for a reason you want to read.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

__all__ = ["submit", "where", "doctor", "smoke_mode", "output_dir", "work_dir",
           "Job", "LocalJob", "GPU_FLAVOR"]
__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# What a "gpu=" size actually buys.
#
# Verified against `hf jobs hardware` on 2026-12-27. Prices are per hour, in USD,
# and are what the course quotes to students -- if they move, this table is the
# one place to fix.
#
# Note 16gb -> l4x1 rather than t4-small. A T4 holds EXACTLY 16 GB, so a job that
# genuinely wants 16 GB of weights and activations will run out on one. The L4 is
# 24 GB for twice the price, which is the honest answer rather than a cheap one
# that OOMs twenty minutes in.
# ---------------------------------------------------------------------------
GPU_FLAVOR: dict[str, tuple[str, float]] = {
    "6gb":  ("t4-small", 0.40),   # 1x T4,  16 GB
    "12gb": ("t4-small", 0.40),   # 1x T4,  16 GB -- 12 fits with room
    "16gb": ("l4x1",     0.80),   # 1x L4,  24 GB -- see note above
    "24gb": ("l4x1",     0.80),   # 1x L4,  24 GB
}

# Minutes a torch job spends on setup before any of your code runs. Measured,
# not guessed: a probe on t4-small spent 288 s of a 300 s budget installing 29
# packages, printed its result, and was still killed as a timeout.
SETUP_MINUTES = 5

_G, _Y, _R, _X = "\033[92m", "\033[93m", "\033[91m", "\033[0m"


class JobError(RuntimeError):
    """A submission could not be made, or a job came back failed."""


# ---------------------------------------------------------------------------
# In-job helpers.
#
# These are imported by the job scripts themselves, which also carry their own
# fallbacks so they still work when run as a bare `python train.py`. Keep the
# behaviour identical to those fallbacks or the two drift apart.
# ---------------------------------------------------------------------------
def smoke_mode() -> bool:
    """True when running as a quick local rehearsal rather than the real thing."""
    return os.environ.get("DS776_SMOKE", "0") == "1"


def output_dir() -> Path:
    """Where a job writes results that should come back. Created if absent."""
    d = Path(os.environ.get("DS776_OUTPUT_DIR", "outputs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def work_dir() -> Path:
    """Scratch space inside the job. Not collected when the job ends."""
    d = Path(os.environ.get("DS776_WORK_DIR", "work"))
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Where a job would run
# ---------------------------------------------------------------------------
def _flavor(gpu: str) -> tuple[str, float]:
    try:
        return GPU_FLAVOR[gpu]
    except KeyError:
        raise JobError(
            f"gpu={gpu!r} is not one of {sorted(GPU_FLAVOR)}. "
            f"Ask for the smallest that fits -- it is also the cheapest."
        ) from None


def where(gpu: str = "6gb") -> str:
    """The hardware a job of this size would land on, e.g. 't4-small'."""
    return _flavor(gpu)[0]


def _hf() -> str:
    exe = shutil.which("hf") or str(Path(sys.executable).with_name("hf"))
    if not Path(exe).exists():
        raise JobError(
            "the `hf` command is missing. It comes with huggingface_hub:\n"
            "    pip install -r requirements.txt"
        )
    return exe


def _run(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    """Run an hf command. Never logs the environment -- it carries the token."""
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def _api():
    """The Hub client. Reads your token from wherever you logged in; this code
    never handles it, prints it, or puts it in a command line."""
    # The Jobs endpoints are marked experimental, and huggingface_hub warns
    # about that on every call. A student submitting homework can do nothing
    # with the warning except worry, and the course pins the version anyway, so
    # it is silenced here rather than in their notebook.
    os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")
    from huggingface_hub import HfApi
    return HfApi()


# ---------------------------------------------------------------------------
# Job handles
# ---------------------------------------------------------------------------
class LocalJob:
    """A smoke run. It already finished, on this machine, for nothing."""

    def __init__(self, script: str, returncode: int, out: str):
        self.script, self.returncode, self._out = script, returncode, out
        self.id = "local"

    @property
    def status(self) -> str:
        return "COMPLETED" if self.returncode == 0 else "ERROR"

    def wait(self, *_a, **_k) -> "LocalJob":
        return self

    def logs(self) -> str:
        return self._out

    def metrics(self) -> dict:
        # The file if the script wrote one, otherwise the last JSON line it
        # printed -- the same two places Job.metrics() looks. A smoke run and a
        # real run of the SAME script must report metrics the same way, or
        # smoke stops being a rehearsal for anything.
        return _metrics_from(output_dir()) or _metrics_from_logs(self._out)

    def __repr__(self) -> str:
        return f"<LocalJob {self.script} {self.status}>"


class Job:
    """A job running on Hugging Face. Poll it with wait().

    Everything here goes through the huggingface_hub API rather than the `hf`
    command. The first version shelled out, which cost two real bugs: `hf jobs
    inspect` prints TSV, not JSON, so every status came back UNKNOWN, and the
    job id had to be scraped from submission output where a loose pattern
    matched the namespace in an API URL instead. The library returns objects.
    """

    def __init__(self, job_id: str, script: str, flavor: str, rate: float,
                 max_minutes: int, namespace: str | None = None):
        self.id, self.script = job_id, script
        self.flavor, self.rate, self.max_minutes = flavor, rate, max_minutes
        self.namespace = namespace
        self._final: str | None = None

    # -- state ------------------------------------------------------------
    @property
    def status(self) -> str:
        if self._final:
            return self._final
        try:
            info = _api().inspect_job(job_id=self.id, namespace=self.namespace)
            st = getattr(info, "status", None)
            s = (getattr(st, "stage", None) or "UNKNOWN").upper()
        except Exception:
            return "UNKNOWN"
        if s in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            self._final = s
        return s

    def wait(self, poll: int = 15, quiet: bool = False) -> "Job":
        """Block until the job finishes, printing a dot per poll."""
        t0 = time.time()
        s = self.status
        while s in ("RUNNING", "SCHEDULING", "UPDATING", "UNKNOWN", "PENDING"):
            if time.time() - t0 > self.max_minutes * 60 + 300:
                print(f"\n{_Y}still going past max_minutes -- "
                      f"hf jobs logs {self.id}{_X}")
                break
            if not quiet:
                print(".", end="", flush=True)
            time.sleep(poll)
            s = self.status
        mins = (time.time() - t0) / 60
        if not quiet:
            colour = _G if s == "COMPLETED" else _R
            print(f"\n{colour}{s}{_X} after {mins:.1f} min "
                  f"(about ${mins / 60 * self.rate:.2f})")
            if s == "ERROR":
                print(f"{_Y}read the logs:{_X}  hf jobs logs {self.id}"
                      + (f" --namespace {self.namespace}" if self.namespace else ""))
        return self

    def logs(self, tail: int | None = None) -> str:
        try:
            return "\n".join(_api().fetch_job_logs(
                job_id=self.id, namespace=self.namespace, tail=tail))
        except Exception as e:
            return f"(could not fetch logs: {type(e).__name__}: {e})"

    def cancel(self) -> None:
        _api().cancel_job(job_id=self.id, namespace=self.namespace)

    def metrics(self) -> dict:
        """Whatever the job printed as its final JSON line.

        A job's filesystem is gone once it ends, so scripts print their results
        as one JSON object on the last line and we read it back from the log.
        """
        return _metrics_from_logs(self.logs())

    @property
    def url(self) -> str:
        ns = self.namespace or "me"
        return f"https://huggingface.co/jobs/{ns}/{self.id}"

    def __repr__(self) -> str:
        return f"<Job {self.id} {self.script} on {self.flavor}>"


def _metrics_from(d: Path) -> dict:
    f = Path(d) / "metrics.json"
    if f.is_file():
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def _metrics_from_logs(text: str) -> dict:
    """The last line that parses as a JSON object wins."""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                v = json.loads(line)
                if isinstance(v, dict):
                    return v
            except json.JSONDecodeError:
                continue
    return {}


# ---------------------------------------------------------------------------
# Submitting
# ---------------------------------------------------------------------------
def submit(script: str, gpu: str = "6gb", max_minutes: int = 20,
           assignment: str | None = None, smoke: bool = False,
           backend: str | None = None, persist: bool = False,
           dry_run: bool = False, env: dict[str, str] | None = None,
           namespace: str | None = None) -> Job | LocalJob:
    """Run `script` on a GPU and come back with a handle to it.

    gpu          one of "6gb", "12gb", "16gb", "24gb" -- the smallest that fits
    max_minutes  a hard stop. The job is killed at this point, so set it above
                 your estimate and below your patience.
    smoke        run on THIS machine on a mini-batch instead. Free, no queue,
                 and the thing to do first every single time.
    assignment   tags the job so it can be matched to your submission
    backend      "own" uses your own Hugging Face account and your own money.
                 The default uses the course pool.
    persist      keep the job's outputs on the Hub rather than only in the logs
    dry_run      print the command that would be submitted, submit nothing
    namespace    whose credit pays. Defaults to your own account; an org name
                 bills that org instead. Students never need this -- they are
                 deliberately NOT members of the course org, because HF has no
                 per-member spending cap and org members share one artifacts
                 bucket. Set DS776_NAMESPACE to avoid passing it every time.
    """
    path = Path(script)
    if not path.is_file():
        raise JobError(f"{script} is not here. Run this from the folder it is in.")

    # --- the rehearsal, which costs nothing ------------------------------
    if smoke:
        print(f"{_G}smoke run{_X} -- {script} on this machine, a mini-batch, free")
        e = {**os.environ, "DS776_SMOKE": "1", **(env or {})}
        p = subprocess.run([sys.executable, str(path)], env=e,
                           capture_output=True, text=True)
        sys.stdout.write(p.stdout[-4000:])
        if p.returncode != 0:
            sys.stdout.write(p.stderr[-4000:])
            print(f"{_R}the smoke run failed. Fix it here before you spend "
                  f"anything on a GPU.{_X}")
        return LocalJob(script, p.returncode, p.stdout + p.stderr)

    flavor, rate = _flavor(gpu)
    worst = max_minutes / 60 * rate

    # A job does not start working the moment it starts running. uv resolves and
    # downloads the script's dependencies first, and for anything importing
    # torch that is ~2.5 GB of CUDA wheels -- measured at 288 s on t4-small on
    # 2026-12-27. A max_minutes that looks generous for the COMPUTE can be
    # swallowed whole by the setup, and the job is then killed with "Job
    # timeout" having printed a perfectly correct answer. That exact run is why
    # this guard exists.
    if max_minutes < SETUP_MINUTES + 2:
        raise JobError(
            f"max_minutes={max_minutes} is too short to be meaningful.\n"
            f"  A job spends about {SETUP_MINUTES} minutes installing torch and "
            f"the CUDA libraries before your first line runs, so this would be "
            f"killed mid-setup and reported as a timeout.\n"
            f"  Use max_minutes={SETUP_MINUTES + 10} or more, or rehearse free "
            f"with submit(..., smoke=True)."
        )

    # --- the pool, which is not the instructor's to spend on a whim -------
    if backend != "own":
        url = os.environ.get("DS776_PROXY_URL")
        key = os.environ.get("DS776_JOB_KEY")
        if not (url and key):
            raise JobError(
                "the course pool needs DS776_PROXY_URL and DS776_JOB_KEY, and "
                "at least one is unset.\n"
                "  * get them from Canvas and put them in your environment, "
                "not in a notebook\n"
                "  * or rehearse for free first:  submit(..., smoke=True)\n"
                "  * or use your own Hugging Face account and your own money: "
                "submit(..., backend='own')"
            )
        raise JobError(
            "the course pool is not accepting jobs yet. Until it is, use "
            "smoke=True to rehearse, or backend='own' to run it on your own "
            "Hugging Face account."
        )

    # --- your own account, your own money --------------------------------
    ns = namespace or os.environ.get("DS776_NAMESPACE")
    name = f"ds776-{assignment or path.stem}"[:60]
    job_env = {"DS776_PERSIST": "1" if persist else "0", **(env or {})}
    labels = {"assignment": assignment} if assignment else None

    if dry_run:
        print(f"  run_uv_job({path.name!r}, flavor={flavor!r}, "
              f"timeout='{max_minutes}m', python='3.11', namespace={ns!r})")
        print(f"  would cost at most ${worst:.2f} ({max_minutes} min on "
              f"{flavor} at ${rate:.2f}/hr)")
        return LocalJob(script, 0, "dry run")

    print(f"submitting {script} to {_G}{flavor}{_X} "
          f"(${rate:.2f}/hr, at most {max_minutes} min = {_Y}${worst:.2f}{_X})"
          + (f", billed to {ns}" if ns else ""))
    try:
        info = _api().run_uv_job(
            str(path),
            flavor=flavor,
            timeout=f"{max_minutes}m",
            # Pin the interpreter to the one students actually have. The
            # default uv image is python3.12 while requirements.txt builds on
            # 3.11, and "it worked in the job" should mean "it works here".
            python="3.11",
            env=job_env,
            labels=labels,
            name=name,
            namespace=ns,
        )
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "402" in msg or "credit balance is insufficient" in msg.lower():
            raise JobError(
                "Hugging Face refused the job over payment, not over anything "
                "wrong with your script:\n"
                f"  {ns or 'your account'} has no prepaid credit left.\n"
                "  * on the course pool, tell the instructor\n"
                "  * on your own account, add credit at "
                "https://huggingface.co/settings/billing\n"
                "  * meanwhile submit(..., smoke=True) still runs free"
            ) from None
        raise JobError(f"submission refused:\n{msg[:1200]}") from None

    job_id = getattr(info, "id", None) or getattr(info, "job_id", None)
    if not job_id:
        raise JobError(f"submitted, but no job id came back: {info!r}")
    job = Job(job_id, script, flavor, rate, max_minutes, ns)
    print(f"  job {job_id}\n  {job.url}")
    return job


def _job_id_from(text: str) -> str | None:
    """Pull the job id out of whatever the CLI printed."""
    import re
    # A job id is 24 hex characters. Match THAT first: the submission output
    # also contains the API URL .../api/jobs/<namespace>, and a looser
    # "/jobs/(...)" pattern happily returns the namespace instead -- which it
    # did, producing a handle that pointed at nothing.
    for pat in (r"\b([0-9a-f]{24})\b",
                r"\bJob ID[:= ]+([A-Za-z0-9_-]{6,})",
                r"/jobs/(?:[\w-]+/)?([0-9a-f]{24})\b",
                r"\b(job_[A-Za-z0-9]{6,})\b"):
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return None


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------
def doctor() -> bool:
    """Check everything a submission needs, and say what is missing."""
    ok = True

    def line(good, label, detail):
        nonlocal ok
        ok = ok and good
        print(f"  {_G+'OK  '+_X if good else _Y+'--  '+_X} {label:22} {detail}")

    print("ds776_jobs doctor")
    print("-" * 62)
    line(True, "version", __version__)

    try:
        exe = _hf()
        v = _run([exe, "version"]).stdout.strip().splitlines()
        line(True, "hf command", (v[-1] if v else exe)[:44])
    except JobError as e:
        line(False, "hf command", str(e).splitlines()[0])
        print("-" * 62)
        return False

    p = _run([_hf(), "auth", "whoami"])
    if p.returncode == 0 and p.stdout.strip():
        line(True, "hugging face", p.stdout.strip().splitlines()[0][:44])
    else:
        line(False, "hugging face", "not logged in -- run: hf auth login")

    url, key = os.environ.get("DS776_PROXY_URL"), os.environ.get("DS776_JOB_KEY")
    line(bool(url and key), "course pool",
         "configured" if (url and key) else
         "not configured (smoke=True and backend='own' still work)")

    print(f"\n  a 6gb job runs on {where('6gb')}, a 24gb job on {where('24gb')}")
    print("  rehearse free with:  submit('train.py', gpu='6gb', smoke=True)")
    print("-" * 62)
    return ok


if __name__ == "__main__":
    sys.exit(0 if doctor() else 1)
