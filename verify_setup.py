#!/usr/bin/env python3
"""DS 776 setup check. Run this first; run it again whenever something breaks.

Every check reports what it found, not just pass/fail, and says what to do about
a failure. Nothing here needs a GPU, a job key, or an API key -- those are
reported as information, because most of the course runs without them.

    python verify_setup.py
"""
from __future__ import annotations
import importlib, os, platform, sys
from pathlib import Path

G, R, Y, B, X = "\033[92m", "\033[91m", "\033[93m", "\033[94m", "\033[0m"
if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
    G = R = Y = B = X = ""

problems: list[str] = []
notes: list[str] = []


def ok(label, detail=""):
    print(f"  {G}OK{X}    {label:28} {detail}")


def bad(label, detail, fix):
    print(f"  {R}FAIL{X}  {label:28} {detail}")
    problems.append(f"{label}: {detail}\n        fix: {fix}")


def info(label, detail, note=""):
    print(f"  {B}--{X}    {label:28} {detail}")
    if note:
        notes.append(note)


print(f"\n{B}DS 776 setup check{X}")
print("=" * 62)

# --- Python ------------------------------------------------------------
v = sys.version_info
if v < (3, 10):
    bad("python", f"{platform.python_version()} is too old",
        "install Python 3.11, or open this repo in the devcontainer (see SETUP.md)")
else:
    ok("python", f"{platform.python_version()}  ({sys.executable})")

# --- the nine packages the course actually uses ------------------------
# Read the pins from requirements.txt rather than repeating them here. The
# hardcoded copy went stale when the pins were bumped to torch 2.14 and
# transformers 5.20, so a student who had installed EXACTLY the right versions
# was told seven of them were unverified. One source, no drift.
def _wanted(names=("torch", "torchvision", "transformers", "datasets",
                   "accelerate", "numpy", "pandas", "matplotlib", "torchinfo")):
    req = Path(__file__).with_name("requirements.txt")
    pins = {}
    if req.is_file():
        import re
        for n, v in re.findall(r"^([A-Za-z0-9_.-]+)==([0-9][^\s#]*)",
                               req.read_text(), re.M):
            pins[n.lower().replace("-", "_")] = v
    return {n: pins[n] for n in names if n in pins}


WANT = _wanted()
print()
for name, want in WANT.items():
    try:
        mod = importlib.import_module(name)
    except ImportError as e:
        bad(name, "not installed",
            f"pip install -r requirements.txt   ({e.__class__.__name__})")
        continue
    got = (getattr(mod, "__version__", "?") or "?").split("+")[0]
    if got == want:
        ok(name, got)
    else:
        # A mismatch is a warning, not a failure: the course mostly works on
        # neighbouring versions. It is recorded because when something DOES
        # break, this line is the first thing worth looking at.
        info(name, f"{got}  {Y}(verified against {want}){X}",
             f"{name} is {got}, not the verified {want} -- harmless until it isn't")

# --- can torch actually do arithmetic ---------------------------------
print()
try:
    import torch
    x = torch.randn(64, 64)
    y = (x @ x.T).sum().item()
    assert y == y  # not NaN
    ok("torch works", "64x64 matmul fine")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gb = round(p.total_memory / 1e9, 1)
        bf16 = p.major >= 8
        ok("your GPU", f"{p.name}, {gb} GB, bf16 {'yes' if bf16 else 'no'}")
        if gb >= 7.5:
            notes.append(f"Your {gb} GB GPU can run every job in this course "
                         f"locally -- no queue, no cost. Try ds776_jobs.doctor().")
        else:
            notes.append(f"Your GPU has {gb} GB; the heavier jobs will go to the "
                         f"course pool. That is normal.")
    else:
        info("your GPU", "none detected (CPU-only)",
             "No GPU here, which is expected and fine. GPU work is submitted; "
             "weeks 1-10 run on CPU anyway.")
except Exception as e:
    bad("torch works", f"{type(e).__name__}: {e}",
        "reinstall torch: pip install --force-reinstall torch==2.8.0")

# --- the two things that need the network ------------------------------
print()
try:
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained("distilbert-base-cased")
    n = len(t("Ada Lovelace met Charles Babbage.")["input_ids"])
    ok("hugging face", f"downloaded a tokenizer, {n} tokens")
except Exception as e:
    bad("hugging face", f"{type(e).__name__}: {str(e)[:60]}",
        "check your network; a proxy or VPN that blocks huggingface.co "
        "will stop every lesson")

# --- optional credentials ---------------------------------------------
print()
for var, what in [("DS776_JOB_KEY", "GPU pool access (Canvas)"),
                  ("OPENROUTER_API_KEY", "LLM calls (weeks 6-12)")]:
    val = os.environ.get(var)
    if val:
        ok(var, f"set, ends {val[-4:]}")
    else:
        info(var, "not set", f"{var} is unset -- needed for {what}")

try:
    import ds776_jobs
    _HAVE_JOBS = True
    ok("ds776_jobs", f"installed, a 6gb job would run on "
                     f"{ds776_jobs.where('6gb').upper()}")
except ImportError:
    _HAVE_JOBS = False
    info("ds776_jobs", "not installed",
         "ds776_jobs is missing -- you need it from week 7 on. See SETUP.md.")

# --- verdict -----------------------------------------------------------
print("=" * 62)
if problems:
    print(f"{R}{len(problems)} problem(s) to fix:{X}\n")
    for p in problems:
        print(f"  * {p}")
    print(f"\nStuck after trying the fix? Post the whole output of this script "
          f"in Slack.\n")
    sys.exit(1)

if _HAVE_JOBS:
    print(f"{G}Setup is good.{X} You can run every notebook in this course.")
else:
    print(f"{G}Setup is good.{X} Everything through week 6 will run. Weeks 7 "
          f"onward also need ds776_jobs -- see SETUP.md.")
if notes:
    print("\nWorth knowing:")
    for n in notes:
        print(f"  * {n}")
print()
