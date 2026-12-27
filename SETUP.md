# DS 776 — Setting up

**Budget 45 minutes in week 1.** Week 1 is deliberately the lightest week of the term
so this has room to go wrong without costing you anything.

There are four ways to run this course. **Pick one** — the first that describes you.
Whichever you pick, every notebook is identical and every assignment is submitted the
same way.

| | You are | Path | GPU work runs |
|---|---|---|---|
| **A** | on a PC with an NVIDIA GPU (8 GB or more) | native install | on your own card |
| **B** | on your own computer, no GPU or a Mac | native install | submitted to the course pool |
| **C** | unable or unwilling to install things | Codespaces, in a browser | submitted to the course pool |
| **D** | locked out of everything else | Google Colab | in the Colab tab |

If you are not sure between A and B, do B. Then run `ds776_jobs.doctor()`, which will
tell you whether your machine qualifies for A, and switching later costs one command.

---

## Path A — your own NVIDIA GPU

Nothing in this course needs more than about **6 GB of VRAM**, so anything from roughly
8 GB up runs the entire term locally: no queue, no waiting, no cost. A gaming PC bought
in the last five years almost certainly qualifies.

```bash
git clone https://github.com/DataScienceUWL/DS776.git
cd DS776
python -m venv .venv && . .venv/Scripts/activate      # Windows
# python -m venv .venv && source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install ./ds776_jobs

python verify_setup.py
```

The CUDA wheels are about 2.5 GB, so give the install a few minutes.

**Windows users:** this works in plain Windows Python. You do not need WSL, Docker, or
Linux. If you already use WSL, install inside WSL instead and it works the same.

## Path B — your own computer, CPU only

Same thing with one word changed: `cpu` instead of `cu128`. The download is about
2.5 GB smaller and there are no drivers to match, which is why this is the path most
people should take.

```bash
git clone https://github.com/DataScienceUWL/DS776.git
cd DS776
python -m venv .venv && . .venv/Scripts/activate      # Windows
# python -m venv .venv && source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install ./ds776_jobs

python verify_setup.py
```

**This is not a degraded path.** Weeks 1 through 10 were built and tested on CPU.
The GPU work is submitted as a job from week 7 on, and a submitted job runs at the
same speed whatever you submitted it from.

**Apple Silicon:** use this path. Torch will find your `mps` device for small things;
the course does not depend on it.

## Path C — Codespaces, in a browser

If installing Python is a problem — a locked-down work laptop, a Chromebook, an
install that has already failed twice — open the repository in a GitHub Codespace. It
is the same environment as path B, prebuilt, running on GitHub's machines, reachable
from any browser.

1. Sign in to GitHub and apply for the **Student Developer Pack** at
   <https://education.github.com/pack> using your UWL email. Do this in week 1;
   approval is usually quick but not instant.
2. Open the course repository and click **Code → Codespaces → Create codespace**.
3. Wait for it to build the first time, then open any notebook.

Codespaces comes with a monthly allowance, counted in **core-hours**. On the 2-core
machine this course is configured for, each hour of use costs two core-hours:

| Your account | Core-hours / month | Hours of actual use |
|---|---|---|
| A free GitHub account | about **120** | about **60** |
| With the Student Developer Pack (which includes Pro) | about **180** | about **90** |

Hands-on work in this course runs four to five hours in a typical week, so **even the
free allowance is roughly three times what you need.** Applying for the pack is worth
doing and is not required.

Two habits keep you clear of the ceiling, and they guard **different** limits:

- **Stop your codespace when you finish for the day.** It keeps running — and keeps
  spending core-hours — if you only close the tab. Use the Codespaces menu → **Stop**.
  Do not leave a long cell running overnight in a browser tab.
- **Delete your codespace when you finish a week's work**, and create a fresh one next
  time. This is the one most people get wrong: **storage is counted for as long as the
  codespace exists, including while it is stopped.** The storage allowance is about
  15 GB-months and a codespace for this course occupies rather more than that if it sits
  there, so stopping is *not* the same as deleting. A fresh one opens ready to use,
  because the environment is prebuilt, and your notebooks live in your own repository —
  nothing is lost.

> These are GitHub's allowances, not something this course operates, and GitHub changes
> them from time to time. Check <https://github.com/features/codespaces> for the current
> terms. If they change in a way that matters, path B or D still works and nothing in
> your notebooks has to change.

## Path D — Google Colab

The last resort, and a completely legitimate one. Nothing is installed, it runs in a
browser, and it has a free GPU.

At the top of any notebook:

```python
!pip install -q transformers==4.56.1 datasets==4.0.0 torchinfo==1.8.0
!pip install -q "ds776-jobs @ git+https://github.com/DataScienceUWL/DS776@main#subdirectory=ds776_jobs"
```

Two things to watch. **Colab forgets everything when it disconnects**, so download your
notebook before you close it — a lost afternoon's work is the standard Colab injury.
And **Colab's free GPU comes and goes**; when it is gone, you get CPU, which is why
submitted jobs are still the reliable path for the heavy weeks.

---

## Your two keys

Neither is needed before week 6. Both come from Canvas.

| | What it is | Needed from |
|---|---|---|
| `DS776_JOB_KEY` | your access to the course GPU pool, with your own minute budget | week 7 |
| `OPENROUTER_API_KEY` | LLM API calls, about $10 of credit for the term | week 6 |

**Keys go in your environment, never in a notebook.** A key pasted into a cell ends up
in your submitted `.ipynb`, which is a file you hand to your instructor and, in the real
world, the single most common way credentials leak.

```bash
# macOS / Linux -- add to ~/.bashrc or ~/.zshrc
export DS776_JOB_KEY=ds776_xxxxxxxx
export OPENROUTER_API_KEY=sk-or-xxxxxxxx
```

```powershell
# Windows PowerShell, permanently
setx DS776_JOB_KEY "ds776_xxxxxxxx"
setx OPENROUTER_API_KEY "sk-or-xxxxxxxx"
```

In **Codespaces**, add them under your repository's
*Settings → Secrets and variables → Codespaces* instead, and they appear in every
codespace you open. In **Colab**, use the key icon in the left sidebar (Secrets), not a
cell.

If a key does leak, say so immediately — it is rotated in two minutes and nothing bad
happens. Hiding it is the only version of this that causes real trouble.

---

## Check it

```bash
python verify_setup.py
```

It names every version it found, tells you whether your GPU qualifies, and for anything
broken it prints the specific command that fixes it. A clean run ends with
*"Setup is good."*

It is normal for `DS776_JOB_KEY` and `OPENROUTER_API_KEY` to show as not set in week 1.

**If it fails:** run it again, read the `fix:` line, and if that does not do it, post
the whole output in Slack. The whole output — not "it didn't work" — is usually enough
for a one-line answer.
