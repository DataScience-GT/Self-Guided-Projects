"""Build each project's notebook from its answer key, and run answer keys to prove they work.

Every project folder holds two hand-written files:

    solution.py        the answer key, in "percent" cell format (VS Code and Jupytext run it cell by cell)
    requirements.txt   what the notebook installs in its first code cell

and one generated file, <folder>.ipynb, which students open.

Cell markers in solution.py:

    # %% [markdown]          prose; each line starts with "# "
    # %%                     code given to the student as-is
    # %% [exercise] Title    code the student writes: the notebook shows an empty cell
                             and hides this code behind a "Click for solution: Title" toggle

A line may end in "# smoke: <replacement>". The notebook drops the comment; --check swaps the
line for the replacement, so slow steps (epochs, sample sizes) run small on a CPU.

    python tools/build.py                 regenerate every notebook
    python tools/build.py --check 03      run project 03's answer key in a fresh kernel (smoke mode)
"""

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
REPO = "DataScience-GT/Self-Guided-Projects"
MARKER = re.compile(r"^# %%(?: \[(\w+)\])?\s*(.*)$")
SMOKE = re.compile(r"\s*# smoke: (.*)$")
# Projects that train or run models on a GPU. Their notebooks ask Colab for a free T4 runtime when opened.
GPU_PROJECTS = {"03", "06", "07", "08"}


def projects():
    return sorted(p for p in ROOT.iterdir() if (p / "solution.py").is_file())


def parse(source):
    cells = []
    for line in source.splitlines():
        m = MARKER.match(line)
        if m:
            cells.append([m.group(1) or "code", m.group(2).strip(), []])
        elif cells:
            cells[-1][2].append(line)
        elif line.strip():
            sys.exit(f"text before the first '# %%' marker: {line!r}")
    return [(kind, title, "\n".join(body).strip("\n")) for kind, title, body in cells]


def apply_smoke(code, smoke):
    lines = []
    for line in code.splitlines():
        m = SMOKE.search(line)
        if m:
            indent = line[: len(line) - len(line.lstrip())]
            line = indent + m.group(1) if smoke else line[: m.start()]
        lines.append(line)
    return "\n".join(lines)


def markdown(body):
    return "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())


def solution_toggle(title, code):
    # <pre> must start its line: CommonMark keeps blank lines inside a <pre> block.
    return (
        f"<details>\n<summary>Click for solution: <b>{html.escape(title)}</b></summary>\n\n"
        f"<pre><code>{html.escape(code)}</code></pre>\n</details>"
    )


def build(project, answers=False, smoke=False):
    """Student notebook by default; with answers=True, the runnable answer key used by --check."""
    cells = parse((project / "solution.py").read_text(encoding="utf-8"))
    reqs = (project / "requirements.txt").read_text(encoding="utf-8").split()
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    gpu = project.name[:2] in GPU_PROJECTS
    if gpu:
        # The same fields Colab saves after Runtime > Change runtime type > T4 GPU.
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"] = {"gpuType": "T4", "provenance": []}

    for i, (kind, title, body) in enumerate(cells):
        if kind == "markdown":
            nb.cells.append(new_markdown_cell(markdown(body)))
        elif kind == "code" or (kind == "exercise" and answers):
            nb.cells.append(new_code_cell(apply_smoke(body, smoke)))
        elif kind == "exercise":
            nb.cells.append(new_code_cell("# Write your code here.\n"))
            nb.cells.append(new_markdown_cell(solution_toggle(title, apply_smoke(body, False))))
        else:
            sys.exit(f"{project.name}: unknown cell kind [{kind}]")

        if i == 0 and not answers:
            # Right after the title cell: open-in-Colab badge, then the install cell.
            url = f"https://colab.research.google.com/github/{REPO}/blob/main/{project.name}/{project.name}.ipynb"
            badge = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"
            if gpu:
                badge += (
                    "\n\nThe Colab link opens this notebook on a free **T4 GPU**. If Colab says no GPU is available"
                    " (the free quota resets after a while), check *Runtime > Change runtime type* later, or keep"
                    " going on CPU with the smaller settings the notebook suggests."
                )
            nb.cells.append(new_markdown_cell(badge))
            # Quoted, or the shell reads "pkg>=6" as a redirect.
            nb.cells.append(new_code_cell("%pip install -q " + " ".join(f'"{r}"' for r in reqs)))
    # Fixed ids, so rebuilding an unchanged project leaves its notebook unchanged in git.
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i}"
    return nb


def check(project):
    from nbclient import NotebookClient

    nb = build(project, answers=True, smoke=True)
    work = ROOT / ".check" / project.name
    work.mkdir(parents=True, exist_ok=True)
    out = work / "answers.ipynb"
    # Run the kernel on this interpreter (the check venv's python), not whatever "python3" names on this machine.
    spec = ROOT / ".check" / "kernels" / "sgp-check"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "sgp-check", "language": "python",
    }))
    os.environ["JUPYTER_PATH"] = str(ROOT / ".check")
    try:
        NotebookClient(nb, timeout=3600, startup_timeout=600, kernel_name="sgp-check",
                       resources={"metadata": {"path": str(work)}}).execute()
    finally:
        nbformat.write(nb, out)
    print(f"PASS {project.name}: every cell ran. Outputs in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="PROJECT", help="folder name or its number prefix, e.g. 03")
    args = ap.parse_args()

    if args.check:
        matches = [p for p in projects() if p.name.startswith(args.check)]
        if len(matches) != 1:
            sys.exit(f"--check {args.check!r} matched {[p.name for p in matches]}")
        check(matches[0])
        return

    for project in projects():
        path = project / f"{project.name}.ipynb"
        nbformat.write(build(project), path)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
