"""Render one or more GAIN figures in isolation, leaving all inputs unchanged."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
# directory: (source, output produced inside the temporary working copy)
TASKS = {
    "fig01": ("fig1.tex", "fig1.pdf"),
    "fig02": ("fig2.py", "fig2_prior.pdf"),
    "fig03": ("render.py", "fig8_local_response.pdf"),
    "fig04": ("render.py", "fig4_coldstart_four_maps_contours.pdf"),
    "fig05": ("render.py", "results/fig3_gmcore.pdf"),
    "fig06": ("render.py", "fig5_ensemble_evolution.pdf"),
    "fig07": ("render.py", "fig7_long_term_cycling.pdf"),
    "fig08": ("render.py", "fig10_physical_balance.pdf"),
    "fig09": ("render.py", "fig9_spatial_match.pdf"),
    "fig10": ("render.py", "fig6_observation_sensitivity.pdf"),
    "rev04": ("../fig04/render.py", "fig4_coldstart_four_maps_contours.pdf"),
    "rev06": ("Figure6.py", "Figure6.pdf"),
    "rev08": ("render.py", "fig8_physical_balance.pdf"),
    "S1": ("plot_s1.py", "figS1_cycling_diagnostics.png"),
    "cold10": ("Figure9.py", "Figure9.pdf"),
    "gfs": ("plot.py", "GFS_GAIN_5h.pdf"),
    "rev01": ("labels.py", "schematic.pdf"),
}


def render(key, workspace):
    script, product = TASKS[key]
    src = FIGURES / key
    work = workspace / key
    shutil.copytree(src, work)
    # Use exactly the same map code for both noise settings.
    target = work / Path(script).name
    if key == "rev04":
        shutil.copyfile(src / script, target)
    command = [sys.executable, "-B", target.name]
    if script.endswith(".tex"):
        command = ["pdflatex", "-no-shell-escape", "-halt-on-error",
                   "-interaction=nonstopmode", script]
    env = dict(os.environ, MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join(map(str, (FIGURES, FIGURES / "plot_style"))),
               CARTOPY_DATA_DIR=str(FIGURES / "cartopy"), OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(command, cwd=work, env=env, check=True)
    source = work / product
    magic = b"%PDF-" if source.suffix == ".pdf" else b"\x89PNG"
    if not source.read_bytes().startswith(magic):
        raise ValueError(f"Unexpected output for {key}")
    out = ROOT / "build" / (key + source.suffix)
    out.parent.mkdir(exist_ok=True)
    shutil.copyfile(source, out)
    print(f"{key} -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", choices=["all", *TASKS])
    args = parser.parse_args()
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(FIGURES / "plot_style", Path(tmp) / "plot_style")
        for key in (TASKS if "all" in args.keys else dict.fromkeys(args.keys)):
            print(f"Rendering {key}", flush=True)
            try:
                render(key, Path(tmp))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"{key} failed: {exc}", file=sys.stderr)
                failed.append(key)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
