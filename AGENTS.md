# GAIN contributor guide

## Objective
Make each manuscript panel independently reproducible from the archived plot inputs on a CPU. Keep all current figure numbers aligned with the manuscript.

## Project orientation
Read [README.md](README.md) for the figure index and [docs/README.md](docs/README.md) for inputs and validation. The saved plotting inputs are the reference for comparisons.

## Repository contribution contract
Keep master as the permanent branch. Use a temporary branch for each revision and retire it after review. Extend an existing renderer for layout changes. Preserve source data and document changes in docs/ with checks under test/.

## Repository constitution
- Canonical implementation: source lives under figures/ and code/. Use reproduce_figures.py as the shared figure launcher. Reuse the existing layout tools.
- Protected/generated paths and canonical output roots: Protect numerical inputs, reference images and third-party notices. Write regenerated figures under ignored build/. Keep weights, temporary work and run data outside version control.
- Acceptance commands: Keep durable method notes under docs/ and executable tests under test/. Run python -m unittest discover -s test and render the affected figures before submitting changes.

## Worktree and hosted Git hygiene
Keep local and hosted trees free of generated runs. Review the staged files and the remote target before publication. Preserve unrelated work.

## Documentation routing
Update the figure index in README.md when the list changes. Record numerical conventions and model inputs under docs/.
