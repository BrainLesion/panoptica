# panoptica

Python package `panoptica` (Poetry): instance-wise segmentation quality metrics for 2D and 3D semantic and instance segmentation maps, with three core modules: instance approximator, instance matcher and instance evaluator (see README).

## Layout
- `panoptica/`: package. `panoptica/metrics/` holds one file per metric, `panoptica/utils/` holds edge-case handling and helpers, `panoptica/configs/` holds the configuration files.
- `unit_tests/`: pytest suite. `unit_tests_visual/`: visual checks. `examples/`: example notebooks and data. `benchmark/`: benchmark scripts. `docs/source/`: Sphinx documentation.
- `CONTRIBUTING.md` describes how to add a metric (steps in `panoptica/metrics/`, `panoptica/metrics/metrics.py`, `panoptica/panoptica_result.py`, `panoptica/utils/edge_case_handling.py`). Follow it when reviewing a new metric.

## Commands
```bash
poetry install --with test,lint
python -m pytest                                   # tests in unit_tests/
poetry run ruff check panoptica/                   # lint (CI)
poetry run ruff format --check panoptica/          # format check (CI)
poetry run mypy panoptica/                         # type check (CI)
pre-commit run --all-files                         # ruff, as in .pre-commit-config.yaml
```
Python >= 3.10. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- Metric formulas: check the formula against the documented definition (for example Dice, IoU, ASSD, clDice, normalized surface dice, and the panoptic quality values in `panoptica_result.py`), the denominators, and the edge cases (empty prediction, empty reference, both empty) that `edge_case_handling` covers.
- Matching: instance IDs, label 0 as background, and one-to-one versus many-to-one matching must stay consistent between matcher, evaluator and `panoptica_result.py`.
- Formatting is enforced by ruff and types by mypy in CI. `CONTRIBUTING.md` still mentions black, but CI and `.pre-commit-config.yaml` use ruff, so follow ruff.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: it is checked by ruff in CI.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`) consistent, and that new behavior has a test.
