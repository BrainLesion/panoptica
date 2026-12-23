# Vendored: DeepMind surface-distance

This folder contains a copy of the reference implementation of the Surface Dice
(Nikolov et al., 2021) from Google DeepMind.

- Source: https://github.com/google-deepmind/surface-distance
- Commit: `ab4f900a207aece549bc9befb19d8904f302a99f`
- License: Apache License 2.0 (see [LICENSE](LICENSE)), Copyright 2018 Google Inc.

## Files

| File | Origin | Changes |
|---|---|---|
| `lookup_tables.py` | `surface_distance/lookup_tables.py` | none |
| `metrics.py` | `surface_distance/metrics.py` | `ndimage.filters.correlate` → `ndimage.correlate` and `ndimage.morphology.distance_transform_edt` → `ndimage.distance_transform_edt` (same functions; the old namespaces are deprecated and removed in SciPy 2.0) |
| `__init__.py` | new | exposes the functions panoptica uses |

The code is kept otherwise verbatim (including DeepMind's 2-space indentation) so it can be
diffed against upstream; it is excluded from ruff (lint and format) in `pyproject.toml`. DeepMind's own
tests (`surface_distance_test.py`, which depend on `absl`) are not copied; the cases
panoptica relies on are reproduced in `unit_tests/test_metrics.py`.

Panoptica's wrapper around this code is
[`panoptica/metrics/normalized_surface_dice_deepmind.py`](../normalized_surface_dice_deepmind.py).
