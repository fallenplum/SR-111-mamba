# SR-111 | Battery degradation trajectory forecasting

This repository provides the SR-111 model, physical input transforms and scoring code. The local operator separates state selection from amplitude representation. It uses a cell's early charge span to scale current and accumulated charge for selection.

## Quick check

Use Python 3.10 or later with NumPy >= 1.22 and PyTorch >= 2.1. In this directory run `python check.py`. This CPU test uses generated mathematical inputs only. It checks the 100,525-parameter architecture, mask handling, fallback, the record-100 anchor, joint scaling, dense vs serial recurrence and scoring. It never trains a model. Do not interpret its predictions as battery results.

## Files and scope

- `views.py` fits channel scalers on source training cells and constructs R and N. Each input cell has float32 values of shape (100, 2, 150, 3) in volts, amperes and ampere-hours. A Boolean mask of shape (100, 2, 150) marks valid slots. The first 20 retained records determine the reference. The first phase has priority.
- `model.py` contains the patch encoder, dense masked Mamba-2, selective routing, cross-record stack and latent flow from the PCSA executed model snapshot. The standalone constructor assembles the modules without the private initializer service. Use `SelfReferenceFlow("SR-111")`. Other arms include SR-000 through SR-110, NORM, PM16 and FUSE.
- `metrics.py` interpolates 128 query predictions in encoded units and converts to SOH in FP32 for scoring. Use the original support mask intersected with confirmed capacity support. Average per-cell metrics across fitted runs, then within sources, then across sources for equal source weights.
- `protocol.py` supplies a compact reference objective and training loop for prepared folds. Pass an iterator of 32-cell effective batches and a source-validation callback. This is a reference adaptation, without the original microbatch scheduler or stored initializers. The fit loop has not been executed as part of this release.

## Data and evaluation

Obtain data from the original providers under their respective terms. The cohort covers CALCE, HUST, ISU_ILCC, MATR, MICH, RWTH, SNL, Stanford_2, Tongji and UL_PUR. Retain the first 100 processed records with masks, and supply encoded targets (SOH minus 0.8, divided by 0.2) and Boolean validity flags at records 1 through 5000. Exclude the held-out source from preprocessing statistics, training and checkpoint selection. The three-run comparison uses 31415, 2024 and 1234.

```python
from views import fit_scalers
from model import SelfReferenceFlow

# training_cells yields pairs (physical_viq, point_mask), one per source-training cell.
scalers = fit_scalers(training_cells)
net = SelfReferenceFlow().eval()
# Load a compatible state_dict here for a trained forecast.
result = net.forward_physical(batch_viq, batch_mask, *scalers)
```

The code provides an executable model and evaluation interface. Rebuilding published scores requires the same processed data, splits, support masks and fits. Raw data, the historical processed cohort, trained checkpoints, individual predictions, private infrastructure and third-party baselines are excluded. The provided code does not establish prospective performance from raw physical cycles.
