# Metrics

A list of all metrics currently supported by Panoptica.
- DSC: Dice Similarity Coefficient
- IoU: Intersection over Union
- clDSC: Centerline Dice
- ASSD: Average Symmetric Surface Distance
- RVD: Relative Volume Difference
- RVAE: Relative Absolute Volume Error
- HD: Hausdorff Distance
- HD95: Hausdorff Distance 95 Percentile
- CEDI: Center Distance
- NSD_DM: Normalized Surface Dice, DeepMind reference implementation


For instance-wise metrics:
- True Positives (tp)
- False Positives (fp)
- False Negatives (fn)

And most importantly, the panoptic metrics:
- Recognition Quality (rq)
- Segmentation Quality (sq)
- Panoptic Quality (pq)

These three original come from [arXiv: Panoptic Segmentation](https://arxiv.org/abs/1801.00868).


---
### Missing a metric? Write us an [github: issue](https://github.com/BrainLesion/panoptica/issues/new?assignees=&labels=&projects=&template=feature_request.md&title=New_Metric:)
Be sure to use the "metric" label.

<br/>
<br/>

# Metric Formulas

Formulas to calculate the different metrics

## Dice

$$
\text{DSC}(X,Y) = \frac{2 |X \cap Y|}{|X| + |Y|} \in [0,1]
$$
Represents an overlap score.

## Intersection over Union

$$
\text{IoU}(X,Y) = \frac{| X \cap Y | }{ |X \cup Y|} \in [0,1]
$$
Represents an overlap score. Is related to DSC, so giving both metrics doesn't really make sense (you can compute one with the other).

## Centerline Dice

Originally from [arXiv: clDice](https://arxiv.org/abs/2003.07311)

Represents an topology-preserving overlap score. Can be used as loss. Uses skeletonize and calculates the Dice coefficient on the skeletonized version of prediction and reference.

## Average Symmetric Surface Distance

$$
\text{ASSD}(X,Y) = \frac{\text{asd}(A,B) + \text{asd}(B,A)}{ |X| + |Y|} \in [0,\infty]
$$
with $\text{asd}(A, B)$ being the average surface distance from the border of $A$ to $B$:
$$
\text{asd}(A,B) = \sum_{a \in A}\min_{b \in B}\text{d}(a, b) \in [0,\infty]
$$
d(a,b) is the distance between both points.

ASSD is a typically good metric to report, as it shows whether errors are local or if the prediction has widespread noise voxels not even close to the reference.


## Relative (Voxel-)Volume Difference

$$
\text{RVD}(X,Y) = \frac{|X| - |Y|}{|Y|} \in [-\infty,\infty]
$$

The relative volume difference is the predicted volume of an instance in relation to the reference volume. For a journal, this might not be the most important metric. However, when the RVD is consistently positive, the predictions are oversegmenting. If negative, it is underpredicting (overall).

## Normalized Surface Dice (DeepMind)

Originally from [arXiv: Clinically Applicable Segmentation of Head and Neck Anatomy for Radiotherapy](https://arxiv.org/abs/1809.04430) (Nikolov et al., 2021). Panoptica uses a vendored copy of the reference implementation from [github: google-deepmind/surface-distance](https://github.com/google-deepmind/surface-distance).

$$
\text{NSD}_{\text{DM}}^{(\tau)}(X,Y) = \frac{\sum_{s \in S_X,\, d(s, S_Y) \le \tau} a(s) + \sum_{s \in S_Y,\, d(s, S_X) \le \tau} a(s)}{\sum_{s \in S_X} a(s) + \sum_{s \in S_Y} a(s)} \in [0,1]
$$

with $S_X$ and $S_Y$ being the surfaces of $X$ and $Y$, $d(s, S)$ the distance from surface element $s$ to the closest point of surface $S$, $a(s)$ the area (3D) or contour length (2D) of $s$, and $\tau$ the tolerance.

Represents the fraction of both surfaces that lies within the tolerance $\tau$ of the other surface. The surface is made of surface elements ("surfels"): every 2x2 (2D) or 2x2x2 (3D) voxel neighbourhood the boundary passes through contributes one surfel, located between voxels, whose length or area in physical units comes from a marching-squares / marching-cubes lookup table. Weighting by area makes the metric robust to anisotropic voxels and staircase boundaries.

- Supports 2D and 3D masks only, as DeepMind's method is defined for these. Panoptica passes `LabelPartGroup` (part label) data to spatial metrics as one-hot arrays with an extra label axis, and the extra axis is not spatial, so the per-instance `NSD_DM` scores raise a `ValueError` for part-label data, in 2D and 3D. The global score (`global_bin_nsd_dm`) is computed separately for each label channel, each a proper 2D/3D mask, and averaged, like the other global metrics.
- Distances and areas use `voxelspacing`, which must be given in the same axis order as the arrays.
- The tolerance $\tau$ is set with the `threshold` argument, in the unit of `voxelspacing`. It corresponds to `tolerance_mm` in DeepMind's implementation and is named `threshold` for consistency with `Metric.NSD`. It defaults to the minimum voxel spacing, or 0.5 if no voxel spacing is given (direct calls only: `Panoptica_Evaluator` always passes a voxel spacing, unit spacing if none is given, so its default is the smallest spacing), and can be changed when calling the metric directly, e.g. `Metric.NSD_DM(ref, pred, voxelspacing=(0.5, 0.5, 2.0), threshold=1.0)`.

Not to be confused with `Metric.NSD`, which uses a different implementation (border voxels counted equally, each direction normalized separately) and gives different values.

## Recognition Quality

$$
\text{RQ}(\text{tp},\text{fp}, \text{fn}) = \frac{\text{tp}}{\text{tp} + \frac{1}{2} \cdot (\text{fp} + \text{fn})} \in [0,1]
$$

It is the F1-score basically. Represents how well your instances match the references well (well = determined by threshold).

## Segmentation Quality

The segmentation quality is the average of all true positive metrics. So for sq_dsc, this is the average of all dice scores among the true positives in this prediction/reference pair.

As this metric is linked to another metric, we support all combinations of it. You can calculate the segmentation quality with IoU, DSC, clDSC, ASSD, and even RVD. 

For a metric $f$, we derive the Segmentation Quality (SQ):

$$
\text{SQ}_f(\text{TP}) = \sum_{(i_{\text{ref}}, i_{\text{pred}}) \in TP} \frac{f(i_{\text{ref}}, i_{\text{pred}})}{|TP|}
$$

## Panoptic Quality

$$
\text{PQ}_f(X,Y) = \text{SQ}_f \cdot \text{RQ} \in [0,1]
$$

Combines the F1-score of instances with the Segmentation Quality.
