# EcoSort AI demonstration · 3–5 minutes

## Prepare before the demonstration

- Use the reference Windows environment: Python 3.11.9 (64-bit), Node 24.14.1,
  npm 11.11.0, installed `.venv` requirements and `frontend/node_modules` from `npm ci`.
- Supply all three trained checkpoints, training histories/summaries, stage checkpoints,
  alphabetical mapping and matching `reports/evaluation_v2/` artifacts listed in README.
  Preserve the original v1.0.0 artifacts. A fresh clone alone
  cannot classify. Do not train, acquire data or rerun evaluation during the demo.
- Prepare a **new JPEG/PNG outside TrashNet**, under 5 MiB and 20 million pixels.
  Photograph one everyday item in good light. Do not promise a particular prediction.
- For production-preview, build explicitly beforehand with
  `npm --prefix frontend run build`. Ensure ports 8000 and 5173 are free.

Start from the repository root:

```powershell
.\scripts\start.ps1 -Mode ProductionPreview
```

Development is also available with `-Mode Development`. Keep the terminal open.
Visit http://127.0.0.1:8000/api/health (or use `Invoke-RestMethod`); confirm
`ready: true`, `inference_ready: true`, and `metrics_ready: true`. Visit
`/api/experiments` and confirm `status: ok` for complete Insights. If degraded,
resolve the reported missing/inconsistent local artifacts before the timed demo.
A legacy two-model evaluation directory is explicitly degraded: ResNet50 metrics
and history remain unavailable. Data from other runs is never substituted. Missing
checkpoints disable only the relevant option; there is no automatic model fallback.
API documentation is at http://127.0.0.1:8000/docs.

## 0:00–1:30 · Classify, then compare

1. Open http://127.0.0.1:5173. Introduce the goal: a sorting aid for six material
   categories, not a guarantee of recyclability. Point out the connected status.
2. Upload the prepared new photo. Show the preview and the explicit model choice.
   MobileNetV2 remains the default balanced option; there is no
   automatic fallback if it is unavailable.
3. Press **Classify image**. Describe only the result actually returned: predicted
   category, six probabilities, sorting recommendation and disclaimer. If it is
   wrong, discuss that limitation openly rather than substituting an invented result.
4. Explain that confidence is the maximum Softmax probability, not guaranteed
   correctness or calibrated certainty. Inference time covers the model call and
   output materialization, not upload, decoding, resizing or total request latency.
5. Press **Compare with Custom CNN** to classify the **same image**. Compare the
   actual category, confidence and duration without assuming which model wins this
   individual example. Then press **Compare with ResNet50** for the same image.
   Wait for each request to finish. CNN has the fastest measured inference,
   MobileNetV2 balances performance/cost, and ResNet50 has the highest measured
   classification accuracy in the supplied evaluation. No image is saved.

## 1:30–3:00 · Read the evidence

1. Open **Model Insights**. Show actual held-out accuracy, macro precision/recall/F1,
   test loss and per-class metrics. Explain why macro F1 matters with imbalanced classes.
2. Open the raw confusion matrix: **rows are actual labels; columns are predictions**.
   The diagonal is correct classifications. Toggle **Row-normalized** to compare the
   share of outcomes within each actual class; each supported row sums to 100%.
3. Show three-model CPU mean/median/p95 latency and model footprint, including
   training batch sizes (CNN/MobileNetV2 32, ResNet50 16). Checkpoint size measures
   disk storage, not runtime RAM. The benchmark uses the
   same single image, batch size 1, five warm-ups and 30 timed calls, excluding model
   loading and preprocessing. Hardware and shared CPU load affect timing.
4. Show training/validation accuracy and loss curves. MobileNetV2 feature extraction
   ends at epoch 10; fine-tuning begins at epoch 11 in these recorded artifacts.
   Select ResNet50 and show its independent history and boundary (also epoch 11
   in the supplied run). Boundaries come from API history, not an assumed constant.
   Explain that the backbone was first frozen, then its last 30 layers were eligible
   for fine-tuning except BatchNormalization. The optimizer was recompiled at a
   lower learning rate; the best checkpoint was selected across both stages by
   validation loss. Do not treat the test set as a tuning tool.

## 3:00–4:00 · Explain the project and limitations

Open **About**. Show TrashNet's 2,527 images, six classes and the recorded
1,767/381/379 train/validation/test split. Contrast the four-block Custom CNN with
MobileNetV2's inverted residuals/depthwise separable convolutions and ResNet50's
residual connections/bottleneck blocks. Both use ImageNet transfer learning and a
shared six-class head. Inputs remain RGB [0,255]: CNN rescales by 1/255,
MobileNetV2 rescales to [-1,1], and ResNet50 converts to BGR and subtracts ImageNet
means inside the saved model. Explain accuracy versus computational cost.

Mention the small, mostly plain-background dataset, paper/trash imbalance, three
exact duplicate pairs with conflicting labels retained within single splits,
possible near duplicates, and uncertainty on clutter, lighting and unfamiliar
packaging. Classification cannot determine contamination, local collection rules
or disposal safety. The interface classifies a single image; it does not localize
multiple objects. Point to the public repository for the implementation.

## Optional camera segment and fallback · up to 1 minute

Use **Use camera** only if physical camera permission and hardware are available.
Capture one item or cancel, showing that closing stops the preview. If permission
is denied or no camera is present, explain the visible message, close the camera,
and select the prepared new photo with **Choose an image**. Continue the same
three-model comparison. Physical-camera capture and ResNet50 inference have been verified. Use adequate lighting and remember that correct predictions are not guaranteed.
Simulated lifecycle tests additionally cover delayed permissions,
duplicate capture prevention and camera resource cleanup.

Finish by showing light/dark theme switching if useful. In the launcher terminal,
press **Q** or **Ctrl+C**; it stops only the services it started. No academic report,
presentation, public deployment or new scientific result is produced by this demo.
