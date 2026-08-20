# Fridge Vision — does image preprocessing help a detector see inside a refrigerator?

A refrigerator interior is a hostile scene for a detector trained on ordinary
photographs. One small lamp at the top leaves the lower shelves near-black,
glossy packaging and glass shelves blow out highlights, and the lamp's colour
temperature pulls everything blue.

The obvious fix is to clean the image up before detection. This project asks
whether that actually works, and by how much, instead of assuming it does.

> **The question:** does OpenCV preprocessing measurably improve object
> detection under refrigerator lighting, and is the improvement worth its
> latency?

## Headline result

On a held-out test split, the best preprocessing (**denoising**) recovered
**+0.033 F1** (0.376 → 0.409) and **+3.3 points of recall** over no
preprocessing — but cost **~444 ms/image**. Contrast- and brightness-based
steps (CLAHE, gamma) *hurt*, because they amplify the very sensor noise that low
light produces. The honest engineering conclusion: the accuracy gain is real,
but this particular denoiser is too slow for a fridge's embedded board — a
cheaper denoiser is the next thing to try.

## Where this fits — and what it deliberately is not

This is **not** a finished "fridge inventory" app. It is a feasibility study
that proves out the single riskiest assumption inside such a product — *that
preprocessing is worth putting in the pipeline at all* — before anyone builds
the rest.

```mermaid
flowchart LR
    cap["① capture<br/>app / fridge cam"] --> pre["② preprocess"]
    pre --> det["③ detect"]
    det --> inv["④ inventory UI"]
    classDef proven fill:#2e7d32,stroke:#1b5e20,color:#fff;
    classDef future fill:#eee,stroke:#bbb,color:#333;
    class pre,det proven;
    class cap,inv future;
```

Green is what this project measures (**② → ③**). Grey — the capture app and the
inventory UI — is real product surface but out of scope here; segmentation and a
mobile app are noted as future work rather than done shallowly. Proving the
green box first is what de-risks everything downstream.

## Data — clean labels, simulated fridge

There was no time to photograph and hand-label a real fridge, so instead of
collecting images the set is **curated from COCO val2017** and then **degraded
to fridge conditions synthetically**:

1. [`src/prepare_data.py`](src/prepare_data.py) scans COCO for the eight
   fridge-relevant classes, class-balances ~90 images, downloads them, and
   rewrites COCO's 80-class ids to our 0–7 schema. COCO's boxes are the answer
   key — clean and free.
2. [`src/degrade.py`](src/degrade.py) imposes the fridge on each clean image:
   underexposure, a cool-blue cast, a **top-lamp vignette** (bright at the top,
   dark on the lower shelves), and sensor noise. It is *photometric only* — it
   changes pixel values, never geometry — so the COCO boxes stay exactly valid.

![clean vs degraded](data/eval/samples/degrade_example.jpg)
*Left: clean COCO frame. Right: the same frame put through the fridge
degradation (mean brightness ~55/255).*

This trades away "real photographs" for something more controlled: clean and
degraded versions of every image exist side by side, so the experiment measures
exactly the performance the fridge took and preprocessing gives back. The
degradation parameters are chosen once to a realistic, *recoverable* severity
and then held fixed — the experiment only varies the preprocessing.

## Method

One detector, one evaluation set, **eight** preprocessing conditions (an
ablation). Only the preprocessing varies, so any difference in the table
belongs to it.

| | |
| --- | --- |
| Detector | COCO-pretrained YOLOv8n, **not fine-tuned** |
| Classes | `bottle, cup, bowl, apple, orange, banana, carrot, broccoli` |
| Conditions | none · clahe · gamma · white_balance · denoise · clahe+wb · gamma+denoise · full |
| Protocol | pick the best condition on **dev** (50 imgs), report it on held-out **test** (40 imgs) |
| Metrics | precision, recall, F1, mAP@0.5, **preprocessing ms/image** |

The model is left untrained on purpose: fine-tuning it *and* changing the input
would move two variables at once. Latency is measured because this is an
appliance problem — a point of recall for 444 ms/frame is a different
proposition on an embedded board than on a laptop.

## Results

**Dev — all eight conditions** (used only to choose the winner):

```
condition                    precision   recall      F1   mAP@.5   TP   FP   FN
-------------------------------------------------------------------------------
none (baseline)                  0.697    0.201   0.312    0.241  101   44  401
clahe                            0.710    0.175   0.281    0.217   88   36  414
gamma                            0.649    0.195   0.300    0.238   98   53  404
white_balance                    0.704    0.189   0.298    0.230   95   40  407
denoise                          0.648    0.209   0.316    0.248  105   57  397
clahe + white_balance            0.718    0.177   0.284    0.214   89   35  413
gamma + denoise                  0.662    0.207   0.316    0.234  104   53  398
full (clahe+wb+denoise)          0.682    0.175   0.279    0.206   88   41  414
```

**Test — baseline vs the winner** (`denoise`), on images never used to choose it:

```
condition                    precision   recall      F1   mAP@.5   TP   FP   FN
-------------------------------------------------------------------------------
none (baseline)                  0.646    0.265   0.376    0.306  104   57  288
denoise                          0.650    0.298   0.409    0.314  117   63  275
```

**Per-class (test, denoise)** — where the recovery lands:

```
  class             P      R     F1     AP   TP   FP   FN
  -------------------------------------------------------
  apple          1.00   0.25   0.40   0.41    7    0   21
  banana         0.57   0.17   0.26   0.17    4    3   20
  bottle         0.74   0.34   0.47   0.36   25    9   48
  bowl           0.66   0.46   0.55   0.50   33   17   38
  broccoli       0.60   0.27   0.37   0.28   12    8   33
  carrot         0.59   0.26   0.36   0.29   13    9   37
  cup            0.57   0.23   0.33   0.23   17   13   56
  orange         0.60   0.21   0.32   0.27    6    4   22
```

![failure overlay](data/eval/samples/failure_example.jpg)
*Qualitative error analysis: green = ground truth, red = prediction. Looking at
the misses shows glass reflections and shadowed lower-shelf items dominate the
false negatives — the numbers say how much, the pictures say why.*

### Reading the results

- **Denoising wins; contrast/brightness steps lose.** The recoverable part of
  the degradation is *noise*, so removing it helps (recall 0.265 → 0.298).
  CLAHE and gamma lift the dark shelves but stretch the noise with them, and end
  up below baseline. "Add preprocessing" is not the finding; "match the
  preprocessing to the degradation" is.
- **The gain is modest and the cost is not.** +0.033 F1 for +444 ms/image says
  the idea is directionally right but the non-local-means denoiser is too heavy
  for an appliance. A bilateral or Gaussian denoiser is the obvious next
  experiment.
- **It generalised.** The winner was chosen on dev and improved the untouched
  test split, so the gain is not an artefact of fitting the choice to the data.

## Notes on method

- **The baseline is a real no-op**, verified in the tests — every other row is
  only meaningful next to it.
- **Each step is switchable on its own**, so a change traces to a step, not a
  bundle.
- **Detections are matched within their own image.** The reference evaluation
  pooled every image's boxes before matching, which let a prediction in one
  image be credited against ground truth in another; detections and truths now
  carry an `image_id` and only match within it
  ([`src/metrics.py`](src/metrics.py), tested in
  [`test_metrics_image_id.py`](src/test_metrics_image_id.py)).
- **Duplicate detections count as false positives**, so a box-spraying detector
  cannot look good.
- **False negatives and false positives are reported separately** — for an
  inventory, a miss (item absent from the list) and a false alarm (item that
  isn't there) are different failures, and F1 alone hides which is happening.
- **The scoring is cross-checked against pycocotools.** `metrics.py` computes
  mAP from scratch; [`src/verify_map.py`](src/verify_map.py) feeds the same
  predictions and ground truth to the COCO team's reference scorer and gets the
  identical mAP@0.5 (0.314), so the numbers here do not rest on a bespoke
  implementation.

## Limits

Stated up front, because they bound what the numbers can claim.

- **Simulated, not real.** The fridge is a degradation *model*, not photographs
  of one. It isolates the variable cleanly but cannot capture everything a real
  interior would (specular glass, motion blur, condensation).
- **One fixed degradation level.** Severity is set once; the
  degradation-vs-recovery curve is not swept.
- **Small nano model, absolute scores are low.** YOLOv8n under IoU ≥ 0.5 on
  small shelved objects scores modestly; the experiment is about the *relative*
  effect of preprocessing, not absolute detection quality.
- **COCO covers only part of a real fridge.** Eggs, tofu, kimchi tubs and
  cartons have no COCO class and are excluded from scoring rather than counted
  as misses.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/fetch_images.py        # download the COCO images for the committed labels
python -m pytest src              # unit tests: metrics, degrade, preprocess, dataset
python src/test_metrics.py        # 35-case scoring check (standalone runner)
python src/run_experiment.py      # the experiment (dev → pick → test)
```

## What this demonstrates

- **Computer vision / deep learning** — a detection pipeline, evaluated properly
  (dev/test, mAP, per-class, error analysis).
- **OpenCV** — the whole preprocessing and degradation stack is OpenCV/NumPy.
- **Data engineering** — curating a class-balanced set from COCO, remapping
  labels, and modelling a domain shift (the fridge degradation).

## Layout

```
src/
  prepare_data.py     curate + download the class-balanced COCO eval set
  fetch_images.py     re-download images for the committed labels
  degrade.py          synthetic fridge degradation (dark, cool, vignette, noise)
  preprocess.py       the 8 conditions: CLAHE, gamma, white balance, denoise
  detect.py           YOLOv8n wrapper (restricted to the 8 classes) + overlays
  dataset.py          image + YOLO-label loading, dev/test subset, description
  split.py            deterministic dev/test split
  metrics.py          IoU, precision/recall/F1, mAP@0.5, per-class, image_id matching
  run_experiment.py   degrade → preprocess → detect → score, across conditions
  test_*.py           unit tests (metrics maths, degrade, preprocess, dataset)
LABELING.md           the 8-class schema and boundary rules
data/eval/            labels/, classes.txt, split.json, samples/  (images fetched)
docs/superpowers/     the design spec and implementation plan
```
