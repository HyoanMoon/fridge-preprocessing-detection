# Fridge Vision — does image preprocessing help a detector see inside a refrigerator?

A refrigerator interior is a hostile scene for a detector trained on ordinary
photographs. One small lamp at the top leaves the lower shelves near-black,
glossy packaging and glass shelves blow out highlights, and the lamp's colour
temperature pulls everything blue.

The obvious fix is to clean the image up before detection. This project asks
whether that actually works, and by how much, instead of assuming it does.

**The question:** does OpenCV preprocessing measurably improve object detection
on refrigerator interiors, and is the improvement worth its latency?

## Method

One detector, one evaluation set, ten preprocessing conditions. Only the
preprocessing varies, so any difference in the table belongs to it.

| | |
| --- | --- |
| Detector | COCO-pretrained YOLO, **not fine-tuned** |
| Conditions | none · CLAHE · gamma · white balance · denoise · and combinations |
| Metrics | precision, recall, F1, mAP@0.5, ms/image |
| Answer key | hand-labelled against [`LABELING.md`](LABELING.md) |

The model is deliberately left untrained. Fine-tuning it *and* changing the
input would move two variables at once, and neither result could then be
attributed to either cause.

Latency is measured alongside accuracy because this is an appliance problem.
A step that buys a point of recall for 200 ms per frame is a different
proposition on an embedded board than on a laptop.

## Running it

```bash
pip install -r requirements.txt
python src/test_metrics.py                      # 35 checks on the scoring maths
python src/run_experiment.py --data data/eval
python src/run_experiment.py --data data/eval --save-overlays out/
```

`test_metrics.py` needs no images, no weights and no network. The scoring code
is what every claim below rests on, so it is tested against cases worked out by
hand rather than against whatever the detector happens to return.

## Results

_Filled in once the evaluation set is labelled._

```
condition                    precision   recall      F1   mAP@.5   TP   FP   FN
-------------------------------------------------------------------------------
baseline (no preprocessing)
clahe
...
```

## Notes on method

**The baseline is a real no-op.** Every other row is only meaningful next to
it, so the first condition passes the image through untouched — verified in
the tests rather than assumed.

**Each step is switchable on its own.** Comparing "with preprocessing" against
"without" would show that a bundle helped without showing which part did, and
leave no way to drop the parts that cost time without earning it.

**Duplicate detections count against the score.** A second box over an object
already found is a false positive, not a second hit — otherwise a detector that
sprays boxes everywhere would look excellent.

**Errors are reported separately, not just as F1.** A false negative means an
item in the fridge is missing from the inventory; a false positive means the
inventory lists food that is not there. Those are not the same mistake to a
user, and averaging them into one number hides the difference.

## Limits

Stated up front because the size of the set bounds what the numbers can claim.

- The evaluation set is small. It shows whether preprocessing moves the needle
  on these images; it is not a general claim about refrigerators.
- COCO's classes cover only part of a real fridge. Eggs, cheese, packaged meat
  and jars have no class and are excluded from scoring rather than counted as
  misses.
- One labeller, no second opinion. Industrial practice is two or three
  annotators with an agreement score; a single pass can be self-consistent and
  still be consistently wrong.
- No held-out split. Conditions are chosen and measured on the same set, which
  risks fitting the choice to this data.

## Layout

```
src/
  metrics.py          IoU, precision / recall / F1, mAP@0.5
  test_metrics.py     35 checks on the maths — no model, no images
  preprocess.py       CLAHE, gamma, white balance, denoise, sharpen
  dataset.py          image + YOLO-label loading, set description
  detect.py           detector wrapper, box overlay drawing
  run_experiment.py   the comparison across conditions
LABELING.md           what gets a box, decided before labelling started
data/eval/            images/, labels/, classes.txt
```
