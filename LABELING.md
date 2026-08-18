# Labelling guide — refrigerator interior

Written before labelling starts. A set labelled on impression cannot be
reproduced, re-labelled consistently, or defended later, and every number in
this project is only as good as the answer key it is scored against.

## Layout

```
data/eval/
  classes.txt        one class name per line; the line number is the class id
  images/            photographs
  labels/            one .txt per image, same stem — YOLO format
```

Each label line is `class_id cx cy w h`, coordinates normalised to 0–1 and
measured from the image's top-left corner.

## Classes

Names are taken from COCO, unchanged, because the detector is COCO-pretrained
and no fine-tuning happens in this project. Renaming them would introduce a
mapping step whose errors would be indistinguishable from the detector's.

```
bottle  cup  bowl
apple  orange  banana  carrot  broccoli
```

These eight are the COCO classes that actually appear in a fridge. The list is
deliberately narrow: the experiment measures whether preprocessing helps the
detector on things it *can* recognise, so classes the model was never taught
are kept out of the answer key entirely.

Anything outside this list is not labelled and is excluded from scoring. Eggs,
cheese, packaged meat, tofu, kimchi tubs and cartons have no COCO class;
labelling them would score the detector for a class it was never taught.

## What gets a box

1. **Draw the tightest box that contains the whole visible object.** Include
   the cap of a bottle and the stem of an apple.
2. **Partly hidden objects still get a box** covering only the visible part,
   provided you can tell what it is without moving anything. A bottle behind a
   carton is labelled; a shape you can only identify because you remember
   putting it there is not.
3. **Each object gets its own box.** Six bottles in a row are six boxes, not
   one. Inventory counting is the point of the application.
4. **Objects touching the frame edge** are labelled if the visible part is
   still identifiable.

## What does not get a box

- Objects smaller than roughly 20×20 px — too small for the model, and
  labelling them only inflates the miss count
- Anything you cannot name with confidence
- Reflections of objects in the glass or the fridge wall
- The container rather than the contents: a closed opaque tub is not `bowl`

## Boundary cases, decided in advance

| Case | Label | Why |
| --- | --- | --- |
| A bottle half behind a carton | `bottle` | Visible part is identifiable (rule 2) |
| A row of six identical bottles | six boxes | One object, one box (rule 3) |
| Milk in a carton, not a bottle | none | Carton has no COCO class |
| An apple in a transparent bag | `apple` | The object is what is visible |
| An apple in an opaque bag | none | Cannot be identified without moving it |
| A reflection of a bottle in the glass shelf | none | Not an object |
| A cut half of an orange | `orange` | Still the same object class |
| A glass of juice | `cup` | A cup-shaped vessel; `wine glass` is not in our set |
| An object mostly out of frame, tip visible | none | Not identifiable (rule 4) |

## When the guide does not decide it

Skip the object and note the case. A guessed label is worse than no label
because it silently corrupts the score in a way nobody can find later. If the
same ambiguity appears three or four times, that is a signal this file needs
another row rather than more guessing.

## Consistency

Label the whole set in one sitting where possible. Judgement drifts across
days, and a set labelled to two standards measures nothing. If a second pass
is needed, re-read this file first and re-check the boundary table.

Re-labelling a subset after finishing is a cheap sanity check: if the second
pass disagrees with the first on more than a few boxes, the guide is too loose
and the numbers should not be trusted yet.
