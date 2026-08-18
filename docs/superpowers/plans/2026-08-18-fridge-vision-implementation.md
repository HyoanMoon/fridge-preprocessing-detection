# Fridge Vision 구현 계획 (Implementation Plan)

> **작업 방식 (이 프로젝트 전용):** 순수 코드 프로젝트가 아니라 **사람 작업(촬영·라벨링) + 코드 + 분석·문서화**가 섞여 있다. 코딩은 합의대로 **Claude가 작성·각색하고 파일마다 설명 + 이해 확인**한다. 그래서 각 태스크에 `이해 체크`를 붙였다 — 북극성이 "Hyoan님이 이해하고 면접에서 설명"이기 때문. 참고 코드(다른 채팅방 산출물)는 **출발점**일 뿐, 이해·수정해 본인 것으로 만든다. 그대로 제출 금지.

**Goal:** 저조도·반사가 심한 냉장고 내부에서 OpenCV 전처리 8조건이 YOLO 탐지 성능을 개선하는지, 그리고 지연시간 값어치를 하는지를 dev/test 분할로 검증하고, 그 결과를 공개 GitHub 저장소로 정리한다.

**Architecture:** 사전학습 YOLOv8n(추론만) 1개 고정 × 같은 이미지 × 전처리 8조건. dev셋에서 최적 조건 선택 → test셋에서 재측정. 정확도(P/R/F1/mAP)와 지연시간(ms/장)을 함께 측정, FP/FN 분리 보고, 클래스별 분해, 실패 사진 정성 분석.

**Tech Stack:** Python 3.13(안 되면 3.11), OpenCV(전처리 전부), Ultralytics YOLOv8n(COCO 사전학습), NumPy. 학습 프레임워크(torch)는 추론에만 사용, 파인튜닝 없음.

## Global Constraints (스펙에서 그대로)

- 탐지기: **YOLOv8n, COCO 사전학습, 파인튜닝 금지.** 움직이는 변수는 전처리 하나뿐.
- 채점 클래스 **8개만**: `bottle, cup, bowl, apple, orange, banana, carrot, broccoli`. 비-COCO 품목은 라벨 스키마에 넣지 않음(채점 제외).
- 전처리 **8조건**: none(baseline) · clahe · gamma · white_balance · denoise · clahe+white_balance · gamma+denoise · full(clahe+wb+denoise).
- 매칭: **IoU ≥ 0.5** 정답, 채점 신뢰도 컷 **conf ≥ 0.25** (mAP는 임계값을 쓸어감).
- 데이터: 자가 촬영 **~60~70장**, 조명 일부러 변주(어두운 사진 필수), **dev 40 / test 25** 분할.
- 지표: 정밀도·재현율·F1·mAP@0.5 + 지연시간(ms/장). **FP/FN 분리 보고**, 중복 박스=FP, **클래스별 분해**, 실패 사진 오버레이.
- 프라이버시: 냉장고 내부 사진 전체를 저장소에 커밋하지 않음(샘플 몇 장만).
- 산출물: 공개 GitHub 저장소, **README = 리포트**. 이력서에 링크 첨부.
- 환경: Apple M1 / 8GB / Python 3.13. venv 사용. 커밋 자주.

---

## 파일 구조

```
~/Desktop/fridge-vision/
├── README.md                 # [Day3] 리포트로 재작성 (참고본 존재)
├── LABELING.md               # [Day1] 라벨링 가이드 (참고본 각색)
├── requirements.txt          # [Day1] 버전 고정
├── .gitignore                # [Day1] 데이터·가중치·venv 제외 (프라이버시)
├── docs/superpowers/
│   ├── specs/2026-08-18-fridge-vision-design.md      # ✅ 완료
│   └── plans/2026-08-18-fridge-vision-implementation.md  # 이 문서
├── src/
│   ├── metrics.py            # ✅ 스펙대로 존재 → 이해·검증만
│   ├── test_metrics.py       # ✅ 35개 → 초록 확인
│   ├── preprocess.py         # 🔧 CONDITIONS 10→8 로 수정
│   ├── test_preprocess.py    # ➕ 신규(baseline 항등성 등)
│   ├── dataset.py            # 🔧 subset() 추가
│   ├── test_dataset.py       # ➕ 신규(YOLO 파싱 검증)
│   ├── detect.py             # 🔧 FRIDGE_CLASSES 8개로 정렬
│   ├── split.py              # ➕ 신규(dev/test 분할)
│   └── run_experiment.py     # 🔧 dev/test·per-class·실패 오버레이
├── data/
│   ├── raw/                  # 원본 촬영본 (gitignore)
│   └── eval/
│       ├── images/           # 라벨링 대상 (gitignore, 샘플만 예외)
│       ├── labels/           # YOLO txt (커밋 OK, 좌표만)
│       ├── classes.txt       # 8개 클래스
│       ├── split.json        # dev/test 배정
│       └── samples/          # 공개용 샘플 몇 장 (커밋)
└── results/
    ├── dev_table.txt
    ├── test_table.txt
    └── overlays/             # 실패 사진 오버레이
```

**✅=그대로 좋음, 🔧=수정, ➕=신규.** 참고 코드가 절반 이상을 커버해서, 신규 코드는 분할·테스트·문서에 집중된다.

---

## Day 1 — 환경·데이터 (사람 작업이 핵심, ~5h)

### Task 0: 저장소 스캐폴드 + 환경 + git

**Files:**
- Create: `~/Desktop/fridge-vision/.gitignore`, `requirements.txt`(수정), 폴더 `data/{raw,eval/{images,labels,samples}}`, `results/overlays`
- venv: `~/Desktop/fridge-vision/.venv`

- [ ] **Step 1: 폴더 뼈대 만들기**
```bash
cd ~/Desktop/fridge-vision
mkdir -p data/raw data/eval/images data/eval/labels data/eval/samples results/overlays
```

- [ ] **Step 2: `.gitignore` 작성 (프라이버시·용량)**
```gitignore
.venv/
__pycache__/
*.pyc
*.pt
data/raw/
data/eval/images/
results/overlays/
!data/eval/samples/
.DS_Store
```
`data/eval/labels/`(좌표 텍스트)와 `data/eval/samples/`(공개용 몇 장)만 커밋된다. 원본 냉장고 사진은 로컬에만 남는다.

- [ ] **Step 3: `requirements.txt`**
```
numpy>=1.26
opencv-python>=4.10
ultralytics>=8.3
```

- [ ] **Step 4: venv 만들고 설치**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Expected: 설치 성공. **실패 시(파이썬 3.13 휠 충돌)** → `brew install python@3.11` 후 `python3.11 -m venv .venv`로 폴백.

- [ ] **Step 5: 설치 검증 (스모크)**
```bash
python -c "import cv2, numpy, ultralytics; print('ok', cv2.__version__)"
```
Expected: `ok 4.x` 출력.

- [ ] **Step 6: git init + 첫 커밋**
```bash
git init
git add .gitignore requirements.txt docs/ src/ LABELING.md README.md
git commit -m "chore: scaffold fridge-vision (env, gitignore, reference code)"
```

**이해 체크:** venv가 왜 필요한지(전역 파이썬 오염 방지), .gitignore로 왜 사진을 빼는지(프라이버시+용량) 한 문장씩 설명할 수 있다.

---

### Task 1: 라벨링 가이드 확정 (`LABELING.md`)

**Files:** Modify `LABELING.md`

- [ ] **Step 1: 참고 `LABELING.md`를 읽고 8클래스에 맞게 각색.** 반드시 포함:
  - 채점 클래스 8개 명시: `bottle, cup, bowl, apple, orange, banana, carrot, broccoli`
  - 매핑 규칙: 콜라/물/우유병→`bottle`, 반찬그릇/국그릇→`bowl`, 머그/유리컵→`cup`
  - 경계 규칙(사전 확정): **50% 이상 보이면 박스**, 뒤에 흐릿하게 겹친 것 처리, 문짝 안쪽 선반 포함 여부, **애매하면 스킵**
  - 비-COCO(계란·반찬통·우유팩·치즈·두부)는 **박스 치지 않음** 명시
- [ ] **Step 2: 커밋**
```bash
git add LABELING.md && git commit -m "docs: labelling guide for 8-class fridge schema"
```

**이해 체크:** "왜 라벨링 전에 규칙을 얼리나?"에 답할 수 있다(즉흥 판단은 정답지를 오염시킴).

---

### Task 2: 냉장고 촬영 (🙋 사람 작업, ~1h)

**Deliverable:** `data/raw/`에 원본 사진 60~70장.

- [ ] **Step 1: 촬영 전 세팅** — 냉장고에 **COCO 품목(병·과일·채소)을 잘 보이게 배치.** 잡을 게 있어야 실험이 된다.
- [ ] **Step 2: 조명 변주하며 촬영** (이게 실험의 생사):
  - 실내등 켠 상태 / **끈 상태(어두움) — 절반 이상** / 냉장고 내부등만
  - 각도: 정면 / 위 / 아래
  - 내용물 많을 때 / 적을 때
- [ ] **Step 3: 폰→맥 전송 후 `data/raw/`에 넣기.**
- [ ] **Step 4: 어두운 사진이 충분한지 즉석 확인**
```bash
source .venv/bin/activate
python -c "
import cv2,glob,numpy as np,sys; sys.path.insert(0,'src'); import preprocess as pp
b=[pp.brightness(cv2.imread(f)) for f in glob.glob('data/raw/*')]
print('count',len(b),'mean',round(np.mean(b),1),'dark(<90):',sum(x<90 for x in b))"
```
**합격 기준:** 총 ≥60장, `dark(<90)` ≥ 20장. 부족하면 어두운 사진 더 촬영.

**이해 체크:** "왜 어두운 사진이 없으면 실험이 무의미한가?"에 답할 수 있다(보정할 게 없으면 전처리 효과 0).

---

### Task 3: 라벨링 (🙋 사람 작업, ~3h)

**Files:** Create `data/eval/images/`(선별 이미지), `data/eval/labels/*.txt`, `data/eval/classes.txt`

- [ ] **Step 1: `classes.txt` 작성** (순서 = 라벨 id):
```
bottle
cup
bowl
apple
orange
banana
carrot
broccoli
```
- [ ] **Step 2: 라벨링 툴 설치·실행.** 1순위 Label Studio(웹, M1 안정):
```bash
pip install label-studio
label-studio start
```
(대안: `pip install labelImg` — 3.13에서 불안정하면 Label Studio 사용)
- [ ] **Step 3: `data/raw`에서 쓸 만한 60~65장을 `data/eval/images/`로 옮기고**, `LABELING.md` 규칙대로 8클래스만 박스. **YOLO 포맷으로 export** → `data/eval/labels/`에 이미지명과 같은 `.txt`.
- [ ] **Step 4: 라벨 로딩 검증**
```bash
python -c "
import sys; sys.path.insert(0,'src')
from pathlib import Path; import dataset as ds
cls=ds.load_classes(Path('data/eval/classes.txt'))
s=ds.load(Path('data/eval/images'),Path('data/eval/labels'),cls)
print(ds.describe(s))"
```
**합격 기준:** images ≥ 60, labelled objects 합리적(장당 2~8개), 8클래스 대부분 등장, mean brightness가 낮은 편.
- [ ] **Step 5: 커밋(라벨만, 이미지 제외)**
```bash
git add data/eval/labels data/eval/classes.txt && git commit -m "data: YOLO labels + class list (images gitignored for privacy)"
```

**이해 체크:** YOLO 라벨 한 줄 `0 0.5 0.4 0.2 0.3`이 무슨 뜻인지 설명할 수 있다(클래스0, 중심 x/y, 폭/높이, 0~1 정규화).

---

## Day 2 — 코드·실험 (Claude 작성·설명, ~5h)

### Task 4: metrics 이해·검증 (✅ 그대로)

**Files:** `src/metrics.py`, `src/test_metrics.py`

- [ ] **Step 1: 테스트 초록 확인**
```bash
python src/test_metrics.py
```
Expected: `35/35 passed` (또는 pytest로 all pass).
- [ ] **Step 2: Claude가 5개 핵심을 설명** — `iou`, `match`(중복=FP), `Counts.precision/recall/f1`, `average_precision`(101포인트), `evaluate`(클래스별). Hyoan님이 각 함수 한 줄 요약을 되말한다.

**이해 체크(면접 직결):** "중복 박스를 왜 FP로 세나?", "정밀도와 재현율의 차이?", "mAP가 왜 신뢰도 임계값을 쓸어가나?" 3문항 답변.

---

### Task 5: preprocess 8조건으로 정리 (🔧)

**Files:** Modify `src/preprocess.py`, Create `src/test_preprocess.py`

- [ ] **Step 1: 실패 테스트 먼저** — `src/test_preprocess.py`:
```python
import sys; sys.path.insert(0, "src")
import numpy as np
import preprocess as pp

def test_baseline_is_identity():
    img = np.random.randint(0, 255, (40, 60, 3), dtype=np.uint8)
    out = pp.CONDITIONS[0](img)
    assert np.array_equal(out, img), "baseline must not alter the image"

def test_exactly_eight_conditions():
    assert len(pp.CONDITIONS) == 8
    assert pp.CONDITIONS[0].name.startswith("none")

def test_steps_preserve_shape_and_dtype():
    img = np.random.randint(0, 255, (40, 60, 3), dtype=np.uint8)
    for cond in pp.CONDITIONS:
        out = cond(img)
        assert out.shape == img.shape and out.dtype == img.dtype, cond.name
```
- [ ] **Step 2: 실패 확인**
```bash
python -m pytest src/test_preprocess.py -v
```
Expected: `test_exactly_eight_conditions` FAIL (현재 10개).
- [ ] **Step 3: `CONDITIONS`를 스펙의 8개로 교체** (`preprocess.py` 하단):
```python
CONDITIONS: list[Pipeline] = [
    Pipeline("none (baseline)"),
    Pipeline("clahe", use_clahe=True),
    Pipeline("gamma", use_gamma=True),
    Pipeline("white_balance", use_white_balance=True),
    Pipeline("denoise", use_denoise=True),
    Pipeline("clahe + white_balance", use_clahe=True, use_white_balance=True),
    Pipeline("gamma + denoise", use_gamma=True, use_denoise=True),
    Pipeline("full (clahe+wb+denoise)", use_clahe=True, use_white_balance=True, use_denoise=True),
]
```
- [ ] **Step 4: 초록 확인**
```bash
python -m pytest src/test_preprocess.py -v
```
Expected: 3 passed.
- [ ] **Step 5: 커밋**
```bash
git add src/preprocess.py src/test_preprocess.py && git commit -m "feat: lock preprocessing to the 8 agreed ablation conditions"
```

**이해 체크:** 8조건이 왜 "절제 실험"인지(단계를 하나씩 켜고 꺼 어느 게 일하는지 분리), baseline이 왜 진짜 no-op이어야 하는지 설명.

---

### Task 6: dataset에 subset 추가 + 파싱 테스트 (🔧➕)

**Files:** Modify `src/dataset.py`, Create `src/test_dataset.py`

**Interfaces — Produces:** `dataset.subset(samples: list[Sample], names: Iterable[str]) -> list[Sample]`

- [ ] **Step 1: 실패 테스트** — `src/test_dataset.py`:
```python
import sys; sys.path.insert(0, "src")
import dataset as ds

def test_parse_labels_center_to_corners():
    # 100x100 이미지, 클래스0, 중심(0.5,0.5), 크기(0.2,0.4) → (40,30,60,70)
    truths = ds.parse_labels("0 0.5 0.5 0.2 0.4", ["bottle"], 100, 100)
    assert len(truths) == 1
    x1, y1, x2, y2 = truths[0].box
    assert (round(x1), round(y1), round(x2), round(y2)) == (40, 30, 60, 70)
    assert truths[0].label == "bottle"

def test_parse_skips_malformed_and_out_of_range():
    assert ds.parse_labels("garbage\n9 0.5 0.5 0.1 0.1", ["bottle"], 100, 100) == []
```
- [ ] **Step 2: 실패 확인** (`subset` 없음/파싱 확인)
```bash
python -m pytest src/test_dataset.py -v
```
- [ ] **Step 3: `dataset.py`에 `subset` 추가**
```python
def subset(samples: list[Sample], names) -> list[Sample]:
    """Keep only samples whose file name is in `names` (for dev/test split)."""
    keep = set(names)
    return [s for s in samples if s.name in keep]
```
- [ ] **Step 4: 초록 확인** → 2 passed.
- [ ] **Step 5: 커밋**
```bash
git add src/dataset.py src/test_dataset.py && git commit -m "feat: dataset.subset for split + label-parsing tests"
```

**이해 체크:** YOLO 정규화 좌표 → 픽셀 코너 변환 공식을 손으로 쓸 수 있다.

---

### Task 7: detect 클래스 8개로 정렬 (🔧)

**Files:** Modify `src/detect.py`

- [ ] **Step 1: `FRIDGE_CLASSES`를 스키마 8개로 교체** (참고본은 14개 → 우리가 라벨 안 한 cake 등을 예측하면 부당한 FP가 됨):
```python
FRIDGE_CLASSES = {
    "bottle", "cup", "bowl",
    "apple", "orange", "banana", "carrot", "broccoli",
}
```
- [ ] **Step 2: 스모크(가중치 자동 다운로드, 네트워크 필요)**
```bash
python -c "
import sys,numpy as np; sys.path.insert(0,'src'); import detect as dt
d=dt.Detector(); out=d(np.zeros((640,640,3),dtype=np.uint8)); print('detector ok, dets=',len(out))"
```
Expected: `yolov8n.pt` 최초 1회 다운로드 후 `detector ok, dets= 0`.
- [ ] **Step 3: 커밋**
```bash
git add src/detect.py && git commit -m "fix: restrict detector output to the 8-class scoring schema"
```

**이해 체크:** "탐지기가 우리가 라벨 안 한 클래스를 예측하면 왜 문제인가?"에 답(전부 FP가 되어 전처리를 억울하게 깎음) → 이게 "정직하게 범위 좁히기"의 코드 버전.

---

### Task 8: dev/test 분할 (➕)

**Files:** Create `src/split.py`, Create `data/eval/split.json`

**Interfaces — Produces:** `split.make_split(images_dir, out_path, dev=40, test=25, seed=0) -> dict`, `split.load_split(path) -> dict[str, list[str]]`

- [ ] **Step 1: `src/split.py` 작성**
```python
"""Deterministic dev/test split. Written once, read back on every run, so the
same images always land in the same half — choosing conditions on dev and
reporting on test is what keeps the final numbers from being fitted to data."""
from __future__ import annotations
import json, random
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def make_split(images_dir: Path, out_path: Path, dev: int = 40, test: int = 25,
               seed: int = 0) -> dict:
    names = sorted(p.name for p in Path(images_dir).iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    random.Random(seed).shuffle(names)
    result = {"dev": names[:dev], "test": names[dev:dev + test]}
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

if __name__ == "__main__":
    r = make_split(Path("data/eval/images"), Path("data/eval/split.json"))
    print(f"dev {len(r['dev'])}  test {len(r['test'])}  → data/eval/split.json")
```
- [ ] **Step 2: 분할 생성**
```bash
python src/split.py
```
Expected: `dev 40  test 25 → data/eval/split.json` (숫자는 실제 장수에 맞게).
- [ ] **Step 3: 분할 균형 확인** — dev/test 각각 describe 해서 밝기·클래스 분포가 비슷한지 눈으로 확인:
```bash
python -c "
import sys; sys.path.insert(0,'src'); from pathlib import Path
import dataset as ds, split as sp
cls=ds.load_classes(Path('data/eval/classes.txt'))
alls=ds.load(Path('data/eval/images'),Path('data/eval/labels'),cls)
spl=sp.load_split(Path('data/eval/split.json'))
for part in ('dev','test'):
    print('==',part,'=='); print(ds.describe(ds.subset(alls,spl[part])))"
```
**합격 기준:** 두 분할 모두 어두운 사진 존재, 클래스가 한쪽에만 몰리지 않음. 심하게 치우치면 `seed` 바꿔 재생성.
- [ ] **Step 4: 커밋**
```bash
git add src/split.py data/eval/split.json && git commit -m "feat: deterministic dev/test split (40/25)"
```

**이해 체크(면접 직결):** "왜 조건 선택과 최종 보고를 다른 데이터로 하나?"에 답(같은 데이터로 고르고 보고하면 과적합 착시).

---

### Task 9: 실험 실행기 dev/test·per-class·실패 오버레이 (🔧)

**Files:** Modify `src/run_experiment.py`, Modify `src/metrics.py`(포매터 1개 추가)

**Interfaces — Produces:** `metrics.format_per_class(report: Report) -> str`

- [ ] **Step 1: `metrics.py`에 클래스별 포매터 추가**
```python
def format_per_class(report: "Report") -> str:
    """Per-class precision/recall/F1/AP with raw TP/FP/FN — the breakdown that
    shows *where* preprocessing helps (e.g. dark bottles) and where it doesn't."""
    head = f"  {'class':<12}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'TP':>5}{'FP':>5}{'FN':>5}"
    lines = [head, "  " + "-" * (len(head) - 2)]
    for label in sorted(report.per_class):
        c = report.per_class[label]
        lines.append(f"  {label:<12}{c.precision:>7.2f}{c.recall:>7.2f}{c.f1:>7.2f}"
                     f"{report.ap.get(label, 0.0):>7.2f}{c.tp:>5}{c.fp:>5}{c.fn:>5}")
    return "\n".join(lines)
```
- [ ] **Step 2: `run_experiment.py`를 dev/test 흐름으로 개편.** 핵심 로직(실제 코드는 실행 시 Claude가 완성하며 설명):
  1. `classes` 로드, `all = ds.load(images, labels, classes)` 1회
  2. `spl = sp.load_split(split.json)`; `dev = ds.subset(all, spl['dev'])`, `test = ds.subset(all, spl['test'])`
  3. **dev에서 8조건 전부** `run(...)` → `dev_reports`, 지연시간 기록; `m.format_table(dev_reports)` 출력·`results/dev_table.txt` 저장
  4. `best = max(dev_reports[1:], key=lambda r: r.overall.f1)` (baseline 제외한 최고), baseline과 비교
  5. **test에서 baseline + best 재측정** → `m.format_table` + `m.format_per_class(best_on_test)` 출력·`results/test_table.txt` 저장
  6. `delta = best_test.overall.f1 - baseline_test.overall.f1`, `overhead_ms` 보고 (효과 미미하면 "그것도 결과" 메시지)
  7. **실패 오버레이:** test에서 best 조건으로 돌린 뒤, `m.match`로 이미지별 FP/FN이 있는 것만 `dt.draw`로 그려 `results/overlays/`에 저장
- [ ] **Step 3: 전체 실험 실행**
```bash
python src/run_experiment.py --data data/eval --split data/eval/split.json
```
Expected: dev 표(8행) → best 선택 → test 표 + 클래스별 표 + "baseline F1 → best F1 (+Δ for +Xms)" + 오버레이 저장 로그.
- [ ] **Step 4: 결과·오버레이 저장 확인 후 커밋**
```bash
git add src/run_experiment.py src/metrics.py results/dev_table.txt results/test_table.txt
git commit -m "feat: dev/test experiment run with per-class breakdown and failure overlays"
```
(`results/overlays/`는 gitignore — 프라이버시. 대신 실패 사례 1~2장을 익명 처리해 `data/eval/samples/`에 선별 커밋)

**이해 체크:** 표를 보고 "어느 조건이 왜 이겼나 / 어떤 클래스에서 이득이 났나 / 지연시간 값어치를 했나"를 Hyoan님 말로 해석한다.

---

## Day 3 — 리포트·공개·면접 준비 (~5h)

### Task 10: README를 리포트로 재작성 + 제품 비전 다이어그램

**Files:** Modify `README.md`

- [ ] **Step 1: 스펙 §5 구조로 재작성** — 연구 질문(한 문장) / **전체 제품 비전 다이어그램**(앱=향후 과제, 모바일 우대 언급) / 방법(탐지기 고정·8조건·dev/test) / **결과 표(실제 숫자 채움)** / 오류 분석(클래스별 + 실패 사진 1~2장) / 한계(솔직히) / 재현 방법.
- [ ] **Step 2: 자격요건 매핑 문단** 추가(CV/DL·OpenCV·데이터 라벨링 → 어느 파일이 증거인지).
- [ ] **Step 3: 커밋**
```bash
git add README.md data/eval/samples && git commit -m "docs: README report with results, product vision, and limits"
```

**이해 체크:** README의 결과 표를 보지 않고도 결론 한 문장을 말할 수 있다.

---

### Task 11: 공개 저장소 프라이버시 점검 + GitHub 푸시 (🙋 사람 협업)

**Files:** 저장소 전체

- [ ] **Step 1: 커밋에 원본 사진이 안 들어갔는지 확인**
```bash
git ls-files | grep -E "data/eval/images|data/raw|overlays" || echo "clean: no private images tracked"
```
Expected: `clean: no private images tracked`. (샘플 폴더만 나오면 OK)
- [ ] **Step 2: 🙋 Hyoan님이 GitHub에서 빈 저장소 생성** (이름 예: `fridge-preprocessing-detection`). 계정·인증은 Claude가 대신 못 함.
- [ ] **Step 3: 원격 연결·푸시**
```bash
git remote add origin https://github.com/<사용자명>/<저장소명>.git
git branch -M main
git push -u origin main
```
- [ ] **Step 4: 웹에서 README 렌더링·이미지 표시 확인.**

**이해 체크:** "왜 원본 사진은 안 올리고 라벨·샘플만 올리나?"에 답(집 내부 프라이버시 + 재현성 균형).

---

### Task 12: 면접 walkthrough 리허설

**Files:** `docs/superpowers/specs/2026-08-18-fridge-vision-design.md` 부록 A 활용

- [ ] **Step 1: 부록 A의 예상질문 6개를 소리 내어 답해본다.** 막히는 질문 표시.
- [ ] **Step 2: 막힌 질문의 근거 코드/결정을 Claude와 되짚어 답을 다듬는다.**
- [ ] **Step 3: 60초 "엘리베이터 피치" 정리** — 문제→왜 이 조각→방법→결과→한계 순.

**이해 체크(최종):** 코드를 안 보고 프로젝트 전체를 60초로 설명하고, "왜 그렇게 했냐" 후속 질문 3개를 방어한다. ← **이게 되면 프로젝트 성공.**

---

## Self-Review (계획 ↔ 스펙 대조)

- **스펙 커버리지:** 연구질문·범위(Task 1,7,10) / 데이터·조명변주(Task 2,3) / dev-test(Task 8) / 8조건·절제(Task 5) / 탐지·클래스정렬(Task 7) / 지표·FP-FN·per-class·실패사진(Task 4,9) / 산출물·프라이버시·GitHub(Task 0,10,11) / 한계·면접(Task 10,12) — 전부 태스크 있음. ✅
- **플레이스홀더:** Task 9 Step 2는 구조만 제시하고 "실행 시 완성"이라 명시 — 이는 합의된 코딩 방식(Claude가 작성·설명)에 따른 의도적 처리이며, 인터페이스(`format_per_class`, `subset`, `load_split`)와 알고리즘 7단계는 확정됨.
- **타입 일관성:** `Detection/Truth/Counts/Report`(metrics), `Sample.name`(dataset), `subset`/`load_split` 시그니처가 태스크 간 일치. ✅
```
