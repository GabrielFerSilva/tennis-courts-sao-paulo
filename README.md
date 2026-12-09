# Outdoor tennis courts of São Paulo

How many outdoor (uncovered) tennis courts are there in the city of São Paulo?

## Overview

**Result: about 1,420 outdoor tennis courts (95 % interval 1,341 to 1,507).** This is the number of
courts visible from above in the 2023/2024 aerial orthophoto of the city. It is estimated from a
person's review of 3,076 of the city's 24,071 tiles, where 1,251 courts were marked.
OpenStreetMap, the best existing map, has 648.

The approach: a classifier looks at the whole city, and a person counts.

1. Cut the 25 cm orthophoto of the city into 24,071 tiles of 256 m.
2. Train a tile classifier ("is there a tennis court here?") **without ever showing it São
   Paulo**, using OpenStreetMap labels of other cities.
3. Rank every São Paulo tile by the model's probability.
4. Review a stratified random sample of the ranking: every promising tile, and a random part of
   the rest. A person clicks each court.
5. Estimate the city total from the clicks, with an interval.

The model never produces the number. It only decides where the person looks, so its mistakes
make the interval wider but do not bias the count.

| Final model on São Paulo, never seen in training | |
|---|---|
| Model | ensemble of 3 ConvNeXt-Tiny, 512 px input |
| Average precision on São Paulo, against the review / against OSM | 0.72 / 0.47 |
| Courts of the city in the 1,000 highest ranked tiles (4 % of the city) | 81 % |

## Architecture

```mermaid
flowchart TD
    A[Orthophoto services<br>SP state WMS, Rio ImageServer] -->|download_ortofotos.py| B[25 cm tiles, 256 m, EPSG:31983]
    O[OpenStreetMap courts] --> C
    B --> C[Tile labels and spatial split<br>preprocessing_data.py, train.py]
    C -->|train: Rio, Vinhedo, Valinhos<br>validation: São José do Rio Preto| D[ConvNeXt-Tiny, 3 seeds]
    D -->|P court of every São Paulo tile| E[Review plan: census + 3 random bands<br>review_courts.py plan]
    E --> F[Person clicks the courts<br>review_courts.py serve]
    F --> G[Difference estimator + bootstrap interval<br>review_courts.py estimate]
    O --> G
```

| Script | What it does |
|---|---|
| [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) | end to end, demo or full, with a log |
| [`scripts/download_ortofotos.py`](scripts/download_ortofotos.py) | tile plan, resumable download, tile index, OSM courts |
| [`scripts/preprocessing_data.py`](scripts/preprocessing_data.py) | tile labels, dataset and dataloader |
| [`scripts/models.py`](scripts/models.py) | ResNet, VGG, MobileNet and ConvNeXt with a 2-class head |
| [`scripts/train.py`](scripts/train.py) | spatial split, training, evaluation, label-noise review files |
| [`scripts/predict.py`](scripts/predict.py) | score any area or image with trained checkpoints |
| [`scripts/review_courts.py`](scripts/review_courts.py) | review plan, review web page, estimate |
| [`scripts/review_labels.py`](scripts/review_labels.py) | any model measured against the review instead of OSM |
| [`scripts/simulate_coverage.py`](scripts/simulate_coverage.py) | test of the interval on simulated truths |
| [`scripts/make_plots.py`](scripts/make_plots.py) | every figure, from files in this repository |
| [`scripts/fetch_imagery.sh`](scripts/fetch_imagery.sh) | bring the imagery back from the training machine, or download it again |

## How to Run

### Setup

Python 3.13, the version the pins in `requirements.txt` were tested with:

```bash
python3.13 -m venv .env
.env/bin/pip install -r requirements.txt
```

GPU training was done with Python 3.10 and [`requirements-gpu.txt`](requirements-gpu.txt).

### One command

```bash
scripts/run_pipeline.sh          # demo: a few minutes on a laptop CPU
scripts/run_pipeline.sh full     # download, train, plan: many hours, needs a GPU and 13 GB of disk
```

Each run writes its outputs and `pipeline.log` to `runs/pipeline/<time>-<mode>/`. The trace of a
demo run with no imagery on disk, which ends with the final estimate, is in
[`experiments/pipeline_demo/`](experiments/pipeline_demo/). A quick check of the `full` mode:
`SEEDS=0 EXTRA_TRAIN_ARGS="--limit-tiles 200 --epochs 1" scripts/run_pipeline.sh full` (it still
downloads the imagery that is missing).

### Step by step

```bash
P=.env/bin/python
# 1. imagery (resumable); repeat for rj, vinhedo, valinhos, rio_preto. The OSM courts used as
#    labels are in data/ (for a new city: download_ortofotos.py courts --cidade <key>)
$P scripts/download_ortofotos.py download --cidade sp

# 2. final model (repeat with --seed 1 and 2)
$P scripts/train.py --model convnext_tiny --img-size 512 --cities rj vinhedo valinhos \
    --val-cities rio_preto --test-city sp --ignore-neg-above 0.99 --seed 0 --workers 8

# 3. review plan, review, estimate
$P scripts/review_courts.py plan --predictions experiments/final/rj_sp-state_seed{0,1,2}/predictions.csv --dir <folder>
$P scripts/review_courts.py serve    --dir <folder>   # http://127.0.0.1:8765, needs the São Paulo tiles
$P scripts/review_courts.py estimate --dir <folder>   # writes estimate.json and courts.geojson there
```

Without `--dir`, the review commands use [`review/`](review/), the plan and answers behind the result.

The imagery is not included (13 GB), except the 9 tiles of the demo. What defines it is: the tile
lists and indexes, city limits, source notes and OSM court files under [`data/`](data/). It is
downloaded with step 1, or copied from the training machine with `scripts/fetch_imagery.sh sp rj`. The review page and
`predict.py --city` without `--around` need the São Paulo tiles on disk.

### Tests

```bash
.env/bin/python -m pytest   # 47 tests, under a minute on a laptop CPU; no imagery, GPU or network
```

They check what the result rests on:

- **The count.** The committed review answers give 1,420 (1,341-1,507), with the 21 + 7 marks
  left out by the rules. The review plan is rebuilt byte for byte from the final models' scores.
  On a small made-up plan, both estimators average to the true count over every possible sample,
  and the rules on the marks behave as described.
- **São Paulo is never trained on.** The split of the final models, rebuilt from the tile
  indexes, is the one in their `predictions.csv`, with no training tile within 2,048 m of São
  Paulo or Rio Preto. The buffer and the tiles shared by two cities are also checked on a
  made-up grid.
- **Labels and coordinates.** UTM conversion matches PROJ to 1 mm, the tile plan is rebuilt from
  the city limit, and training and review use the same rule for OSM courts.
- **Models.** The three published checkpoints load and reproduce their saved predictions on two
  demo tiles (skipped when those tiles are not on disk). Metrics and loss are checked against
  values worked out by hand.

## Demo Guide

Run `scripts/run_pipeline.sh`. It needs no GPU and changes no tracked file.

| Step | What to look at |
|---|---|
| 1. Scores the 9 tiles around a point in Pinheiros with the 3 final models. The tiles are included, so this works offline; for another point the tiles are downloaded | the printed table and `predict/sheet.jpg`: the sports club comes first |
| 2. Rebuilds the review plan from the models' scores of all 24,071 tiles | `cmp` shows it is byte for byte the plan that was reviewed |
| 3. Estimates the number of courts from the review answers, on a copy | per-stratum table, estimate and intervals |
| 4. Redraws the figures | `figures/*.png` |

To try another place or city:

```bash
DEMO_POINT=-23.6000,-46.7200 DEMO_RADIUS=400 scripts/run_pipeline.sh
.env/bin/python scripts/predict.py --checkpoint experiments/final/rj_sp-state_seed*/best_fp16.pt \
    --city campinas --around -22.9056,-47.0608 --radius 300
```

## Results

### Choosing the architecture and input size

Four architectures, two input sizes, three seeds each, on the same spatial split of São Paulo and
Rio blocks. Mean average precision (AP); only about 1 % of the tiles have a court, so accuracy
says nothing.

| Model | AP validation, 256 / 512 px | AP test, 256 / 512 px |
|---|---|---|
| **ConvNeXt-Tiny** | 0.52 / **0.57** | 0.49 / 0.48 |
| MobileNetV3-Large | 0.44 / 0.53 | 0.32 / 0.49 |
| ResNet-50 | 0.43 / 0.50 | 0.34 / 0.43 |
| ResNet-18 | 0.40 / 0.50 | 0.28 / 0.44 |

ConvNeXt-Tiny at 512 px was chosen on validation. On test it ties with MobileNetV3-Large.

![model comparison](docs/figures/model_comparison.png)
![training curves](docs/figures/training_curves.png)

### The final model: São Paulo never seen

| Training data (all 3 seeds) | AP validation (Rio Preto) | AP São Paulo, mean of seeds | AP São Paulo, ensemble |
|---|---|---|---|
| **Rio + Vinhedo + Valinhos** (final) | **0.79** | **0.45** | **0.47** |
| Rio only (ablation) | 0.74 | 0.40 | 0.43 |
| ResNet-18, 256 px, Rio only (first attempt) | | 0.14 | 0.20 |

Against OSM, every court that OSM lacks counts as an error. The review gives the real labels for a
random sample of the city, so each model can also be measured against it
([`scripts/review_labels.py`](scripts/review_labels.py); each reviewed tile weighs as the tiles of
its stratum it stands for, so the numbers hold for the whole city):

| Ensemble of 3 seeds | AP against the review (95 %) | AP against OSM | Precision / recall at the validation threshold, review | same, OSM |
|---|---|---|---|---|
| **Rio + Vinhedo + Valinhos** (final) | **0.72** (0.67-0.77) | 0.47 | 0.83 / 0.58 | 0.38 / 0.65 |
| Rio only | 0.71 (0.66-0.75) | 0.43 | 0.89 / 0.50 | 0.42 / 0.58 |
| ResNet-18, 256 px, Rio only | 0.24 (0.23-0.25) | 0.20 | 0.35 / 0.16 | 0.24 / 0.26 |

Most "false positives" against OSM are real courts. The gain of Vinhedo and Valinhos, clear on
the validation city and against OSM, is within the noise against the review (difference
-0.08 to +0.06). Ranked by the final model, the 1,000 highest tiles hold about 81 % of the city's
courts and the 3,000 highest about 91 %; the model alone, at its threshold, says yes to 537 tiles
holding about 73 % of the courts. That is why it chooses where to look and does not count.
Numbers in [`docs/figures/review_evaluation.csv`](docs/figures/review_evaluation.csv).

![São Paulo precision-recall](docs/figures/sp_transfer.png)

### The review plan

![review plan](docs/figures/review_plan.png)

3,076 tiles are planned: a census of the 1,000 highest ranked tiles and every tile with an OSM
court (1,076 tiles), plus 600, 600 and 800 random tiles of the three lower bands. The tiles are
shown in an order that interleaves the strata, so the estimate is valid wherever the review
stops.

### The count

All 3,076 tiles were reviewed, in about three hours.
[`docs/review_demo.mp4`](docs/review_demo.mp4) shows 80 seconds of it, tiles 2,366 to 2,399:

- the tile (yellow frame) with 32 m of its neighbours around it
- OSM courts as orange crosses, confirmed by a click each (numbered circles) or left out when
  nothing is there, as on the first tile
- tiles with no court, among them a multi-sport court that is not counted, saved with Enter
- the page's running estimate and per-stratum progress. It reads about 1,570 there, with 2,365
  tiles reviewed; the final one, with every tile and the two rules below, is 1,420.

Two fixed rules were applied to the 1,279 marks before counting
([`review/marks_left_out.csv`](review/marks_left_out.csv)); the answers in
`review/annotations.jsonl` stay as they were given:

- **Same court twice (21 marks).** A court on the edge of two tiles was sometimes clicked in both.
  Marks closer than 10 m are one court (courts side by side are 14 m or more apart), counted in
  the tile that holds its center. All 21 were checked by eye.
- **Outside the city (7 marks).** Courts 6 to 139 m beyond the city limit, on border tiles.

| Stratum | Tiles | Reviewed | Courts marked | Each reviewed tile stands for | Estimated courts |
|---|---|---|---|---|---|
| census | 1,076 | 1,076 | 1,206 | 1 tile | 1,206 (exact) |
| band 1 | 1,968 | 600 | 34 | 3.3 tiles | 112 |
| band 2 | 4,965 | 600 | 10 | 8.3 tiles | 83 |
| band 3 | 16,062 | 800 | 1 | 20.1 tiles | 20 |
| **total** | 24,071 | 3,076 | 1,251 | | **1,420** (95 % interval 1,341-1,507) |

The 95 % interval is a stratified bootstrap of the band samples (normal interval 1,344-1,497).
With every mark as given, the estimate would be 1,460: the three repeated marks in the bands
weighed 3.3 or 8.3 courts each. The difference and expansion estimators give the same number
here because every tile with an OSM court is in the census, so the bands have no OSM courts.
Of the 648 OSM courts, 75 (12 %) were not confirmed: roofed, demolished or misplaced.

![estimate as the review advances](docs/figures/estimate.png)

## Design decisions

| Decision | Why |
|---|---|
| Count by human review, not by the model | Precision against OSM is far from what a count needs. A model count would carry an unknown bias; a random sample gives an unbiased estimate with an interval. |
| Classify tiles instead of detecting courts | OSM gives court positions, not reliable outlines. The person does the localization. |
| São Paulo is the test set and is never trained on | The scores that build the plan are not inflated by memorised courts. |
| Spatial splits with a 2,048 m buffer, validation is a whole city | Neighbouring tiles share clubs and condominiums; random splits would leak. |
| Add Vinhedo and Valinhos | Same imagery as São Paulo, without showing São Paulo. Better than Rio alone in every seed. |
| Ignore negatives with P(court) > 0.99 in the loss | They are likely courts missing from OSM. The effect against a 0.90 cutoff was small (validation AP 0.46 vs 0.44, ranges overlap). |
| 25 % of positives in each batch | Positives are 1 % of the tiles. |
| Review plan rebuilt with the final model | The first plan came from the ResNet-18 runs. It was replaced before the review started, using only model scores and OSM, never review answers, so the estimator stays unbiased. |
| Difference estimator | It starts from the OSM count and only estimates the correction, including OSM courts that are not visible. |
| Fixed rules on the marks, raw answers kept | Repeated and out-of-city marks are removed by code that anyone can rerun and check, not by editing answers. A judgement-based second look only at the marked tiles would remove false positives without looking for missed courts, and bias the count down. |

## Limitations

- The count is of courts **visible from above** in imagery flown in 2023/2024. Roofed courts are
  not counted, which matches "outdoor". Courts built or demolished since are not reflected.
- **One reviewer**, no second opinion. Beach tennis, padel and multi-sport courts can be
  confused with tennis courts. No court was marked as doubtful.
- **The reviewer saw the stratum of each tile** and the running estimate on the review page.
  Empty tiles of the two lowest bands took a median of 1 s, against 2 s in the census and band 1:
  emptier images, or lower attention, cannot be told apart. A court missed in band 3 is worth 20
  in the total. A blind second pass (strata hidden, census tiles mixed in) would measure this.
- **The interval is somewhat narrow.** On simulated truths the 95 % bootstrap interval contained
  the truth 87 to 94 % of the time, because courts in the low bands are rare and clustered
  ([`experiments/estimator_coverage/`](experiments/estimator_coverage/)). The estimate itself
  showed no bias.
- The architecture was compared on a split that included São Paulo blocks. The final models were
  then trained without any São Paulo tile.
- Retraining on a GPU does not give identical weights. The review plan is reproduced from the
  saved predictions.
- Pretraining of the final model is ImageNet. One simple run with aerial-image weights
  (SatlasPretrain, Swin-V2-B, default settings, one seed) did worse: AP against the review 0.57,
  against 0.72 for the final ensemble ([`experiments/hp_search/`](experiments/hp_search/)). It
  was not tuned, so this does not rule aerial pretraining out.
- The imagery comes from public map services that may change.

## Evidence

| Where | What |
|---|---|
| [`report.pdf`](report.pdf) | the project report: data, splits, models, the count and its limits. LaTeX source and figure script in [`docs/report/`](docs/report/) |
| [`experiments/`](experiments/) | config, metrics, per-epoch history and log of every run; predictions; final checkpoints |
| [`experiments/pipeline_demo/`](experiments/pipeline_demo/) | log and scored tiles of an end-to-end run |
| [`tests/`](tests/) | automated tests of the count, the split, the labels and the models (`.env/bin/python -m pytest`) |
| [`docs/figures/`](docs/figures/) | figures and the numbers behind them (CSV) |
| [`docs/review_demo.mp4`](docs/review_demo.mp4) | 80 s screen recording of the review (720p copy) |
| [`docs/review_tennis_courts_program.mov`](docs/review_tennis_courts_program.mov) | the same recording at its original resolution (2880 x 1680, 500 MB) |
| [`review/`](review/) | the plan, every answer of the review (appended, with time), the estimate (`estimate.json`), the courts as points (`courts.geojson`) and the marks left out by the rules |

Imagery: IGC / SEMIL, Government of São Paulo State (DataGEO / IDE-SP), and Instituto Pereira
Passos, Rio de Janeiro. Court locations: © OpenStreetMap contributors.
