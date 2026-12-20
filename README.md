# judgeaudit

A small Python package for checking whether an LLM judge agrees with human labels well enough to replace one human annotator. It implements the AltRA-Test from Omar et al. (2026), which works on pooled labels from anonymous annotators, so different people can have labelled different items.

I could not find code released for the paper, so this is written from its description. A few details the paper does not state are my own choices, listed under Limits below.

There is also a copy of the test in JavaScript (`docs/`), so you can paste a CSV into a web page and get a verdict without installing anything. Nothing is uploaded. The page is at https://fahimkarim01.github.io/judgeaudit/ and also shows the replication results.

## Install

```
git clone https://github.com/fahimkarim01/judgeaudit
cd judgeaudit
pip install .
```

Needs Python 3.10 or newer.

## Usage

The input is one row per item. Human labels go in columns starting with `human` (at least three per item, blanks allowed) and each judge gets its own column:

```
human_1,human_2,human_3,human_4,Gemini-Flash,Q3-14b
1,3,3,,3,2
5,1,2,,2,2
```

`examples/cebab_stars.csv` is a real example with 300 restaurant reviews rated 1 to 5 by humans and four LLM judges.

Command line:

```
judgeaudit test examples/cebab_stars.csv --judge Gemini-Flash --metric ordinal --levels 1,2,3,4,5
```

```
judge: Gemini-Flash
PASS  (p = 0.0133, lower 5% bound = +0.0089)
human agreement 0.722   mixed-panel agreement 0.731   margin 0.028
items used 300 (dropped 0), bootstrap draws 300
```

The exit code is 0 on a pass and 1 on a fail. Use `--metric ordinal` when labels are ordered numbers and `nominal` (the default) for plain categories.

```
judgeaudit compare examples/cebab_stars.csv --metric ordinal
judgeaudit plan examples/cebab_stars.csv --judge Gemini-Flash --metric ordinal
```

`compare` tests every judge column and corrects for the number of judges (Holm by default, `--adjust bh` for Benjamini-Hochberg). `plan` shows how the verdict changes when you use fewer items.

From Python:

```python
from judgeaudit import altra_test
from judgeaudit.data import load_csv

human, judges = load_csv("examples/cebab_stars.csv")
res = altra_test(human, judges["Gemini-Flash"], levels=[1, 2, 3, 4, 5], metric="ordinal", B=1000)
print(res.summary())
```

## How the test works

In each of B bootstrap rounds (300 by default) the items are resampled with replacement. For every sampled item, three of its human labels are drawn without replacement. That is the human panel. The mixed panel is the same panel with one randomly chosen label replaced by the judge's label. Krippendorff's alpha is computed for both sets of panels (R_h and R_m), and the difference is adjusted by a margin that is larger when the humans disagree more:

```
delta_adj = (R_m - R_h) + 0.1 * (1 - R_h)
```

The judge passes if the 5% quantile of delta_adj is above zero. The p-value I report is `(1 + #{delta_adj <= 0}) / (B + 1)`.

## Checks I ran

All numbers below come from the files in `results/`, produced by the scripts in `scripts/`.

Human agreement. The paper publishes the human Krippendorff's alpha for each task. Computed from the public data, mine is within 0.01 of it on all 14 tasks I used (see the table below).

Replication. The authors released judge labels for many prompting setups per task (`naghamo/altra-test` on Hugging Face). I ran the test on every setting of 14 tasks, 856 in total. I left out the image, audio and video tasks because they are large. Pass rates by judge family, next to the paper's rates over all 20 tasks:

| Family | Here | Paper |
|---|---|---|
| Zero-shot | 36.2% (58 of 160) | 37.3% |
| Few-shot | 32.9% (50 of 152) | 35.3% |
| Chain of thought | 30.0% (45 of 150) | 35.3% |
| Ensemble | 32.6% (45 of 138) | 41.3% |
| GEPA | 23.8% (10 of 42) | 18.8% |
| Other variants | 44.4% (95 of 214) | not reported |

These are close except for ensembles, where I get a lower rate and a different ordering. The tasks differ (14 against 20), so I can't say whether that is the cause.

Per task:

| Task | Scale | Human alpha, paper | Human alpha, here | Settings passing | After Holm |
|---|---|---|---|---|---|
| CEBaB | ordinal | 0.72 | 0.722 | 98 / 98 | 98 |
| ChaosNLI | nominal | 0.28 | 0.286 | 64 / 76 | 25 |
| EPIC | ordinal | 0.20 | 0.203 | 56 / 88 | 13 |
| D10K Prompts | ordinal | 0.37 | 0.360 | 26 / 52 | 6 |
| Scruples | nominal | 0.38 | 0.384 | 14 / 48 | 9 |
| FER+ | nominal | 0.51 | 0.511 | 10 / 43 | 4 |
| MultiPref | ordinal | 0.28 | 0.281 | 12 / 60 | 4 |
| DICES-350 | ordinal | 0.20 | 0.198 | 9 / 48 | 0 |
| CIFAR-10H | nominal | 0.88 | 0.882 | 7 / 43 | 0 |
| SummEval | ordinal | 0.60 | 0.603 | 3 / 48 | 1 |
| ConvAbuse | ordinal | 0.72 | 0.716 | 4 / 66 | 0 |
| Measuring Hate Speech | ordinal | 0.53 | 0.530 | 0 / 60 | 0 |
| Loneliness | ordinal | 0.90 | 0.901 | 0 / 66 | 0 |
| Persuasion | ordinal | 0.31 | 0.303 | 0 / 60 | 0 |

The paper says every judge passes on CEBaB and none passes on Persuasion, Measuring Hate Speech or Loneliness. Both hold here.

Simulation. With simulated labels where the truth is known (4 labels, 6 annotators, 200 items, 100 runs per cell, noise rates 0.1 to 0.5), a judge worse than the humans passes 1.9% of the time on average and at most 16%. A better judge passed in every run. A judge exactly as good as the humans passes between 19% (low noise) and 97% (high noise), which follows from the margin: it is larger when humans disagree more.

Many settings. Testing every prompt variant and keeping the passes makes lucky passes likely. Of the 856 settings, 302 pass the raw test (this count re-runs borderline settings with more draws, so it is one lower than the 303 in the family table), 254 survive Benjamini-Hochberg and 160 survive Holm, each applied within a task.

Sample size. For the 160 zero-shot settings I drew random subsets of 50 to 200 items and asked from what size the subset gives the same verdict as the full 300 in at least 90% of draws:

| Full-sample verdict | Settings | Agree within 200 items | Median items needed |
|---|---|---|---|
| Fail | 102 | 100 | 50 |
| Pass | 58 | 36 | 150 |

A clear fail shows up with about 50 items. A pass takes longer to trust, and 22 of the 58 never settled within 200 items.

## Limits

- The paper does not say how the ordinal distance or the p-value are defined. I use squared distance between ordered codes, scaled to [0, 1], and the p-value above. The human-agreement match is the only check I have on the distance; a nominal distance gives clearly different values (0.38 instead of 0.72 on CEBaB). Nothing checks the p-value definition.
- A pass means the judge was not distinguishably worse than a random human label on this sample, at this margin. It does not carry over to other data or prompts.
- When human agreement is below about 0.2 the margin gets wide and the package prints a warning.
- Under about 100 items the verdict is unstable.
- Bootstrap p-values have resolution 1/(B+1). `compare` re-runs borderline judges with more draws before correcting.
- The CLI assumes nominal labels unless told otherwise; the web page guesses ordinal when every label is a number.
- The JavaScript version uses a different random generator, so it agrees with the Python one only up to bootstrap noise. On the example with 4,000 draws, mixed-panel agreement is 0.7310 vs 0.7310, 0.7836 vs 0.7837 and 0.7874 vs 0.7875.

## Reproducing

The simulation needs no data. The replication needs the parquet files from the Hugging Face dataset in a folder called `data`:

```
pip install ".[dev]"
python scripts/replicate.py data
python scripts/multiplicity_check.py data
python scripts/items_needed.py data
python scripts/validate_simulation.py
python scripts/build_site_data.py
pytest
```

On a laptop CPU the replication takes a couple of minutes, the multiplicity check about seven, the sample-size run about thirteen and the simulation about seven.

## References

- Nagham Omar, Rotem Dror, Almog Gueta, Avigdor Gal, Roi Reichart, Nitay Calderon. AltRA-Test: An Alternative Annotator Test for LLM Judges Without Shared Annotators. arXiv 2611.26073, 2026.
- Nitay Calderon, Roi Reichart, Rotem Dror. The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically Justify Replacing Human Annotators with LLMs. arXiv 2501.10970, 2025.
- Data: `naghamo/altra-test` on Hugging Face, CC BY 4.0. `examples/cebab_stars.csv` is 300 items from its CEBaB part, which comes from the CEBaB dataset; that licence applies too.

I am not affiliated with the authors.

## Licence

MIT. Md. Fahim Karim ([@fahimkarim01](https://github.com/fahimkarim01))
