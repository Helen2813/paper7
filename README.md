# Evaluating the Identifiability of Temporal Delay and Response Attenuation in Endometrial Decidualization

**Elena Krikun, Wael Fahmy and Abedalrhman Alkhateeb** · Lakehead University

A cell can show a weak response at a particular time because it responded later or because its response was smaller. Which of these explanations can the sampling schedule distinguish?

**[Start with the V04 analysis](publication/v04/README.md)** · [Results by culture](publication/v04/results/v04/joint_summary.csv) · [PRL and IGFBP1](publication/v04/journal/figures/markers.pdf) · [Sensitivity to cutoffs](publication/v04/results/v04/sensitivity.csv)

## Why the missing 72-hour measurement matters

In four primary cultures, predicting a response at 96 hours after a 24-hour delay requires the expression level at 72 hours. The study measured expression at 48 and 96 hours. We varied the missing value between those two measurements and refitted the baseline and amplitude for each choice.

![Workflow for a 24-hour delay. Six values assume the initial level, three match measured times and one varies between neighboring observations.](publication/v04/journal/figures/pipeline.png)

| Question | Result |
| --- | ---: |
| How many profiles passed the observed range cutoff? | 56,988 |
| How many had a small error for every allowed value at 72 hours? | 216 |
| How many had a small error under linear interpolation? | 852 |
| How many could have a small error for at least one allowed value? | 2,315 |
| How many of these could vary after shifting? | 2,314 |
| How many could meet both the error and shape criteria at the same value? | 91 |

Each profile represents one source row in one culture. The 91 profiles represent 82 distinct source rows. After a further expression screen, 30 profiles remained. These counts describe what is possible under the model. The biological delay is unknown.

The result depends on what we assume about expression before stimulation. Among the same 2,314 profiles, the measured values and the assumed baseline together ruled out close shape agreement for 94.1%. Using the three measured matches alone ruled it out for 25.2%. The [analysis guide](publication/v04/README.md) explains the thresholds, the role of the baseline and the separate eight-donor comparison.

## Check the published files

From the repository root, run the following with Python 3.12. The first check uses only the Python standard library and does not download data.

```bash
python3 publication/v04/verify.py
```

See [reproduction instructions](publication/v04/README.md#reproduce-the-24-hour-comparison) for the calculation from GEO counts. The three public studies are [GSE246591](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246591), [GSE200200](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE200200) and [GSE243039](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243039).

## Earlier work

- The [earlier manuscript bundle](publication/recomb2027_paper7/README.md) preserves the original analysis and instructions.
- The [development experiments](reproducibility/) concern recorded exposure duration. Those experiments do not validate transcription onset. The [previous README](https://github.com/Helen2813/paper7/blob/d92f4e678edf1e9ee2dc4f01d2cc006682d0ab0e/README.md) documents the development results and limitations.
- The [OnsetAudit prototype](onsetaudit/) inspects sample metadata. Run it with `bash launch_onsetaudit.sh`. The original versioned scripts remain at the repository root.

Research use only. The descriptive cutoffs have no calibrated clinical interpretation.
