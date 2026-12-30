# SlabFlow

Start at the edge of an annotation. Give SlabFlow **one labeled CT plane** and the adjacent grayscale CT planes. It proposes surface masks for those planes and orders small regions for review. There is no need for a label on the far side of the volume. No training, GPU or network service is required for inference.

On 32 Vesuvius Challenge test stacks, the combined tracker made **25,057 fewer pixel errors (2.01%)** than propagating the same mask using OpenCV Farnebäck with a 35 pixel window. It improved foreground Dice on 26 of 32 stacks. The gains are modest. Start by checking four steps from the seed. Errors accumulate quickly.

![Per stack comparison with Farnebäck](comparison.svg)

## Run on a labeled stack

Use Python 3.12 and a fresh output directory. The example uses the [public surface dataset](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle). Read the [Vesuvius data license](https://dl.ash2txt.org/LICENSE.txt) and verify permission before downloading. The optional download command uses curl and retrieves 56 pairs (2.84 GB). Use trusted TIFFs only. Keep images, masks and review outputs local.

~~~sh
python -m pip install -r requirements.txt
python test_flow.py
python download.py ct --fetch
python flow.py ct/images/sample_00018.tif ct/labels/sample_00018.tif 80 96 result
python demo.py ct sample_00018.tif 80 1 8 local.png
~~~

The example reads CT pages 80 through 96 and **only page 80** of the labels. Indices start at zero. Page 0 of result/proposal.tif is the proposal for source page 81. Reverse the direction by setting the end below the start. For an in-memory seed call `flow.propose(stack, seed)` with a uint8 array shaped (depth, height, width) in travel order and a two dimensional mask at index 0. Each result contains the proposed mask, disagreement scores by tile, the slab estimate and the Farnebäck estimate. All masks use 0 for background, 1 for surface and 2 for unknown.

Open result/review.csv and select a source page. Each row points to the upper left corner of a 16 × 16 tile. Review the top ranks against the CT, then check the boundaries and unknown regions before extending anything. A seed cannot supply a missing sheet. The CLI never changes the input files. Annotations in a longer run can differ from shorter runs because the slab sees the whole input CT interval.

The optional demo uses a held reference for retrospective comparison. It shows copying, Farnebäck, SlabFlow and suggested inspection tiles. Green marks correct foreground, orange false positives, cyan misses and yellow tile borders. Unknown reference areas are dimmed. Try sample_00476.tif and sample_00844.tif as well to see both an improvement and a regression. The plot above uses counts only.

## Final evaluation

| Steps from seed | Copy Dice | Farnebäck 35 | Slab alone | SlabFlow | Errors with Farnebäck | Errors with SlabFlow |
|---|---:|---:|---:|---:|---:|---:|
| 4 | .634842 | .804595 | .811593 | .814206 | 243,763 | 231,836 |
| 8 | .412460 | .682514 | .686979 | .691889 | 395,540 | 384,419 |
| 16 | .231791 | .511812 | .504899 | .514864 | 605,961 | 603,952 |
| Pooled | .427671 | .666558 | .667942 | .673775 | 1,245,264 | 1,220,207 |

The second run reproduced all 1,152 method rows except timing. We scored 288 distinct targets from 96 seed planes. Across 16,773,364 known reference pixels, precision rose from .668437 to .674620 and recall from .664689 to .672932. Median time for both flows, fusion and ranking was 1.68 seconds per 16 step interval with five concurrent CPU workers, excluding reads. The combined method does more work than Farnebäck alone.

**What to check first.** Selecting the densest 5% of tiles on each plane covered 17.43% of errors. Ranking by tracker disagreement covered 16.45%, and change from the seed covered 16.05%. We chose density as the default after this comparison. Use `--order disagreement` to inspect conflicting paths. All three use the same budget, rounded up (5,697 of 113,904 tiles). This measures concentration of errors. It does not show how long an annotator would need or whether they would notice an error.

## How the tracking works

1. Smooth the CT slab with Gaussian sigmas (0.8, 2, 2) along (z, y, x). Form products of intensity gradients and average them over a broader region with sigmas (5, 11, 11). Fit a local velocity by least squares on the brightness constraint. Add 1 + 0.01 times the spatial tensor trace to both diagonal terms. Limit speed to three pixels per step.
2. Integrate each step backwards with a trapezoidal correction. Separately, compute backward OpenCV Farnebäck flow between adjacent CT planes (scale 0.5, 3 levels, window 35, 3 iterations, polynomial size 5, sigma 1.2). Compose each displacement history back to the original plane.
3. Mix the two source coordinates with weights 0.6 for the slab and 0.4 for Farnebäck. Sample the seed once with bilinear weights. Mark unknown when known support is below half. Otherwise require at least half of the known mass for foreground. This avoids repeatedly resampling thin masks.

Both paths can follow the wrong surface near touching sheets, sharp turns or large motions. They can also agree on the same mistake. No claim is made about sheet identity, ink detection, reading accuracy or superiority to trained segmentation systems.

## Reproduce the comparison

~~~sh
python bench.py ct dev new_dev.csv
python bench.py ct test new_test.csv
python score.py new_test.csv
python check.py ct new_blind.csv
python report.py new_blind.csv
python figure.py
~~~

The [manifest](manifest.csv) records filenames, byte counts and splits. We used the first four of 892 sorted image names for tuning, including trials with narrower windows and projected gradients. For the initial comparison, we took 20 evenly spaced entries from the remainder. We selected position floor((i + 0.5) × N / k) for i from 0 through k minus one, with N remaining names and k desired samples. The [initial results](summary.txt) led us to combine the slab and Farnebäck paths. We fixed the blend before evaluating another 32 files selected the same way from the remaining 868. These files were held out for this tracker. Some labels may have appeared in other work. Files need not represent different scrolls.

For depth D the seeds are at floor(D/4), floor(D/2) and floor(3D/4), moving forward, backward and forward respectively. Each method sees the same seed. We hide all other labels until scoring. Reference 2 is ignored. Unknown predictions on true foreground count as misses. Errors sum false positives and false negatives. Dice is twice the intersection divided by the sum of predicted and true foreground sizes. Wins pool the nine targets per file. [Counts](blind.csv) and [report](blind.txt) include all final files. The figure script reads blind.csv. Timings and floating point details may vary across platforms.

## Credit and use

Data used in this work were obtained from the EduceLab-Scrolls dataset where applicable. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). See the [Vesuvius Challenge datasets](https://scrollprize.org/data_datasets).

MIT covers this project's software and documentation. Data and third party libraries retain their own terms. OpenAI Codex implemented the code, ran the comparisons and prepared the documentation. No human annotation, adoption or endorsement is claimed.
