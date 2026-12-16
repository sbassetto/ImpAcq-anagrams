# ImpAcq · Anagrams

**Does repeated exposure to unsuccessful problem-solving situations alter subsequent cognitive performance and regional neural responses?**

Pierre Lechat, Eva Alonso-Ortiz and Jean-Samuel Bassetto · Manuscript 8.9f

This repository reproduces the study analyses from coded trial records and masked imaging derivatives. Each participant has a single identifier across MRI, skin conductance, button presses and questionnaire responses. The [analysis guide](docs/ImpAcq_Analysis_Guide.pdf) maps each input and program to the manuscript tables, figures and statistical comparisons.

## Run the analyses

Use Python 3.12 and run the following commands from the repository root. The full dataset uses Git LFS for NIfTI files and compressed physiological traces. After cloning with Git LFS installed, run `git lfs pull` to retrieve them. A source archive containing pointer files alone cannot support the imaging analysis.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

| Command | Starting material | Output |
| --- | --- | --- |
| `python run.py --tables` | Button logs, word events, archived conductance medians, motion summaries and 44 OCEAN items | `results/tables/` |
| `python run.py` | The same records plus EDA and trigger waveforms, masked functional MRI, native ROI coordinates and MNI regional time courses | `results/full/` |
| `python run.py --project-mni` | Replaces the MNI time course input with a new projection from the masked BOLD runs at fixed common voxels. Also rebuilds the 13-person T1 mean. Requires FSL with `FSLDIR` set, the MNI152 2 mm T1 template and its brain mask | `results/projected/` |

The full release contains `data/scans.tsv`. Without that index only the tables command can run. The commands do not download data. A rerun replaces the outputs in its own results folder. [Selected reference estimates](reference/) are separate from the computations. No analysis script reads that directory.

## Follow one observation

Start with [participants.tsv](data/participants.tsv) and the acquisition key in [acquisitions.tsv](data/acquisitions.tsv). In the complete release, use `data/scans.tsv` to resolve all relative paths against `data/`. For a task run, select `status == inclus` before joining on participant and run. A button press indicates a perceived solution. The oral notes do not establish correctness for every word.

| Question | Sample | Read first |
| --- | --- | --- |
| H1 · Did responses take longer on shared targets? | 13 people, 39 runs | `outcomes.tsv`, `table2.tsv`, `without_recent.tsv` |
| H2 · Did conductance vary with earlier omissions? | 64 runs for descriptions, 39 and 60 for inference | `conductance_levels.tsv`, `conductance_tests.tsv` |
| H3 · Did the dorsal raphe shift at a press differ by list? | 12 people for five runs, 13 for three | `table4.tsv`, `MNI/phases.tsv`, `native/phases.tsv` |
| Did regional responses or correlations vary with run or list? | Same panels, plus 13 post-task rest scans | `native/regional.tsv`, `MNI/regional.tsv`, `task_pairs.tsv`, `rest_pairs.tsv` |

## Analysis flow

```mermaid
flowchart TD
    A["Events, presses, EDA and OCEAN"] --> B["records.py"]
    B --> C["behavior.py"]
    D["Masked BOLD, transforms and ROI data"] --> E["imaging.py"]
    B --> E
    E --> F["regional.py"]
    E --> G["connectivity.py"]
    C --> F
    H["model.py"] --> C
    H --> F
    H --> G
    C --> I["figures.py"]
    F --> I
    G --> I
    I --> J["Figures 2 to 5"]
```

[Figure 1](docs/Figure1.svg) records the experimental protocol. The three common targets were GARE, BEAU and RECENT in fixed order. The two lists also differed in their final two targets. Report direction is difficult list minus comparison list. A difference on an individual word cannot distinguish a word effect from its position in the sequence.

## Scope and reuse

The 14 acquisition folders include a pre-pilot. The task analysis includes 64 of 72 task acquisitions. Post-task rest has no pre-task baseline. The imaging pipeline starts after realignment, distortion correction where available and masking. Do not repeat those operations on these derivatives. The public analysis cannot reconstruct the original unmasked images or evaluate the effect of masking against them. This study-specific organization uses tab-separated files and NIfTI derivatives.

Keep direct identifiers, original DICOM files, raw questionnaires with identifying information, clinical or free-text notes and linkage records outside the repository. Do not attempt re-identification. Cite the authors, manuscript and revision used, as listed in [CITATION.cff](CITATION.cff). Contact the corresponding author about reuse permissions. No additional licence is asserted here.
