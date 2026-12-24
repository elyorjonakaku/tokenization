# Supplementary material: BPE vs WordPiece vs Unigram (controlled factorial comparison)

## Contents
- `src/01_prepare_data.py` – builds the six 330k-token corpora, gold and stem segmentations from UD v2, SIGMORPHON 2022 and UniMorph 4.0.
- `src/merge_trainer.c` – BPE (frequency) and WordPiece (exact unigram likelihood gain) merge learner.
- `src/02_run_experiments.py` – 10-fold block CV; trains vocabularies, runs 8 vocabulary x inference cells, all metrics and the Kneser-Ney trigram LM.
- `src/03_analysis.py` – statistics (corrected resampled t-test + Holm, Friedman/Nemenyi, two-way ANOVA eta^2, Spearman) and 300-DPI figures.
- `src/04_fig1.py` – pipeline figure.
- `results/raw/` – 1,440 per-fold result rows; `results/tables/` – every table in the paper; `results/figures/`; `results/environment.txt`; `requirements.txt`.

## Reproduce (Linux, ~70 min on 2 CPU cores)
1. Clone the data into `data/`: `UniversalDependencies/UD_English-EWT, UD_English-GUM, UD_Spanish-AnCora, UD_Czech-PDT, UD_Russian-SynTagRus, UD_Finnish-TDT, UD_Finnish-FTB, UD_Turkish-BOUN, -Kenet, -Penn, -Tourism, -IMST`, `sigmorphon/2022SegmentationST` as `data/sig22`, `unimorph/fin` as `data/um_fin`.
2. `pip install -r requirements.txt` and `gcc -O3 -march=native -o src/merge_trainer src/merge_trainer.c -lm`
3. `python src/01_prepare_data.py data pool > results/corpus_stats.tsv`
4. `python src/02_run_experiments.py pool results/raw 2`
5. `python src/03_analysis.py results` (expects `results/raw` and `results/corpus_stats.tsv`)

Seed 42 everywhere; all random choices (block shuffling) are deterministic.
"# tokenization" 
"# tokenization" 
