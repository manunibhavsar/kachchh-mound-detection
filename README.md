# Archaeological Mound Detection in Kachchh

Does spatial context improve archaeological mound detection? This project compares a
**per-pixel Random Forest** with a **patch-based CNN** for detecting Harappan mounds in
Kachchh, Gujarat, using Sentinel-1 and Sentinel-2 data.

## Data
- **Sentinel-1 GRD** (IW mode, VV + VH), ascending and descending passes, median composites, 2014–2020
- **Sentinel-2** (harmonized), 9 bands (B2–B7, B8A, B11, B12), cloud < 20%, median composite, 2015–2020
- Combined into a **13-band composite** (4 radar + 9 optical) in Google Earth Engine
- **ESA WorldCover 2021**, used to sample background (non-mound) points evenly across land-cover types
- **9 known sites:** Dholavira, Surkotada, Kanmer, Shikarpur, Khirasara, Kotada Bhadli, Juni Kuran, Desalpar, Pabumath

## Methods
**Random Forest** (`random_forest_mound_detection.js`)
- Positives: 250 m buffers around the 9 sites; negatives: 40 stratified points per WorldCover class (100 m buffers)
- Pixels sampled at 10 m, split 70/30 at random; 128 trees
- Probability map displayed above 0.55, following Orengo et al. (2020)

**CNN** (`cnn_patch_export.js` + `Kachchh_Mound_Detection_CNN.ipynb`)
- 33 × 33-pixel patches (≈330 m) of the 13-band composite: 30 points per site plus the same stratified negatives
- Exported as TFRecord from Earth Engine, trained in Google Colab
- Tested with **site-grouped cross-validation**: 3 folds, each holding out 3 whole sites

## Results
| Model | Test design | Kappa |
|---|---|---|
| Random Forest | Random 70/30 pixel split | 0.866 |
| CNN | Site-grouped CV (3 folds) | 0.115 ± 0.167 |

CNN folds: 0.090 (Juni Kuran, Kanmer, Surkotada), 0.330 (Dholavira, Khirasara, Pabumath),
−0.076 (Desalpar, Kotada Bhadli, Shikarpur).

## What I learned
- **The two scores are not directly comparable.** In the random pixel split, pixels from the
  same site appear in both training and testing, so the Random Forest score is likely
  inflated by spatial leakage.
- When whole sites are held out, the CNN struggles to generalise. With only 9 known sites,
  there is too little variety to learn what a mound looks like in general.
- A fair comparison needs both models tested on the same held-out sites.

## Limitations
- Only 9 positive sites
- Background points could include unrecorded mounds
- Results are candidate areas, not confirmed sites; ground checking would be needed

## How to run
1. Paste either `.js` script into the [Earth Engine Code Editor](https://code.earthengine.google.com) and click **Run**.
2. For the CNN, run the export task in `cnn_patch_export.js`, then open the notebook in Colab with the TFRecord file from Google Drive.

## Reference
Orengo, H. A., et al. (2020). Automated detection of archaeological mounds using machine-learning
classification of multisensor and multitemporal satellite data. *PNAS*, 117(31), 18240–18250.
