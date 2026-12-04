# Données Kaggle — WiDS Datathon 2022

Les fichiers complets (`train.csv` — 75 757 bâtiments × 64 variables — et `test.csv`) proviennent de la compétition publique **WiDS Datathon 2022** sur Kaggle :

- Source : https://www.kaggle.com/competitions/widsdatathon2022/data

## Utilisation avec les données complètes

1. Télécharger `train.csv` depuis Kaggle.
2. Le placer dans `data/raw/train.csv` (ignoré automatiquement par `.gitignore`).
3. Lancer les scripts (`make train-clf`, `make train-reg`) ou le notebook `notebooks/energy_efficiency_modeling.ipynb` : la configuration (`src/config.py`) détecte automatiquement `data/raw/train.csv` en priorité, et bascule sinon sur l'échantillon réaliste `data/sample/wids_energy_sample.csv`.
