# src/splatpose — Parte 1 (owner: Andrea)

Non reimplementiamo SplatPose: `third_party/SplatPose/` (clonato da
https://github.com/m-kruse98/SplatPose dal notebook di setup) resta il codice ufficiale,
intoccato. Qui dentro ci va solo il nostro codice che lo fa girare con i nostri percorsi e lo
collega al resto del progetto.

## File

- **`run_class.py`** — lancia `train_and_render.py` (ufficiale) come sottoprocesso per una
  classe, misura tempo totale e picco di memoria GPU (poll di `nvidia-smi`), fa il parsing
  delle metriche stampate (image/pixel AUROC, AUPRO) e scrive una riga in
  `results/metrics.csv`. Usato da `notebooks/part1_splatpose.ipynb`. Esempio:
  `python src/splatpose/run_class.py --class 02Unicorn --config default`.

## Ancora da fare (prossimi branch `andrea/...`)

- Export di pose stimate, render di riferimento e mappe di anomalia nel formato del
  contratto dati (`poses/`, `renders/`, `anomaly_maps/`) — oggi `train_and_render.py` tiene
  questi dati solo in memoria e li scarta dopo aver stampato le metriche.
- Training delle 4 splat di default con salvataggio dei checkpoint a 7k/15k/30k iterazioni.
- Harness per l'ablation (viste, iterazioni, step di refinement) sopra `run_class.py`.
- Estensione 2 lato confronto fisso (DINOv2 al posto di EfficientNet-B4).
- Supporto allo script di training riusato da Germana in Estensione 1.
