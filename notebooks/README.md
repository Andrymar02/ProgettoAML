# notebooks

- `00_setup_colab.ipynb` — notebook comune: monta Drive, clona il repo, installa le dipendenze,
  compila il rasterizer CUDA di 3DGS. Da eseguire per primo, su qualunque account Colab (incluso
  l'account di backup, vedi `docs/divisione_lavoro.md`).

Ogni owner aggiunge qui il proprio notebook quando inizia a produrre risultati:

- `part1_splatpose.ipynb` (Andrea) — riproduzione + ablation (Tabella 1).
- `part2_editing.ipynb` (Angelo) — editing della splat + generazione dataset sintetico.
- `part3_detector.ipynb` (Francesco) — training/valutazione single vs two-stream (Tabella 2).
- `ext1_no_pose.ipynb` (Germana) — splat senza pose note (COLMAP/VGGT).
- `ext2_dinov2.ipynb` (Andrea + Francesco) — confronto fisso e teste con DINOv2.

Ogni notebook deve: fissare il seed, salvare la config usata accanto ai risultati, e scrivere
ogni risultato come una riga in `results/metrics.csv`.
