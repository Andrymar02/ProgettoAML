# src/editing — Parte 2 (owner: Angelo)

Libreria di editing sui tensori della splat (posizione, scala, rotazione, opacità, SH) e
generatore del dataset sintetico in formato MAD:

- Caricamento/rendering della splat da una posa qualunque.
- Selezione di Gaussiani di superficie (filtri opacità/visibilità, kNN attorno a un seed, normale stimata).
- Operazioni `stain()`, `missing()`, `burr()` con parametri randomizzati.
- Rendering delle maschere di ground truth (editati in bianco, resto in nero; per `missing`,
  render dei Gaussiani rimossi prima dell'edit).
- Generatore che produce, per classe, molte versioni editate × più viste, in
  `synthetic/<classe>/<edit_id>/{image,ref,mask}/<vista>.png` + `meta.json`.

Dataset di default: fino a 2k campioni per classe (vedi checkpoint di taglio in
`docs/divisione_lavoro.md`); si sale a 5k solo se il tempo lo permette.
