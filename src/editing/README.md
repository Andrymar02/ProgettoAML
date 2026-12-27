# src/editing — Parte 2 (owner: Angelo)

Libreria di editing sui tensori della splat (posizione, scala, rotazione, opacità, SH) e
generatore del dataset sintetico in formato MAD:

- Caricamento/rendering della splat da una posa qualunque.
- Selezione di Gaussiani di superficie (filtri opacità/visibilità, kNN attorno a un seed, normale stimata).
- Operazioni `stain()`, `missing()`, `burr()` con parametri randomizzati.
- Rendering delle maschere di ground truth (editati in bianco, resto in nero; per `missing`,
  render dei Gaussiani rimossi prima dell'edit).
- Generatore che produce, per classe, molte versioni editate × più viste, in
  `synthetic/<classe>/<edit_id>/{image,clean,ref,mask}/<vista>.png` + `meta.json`. Per una
  vista con posa di camera `P`:
  - `image/`: render della splat editata alla posa `P`;
  - `mask/`: maschera del difetto alla posa `P`, un canale, 0/255, allineata pixel per pixel a `image`;
  - `clean/`: render della stessa splat prima dell'edit alla posa `P` (diversa da `image` solo
    dentro la maschera);
  - `ref/`: render della splat di default di Andrea (`splats/<classe>/default`) a una posa
    **perturbata** `P'`: rotazione attorno a un asse casuale di un angolo uniforme in [0°, 2°]
    (`R' = R · ΔR`, nel frame della camera) e traslazione del centro della camera di lunghezza
    uniforme in [0, 0,02·d], con d = distanza camera-oggetto. Simula l'errore della posa stimata
    da SplatPose al test, come chiesto dal TA; seed fisso, una perturbazione per vista.
- `meta.json` di ogni edit, campi obbligatori: `"type"` (`Stains` | `Missing` | `Burrs`) e
  `"ref_perturbation"` (`{"<vista>": {"rot_deg": ..., "trans_frac": ...}}`); gli altri liberi.

Le regole complete (piano B per la v1, splat più fine, limiti non tarati sul test) sono in
`docs/divisione_lavoro.md`, sezione **Convenzioni sui nomi**, punto 2: in caso di dubbio vale
quella.

Dataset: 2k campioni per classe, fisso (vedi checkpoint di taglio in `docs/divisione_lavoro.md`).
