# src/splatpose — Parte 1 (owner: Andrea)

Codice per ricostruzione 3DGS, stima della posa e detection (confronto fisso), oltre allo
script di ablation. Riusa/fa fork del codice ufficiale SplatPose
(https://github.com/m-kruse98/SplatPose) e vi aggiunge l'export nel formato del contratto dati:

- `splats/<classe>/<config>/point_cloud.ply`
- `poses/<classe>/<config>/test_poses.pt`
- `renders/<classe>/<config>/<nome_img>.png`
- `anomaly_maps/<classe>/<config>/<nome_img>.npy` + `scores.csv`

Serve anche per l'Estensione 2 lato confronto fisso (DINOv2 al posto di EfficientNet-B4) e
come base per lo script di training riusato in Estensione 1 (splat senza pose note).
