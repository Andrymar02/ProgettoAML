# notebooks

## Come aprire ed eseguire questi notebook — leggi prima di lanciarne uno

**Regola:** niente copie personali salvate su Drive di questi notebook. Il codice vive solo
qui, nel repo. Una copia salvata a parte si disallinea alla prima modifica, e nessuno se ne
accorge finché non rifà lo stesso errore già corretto altrove (è già successo con
`00_setup_colab.ipynb`: una copia su Drive teneva un bug già risolto su GitHub, e pullare il
repo dentro Colab non l'aggiornava, perché sono due file diversi).

Ogni sessione, per ogni notebook qui dentro:

1. Su Colab: `File` → `Apri blocco note` → scheda `GitHub` → incolla
   `https://github.com/Andrymar02/ProgettoAML`, scegli il branch giusto (`main`,
   `andrea/main`, ...) e il file. Si apre in modalità "playground": non è salvato da nessuna
   parte finché non lo decidi tu esplicitamente.
2. Esegui le celle iniziali del notebook, che clonano il repo dentro `/content/ProgettoAML`
   (vedi `00_setup_colab.ipynb`) — quella è la copia vera su cui gira tutto il resto.
3. Se durante la sessione qualcuno aggiorna il notebook su GitHub: fai `git pull` dentro
   `/content/ProgettoAML`, poi **chiudi questa scheda e aprine una nuova da GitHub** (punto 1).
   Non continuare sulla scheda vecchia: `git pull` aggiorna il file su disco, non le celle già
   caricate nell'editor di questa scheda.
4. Per modificare la *logica* di un notebook (non solo eseguirlo): fallo nel repo clonato sul
   tuo computer, committa e pusha, poi riapri da GitHub su Colab per testarlo. Non editare la
   logica dentro Colab lasciandola solo lì: o si perde, o resta visibile solo a te.
5. "Salva una copia su Drive" va bene solo per rivedere in un secondo momento l'output di un
   run già fatto (grafici, log) — mai come punto di partenza per la sessione successiva.

I dati e i checkpoint (splat, pose, dataset sintetico, risultati) vivono su Drive come da
contratto dati — il codice dei notebook no, resta solo nel repo.

## Notebook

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
