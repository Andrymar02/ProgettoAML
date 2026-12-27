"""Script per generare le tabelle del report da results/metrics.csv — owner: Germana.

Legge le righe salvate dal gruppo (colonne attese:
classe, parte, config, image_auroc, pixel_auroc, aupro, data, autore)
e genera tabelle formattate in Markdown e LaTeX pronte per il report.

Uso:
    python src/generate_tables.py --csv results/metrics.csv --out results/tables
    (genera le tabelle ufficiali in results/tables/)
    python src/generate_tables.py --demo   
    (esegue solo un test di funzionamento con dati finti senza scrivere file
    per rimuoverli dopo aver testato:
    rm -rf demo_metrics.csv demo_tables
    )

"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = [
    "classe",
    "parte",
    "config",
    "image_auroc",
    "pixel_auroc",
    "aupro",
    "data",
    "autore",
]
METRIC_COLS = ["image_auroc", "pixel_auroc", "aupro"]


def load_metrics(csv_path: Path) -> pd.DataFrame:
    """Carica e valida results/metrics.csv."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV: {missing}")

    for col in METRIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def format_table(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
    as_percent: bool = False,
    decimals: int = 3,
) -> pd.DataFrame:
    """Prepara una tabella ordinata e arrotondata per l'esportazione."""
    cols = (group_cols or ["classe", "config"]) + METRIC_COLS
    table = df[cols].copy()

    # In caso di esperimenti duplicati sulla stessa chiave, prende l'ultimo inserito
    if group_cols is not None:
        table = table.drop_duplicates(subset=group_cols, keep="last")

    # Aggiunge la riga media sulle classi se 'classe' è presente
    if "classe" in table.columns and len(table) > 1:
        mean_vals = {c: table[c].mean() for c in METRIC_COLS}
        mean_row = {c: ("Media" if c == "classe" else "-") for c in table.columns if c not in METRIC_COLS}
        mean_row.update(mean_vals)
        table = pd.concat([table, pd.DataFrame([mean_row])], ignore_index=True)

    for col in METRIC_COLS:
        if as_percent:
            table[col] = table[col].map(lambda x: f"{x * 100:.{max(decimals - 2, 1)}f}%" if pd.notna(x) else "-")
        else:
            table[col] = table[col].map(lambda x: f"{x:.{decimals}f}" if pd.notna(x) else "-")

    return table


def df_to_markdown(df: pd.DataFrame) -> str:
    """Converte un DataFrame in tabella Markdown senza dipendenze extra (es. tabulate)."""
    headers = list(df.columns)
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Converte un DataFrame in un blocco table LaTeX pronto per Overleaf."""
    headers = [h.replace("_", "\\_") for h in df.columns]
    col_fmt = "l" * (len(headers) - len(METRIC_COLS)) + "c" * len(METRIC_COLS)

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\hline",
        " & ".join(headers) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        vals = [str(row[h]).replace("_", "\\_").replace("%", "\\%") for h in df.columns]
        if vals and vals[0] == "Media":
            lines.append("\\hline")
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def generate_all_tables(
    csv_path: Path,
    out_dir: Path,
    as_percent: bool = False,
    decimals: int = 3,
) -> None:
    """Genera file .md e .tex separati per ogni valore della colonna 'parte'."""
    df = load_metrics(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    for parte, sub_df in df.groupby("parte", sort=True):
        safe_name = str(parte).lower().replace(" ", "_")
        formatted = format_table(sub_df, group_cols=["classe", "config"], as_percent=as_percent, decimals=decimals)

        md_text = f"### Tabella — {parte}\n\n" + df_to_markdown(formatted) + "\n"
        tex_text = df_to_latex(
            formatted,
            caption=f"Risultati {parte}",
            label=f"tab:{safe_name}",
        ) + "\n"

        (out_dir / f"{safe_name}.md").write_text(md_text, encoding="utf-8")
        (out_dir / f"{safe_name}.tex").write_text(tex_text, encoding="utf-8")

        print(f"\n--- {parte} ---")
        print(md_text)
        print(tex_text)


def run_demo() -> None:
    """Esegue una prova su un CSV finto per verificare il funzionamento."""
    demo_csv = Path("demo_metrics.csv")
    demo_out = Path("demo_tables")

    demo_data = pd.DataFrame([
        {"classe": "Unicorn", "parte": "part1_splatpose", "config": "default", "image_auroc": 0.9124, "pixel_auroc": 0.9451, "aupro": 0.8612, "data": "2026-12-28", "autore": "Andrea"},
        {"classe": "Mallard", "parte": "part1_splatpose", "config": "default", "image_auroc": 0.8840, "pixel_auroc": 0.9310, "aupro": 0.8295, "data": "2026-12-28", "autore": "Andrea"},
        {"classe": "Unicorn", "parte": "part3_detector", "config": "two_stream_2k", "image_auroc": 0.9410, "pixel_auroc": 0.9620, "aupro": 0.8930, "data": "2027-01-03", "autore": "Francesco"},
        {"classe": "Unicorn", "parte": "ext1_no_pose", "config": "vggt_estimated", "image_auroc": 0.8750, "pixel_auroc": 0.9180, "aupro": 0.8010, "data": "2027-01-04", "autore": "Germana"},
    ])
    demo_data.to_csv(demo_csv, index=False)

    generate_all_tables(demo_csv, demo_out, as_percent=False, decimals=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera tabelle Markdown e LaTeX da results/metrics.csv")
    parser.add_argument("--csv", type=Path, default=Path("results/metrics.csv"), help="Percorso di metrics.csv")
    parser.add_argument("--out", type=Path, default=Path("results/tables"), help="Cartella di output")
    parser.add_argument("--percent", action="store_true", help="Formatta le metriche in percentuale (es. 91.2%)")
    parser.add_argument("--decimals", type=int, default=3, help="Numero di decimali")
    parser.add_argument("--demo", action="store_true", help="Esegue un test su dati finti")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        generate_all_tables(args.csv, args.out, as_percent=args.percent, decimals=args.decimals)


if __name__ == "__main__":
    main()
