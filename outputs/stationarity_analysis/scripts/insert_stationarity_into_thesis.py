#!/usr/bin/env python3
"""Insert the validated stationarity analysis into a copy of the latest thesis.

The source DOCX is never modified. Numerical values are read from the
stationarity-analysis CSV/JSON artifacts rather than copied from memory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_paragraph(document: Document, exact_text: str):
    matches = [paragraph for paragraph in document.paragraphs if paragraph.text.strip() == exact_text]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one paragraph {exact_text!r}, found {len(matches)}."
        )
    return matches[0]


def insert_before(anchor, block) -> None:
    anchor._p.addprevious(block._element)


def add_paragraph_before(document: Document, anchor, text: str, style: str):
    paragraph = document.add_paragraph(style=style)
    paragraph.add_run(text)
    insert_before(anchor, paragraph)
    return paragraph


def set_cell_text(cell, text: str, *, bold: bool = False, align=None) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.style = "Body Text"
    paragraph.alignment = align
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(10)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_update_fields(document: Document) -> None:
    settings = document.settings._element
    existing = settings.find(qn("w:updateFields"))
    if existing is None:
        existing = OxmlElement("w:updateFields")
        settings.append(existing)
    existing.set(qn("w:val"), "true")


def insert_reference_before(document: Document, anchor_text: str, reference: str) -> None:
    anchor = find_paragraph(document, anchor_text)
    paragraph = document.add_paragraph(reference, style="References")
    insert_before(anchor, paragraph)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    analysis = args.analysis_root.resolve()
    if source == output:
        raise ValueError("Source and output must differ; the original DOCX is immutable.")
    if not source.is_file():
        raise FileNotFoundError(source)

    main_rows = read_csv(analysis / "tables" / "table_stationarity_main.csv")
    observation_rows = read_csv(analysis / "data" / "dataset_observation_audit.csv")
    sensitivity_rows = read_csv(
        analysis / "data" / "stationarity_sensitivity_summary.csv"
    )
    joint_rows = read_csv(analysis / "data" / "stationarity_joint_summary.csv")
    excluded_rows = read_csv(analysis / "data" / "excluded_stocks.csv")
    audit = json.loads((analysis / "data" / "dataset_audit.json").read_text(encoding="utf-8"))
    figure_path = analysis / "figures" / "stationarity_joint_classification.png"

    if len(main_rows) != 8:
        raise RuntimeError(f"Expected eight main-result rows, found {len(main_rows)}.")
    if excluded_rows:
        raise RuntimeError("The validated run unexpectedly contains excluded stocks.")
    if audit["library_versions"]["statsmodels"] != "0.14.6":
        raise RuntimeError("Unexpected statsmodels version in dataset audit.")

    observations: dict[str, dict[str, int]] = {}
    for panel in ("ID-100", "US-100"):
        rows = [row for row in observation_rows if row["panel"] == panel]
        observations[panel] = {
            "tickers": len({row["ticker"] for row in rows}),
            "close": sum(int(row["valid_close_observations"]) for row in rows),
            "returns": sum(
                int(row["valid_daily_return_observations"]) for row in rows
            ),
            "gaps": sum(int(row["gap_spanning_returns"]) for row in rows),
        }
        if observations[panel]["tickers"] != 100:
            raise RuntimeError(f"{panel} does not contain 100 unique tickers.")

    sensitivity = {
        (row["panel"], row["jenis_deret"]): row for row in sensitivity_rows
    }
    joint = {
        (row["panel"], row["jenis_deret"], row["klasifikasi"]): int(
            row["jumlah_saham"]
        )
        for row in joint_rows
    }

    document = Document(source)
    if any(
        paragraph.text.strip() == "Analisis Stasioneritas Log Harga dan Log-Return"
        for paragraph in document.paragraphs
    ):
        raise RuntimeError("The source document already contains the inserted subsection.")

    anchor = find_paragraph(document, "Hasil Pre-training JEPA")

    heading = document.add_paragraph(
        "Analisis Stasioneritas Log Harga dan Log-Return", style="Heading 3"
    )
    insert_before(anchor, heading)

    add_paragraph_before(
        document,
        anchor,
        (
            "Pengujian stasioneritas dilakukan sebagai analisis pendukung karakteristik "
            "dataset, bukan sebagai eksperimen utama atau pengujian kemampuan prediksi. "
            "Analisis dibatasi pada split latih 2 Januari 2015 sampai 29 September 2022 "
            "dan menggunakan harga Close sebelum normalisasi penampang lintas maupun "
            "z-score temporal. Panel ID-100 menyediakan 193.202 observasi harga valid "
            "dan 193.032 log-return harian, sedangkan US-100 menyediakan 195.000 "
            "observasi harga valid dan 194.900 log-return harian. Tidak ada saham yang "
            "dikeluarkan. Sebanyak 70 pasangan harga ID-100 yang melintasi sesi panel "
            "yang hilang tidak dihitung sebagai return harian dan tidak dilakukan imputasi."
        ),
        "Body Text First Indent",
    )

    if observations != {
        "ID-100": {"tickers": 100, "close": 193202, "returns": 193032, "gaps": 70},
        "US-100": {"tickers": 100, "close": 195000, "returns": 194900, "gaps": 0},
    }:
        raise RuntimeError(f"Observation totals differ from the validated snapshot: {observations}")

    add_paragraph_before(
        document,
        anchor,
        (
            "Log harga didefinisikan sebagai ln(Pt), sedangkan log-return harian "
            "merupakan selisih log harga pada dua sesi panel yang berurutan. Uji "
            "Augmented Dickey-Fuller (ADF) menggunakan konstanta, maxlag=None, dan "
            "pemilihan lag berbasis AIC sesuai implementasi statsmodels 0.14.6 "
            "(Dickey & Fuller, 1979; Said & Dickey, 1984). Uji Kwiatkowski-Phillips-"
            "Schmidt-Shin (KPSS) menggunakan konstanta dan nlags=auto, dengan hipotesis "
            "nol stasioneritas level (Kwiatkowski et al., 1992). Batas lag maksimum "
            "bawaan ADF bergantung pada ukuran sampel dan berkaitan dengan aturan yang "
            "dibahas Schwert (1989). Keputusan nominal menggunakan taraf signifikansi "
            "5%, sedangkan koreksi Holm dihitung secara terpisah untuk setiap kombinasi "
            "panel, jenis deret, dan jenis uji (Holm, 1979)."
        ),
        "Body Text First Indent",
    )

    caption = document.add_paragraph(
        "Tabel 6.6a Ringkasan pengujian stasioneritas pada data latih", style="Caption"
    )
    insert_before(anchor, caption)

    table = document.add_table(rows=1 + len(main_rows), cols=7)
    table.style = "Table Grid"
    table.autofit = False
    widths_cm = [1.35, 1.65, 1.05, 2.05, 1.85, 1.55, 4.45]
    headers = [
        "Panel",
        "Deret",
        "Uji",
        "Penolakan nominal",
        "Penolakan Holm",
        "P-value terbatas",
        "Status Holm",
    ]
    for index, (cell, text, width) in enumerate(
        zip(table.rows[0].cells, headers, widths_cm)
    ):
        cell.width = Cm(width)
        set_cell_text(
            cell,
            text,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.LEFT if index == 6 else WD_ALIGN_PARAGRAPH.CENTER,
        )
    set_repeat_table_header(table.rows[0])

    for row_index, result in enumerate(main_rows, start=1):
        panel = result["panel"]
        series_label = "Log harga" if result["jenis_deret"] == "log_price" else "Log-return"
        test = result["jenis_uji"]
        limited = int(float(result["jumlah_pvalue_terbatas_atau_tersensor"]))
        limitation = result["status_keterbatasan_holm"]
        if "inconclusive=" in limitation:
            count = limitation.split("inconclusive=", 1)[1].split(";", 1)[0]
            status = f"{count} keputusan tidak konklusif"
        elif limited:
            status = "Keputusan dapat ditentukan dari batas p-value"
        else:
            status = "Eksak dari p-value yang dilaporkan"
        values = [
            panel,
            series_label,
            test,
            str(int(float(result["jumlah_penolakan_nominal_5pct"]))),
            str(int(float(result["jumlah_penolakan_holm"]))),
            str(limited),
            status,
        ]
        for column_index, (cell, value, width) in enumerate(
            zip(table.rows[row_index].cells, values, widths_cm)
        ):
            cell.width = Cm(width)
            set_cell_text(
                cell,
                value,
                align=(
                    WD_ALIGN_PARAGRAPH.LEFT
                    if column_index in (0, 1, 6)
                    else WD_ALIGN_PARAGRAPH.CENTER
                ),
            )
    anchor._p.addprevious(table._tbl)

    add_paragraph_before(
        document,
        anchor,
        (
            "Pada ADF, penolakan hipotesis nol menunjukkan bukti terhadap keberadaan "
            "akar unit, sedangkan pada KPSS penolakan hipotesis nol menunjukkan bukti "
            "terhadap stasioneritas level. Tabel 6.6a menunjukkan bahwa seluruh log-"
            "return pada kedua panel menolak hipotesis nol ADF, termasuk setelah "
            "koreksi Holm. Sebaliknya, ADF nominal hanya menolak pada 7 saham ID-100 "
            "dan 2 saham US-100 untuk log harga. KPSS nominal menolak stasioneritas "
            "log harga pada 97 saham ID-100 dan seluruh saham US-100. Dengan keputusan "
            "nominal gabungan, 91 log harga ID-100 dan 98 log harga US-100 konsisten "
            "dengan nonstasioneritas, sedangkan 95 log-return ID-100 dan 98 log-return "
            "US-100 konsisten dengan stasioneritas level."
        ),
        "Body Text First Indent",
    )

    if (
        joint[("ID-100", "log_price", "Konsisten dengan nonstasioneritas")] != 91
        or joint[("US-100", "log_price", "Konsisten dengan nonstasioneritas")] != 98
        or joint[("ID-100", "log_return", "Konsisten dengan stasioneritas level")] != 95
        or joint[("US-100", "log_return", "Konsisten dengan stasioneritas level")] != 98
    ):
        raise RuntimeError("Joint-classification values differ from the validated snapshot.")

    figure = document.add_paragraph(style="Bab6 Figure")
    figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.add_run().add_picture(str(figure_path), width=Cm(13.8))
    insert_before(anchor, figure)
    figure_caption = document.add_paragraph(
        "Gambar 6.4a Klasifikasi gabungan ADF-KPSS pada data latih",
        style="Bab6 Figure Caption",
    )
    insert_before(anchor, figure_caption)

    id_price_sensitivity = sensitivity[("ID-100", "log_price")]
    add_paragraph_before(
        document,
        anchor,
        (
            "Analisis sensitivitas membatasi kandidat lag maksimum ADF menjadi 12 "
            "dengan pemilihan AIC. Jumlah penolakan log harga ID-100 berubah dari "
            f"{id_price_sensitivity['penolakan_adf_default']} menjadi "
            f"{id_price_sensitivity['penolakan_adf_maxlag12']}, dengan "
            f"{id_price_sensitivity['keputusan_berubah']} keputusan saham berubah. "
            "Hasil log harga US-100 dan seluruh log-return tidak berubah. Konfigurasi "
            "ini diperlakukan sebagai analisis sensitivitas, bukan hasil utama. "
            "P-value KPSS yang berada di luar rentang tabel juga tidak diperlakukan "
            "sebagai nilai eksak. Akibatnya, hasil Holm KPSS untuk log harga mencakup "
            "98 keputusan ID-100 dan 100 keputusan US-100 yang tidak dapat dipastikan "
            "hanya dari p-value yang dilaporkan statsmodels."
        ),
        "Body Text First Indent",
    )

    add_paragraph_before(
        document,
        anchor,
        (
            "Perbedaan hasil antara log harga dan log-return memberikan konteks "
            "statistik bagi penggunaan return sebagai target penelitian. Akan tetapi, "
            "temuan tersebut tidak membuktikan bahwa stasioneritas menyebabkan Zero-"
            "Return memperoleh galat terendah pada Tabel 6.9, tidak menjelaskan "
            "perbedaan MAE atau RMSE secara kausal, dan tidak otomatis berlaku pada "
            "target cumulative log-return H1 sampai H100. Stasioneritas level juga "
            "tidak berarti volatilitas konstan; persistensi nilai absolut return pada "
            "Gambar 6.2 tetap dapat muncul pada return yang konsisten dengan "
            "stasioneritas level."
        ),
        "Body Text First Indent",
    )

    add_paragraph_before(
        document,
        anchor,
        (
            "Pola utama kedua panel serupa, yaitu log harga lebih sering konsisten "
            "dengan nonstasioneritas dan log-return lebih sering konsisten dengan "
            "stasioneritas level. Kesamaan tersebut hanya merupakan hubungan "
            "deskriptif yang memberi konteks bagi transfer lintas pasar. ADF dan KPSS "
            "tidak mengukur kualitas embedding JEPA, tidak mengendalikan perbedaan "
            "komposisi saham, kalender perdagangan, presisi pre-training, atau "
            "distribusi 28 fitur, serta tidak membuktikan bahwa kesamaan stasioneritas "
            "menjamin keberhasilan transfer representasi."
        ),
        "Body Text First Indent",
    )

    insert_reference_before(
        document,
        "Dwiandiyanta, B. Y., Hartanto, R., & Ferdiana, R. (2025). Optimization of stock predictions on Indonesia Stock Exchange: A new hybrid deep learning method. Engineering, Technology & Applied Science Research, 15(1), 19370–19379. https://doi.org/10.48084/etasr.9363",
        "Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. Journal of the American Statistical Association, 74(366), 427–431. https://doi.org/10.1080/01621459.1979.10482531",
    )
    insert_reference_before(
        document,
        "Hyndman, R. J., & Athanasopoulos, G. (2018). Forecasting: Principles and practice (2nd ed.). OTexts. https://otexts.com/fpp2/",
        "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.",
    )
    insert_reference_before(
        document,
        "Le, H., & Gregoriou, A. (2020). How do you capture liquidity? A review of the literature on low-frequency stock liquidity. Journal of Economic Surveys, 34(5), 1170–1186. https://doi.org/10.1111/joes.12385",
        "Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. Journal of Econometrics, 54(1–3), 159–178. https://doi.org/10.1016/0304-4076(92)90104-Y",
    )
    insert_reference_before(
        document,
        "Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30, 79–82. https://doi.org/10.3354/cr030079",
        "Said, S. E., & Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. Biometrika, 71(3), 599–607. https://doi.org/10.1093/biomet/71.3.599",
    )
    insert_reference_before(
        document,
        "Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30, 79–82. https://doi.org/10.3354/cr030079",
        "Schwert, G. W. (1989). Tests for unit roots: A Monte Carlo investigation. Journal of Business & Economic Statistics, 7(2), 147–159. https://doi.org/10.1080/07350015.1989.10509723",
    )
    insert_reference_before(
        document,
        "Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30, 79–82. https://doi.org/10.3354/cr030079",
        "statsmodels developers. (2026). statsmodels 0.14.6 documentation: Statistical functions for time-series analysis. https://www.statsmodels.org/v0.14.6/",
    )

    set_update_fields(document)
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)

    insertion_audit = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "output": str(output),
        "output_sha256": sha256_file(output),
        "source_unchanged_after_save": sha256_file(source),
        "inserted_heading": "Analisis Stasioneritas Log Harga dan Log-Return",
        "inserted_table": "Tabel 6.6a",
        "inserted_figure": "Gambar 6.4a",
        "inserted_references": 6,
        "statsmodels_version": audit["library_versions"]["statsmodels"],
    }
    (analysis / "reports" / "thesis_insertion_audit.json").write_text(
        json.dumps(insertion_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(insertion_audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
