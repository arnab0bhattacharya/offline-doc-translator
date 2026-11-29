"""
bench/corpus/generate.py
========================
Builds the public benchmark document suite (Word .docx, PowerPoint .pptx, Excel .xlsx)
with realistic Japanese business text testing:
  - 万 and 億 large-number scales
  - Japanese era dates (令和 / 平成 / 年度)
  - Full-width digits and punctuation
  - Mixed bold / red safety warning formatting
  - Long multi-clause paragraphs (450-650 chars)
  - Repeated cells in spreadsheets
  - PowerPoint speaker notes
  - Embedded DrawingML charts in PPTX and XLSX
"""

import hashlib
import json
import os
from typing import Any

from .ooxml_builder import (
    ChartSpec,
    DocxDocumentSpec,
    DocxParagraphSpec,
    DocxRunSpec,
    PptxDeckSpec,
    PptxSlideSpec,
    XlsxSheetSpec,
    XlsxWorkbookSpec,
    build_docx,
    build_pptx,
    build_xlsx,
)

CORPUS_ROOT = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(CORPUS_ROOT, "public")
DEFAULT_HELDOUT_DIR = os.path.join(CORPUS_ROOT, "heldout_do_not_edit")


def resolve_heldout_dir() -> str:
    """Returns the sealed held-out suite directory, honoring OFFLINE_TRANSLATOR_HELDOUT_DIR."""
    override = os.environ.get("OFFLINE_TRANSLATOR_HELDOUT_DIR")
    if override:
        return os.path.abspath(override)
    return DEFAULT_HELDOUT_DIR


def compute_sha256_manifest(directory: str, filenames: list[str]) -> dict[str, str]:
    """Computes SHA-256 digests for a list of files inside directory."""
    digests: dict[str, str] = {}
    for fname in sorted(filenames):
        fpath = os.path.join(directory, fname)
        if os.path.isfile(fpath):
            hasher = hashlib.sha256()
            with open(fpath, "rb") as f:
                while chunk := f.read(65536):
                    hasher.update(chunk)
            digests[fname] = hasher.hexdigest()
    return digests


def verify_heldout_seal(heldout_dir: str | None = None) -> tuple[bool, list[str]]:
    """Checks .sha256_manifest.json inside heldout_dir to detect unintended edits."""
    target_dir = heldout_dir or resolve_heldout_dir()
    manifest_path = os.path.join(target_dir, ".sha256_manifest.json")
    if not os.path.isfile(manifest_path):
        return False, [f"Missing seal manifest: {manifest_path}"]

    try:
        with open(manifest_path, encoding="utf-8") as f:
            expected: dict[str, str] = json.load(f)
    except (OSError, json.JSONDecodeError) as err:
        return False, [f"Invalid seal manifest: {err}"]

    issues: list[str] = []
    for fname, expected_digest in sorted(expected.items()):
        fpath = os.path.join(target_dir, fname)
        if not os.path.isfile(fpath):
            issues.append(f"Missing sealed file: {fname}")
            continue
        actual = compute_sha256_manifest(target_dir, [fname]).get(fname)
        if actual != expected_digest:
            issues.append(f"SHA-256 mismatch on sealed file: {fname}")

    return len(issues) == 0, issues


def generate_public_corpus(output_dir: str = PUBLIC_DIR) -> str:
    """Creates public benchmark .docx, .pptx, .xlsx fixtures and expectations.json."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Word (.docx): Supplier SOP & Service Agreement
    long_sop_para = (
        "第７条（品質保証および損害賠償責任）納入業者は、令和6年4月1日から令和7年3月31日までの契約期間中、"
        "全出荷ロットにおいて検査合格率９９．５％以上を維持するものとし、重大欠陥が判明した場合は発見から"
        "２４時間以内に製造品質統括部（連絡先：０３－５５５５－０１９９）へ書面で是正報告書を提出すること。"
        "なお、通常保守範囲における年間補償上限額は1億2,500万円とするが、故意または重過失により生産ラインが"
        "停止した場合には、実損害額全額について賠償義務を負い、記録簿への責任者署名を完了した上で再発防止策を"
        "１４営業日以内に実施しなければならない。"
    )

    docx_spec = DocxDocumentSpec(
        header_text="標準作業手順書・業務委託契約書（令和6年4月1日改訂版）",
        footer_text="社外秘 - 管理番号 DOC-０３ 品質管理統括部",
        footnote_text="脚注１：特別補償基準額850万円の算定根拠は令和6年度社内規定第８条に基づく。",
        comment_text="法務部確認メモ：違約金上限450万円の表記と署名欄の要件を確認済み。",
        paragraphs=[
            DocxParagraphSpec(
                style="Heading1",
                runs=[DocxRunSpec("製造設備保守契約および安全作業手順書")],
            ),
            DocxParagraphSpec(
                runs=[
                    DocxRunSpec("適用開始日：令和6年4月1日（旧規定：平成31年4月30日廃止）"),
                ],
            ),
            DocxParagraphSpec(
                runs=[
                    DocxRunSpec("注意：", bold=False),
                    DocxRunSpec(
                        "通電中は絶対に保護カバーを開けないでください（感電厳禁）。", bold=True, color_hex="C00000"
                    ),
                    DocxRunSpec(" 作業後は責任者が必ず点検記録簿へ署名してください。", bold=False),
                ],
            ),
            DocxParagraphSpec(
                runs=[
                    DocxRunSpec(
                        "年間保守契約の上限予算は48億5,000万円とし、緊急部品調達の上限は１件あたり350万円とする。"
                    )
                ],
            ),
            DocxParagraphSpec(
                runs=[
                    DocxRunSpec(
                        "対象施設：第３工場 １２号ライン（目標稼働率：９８．５％、緊急窓口：０３－５５５５－０１９９）"
                    )
                ],
            ),
            DocxParagraphSpec(
                runs=[DocxRunSpec(long_sop_para)],
            ),
        ],
    )
    docx_name = "sop_contract_ja.docx"
    build_docx(docx_spec, os.path.join(output_dir, docx_name))

    # 2. PowerPoint (.pptx): Executive Quarterly Board Deck
    long_deck_para = (
        "来期の重点投資計画として、関東および関西の主要物流拠点に対し総額1億8,000万円の自動仕分け装置を"
        "導入し、出荷リードタイムを従来の４８時間から１８時間へ短縮するとともに、人為的ピッキング誤りを"
        "前年比８５％削減する目標を設定しました。また、為替変動リスクに備えて年間調達コスト2億4,000万円分の"
        "長期固定契約を締結し、監査部門による月次進捗確認および最終承認プロセスを徹底いたします。"
    )

    pptx_spec = PptxDeckSpec(
        slides=[
            PptxSlideSpec(
                title="2025年度（令和7年度）第３四半期 業績報告",
                paragraphs=[
                    [
                        DocxRunSpec(
                            "全社売上高は32億4,000万円となり、前年同期比１４．８％増（プラス4億2,000万円）を達成しました。"
                        )
                    ],
                    [
                        DocxRunSpec("重要通知："),
                        DocxRunSpec(
                            "令和7年3月31日までに価格改定書を全取引先へ必ず送付すること（期限厳守）。",
                            bold=True,
                            color_hex="C00000",
                        ),
                        DocxRunSpec(" 問い合わせ窓口：０６－４４４４－０１２３"),
                    ],
                ],
                notes_text=(
                    "発表メモ：役員会では、営業利益が1億2,500万円改善した理由と令和6年4月の体制変更を説明してください。"
                ),
                has_chart=False,
            ),
            PptxSlideSpec(
                title="来期設備投資計画および四半期推移",
                paragraphs=[[DocxRunSpec(long_deck_para)]],
                notes_text=("質疑応答対策：原材料費上昇による影響額2,400万円は第４四半期の単価見直しで回収予定です。"),
                has_chart=True,
            ),
        ],
        chart=ChartSpec(
            title="四半期別売上推移（単位：万円）",
            series_names=["国内クラウド事業", "海外製造ソリューション"],
            categories=["第１四半期", "第２四半期", "第３四半期", "第４四半期"],
            series_values=[[42000, 48500, 53100, 61000], [18000, 21500, 24000, 29500]],
            value_axis_title="売上金額（万円）",
        ),
    )
    pptx_name = "q4_executive_deck_ja.pptx"
    build_pptx(pptx_spec, os.path.join(output_dir, pptx_name))

    # 3. Excel (.xlsx): Financial Report + Repeated Rows + Formulas + Chart
    sheet1_rows: list[list[dict[str, object]]] = [
        [{"text": "令和6年度 月次損益・予算実績一覧（平成31年度基準比較）", "style": 1}],
        [
            {
                "text": "年間売上目標：15億6,000万円（前年比＋8,500万円、達成率１０５．２％、第３四半期集計）",
                "style": 0,
            }
        ],
        [
            {"text": "番号", "style": 1},
            {"text": "担当部門", "style": 1},
            {"text": "予算実績額（円）", "style": 1},
            {"text": "確認状況", "style": 1},
        ],
    ]
    dept_cycle = ["東京本社営業部", "大阪第一支店", "名古屋製造本部"]
    status_cycle = ["承認済み", "確認待ち", "再提出不可"]
    amounts = [120000000, 85000000, 95000000]
    total_sum = 0
    for idx in range(36):
        amt = amounts[idx % len(amounts)]
        total_sum += amt
        sheet1_rows.append(
            [
                {"num": idx + 1, "style": 0},
                {"text": dept_cycle[idx % len(dept_cycle)], "style": 0},
                {"num": amt, "style": 2},
                {"text": status_cycle[idx % len(status_cycle)], "style": 0},
            ]
        )
    last_data_row = 3 + 36
    sheet1_rows.append(
        [
            {"text": "合計", "style": 3},
            {"text": "全社総計（注：金額改ざん厳禁）", "style": 3},
            {"formula": f"SUM(C4:C{last_data_row})", "value": total_sum, "style": 3},
            {"text": "経理部確定", "style": 3},
        ]
    )

    sheet2_rows = [
        [{"text": "部門別年間予算配分（令和7年度）", "style": 1}, {"text": "配賦予算（万円）", "style": 1}],
        [{"text": "開発技術本部", "style": 0}, {"num": 48500, "style": 2}],
        [{"text": "法人営業本部", "style": 0}, {"num": 36200, "style": 2}],
        [{"text": "品質保証部門", "style": 0}, {"num": 19400, "style": 2}],
    ]

    xlsx_spec = XlsxWorkbookSpec(
        sheets=[
            XlsxSheetSpec(name="損益計算書", rows=sheet1_rows),
            XlsxSheetSpec(name="部門別予算明細", rows=sheet2_rows),
        ],
        chart=ChartSpec(
            title="部門別予算配分比較（令和7年度）",
            series_names=["年間配賦予算"],
            categories=["開発技術本部", "法人営業本部", "品質保証部門"],
            series_values=[[48500, 36200, 19400]],
            value_axis_title="予算額（万円）",
        ),
        comment_cell_ref="C2",
        comment_text="財務監査メモ：第３四半期の販売管理費1億200万円には特別賞与を含みます。",
    )
    xlsx_name = "fy_financial_report_ja.xlsx"
    build_xlsx(xlsx_spec, os.path.join(output_dir, xlsx_name))

    expectations: dict[str, Any] = {
        "suite": "public",
        "direction": "ja2en",
        "documents": [
            {
                "filename": docx_name,
                "format": "docx",
                "numeric_checks": [
                    {
                        "part": "word/document.xml",
                        "unit_index": 1,
                        "kind": "era_date",
                        "era": "Reiwa",
                        "era_year": 6,
                        "western_year": 2024,
                        "month": 4,
                        "day": 1,
                    },
                    {
                        "part": "word/document.xml",
                        "unit_index": 1,
                        "kind": "era_date",
                        "era": "Heisei",
                        "era_year": 31,
                        "western_year": 2019,
                        "month": 4,
                        "day": 30,
                    },
                    {
                        "part": "word/document.xml",
                        "unit_index": 3,
                        "kind": "scale_jpy",
                        "expected_values": [4_850_000_000, 3_500_000],
                    },
                    {
                        "part": "word/document.xml",
                        "unit_index": 4,
                        "kind": "scalars",
                        "expected_tokens": ["3", "12", "98.5", "03", "5555", "0199"],
                    },
                    {
                        "part": "word/document.xml",
                        "unit_index": 5,
                        "kind": "scale_jpy",
                        "expected_values": [125_000_000],
                    },
                ],
                "long_paragraph_checks": [
                    {
                        "part": "word/document.xml",
                        "unit_index": 5,
                        "min_output_chars": 240,
                        "tail_keywords_any": [
                            "recurr",
                            "prevent",
                            "14",
                            "sign",
                            "record",
                            "business days",
                            "implement",
                        ],
                    }
                ],
                "prohibition_checks": [
                    {
                        "part": "word/document.xml",
                        "unit_index": 2,
                        "expected_negation_any": ["not", "never", "prohibit", "forbid", "do not", "must not"],
                    }
                ],
            },
            {
                "filename": pptx_name,
                "format": "pptx",
                "numeric_checks": [
                    {
                        "part": "ppt/slides/slide1.xml",
                        "unit_index": 0,
                        "kind": "era_date",
                        "era": "Reiwa",
                        "era_year": 7,
                        "western_year": 2025,
                        "month": None,
                        "day": None,
                    },
                    {
                        "part": "ppt/slides/slide1.xml",
                        "unit_index": 1,
                        "kind": "scale_jpy",
                        "expected_values": [3_240_000_000, 420_000_000],
                    },
                    {
                        "part": "ppt/slides/slide1.xml",
                        "unit_index": 1,
                        "kind": "scalars",
                        "expected_tokens": ["14.8"],
                    },
                    {
                        "part": "ppt/slides/slide1.xml",
                        "unit_index": 2,
                        "kind": "era_date",
                        "era": "Reiwa",
                        "era_year": 7,
                        "western_year": 2025,
                        "month": 3,
                        "day": 31,
                    },
                    {
                        "part": "ppt/slides/slide2.xml",
                        "unit_index": 1,
                        "kind": "scale_jpy",
                        "expected_values": [180_000_000, 240_000_000],
                    },
                ],
                "long_paragraph_checks": [
                    {
                        "part": "ppt/slides/slide2.xml",
                        "unit_index": 1,
                        "min_output_chars": 190,
                        "tail_keywords_any": ["audit", "month", "approv", "process", "contract", "cost"],
                    }
                ],
                "prohibition_checks": [
                    {
                        "part": "ppt/slides/slide1.xml",
                        "unit_index": 2,
                        "expected_negation_any": ["must", "strictly", "deadline", "by ", "required"],
                    }
                ],
            },
            {
                "filename": xlsx_name,
                "format": "xlsx",
                "numeric_checks": [
                    {
                        "part": "xl/worksheets/sheet1.xml",
                        "cell_ref": "A1",
                        "kind": "era_date",
                        "era": "Reiwa",
                        "era_year": 6,
                        "western_year": 2024,
                        "month": None,
                        "day": None,
                    },
                    {
                        "part": "xl/worksheets/sheet1.xml",
                        "cell_ref": "A2",
                        "kind": "scale_jpy",
                        "expected_values": [1_560_000_000, 85_000_000],
                    },
                    {
                        "part": "xl/worksheets/sheet1.xml",
                        "cell_ref": "A2",
                        "kind": "scalars",
                        "expected_tokens": ["105.2"],
                    },
                ],
                "long_paragraph_checks": [],
                "prohibition_checks": [],
            },
        ],
    }

    exp_path = os.path.join(output_dir, "expectations.json")
    with open(exp_path, "w", encoding="utf-8") as f:
        json.dump(expectations, f, ensure_ascii=False, indent=2)

    return output_dir


if __name__ == "__main__":
    out = generate_public_corpus()
    print(f"Generated public corpus in: {out}")
