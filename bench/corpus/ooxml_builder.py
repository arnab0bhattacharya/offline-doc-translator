"""
bench/corpus/ooxml_builder.py
=============================
Zero-dependency builders for realistic OOXML (.docx, .pptx, .xlsx) test files
containing multi-part business structure (headers, footers, footnotes, comments,
mixed inline bold/color runs, speaker notes, charts, shared strings, and formulas).
"""

import html
import os
import zipfile
from dataclasses import dataclass, field


def _xe(text: str) -> str:
    """XML-escapes text content or attribute values."""
    return html.escape(text, quote=True)


@dataclass
class DocxRunSpec:
    text: str
    bold: bool = False
    color_hex: str | None = None


@dataclass
class DocxParagraphSpec:
    runs: list[DocxRunSpec]
    style: str | None = None


@dataclass
class DocxDocumentSpec:
    paragraphs: list[DocxParagraphSpec]
    header_text: str
    footer_text: str
    footnote_text: str
    comment_text: str


@dataclass
class PptxSlideSpec:
    title: str
    paragraphs: list[list[DocxRunSpec]]
    notes_text: str
    has_chart: bool = False


@dataclass
class ChartSpec:
    title: str
    series_names: list[str]
    categories: list[str]
    series_values: list[list[float]]
    value_axis_title: str


@dataclass
class PptxDeckSpec:
    slides: list[PptxSlideSpec]
    chart: ChartSpec


@dataclass
class XlsxSheetSpec:
    name: str
    rows: list[list[dict[str, object]]] = field(default_factory=list)


@dataclass
class XlsxWorkbookSpec:
    sheets: list[XlsxSheetSpec]
    chart: ChartSpec
    comment_cell_ref: str
    comment_text: str


def _build_drawing_chart_xml(spec: ChartSpec) -> str:
    """Builds a valid DrawingML <c:chartSpace> XML part for PPTX or XLSX."""
    series_blocks: list[str] = []
    for idx, (s_name, vals) in enumerate(zip(spec.series_names, spec.series_values, strict=True)):
        cat_pts = "".join(f'<c:pt idx="{i}"><c:v>{_xe(cat)}</c:v></c:pt>' for i, cat in enumerate(spec.categories))
        val_pts = "".join(f'<c:pt idx="{i}"><c:v>{val}</c:v></c:pt>' for i, val in enumerate(vals))
        series_blocks.append(
            "<c:ser>"
            f'<c:idx val="{idx}"/><c:order val="{idx}"/>'
            f"<c:tx><c:strRef><c:f>Sheet!R{idx + 1}</c:f>"
            f'<c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>{_xe(s_name)}</c:v></c:pt>'
            "</c:strCache></c:strRef></c:tx>"
            f'<c:cat><c:strLit><c:ptCount val="{len(spec.categories)}"/>{cat_pts}</c:strLit></c:cat>'
            f'<c:val><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(vals)}"/>{val_pts}</c:numLit></c:val>'
            "</c:ser>"
        )

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<c:chart>"
        "<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/>"
        f"<a:p><a:r><a:t>{_xe(spec.title)}</a:t></a:r></a:p>"
        '</c:rich></c:tx><c:overlay val="0"/></c:title>'
        "<c:plotArea><c:layout/>"
        '<c:barChart><c:barDir val="col"/><c:grouping val="clustered"/>'
        f"{''.join(series_blocks)}"
        '<c:axId val="1"/><c:axId val="2"/>'
        "</c:barChart>"
        '<c:catAx><c:axId val="1"/><c:scaling><c:orientation val="minMax"/></c:scaling>'
        '<c:delete val="0"/><c:axPos val="b"/><c:crossAx val="2"/></c:catAx>'
        '<c:valAx><c:axId val="2"/><c:scaling><c:orientation val="minMax"/></c:scaling>'
        '<c:delete val="0"/><c:axPos val="l"/>'
        "<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/>"
        f"<a:p><a:r><a:t>{_xe(spec.value_axis_title)}</a:t></a:r></a:p>"
        '</c:rich></c:tx><c:overlay val="0"/></c:title>'
        '<c:crossAx val="1"/></c:valAx>'
        "</c:plotArea>"
        '<c:legend><c:legendPos val="b"/></c:legend>'
        "</c:chart>"
        "</c:chartSpace>"
    )


def build_docx(spec: DocxDocumentSpec, output_path: str) -> None:
    """Writes a multi-part Word (.docx) archive to output_path."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    ns_w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    body_paras: list[str] = []
    for p_spec in spec.paragraphs:
        ppr = f'<w:pPr><w:pStyle w:val="{_xe(p_spec.style)}"/></w:pPr>' if p_spec.style else ""
        runs_xml: list[str] = []
        for run in p_spec.runs:
            rpr_parts: list[str] = []
            if run.bold:
                rpr_parts.append("<w:b/>")
            if run.color_hex:
                rpr_parts.append(f'<w:color w:val="{_xe(run.color_hex)}"/>')
            rpr = f"<w:rPr>{''.join(rpr_parts)}</w:rPr>" if rpr_parts else ""
            runs_xml.append(f'<w:r>{rpr}<w:t xml:space="preserve">{_xe(run.text)}</w:t></w:r>')
        body_paras.append(f"<w:p>{ppr}{''.join(runs_xml)}</w:p>")

    # Include footnote and comment references in final paragraph so Word tools validate links cleanly
    ref_para = (
        "<w:p>"
        '<w:commentRangeStart w:id="0"/>'
        '<w:r><w:t xml:space="preserve">補足事項</w:t><w:footnoteReference w:id="1"/></w:r>'
        '<w:commentRangeEnd w:id="0"/>'
        '<w:r><w:commentReference w:id="0"/></w:r>'
        "</w:p>"
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{ns_w}" xmlns:r="{ns_r}">'
        "<w:body>"
        f"{''.join(body_paras)}"
        f"{ref_para}"
        "<w:sectPr>"
        '<w:headerReference w:type="default" r:id="rId2"/>'
        '<w:footerReference w:type="default" r:id="rId3"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        "</w:sectPr>"
        "</w:body></w:document>"
    )

    header_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:hdr xmlns:w="{ns_w}"><w:p><w:r><w:t>{_xe(spec.header_text)}</w:t></w:r></w:p></w:hdr>'
    )
    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{ns_w}"><w:p><w:r><w:t>{_xe(spec.footer_text)}</w:t></w:r></w:p></w:ftr>'
    )
    footnotes_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:footnotes xmlns:w="{ns_w}">'
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>'
        '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>'
        f'<w:footnote w:id="1"><w:p><w:r><w:t>{_xe(spec.footnote_text)}</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    comments_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:comments xmlns:w="{ns_w}">'
        '<w:comment w:id="0" w:author="QAReviewer" w:initials="QA">'
        f"<w:p><w:r><w:t>{_xe(spec.comment_text)}</w:t></w:r></w:p>"
        "</w:comment></w:comments>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:styles xmlns:w="{ns_w}">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
        '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>'
        "</w:styles>"
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/header1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
        '<Override PartName="/word/footer1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '<Override PartName="/word/footnotes.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        '<Override PartName="/word/comments.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        '<Relationship Id="rId4" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>'
        '<Relationship Id="rId5" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments" Target="comments.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("word/document.xml", document_xml)
        z.writestr("word/styles.xml", styles_xml)
        z.writestr("word/header1.xml", header_xml)
        z.writestr("word/footer1.xml", footer_xml)
        z.writestr("word/footnotes.xml", footnotes_xml)
        z.writestr("word/comments.xml", comments_xml)


def build_pptx(spec: PptxDeckSpec, output_path: str) -> None:
    """Writes a PowerPoint (.pptx) archive with speaker notes and an embedded chart."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    ns_a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    ns_p = "http://schemas.openxmlformats.org/presentationml/2006/main"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ns_c = "http://schemas.openxmlformats.org/drawingml/2006/chart"

    ct_overrides = [
        '<Override PartName="/ppt/presentation.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/ppt/charts/chart1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>',
    ]

    pres_rels = [
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" '
        'Target="slideMasters/slideMaster1.xml"/>',
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" '
        'Target="theme/theme1.xml"/>',
    ]
    sld_id_list: list[str] = []

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as z:
        for idx, slide in enumerate(spec.slides, start=1):
            rid = f"rId{idx + 2}"
            pres_rels.append(
                f'<Relationship Id="{rid}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                f'Target="slides/slide{idx}.xml"/>'
            )
            sld_id_list.append(f'<p:sldId id="{255 + idx}" r:id="{rid}"/>')
            ct_overrides.append(
                f'<Override PartName="/ppt/slides/slide{idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )

            paras_xml: list[str] = []
            for p_runs in slide.paragraphs:
                r_xml: list[str] = []
                for run in p_runs:
                    b_attr = ' b="1"' if run.bold else ""
                    clr = f'<a:solidFill><a:srgbClr val="{_xe(run.color_hex)}"/></a:solidFill>' if run.color_hex else ""
                    rpr = f'<a:rPr lang="ja-JP"{b_attr}>{clr}</a:rPr>'
                    r_xml.append(f'<a:r>{rpr}<a:t xml:space="preserve">{_xe(run.text)}</a:t></a:r>')
                paras_xml.append(f"<a:p>{''.join(r_xml)}</a:p>")

            chart_frame = ""
            slide_rels = [
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" '
                'Target="../slideLayouts/slideLayout1.xml"/>',
                '<Relationship Id="rId2" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" '
                f'Target="../notesSlides/notesSlide{idx}.xml"/>',
            ]
            if slide.has_chart:
                slide_rels.append(
                    '<Relationship Id="rId3" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
                    'Target="../charts/chart1.xml"/>'
                )
                chart_frame = (
                    "<p:graphicFrame>"
                    '<p:nvGraphicFramePr><p:cNvPr id="4" name="Chart 1"/>'
                    "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
                    '<p:xfrm><a:off x="609600" y="3400000"/><a:ext cx="7924800" cy="2800000"/></p:xfrm>'
                    '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
                    f'<c:chart xmlns:c="{ns_c}" xmlns:r="{ns_r}" r:id="rId3"/>'
                    "</a:graphicData></a:graphic></p:graphicFrame>"
                )

            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<p:sld xmlns:a="{ns_a}" xmlns:r="{ns_r}" xmlns:p="{ns_p}">'
                "<p:cSld><p:spTree>"
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                "<p:grpSpPr><a:xfrm/></p:grpSpPr>"
                "<p:sp>"
                '<p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="457200" y="274638"/><a:ext cx="8229600" cy="900000"/></a:xfrm></p:spPr>'
                f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{_xe(slide.title)}</a:t></a:r></a:p></p:txBody>"
                "</p:sp>"
                "<p:sp>"
                '<p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="457200" y="1300000"/><a:ext cx="8229600" cy="1900000"/></a:xfrm></p:spPr>'
                f"<p:txBody><a:bodyPr/><a:lstStyle/>{''.join(paras_xml)}</p:txBody>"
                "</p:sp>"
                "<p:sp>"
                '<p:nvSpPr><p:cNvPr id="5" name="SlideNum"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="8000000" y="6400000"/><a:ext cx="800000" cy="300000"/></a:xfrm></p:spPr>'
                "<p:txBody><a:bodyPr/><a:lstStyle/>"
                f'<a:p><a:fld id="{{12345678-1234-1234-1234-12345678901{idx}}}" type="slidenum">'
                f"<a:t>{idx}</a:t></a:fld></a:p></p:txBody>"
                "</p:sp>"
                f"{chart_frame}"
                "</p:spTree></p:cSld></p:sld>"
            )

            notes_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<p:notes xmlns:a="{ns_a}" xmlns:r="{ns_r}" xmlns:p="{ns_p}">'
                "<p:cSld><p:spTree>"
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                "<p:grpSpPr><a:xfrm/></p:grpSpPr>"
                "<p:sp>"
                '<p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                "<p:txBody><a:bodyPr/><a:lstStyle/>"
                f"<a:p><a:r><a:t>{_xe(slide.notes_text)}</a:t></a:r></a:p>"
                "</p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:notes>"
            )
            notes_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                f'Target="../slides/slide{idx}.xml"/>'
                "</Relationships>"
            )

            z.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
            z.writestr(
                f"ppt/slides/_rels/slide{idx}.xml.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f"{''.join(slide_rels)}</Relationships>",
            )
            z.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", notes_xml)
            z.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", notes_rels)

        z.writestr("ppt/charts/chart1.xml", _build_drawing_chart_xml(spec.chart))
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f"{''.join(ct_overrides)}</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="ppt/presentation.xml"/></Relationships>',
        )
        z.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:presentation xmlns:a="{ns_a}" xmlns:r="{ns_r}" xmlns:p="{ns_p}">'
            "<p:sldMasterIdLst>"
            '<p:sldMasterId id="2147483648" r:id="rId1"/>'
            "</p:sldMasterIdLst>"
            f"<p:sldIdLst>{''.join(sld_id_list)}</p:sldIdLst>"
            '<p:sldSz cx="9144000" cy="6858000" type="screen4x3"/>'
            '<p:notesSz cx="6858000" cy="9144000"/>'
            "</p:presentation>",
        )
        z.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{''.join(pres_rels)}</Relationships>",
        )
        z.writestr(
            "ppt/slideMasters/slideMaster1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sldMaster xmlns:a="{ns_a}" xmlns:r="{ns_r}" xmlns:p="{ns_p}">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            "<p:grpSpPr><a:xfrm/></p:grpSpPr></p:spTree></p:cSld>"
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
            'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
            "</p:sldMaster>",
        )
        z.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" '
            'Target="../slideLayouts/slideLayout1.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" '
            'Target="../theme/theme1.xml"/>'
            "</Relationships>",
        )
        z.writestr(
            "ppt/slideLayouts/slideLayout1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sldLayout xmlns:a="{ns_a}" xmlns:r="{ns_r}" xmlns:p="{ns_p}" type="blank">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            "<p:grpSpPr><a:xfrm/></p:grpSpPr></p:spTree></p:cSld></p:sldLayout>",
        )
        z.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" '
            'Target="../slideMasters/slideMaster1.xml"/></Relationships>',
        )
        z.writestr(
            "ppt/theme/theme1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<a:theme xmlns:a="{ns_a}" name="DefaultTheme"><a:themeElements>'
            '<a:clrScheme name="Office"><a:dk1><a:srgbClr val="000000"/></a:dk1>'
            '<a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F497D"/></a:dk2>'
            '<a:lt2><a:srgbClr val="EEECE1"/></a:lt2><a:accent1><a:srgbClr val="4F81BD"/></a:accent1>'
            '<a:accent2><a:srgbClr val="C0504D"/></a:accent2><a:accent3><a:srgbClr val="9BBB59"/></a:accent3>'
            '<a:accent4><a:srgbClr val="8064A2"/></a:accent4><a:accent5><a:srgbClr val="4BACC6"/></a:accent5>'
            '<a:accent6><a:srgbClr val="F79646"/></a:accent6><a:hlink><a:srgbClr val="0000FF"/></a:hlink>'
            '<a:folHlink><a:srgbClr val="800080"/></a:folHlink></a:clrScheme>'
            '<a:fontScheme name="Office"><a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/>'
            '<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/>'
            '<a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>'
            '<a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '</a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '</a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
            '<a:ln w="38100"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
            "<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle>"
            "<a:effectStyle><a:effectLst/></a:effectStyle>"
            "<a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>"
            '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
            "</a:fmtScheme></a:themeElements></a:theme>",
        )


def _col_letter(col_idx: int) -> str:
    """Converts 1-based column index to Excel column letter (1->A, 27->AA)."""
    out = ""
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def build_xlsx(spec: XlsxWorkbookSpec, output_path: str) -> None:
    """Writes an Excel (.xlsx) archive with sharedStrings, formulas, styles, comments, and chart."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    ns_s = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    shared_strings: list[str] = []
    shared_index: dict[str, int] = {}

    def _intern(text: str) -> int:
        if text not in shared_index:
            shared_index[text] = len(shared_strings)
            shared_strings.append(text)
        return shared_index[text]

    sheet_entries: list[str] = []
    wb_rels: list[str] = []
    ct_overrides: list[str] = [
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        '<Override PartName="/xl/sharedStrings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>',
        '<Override PartName="/xl/comments1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.comments+xml"/>',
        '<Override PartName="/xl/drawings/drawing1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>',
        '<Override PartName="/xl/charts/chart1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>',
    ]

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as z:
        for s_idx, sheet in enumerate(spec.sheets, start=1):
            rid = f"rId{s_idx}"
            sheet_entries.append(f'<sheet name="{_xe(sheet.name)}" sheetId="{s_idx}" r:id="{rid}"/>')
            wb_rels.append(
                f'<Relationship Id="{rid}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{s_idx}.xml"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{s_idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )

            rows_xml: list[str] = []
            for r_idx, row in enumerate(sheet.rows, start=1):
                cells_xml: list[str] = []
                for c_idx, cell in enumerate(row, start=1):
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    style_id = int(cell.get("style", 0))
                    s_attr = f' s="{style_id}"' if style_id else ""
                    if "formula" in cell:
                        formula = str(cell["formula"])
                        val = cell.get("value", 0)
                        cells_xml.append(f'<c r="{ref}"{s_attr}><f>{_xe(formula)}</f><v>{val}</v></c>')
                    elif "num" in cell:
                        cells_xml.append(f'<c r="{ref}"{s_attr}><v>{cell["num"]}</v></c>')
                    else:
                        txt = str(cell.get("text", ""))
                        if cell.get("inline"):
                            cells_xml.append(
                                f'<c r="{ref}"{s_attr} t="inlineStr">'
                                f'<is><t xml:space="preserve">{_xe(txt)}</t></is></c>'
                            )
                        else:
                            idx = _intern(txt)
                            cells_xml.append(f'<c r="{ref}"{s_attr} t="s"><v>{idx}</v></c>')
                rows_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

            drawing_tag = '<drawing r:id="rIdChart"/>' if s_idx == len(spec.sheets) else ""
            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<worksheet xmlns="{ns_s}" xmlns:r="{ns_r}">'
                f"<sheetData>{''.join(rows_xml)}</sheetData>"
                f"{drawing_tag}</worksheet>"
            )
            z.writestr(f"xl/worksheets/sheet{s_idx}.xml", sheet_xml)

            sheet_rel_items: list[str] = []
            if s_idx == 1:
                sheet_rel_items.append(
                    '<Relationship Id="rIdComment" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments" '
                    'Target="../comments1.xml"/>'
                )
            if s_idx == len(spec.sheets):
                sheet_rel_items.append(
                    '<Relationship Id="rIdChart" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" '
                    'Target="../drawings/drawing1.xml"/>'
                )
            if sheet_rel_items:
                z.writestr(
                    f"xl/worksheets/_rels/sheet{s_idx}.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    f"{''.join(sheet_rel_items)}</Relationships>",
                )

        si_xml = "".join(f'<si><t xml:space="preserve">{_xe(s)}</t></si>' for s in shared_strings)
        z.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<sst xmlns="{ns_s}" count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
            f"{si_xml}</sst>",
        )

        next_rid = len(spec.sheets) + 1
        wb_rels.append(
            f'<Relationship Id="rId{next_rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        )
        wb_rels.append(
            f'<Relationship Id="rId{next_rid + 1}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" '
            'Target="sharedStrings.xml"/>'
        )

        z.writestr(
            "xl/styles.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<styleSheet xmlns="{ns_s}">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
            '<fills count="2"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill></fills>'
            '<borders count="2"><border/><border><top style="thin"/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="4">'
            '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
            '<xf numFmtId="3" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
            '<xf numFmtId="3" fontId="1" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1"/>'
            "</cellXfs></styleSheet>",
        )
        z.writestr(
            "xl/comments1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<comments xmlns="{ns_s}"><authors><author>Auditor</author></authors>'
            f'<commentList><comment ref="{_xe(spec.comment_cell_ref)}" authorId="0">'
            f"<text><r><t>{_xe(spec.comment_text)}</t></r></text>"
            "</comment></commentList></comments>",
        )
        z.writestr("xl/charts/chart1.xml", _build_drawing_chart_xml(spec.chart))
        z.writestr(
            "xl/drawings/drawing1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<xdr:twoCellAnchor><xdr:from><xdr:col>0</xdr:col><xdr:colOff>0</xdr:colOff>"
            "<xdr:row>10</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>"
            "<xdr:to><xdr:col>5</xdr:col><xdr:colOff>0</xdr:colOff>"
            "<xdr:row>24</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>"
            '<xdr:graphicFrame><xdr:nvGraphicFramePr><xdr:cNvPr id="2" name="Chart 1"/>'
            "<xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm/>"
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            f'xmlns:r="{ns_r}" r:id="rId1"/>'
            "</a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor></xdr:wsDr>",
        )
        z.writestr(
            "xl/drawings/_rels/drawing1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
            'Target="../charts/chart1.xml"/></Relationships>',
        )
        z.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<workbook xmlns="{ns_s}" xmlns:r="{ns_r}">'
            f"<sheets>{''.join(sheet_entries)}</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{''.join(wb_rels)}</Relationships>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f"{''.join(ct_overrides)}</Types>",
        )
