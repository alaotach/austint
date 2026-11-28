#!/usr/bin/env python3
"""Generate publication-grade IEEE Word (.docx) ML Report for Intelligent OSINT."""

from __future__ import annotations

import shutil
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "report" / "figures"
OUT_DOCX = REPO / "report" / "Intelligent_OSINT_Report.docx"
ARTIFACT_DOCX = Path("/home/aloo/.gemini/antigravity/brain/fcc92534-0ee1-4246-9296-567bac6acff1/Intelligent_OSINT_Report.docx")

NAVY = RGBColor(0x1E, 0x3A, 0x8A)
SLATE = RGBColor(0x33, 0x41, 0x55)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x64, 0x74, 0x8B)


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="1E3A8A"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="1E3A8A"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number(run) -> None:
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.extend([fld1, instr, fld2, fld3])


def add_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Cambria"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = NAVY
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="93C5FD"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)


def add_subheading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Cambria"
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.italic = True
    r.font.color.rgb = SLATE


def add_body(doc: Document, text: str, *, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Cambria"
        rb.font.size = Pt(10)
        rb.font.bold = True
        rb.font.color.rgb = INK
    r = p.add_run(text)
    r.font.name = "Cambria"
    r.font.size = Pt(10)
    r.font.color.rgb = INK


def add_equation(doc: Document, eq_text: str, label: str = "") -> None:
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    row = t.rows[0]
    c0, c1 = row.cells[0], row.cells[1]
    c0.width = Inches(5.9)
    c1.width = Inches(0.8)
    set_cell_bg(c0, "F8FAFC")
    set_cell_bg(c1, "F8FAFC")
    set_cell_margins(c0, top=70, bottom=70, left=140, right=60)
    set_cell_margins(c1, top=70, bottom=70, left=20, right=100)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_after = Pt(0)
    r0 = p0.add_run(eq_text)
    r0.font.name = "Cambria Math"
    r0.font.size = Pt(10)
    r0.font.color.rgb = INK
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_after = Pt(0)
    r1 = p1.add_run(label)
    r1.font.name = "Cambria"
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = MUTED
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_code_block(doc: Document, title: str, lines: list[str]) -> None:
    t = doc.add_table(rows=2, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t, color="CBD5E1")
    hcell = t.rows[0].cells[0]
    set_cell_bg(hcell, "EFF6FF")
    set_cell_margins(hcell, top=60, bottom=60, left=120, right=120)
    hp = hcell.paragraphs[0]
    hp.paragraph_format.space_after = Pt(0)
    hr = hp.add_run(title)
    hr.font.name = "Cambria"
    hr.font.size = Pt(9.5)
    hr.font.bold = True
    hr.font.color.rgb = NAVY

    bcell = t.rows[1].cells[0]
    set_cell_bg(bcell, "F8FAFC")
    set_cell_margins(bcell, top=80, bottom=80, left=120, right=120)
    bp = bcell.paragraphs[0]
    bp.paragraph_format.space_after = Pt(0)
    bp.paragraph_format.line_spacing = 1.12
    br = bp.add_run("\n".join(lines))
    br.font.name = "Consolas"
    br.font.size = Pt(8.2)
    br.font.color.rgb = INK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    *,
    right_align_cols: set[int] | None = None,
    col_widths: list[float] | None = None,
    caption: str = "",
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        cr.font.name = "Cambria"
        cr.font.size = Pt(9)
        cr.font.bold = True
        cr.font.color.rgb = SLATE

    right_align_cols = right_align_cols or set()
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t)

    # Repeating header row
    hdr_row = t.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_bg(cell, "1E3A8A")
        set_cell_margins(cell, top=75, bottom=75, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Cambria"
        r.font.size = Pt(8.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, rdata in enumerate(rows):
        row = t.rows[i + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            set_cell_bg(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Consolas" if j in right_align_cols else "Cambria"
            r.font.size = Pt(8.2 if j in right_align_cols else 8.5)
            r.font.color.rgb = INK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.3) -> None:
    fpath = FIG_DIR / filename
    if not fpath.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(fpath), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(7)
    cr = cp.add_run(caption)
    cr.font.name = "Cambria"
    cr.font.size = Pt(8.8)
    cr.font.italic = True
    cr.font.color.rgb = SLATE


def build_report() -> None:
    doc = Document()

    # A4 page setup
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    # Header & Page Number Footer
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run("INTELLIGENT OSINT (AUSTINT) // IEEE ML TECHNICAL REPORT")
    hr.font.name = "Consolas"
    hr.font.size = Pt(7.5)
    hr.font.color.rgb = MUTED

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = ftr.add_run("Intelligent OSINT — Production URL: https://osint.eryzalabs.cloud  |  Page ")
    fr1.font.name = "Cambria"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = MUTED
    fr2 = ftr.add_run()
    fr2.font.name = "Cambria"
    fr2.font.size = Pt(8.5)
    fr2.font.color.rgb = MUTED
    add_page_number(fr2)

    # Title Block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run("Collective Multimodal Identity Resolution for Public-Source Intelligence (Intelligent OSINT)")
    tr.font.name = "Cambria"
    tr.font.size = Pt(16)
    tr.font.bold = True
    tr.font.color.rgb = NAVY

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(10)
    sr = sp.add_run("Technical Machine Learning Report (IEEE Format) · November 2026 · https://osint.eryzalabs.cloud · Branch: main (fd489c1)")
    sr.font.name = "Cambria"
    sr.font.size = Pt(9.5)
    sr.font.italic = True
    sr.font.color.rgb = SLATE

    # Abstract Box
    atbl = doc.add_table(rows=1, cols=1)
    atbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    acell = atbl.rows[0].cells[0]
    acell.width = Inches(6.77)
    set_cell_bg(acell, "F1F5F9")
    set_cell_margins(acell, top=100, bottom=100, left=140, right=140)
    ap = acell.paragraphs[0]
    ap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ap.paragraph_format.space_after = Pt(4)
    ap.paragraph_format.line_spacing = 1.15
    ar1 = ap.add_run("Abstract—")
    ar1.font.name = "Cambria"
    ar1.font.size = Pt(9.5)
    ar1.font.bold = True
    ar1.font.color.rgb = NAVY
    ar2 = ap.add_run(
        "Automated Open-Source Intelligence (OSINT) graph construction faces three coupled challenges: false-positive "
        "username matches from catch-all HTTP 200 pages, entity ambiguity when linking sparse cross-platform profiles, "
        "and confidence collapse under naive multiplicative chain decay. We present Intelligent OSINT (AUSTINT), an "
        "agentic knowledge-graph constructor with 14 public collectors, deterministic soft-404 probing, tiered per-platform "
        "extractors, a mandatory consent gate, swappable identity resolvers, and a redesigned production dashboard. "
        "On the OSINT-Link benchmark (1,003 public profiles; 1,533 cleaned pairs across train, val, test, and held-out "
        "platform ood_platform_test), a 2-layer typed GraphSAGE+GAT collective resolver (CollectiveGNN, Phase D) achieves "
        "0.9340 PR-AUC and 0.8427 F1 on test after pair-forming link masking and split isolation. Paired person-clustered "
        "bootstrap (1,000 iterations) shows CollectiveGNN is statistically tied with histogram gradient boosting (HistGBM, "
        "0.9174 PR-AUC) and a zero-shot GPT-4.1 LLM judge (0.9380 PR-AUC), while significantly outperforming username-similarity "
        "shortcuts (+0.1746 PR-AUC) and the standalone Phase C multimodal encoder (+0.1136 PR-AUC) at 0.6929 ms/pair end-to-end "
        "CPU latency. On a small cleaned out-of-platform split (94 pairs, 14 positives), ranking holds (0.9018 PR-AUC) while the "
        "fixed threshold drops F1 to 0.4333, and the LLM judge leads on F1. We document leakage audits, an OOD name-copy dataset "
        "artifact, shortcut-bias probes, and real deployment results."
    )
    ar2.font.name = "Cambria"
    ar2.font.size = Pt(9.5)
    ar2.font.color.rgb = INK

    kp = acell.add_paragraph()
    kp.paragraph_format.space_after = Pt(0)
    kr1 = kp.add_run("Index Terms—")
    kr1.font.name = "Cambria"
    kr1.font.size = Pt(9)
    kr1.font.bold = True
    kr1.font.italic = True
    kr1.font.color.rgb = NAVY
    kr2 = kp.add_run("Collective Entity Resolution, Graph Attention Networks, Contrastive Learning, Temperature Scaling, Open-Source Intelligence, Knowledge Graphs.")
    kr2.font.name = "Cambria"
    kr2.font.size = Pt(9)
    kr2.font.italic = True
    kr2.font.color.rgb = SLATE

    # Section I
    add_heading(doc, "I. INTRODUCTION")
    add_body(
        doc,
        "Constructing an accurate target knowledge graph from heterogeneous public web sources requires deciding whether each newly "
        "discovered profile, email, repository, or domain belongs to the investigated subject. Heuristic OSINT scripts suffer from "
        "two structural failure modes: (1) unverified expansion from catch-all HTTP 200 hosts that return profile templates for "
        "arbitrary usernames, and (2) multiplicative confidence decay c_k = prod_i (gamma * s_i) with gamma = 0.85, which compresses "
        "92.04% of multi-hop in-distribution test scores below 0.1 (PR-AUC 0.4569, untuned F1 0.0465; val-tuned threshold 0.01 yields F1 0.4000)."
    )
    add_body(
        doc,
        "Under a strict mandatory authorization gate (Scope.consent_confirmed == True), Intelligent OSINT formulates candidate admission as "
        "calibrated probabilistic inference followed by collective graph refinement. Our key contributions are: (i) the OSINT-Link "
        "weak-supervision dataset with link masking and person-level splits; (ii) rigorous comparison of five resolver families against "
        "single-feature shortcut baselines via person-clustered paired bootstrap; (iii) documented audits covering GNN leakage checks and an "
        "OOD Mastodon rel=\"me\" name-copy artifact; and (iv) an AWS-deployed production interface (https://osint.eryzalabs.cloud) "
        "with per-platform structured extractors and Wikipedia-style source citations."
    )

    # Section II
    add_heading(doc, "II. RELATED WORK")
    add_body(
        doc,
        "Collective entity resolution exploits relational dependencies across candidate match decisions rather than scoring pairs "
        "independently [1]. GraphSAGE inductive aggregation [2] and Graph Attention Networks (GAT) [3] support weighted message passing "
        "over heterogeneous evidence graphs. Character-level 1D CNNs [4] capture username morphology (e.g., lavish.singh vs. lavishsingh2011), "
        "while symmetric InfoNCE contrastive pretraining [5], [6] aligns cross-platform embeddings on a hypersphere. Post-hoc temperature scaling [7] "
        "and Expected Calibration Error (ECE) [8] quantify probability calibration. Textual similarity relies on Sentence-BERT all-MiniLM-L6-v2 [10], "
        "tree-based tabular baselines follow histogram gradient boosting (scikit-learn HistGBM, inspired by LightGBM [11]), and sequential "
        "tool selection under budget constraints is formulated via disjoint LinUCB [9] (implemented and unit-tested, left for future live evaluation)."
    )

    # Section III
    add_heading(doc, "III. SYSTEM ARCHITECTURE & COLLECTION PIPELINE")
    add_body(
        doc,
        "The system orchestrates deterministic public collection, live catch-all probing, tiered extraction, local ML enrichment, "
        "swappable entity resolution, and collective GNN refinement across 14 collector modules: email_intel, sherlock, maigret, "
        "github_code_intel, playstore_intel, exa_search, crtsh, domain_intel, web_archive_crawl, threat_intel, open_data_intel, "
        "nominatim, wikidata, and breach_intel (disabled by default via OSINT_ENABLE_BREACH_INTEL). Every host is probed with a "
        "synthetic nonexistent handle (zzqwx991827364nonexistent) and filtered against 35 curated catch-all hosts plus 64 KB soft-404 DOM inspection."
    )
    add_figure(doc, "pipeline_architecture.png", "Fig. 1. End-to-end Intelligent OSINT acquisition, soft-404 filtering, tiered extraction, ML resolution, and CollectiveGNN pipeline.")

    # Section IV
    add_heading(doc, "IV. MATHEMATICAL FORMULATIONS & ALGORITHMS")
    add_subheading(doc, "A. Contextual Feature Vector (TargetContext)")
    add_body(
        doc,
        "Given incremental TargetContext C = (N, U, L, D, T) and candidate hit h, features.py computes a 9-dimensional vector x_hand in [0, 1]^9 "
        "with pair-forming self-declared links masked prior to overlap computation:"
    )
    add_equation(doc, "x_hand(h, C) = [ s_name, s_uname, s_text, I_loc, I_dom, l_uname, s_tok, I_text, I_exact ]^T", "(1)")

    add_subheading(doc, "B. Monotonic Constrained Logistic Regression (LearnedResolver)")
    add_body(
        doc,
        "To guarantee that stronger entity evidence never reduces match likelihood, resolver.py fits balanced class-weighted logistic regression "
        "via L-BFGS-B under non-negativity box constraints w >= 0:"
    )
    add_equation(doc, "min_{w >= 0, b}  (1 / sum w_i) * sum_i omega_i * l_BCE(sigma(w^T x_i + b), y_i) + (1 / 2N) * ||w||_2^2", "(2)")

    add_subheading(doc, "C. Multimodal Dual-Encoder Network (MultimodalIdentityNet, Phase C)")
    add_body(
        doc,
        "In neural.py, each profile p is projected into an l2-normalized 64-D embedding e_p fusing: (1) a 3-branch 1D CharCNN over character IDs "
        "(L <= 32, kernel sizes k in {2, 3, 4}, 32 filters each + max-pool), (2) a 2-layer ReLU MLP over bio embedding (64-D) and 16-bin MD5 location "
        "hash, and (3) an avatar CLIP embedding (64-D) MLP alongside scalar pHash similarity. Stage 1 pretrains on positive pairs with symmetric InfoNCE (tau = 0.1):"
    )
    add_equation(doc, "L_InfoNCE = -(1 / 2B) * sum_{i=1}^B [ log(exp(e_a_i^T e_b_i / tau) / sum_j exp(e_a_i^T e_b_j / tau)) + transpose ]", "(3)")
    add_body(
        doc,
        "Stage 2 trains a 146 -> 64 -> 32 -> 1 pair classifier on z_ab = [|e_a - e_b|; e_a * e_b; f_link; x_hand; s_pHash] using positive-weighted BCE, "
        "followed by L-BFGS validation temperature scaling (T = 1.449): p_hat = sigma(z / T)."
    )

    add_subheading(doc, "D. Collective Identity Resolution via Typed GraphSAGE+GAT (CollectiveGNN, Phase D)")
    add_body(
        doc,
        "In gnn.py, each split or investigation forms a directed graph G = (V, E, R) (12-D node features, hidden dim 32) with four edge types "
        "R = {links, mentions, shared_domain, similarity} (Jaccard_2 >= 0.65, excluding 19 generic hosting domains). Two GraphSAGE+GAT layers "
        "compute typed attention over neighbors and output a residual logit correction over Phase C logits (validation T_GNN = 2.216, val ECE 0.0351 -> 0.0280):"
    )
    add_equation(doc, "alpha_{u->v, r} = softmax_u( LeakyReLU_0.2( a^T [W_self h_v ; W_neigh h_u ; e_r] ) )", "(4)")
    add_equation(doc, "z_v^GNN = logit(clip(p_v^(C), 1e-4, 1 - 1e-4)) + Delta_theta([h_v^(0) ; h_v^(2)]),   p_hat_v^GNN = sigma(z_v^GNN / T_GNN)", "(5)")
    add_body(
        doc,
        "Because separate graphs are built per split and candidates sharing an anchor can exchange messages within a split, CollectiveGNN operates "
        "transductively within an investigation graph (matching deployment) with zero cross-split train-to-test leakage."
    )

    add_subheading(doc, "E. Contextual Bandit Policy (LinUCB, Phase E — Implemented, Future Evaluation)")
    add_body(
        doc,
        "bandit.py models sequential collector choice over a 16-D frontier state s (entity type one-hot + confidence, depth, budget ratio, graph stats) "
        "with disjoint ridge updates A_a <- A_a + s s^T, b_a <- b_a + (r / c_a) s, and UCB acquisition theta_a^T s + alpha * sqrt(s^T A_a^-1 s) (alpha = 0.5). "
        "Unit tests pass, while benchmark evaluation reports skipped_no_agent_transitions pending live policy_transitions.jsonl logs."
    )

    add_code_block(
        doc,
        "Algorithm 1: Two-Stage Contrastive Multimodal Training & Collective GNN Refinement",
        [
            "Input: Training pairs D_train, validation pairs D_val, epochs E_c=8, E_cls=15, E_gnn=60",
            "1. Pretrain CharCNN + Bio/Loc + CLIP encoders on positive pairs D_pos via symmetric InfoNCE (tau=0.1).",
            "2. Train pair MLP classifier on [|e_a - e_b|, e_a * e_b, f_link, x_hand, s_pHash] with balanced BCE; fit T_C via L-BFGS.",
            "3. Build isolated candidate graph G_split with pair-forming links masked; initialize node feats with p_C and logit(p_C)/6.",
            "4. Train 2-layer typed GraphSAGE+GAT to predict residual delta logits z_GNN = logit(p_C) + Delta(h_0, h_2).",
            "5. Fit scalar temperature T_GNN on D_val; apply p_GNN = sigmoid(z_GNN / T_GNN) during agent graph refinement.",
        ],
    )

    # Section V
    add_heading(doc, "V. DATASET & EXPERIMENTAL SETUP (OSINT-LINK)")
    add_body(
        doc,
        "Positives are weakly supervised from self-declared cross-platform links (GitHub social accounts/blog, bidirectional rel=\"me\", Mastodon verified "
        "links) across 1,003 public profiles. Raw bios and photos are never persisted. Splits are person-disjoint across train/val/test "
        "(person_leakage_verified = True). During auditing, we removed 26 duplicate rows, 2 test-overlap rows, and 18 Mastodon rel=\"me\" positives "
        "where display_name was copied onto personal_site (which inflated exact-name shortcuts); the cleaned ood_platform_test split contains 94 pairs "
        "(14 positives across unseen platforms devto and mastodon, with 61 unique persons; note OOD holds out platforms rather than people). "
        "An automated 100-pair check found 0/100 zero-signal positives; interactive manual noise estimation remains future work."
    )
    add_styled_table(
        doc,
        ["Split", "Total Pairs", "Positives", "Negatives", "Pos Rate", "Unique Persons", "Role"],
        [
            ["train", "1,017", "363", "654", "0.3569", "273", "Model training"],
            ["val", "196", "70", "126", "0.3571", "58", "Threshold & temperature fit"],
            ["test", "226", "83", "143", "0.3673", "60", "In-distribution evaluation"],
            ["ood_platform_test (cleaned)", "94", "14", "80", "0.1489", "61", "Held-out platforms (devto, mastodon)"],
        ],
        right_align_cols={1, 2, 3, 4, 5},
        col_widths=[1.75, 0.72, 0.72, 0.72, 0.68, 0.85, 1.33],
        caption="TABLE I. OSINT-Link Benchmark Splits (1,533 Total Cleaned Pairs, Seed=42).",
    )

    # Section VI
    add_heading(doc, "VI. QUANTITATIVE RESULTS, ABLATIONS & AUDITS")
    add_styled_table(
        doc,
        ["Model", "Precision", "Recall", "F1", "PR-AUC", "ECE", "Latency (ms/pair)"],
        [
            ["Chain Heuristic (untuned)", "--", "--", "0.0465", "0.4569", "0.3425", "--"],
            ["Chain Heuristic (val t=0.01)", "0.4306", "0.3735", "0.4000", "0.4569", "0.3425", "--"],
            ["rule_baseline (t=0.4)", "0.8431", "0.5181", "0.6418", "0.7414", "0.1369", "0.0021"],
            ["logistic_regression (w>=0)", "0.8955", "0.7229", "0.8000", "0.8685", "0.1323", "0.0008"],
            ["hist_gradient_boosting", "0.9531", "0.7349", "0.8299", "0.9174", "0.0549", "0.0048"],
            ["phase_c_neural (CharCNN+CLIP)", "0.6951", "0.6867", "0.6909", "0.8216", "0.0875", "0.1609"],
            ["phase_c_plus_gnn (Audited)", "0.7895", "0.9036", "0.8427", "0.9340", "0.0707", "0.6929 (e2e) / 0.0056 (gnn)"],
            ["LLM Judge minimal* (t=0.18)", "--", "--", "0.8344", "0.9249", "0.1135 (0.0806 iso)", "n/a (61,468 tok, ~$0.14)"],
            ["LLM Judge field_by_field* (t=0.17)", "--", "--", "0.8642", "0.9380", "0.1292 (0.0644 iso)", "n/a (72,889 tok, ~$0.17)"],
            ["username_sim_only (shortcut)", "1.0000", "0.6024", "0.7519", "0.7621", "0.2172", "--"],
            ["platform_pair_only (shortcut)", "0.5940", "0.9518", "0.7315", "0.6156", "0.0516", "--"],
        ],
        right_align_cols={1, 2, 3, 4, 5, 6},
        col_widths=[1.85, 0.68, 0.65, 0.65, 0.68, 0.98, 1.28],
        caption="TABLE II. In-Distribution Test Split Performance (n=226, 83 Positives). *Reported as gpt-4.1 via unofficial route (g4f/Copilot); official API cost estimated at $2/1M in, $8/1M out.",
    )

    add_styled_table(
        doc,
        ["Model", "Precision", "Recall", "F1", "PR-AUC", "ECE", "Latency (ms/pair)"],
        [
            ["Chain Heuristic (val t=0.01)", "0.1724", "0.3571", "0.2326", "0.2448", "0.1538", "--"],
            ["rule_baseline (t=0.4)", "0.8182", "0.6429", "0.7200", "0.8414", "0.1828", "0.0014"],
            ["logistic_regression (w>=0)", "0.8571", "0.8571", "0.8571", "0.8872", "0.1742", "0.0020"],
            ["hist_gradient_boosting", "0.9231", "0.8571", "0.8889", "0.8605", "0.0442", "0.0115"],
            ["phase_c_neural (cleaned OOD)", "0.4815", "0.9286", "0.6341", "0.8586", "0.2508", "0.0826"],
            ["phase_c_plus_gnn (Audited)", "0.2826", "0.9286", "0.4333", "0.9018", "0.3250", "--"],
            ["LLM Judge minimal*", "--", "--", "0.8966", "0.9911", "0.0670 (0.0363 iso)", "n/a*"],
            ["LLM Judge field_by_field*", "--", "--", "0.9655", "0.9952", "0.0712 (0.0292 iso)", "n/a*"],
            ["username_sim_only (shortcut)", "0.8462", "0.7857", "0.8148", "0.8323", "0.1789", "--"],
            ["exact_display_name_only", "1.0000", "0.5000", "0.6667", "0.5745", "0.2172", "--"],
        ],
        right_align_cols={1, 2, 3, 4, 5, 6},
        col_widths=[1.85, 0.72, 0.68, 0.68, 0.72, 1.05, 1.07],
        caption="TABLE III. Cleaned Out-of-Platform OOD Split Performance (n=94, 14 Positives, devto/mastodon Held Out).",
    )

    add_styled_table(
        doc,
        ["Split", "Comparison", "Delta PR-AUC [95% CI]", "PR-AUC Sig.", "Delta F1 [95% CI]", "F1 Sig."],
        [
            ["test", "GNN vs username_sim_only", "+0.1746 [+0.1059, +0.2477]", "significant", "+0.0949 [+0.0145, +0.1798]", "significant"],
            ["test", "GNN vs Neural (Phase C)", "+0.1136 [+0.0726, +0.1581]", "significant", "+0.1534 [+0.0915, +0.2233]", "significant"],
            ["test", "Neural vs HistGBM", "-0.0948 [-0.1541, -0.0429]", "significant", "-0.1373 [-0.2089, -0.0699]", "significant"],
            ["test", "GNN vs HistGBM", "+0.0188 [-0.0226, +0.0636]", "not significant", "+0.0161 [-0.0609, +0.0912]", "not significant"],
            ["test", "GNN vs LLM minimal", "+0.0108 [-0.0367, +0.0611]", "not significant", "+0.0109 [-0.0742, +0.0921]", "not significant"],
            ["test", "GNN vs LLM field_by_field", "-0.0021 [-0.0430, +0.0432]", "not significant", "-0.0198 [-0.0898, +0.0559]", "not significant"],
            ["ood", "GNN vs HistGBM", "+0.0362 [-0.0434, +0.1161]", "not significant", "-0.4499 [-0.6300, -0.2701]", "significant"],
            ["ood", "GNN vs LLM field_by_field", "-0.0949 [-0.2473, +0.0000]", "not significant", "-0.5281 [-0.7028, -0.3422]", "significant"],
        ],
        right_align_cols={2, 4},
        col_widths=[0.55, 1.55, 1.50, 0.85, 1.47, 0.85],
        caption="TABLE IV. Person-Clustered Paired Bootstrap (1,000 Iterations, Seed=42). On test, GNN is statistically tied with HistGBM and LLM judges.",
    )

    add_figure(doc, "pr_curves.png", "Fig. 2. Precision-Recall operating points on the held-out platform split (seed=42).", width_in=5.5)
    add_figure(doc, "reliability_diagram.png", "Fig. 3. Validation calibration reliability diagram for temperature-scaled Phase C and Phase D CollectiveGNN.", width_in=5.5)

    add_subheading(doc, "A. GNN Leakage Audit, False-Positive Rates, & Phase C Ablations")
    add_body(
        doc,
        "Removing pair-forming edges and enforcing split graph isolation preserves test performance (pre-audit 0.9250 PR-AUC vs. audited 0.9340 PR-AUC), "
        "whereas removing shared-anchor edges (candidate-only graph) lowers test PR-AUC to 0.8532 (F1 0.7123) and OOD PR-AUC to 0.7897 (F1 0.6316), confirming "
        "that CollectiveGNN benefits substantially from within-investigation anchor context. On the 143 test negatives, CollectiveGNN reduces false-positive rate "
        "relative to Phase C Neural on same_display_name_diff_links (0.500 -> 0.300, n=10), similar_username_diff_person (0.192 -> 0.154, n=52), and "
        "diff_person_fallback (0.167 -> 0.139, n=36), while matching on same_name_diff_org_city (0.089, n=45). On the pre-cleaning OOD split (140 rows), "
        "removing bio/location (0.8849 PR-AUC) or contrastive pretraining (0.8997 PR-AUC) raised test PR-AUC over full_model (0.8216), showing those "
        "components are not justified by in-distribution gains alone."
    )

    # Section VII
    add_heading(doc, "VII. PRODUCTION SYSTEM & CONSENTED CASE STUDY (JYOTI SINGH KIRAR)")
    add_body(
        doc,
        "Intelligent OSINT is deployed behind Nginx + Let's Encrypt TLS on AWS EC2 at https://osint.eryzalabs.cloud (systemd service bound to 127.0.0.1:2436). "
        "Because the dashboard is publicly reachable, deployment access should be restricted via HTTP Basic Auth / IP allowlist before multi-user exposure. "
        "Across self-evaluation on alaotach's 20 known public profiles (data/ground_truth/self.json), the agent achieved 50.0% open-profile recall (10/20 matched, "
        "53 total profile nodes discovered) plus 1/3 login-walled profiles; tiered platform extractors expanded field coverage on GitHub (8 -> 12 fields), "
        "SoundCloud (2 -> 7), YouTube API (2 -> 9), Chess.com (6 -> 8), and Wattpad (5 -> 7)."
    )
    add_body(
        doc,
        "Figures 4–12 illustrate the redesigned dashboard on the consented investigation of Jyoti Singh Kirar (written consent confirmed on file; "
        "14 nodes, 31 edges, 25 audit events): consent-gated Launch, Live Scan matrix, source-cited Intelligence Dossier with loaded media thumbnails "
        "and Wikipedia-style superscript citations, Compact default cards below the sticky filter bar, centered 780px Inspector Dialog Modal, Cytoscape "
        "Knowledge Graph, year-grouped Timeline, grouped Audit log, and print-ready executive Report."
    )
    add_figure(doc, "jyoti_launch.png", "Fig. 4. Launch screen with 4 grouped sections, empty default seed, mandatory authorization gate helper text, and Saved Snapshots.", width_in=5.9)
    add_figure(doc, "jyoti_scan.png", "Fig. 5. Live Scan telemetry showing unified Partial state pill, -- budget safeguards, and merged Collector Matrix & Category Progress.", width_in=5.9)
    add_figure(doc, "jyoti_results.png", "Fig. 6. Subject Identity Dossier for Jyoti Singh Kirar (written consent on file) with loaded thumbnails, conflict badges, and superscript citations.", width_in=5.9)
    add_figure(doc, "jyoti_cards.png", "Fig. 7. Compact default card layout below the sticky filter bar and Compact/Detailed switcher.", width_in=5.9)
    add_figure(doc, "jyoti_inspector.png", "Fig. 8. Centered Inspector dialog modal displaying confidence score, field coverage, and extracted attributes.", width_in=5.9)
    add_figure(doc, "jyoti_graph.png", "Fig. 9. Interactive Cytoscape.js knowledge graph (14 nodes, 31 edges) with type legend and node detail sidebar.", width_in=5.9)
    add_figure(doc, "jyoti_timeline.png", "Fig. 10. Year-grouped dated events timeline with compact empty-map bar when zero GPS coordinates exist.", width_in=5.9)
    add_figure(doc, "jyoti_audit.png", "Fig. 11. Governance audit log grouping consecutive identical planner decisions with expandable syntax-colored JSON.", width_in=5.9)
    add_figure(doc, "jyoti_report.png", "Fig. 12. Executive investigation report with reconciled entity totals, provenance breadcrumbs, and @media print support.", width_in=5.9)

    # Section VIII
    add_heading(doc, "VIII. ETHICS, GOVERNANCE & THREATS TO VALIDITY")
    add_body(
        doc,
        "Every scan is gated by consent_confirmed=True and logged to audit.jsonl; breach lookups are disabled by default and sensitive attributes "
        "are masked behind explicit UI reveal controls. Key validity threats remain: (1) Small dataset size (1,533 pairs; 14 OOD positives) yields wide "
        "confidence intervals; (2) Developer skew toward GitHub and Fediverse profiles limits demographic generality; (3) OOD cleaning dropped 18 artifact "
        "positives, leaving an imbalanced 14/94 split where CollectiveGNN's fixed threshold suffers low precision (0.2826) despite strong ranking (0.9018 PR-AUC) "
        "— we hypothesize per-platform threshold recalibration will resolve this gap; (4) CollectiveGNN relies on transductive within-investigation anchor "
        "context; (5) LLM judge runs used unofficial g4f/EryzaLabs routes and raw_no_sim is non-comparable due to absent stored bios; and (6) Phase E "
        "LinUCB expansion remains unevaluated empirically."
    )

    # Section IX
    add_heading(doc, "IX. CONCLUSION & FUTURE WORK")
    add_body(
        doc,
        "CollectiveGNN matches histogram gradient boosting and GPT-4.1 zero-shot judges in-distribution (0.9340 PR-AUC, statistically tied under "
        "person-clustered bootstrap) at 0.6929 ms/pair CPU latency while significantly beating username-similarity shortcuts (+0.1746 PR-AUC) and "
        "standalone neural encoders (+0.1136 PR-AUC). Future work will collect live agent policy_transitions.jsonl logs to benchmark LinUCB vs. Rule "
        "and LLM planners, calibrate per-platform decision thresholds on unseen sites, and complete a full manual label-noise audit."
    )

    # References
    add_heading(doc, "REFERENCES")
    refs = [
        "[1] I. Bhattacharya and L. Getoor, \"Collective entity resolution in relational data,\" ACM Trans. Knowl. Discov. Data (TKDD), vol. 1, no. 1, 2007.",
        "[2] W. L. Hamilton, R. Ying, and J. Leskovec, \"Inductive representation learning on large graphs,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
        "[3] P. Velickovic, G. Cucurull, A. Casanova, A. Romero, P. Lio, and Y. Bengio, \"Graph attention networks,\" in Proc. ICLR, 2018.",
        "[4] X. Zhang, J. Zhao, and Y. LeCun, \"Character-level convolutional networks for text classification,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), 2015.",
        "[5] A. van den Oord, Y. Li, and O. Vinyals, \"Representation learning with contrastive predictive coding,\" arXiv:1807.03748, 2018.",
        "[6] A. Radford et al., \"Learning transferable visual models from natural language supervision,\" in Proc. ICML, PMLR, 2021.",
        "[7] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On calibration of modern neural networks,\" in Proc. ICML, PMLR, 2017.",
        "[8] M. P. Naeini, G. F. Cooper, and M. Hauskrecht, \"Obtaining well calibrated probabilities using Bayesian binning,\" in Proc. AAAI, 2015.",
        "[9] L. Li, W. Chu, J. Langford, and R. E. Schapire, \"A contextual-bandit approach to personalized news article recommendation,\" in Proc. WWW, 2010.",
        "[10] N. Reimers and I. Gurevych, \"Sentence-BERT: Sentence embeddings using Siamese BERT-networks,\" in Proc. EMNLP-IJCNLP, 2019.",
        "[11] G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), 2017 (algorithmic basis for scikit-learn HistGradientBoostingClassifier).",
    ]
    for ref in refs:
        rp = doc.add_paragraph()
        rp.paragraph_format.space_after = Pt(2.5)
        rp.paragraph_format.left_indent = Inches(0.25)
        rp.paragraph_format.first_line_indent = Inches(-0.25)
        rr = rp.add_run(ref)
        rr.font.name = "Cambria"
        rr.font.size = Pt(8.8)
        rr.font.color.rgb = INK

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    shutil.copy2(OUT_DOCX, ARTIFACT_DOCX)
    print(f"Generated {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    build_report()
