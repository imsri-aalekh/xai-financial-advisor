#!/usr/bin/env python3
"""
Generate Viva Defense PowerPoint Presentation — Clean Academic Style
Aalekh Srivastava | BITS Pilani WILP | M.Tech AI & ML
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
import os

# ── Clean Academic Color Palette ──
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
MED_GRAY = RGBColor(0x66, 0x66, 0x66)
LIGHT_GRAY = RGBColor(0x99, 0x99, 0x99)
VERY_LIGHT = RGBColor(0xE8, 0xE8, 0xE8)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)         # Dark academic blue
ACCENT_LIGHT = RGBColor(0x2E, 0x75, 0xB6)   # Lighter blue for highlights
GREEN = RGBColor(0x2D, 0x8A, 0x4E)
RED = RGBColor(0xC0, 0x39, 0x2B)
AMBER = RGBColor(0xD4, 0x8B, 0x0B)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_bg_white(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_WHITE


def add_text(slide, left, top, width, height, text,
             size=18, color=BLACK, bold=False, align=PP_ALIGN.LEFT, name="Calibri"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = name
    p.alignment = align
    return tb


def add_bullets(slide, left, top, width, height, items,
                size=16, color=DARK_GRAY, spacing=1.2, bold=False, name="Calibri"):
    """Add a bulleted list. Items can be strings or (text, color, bold) tuples."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        if isinstance(item, str):
            txt, clr, bld = item, color, bold
        else:
            txt = item[0]
            clr = item[1] if len(item) > 1 else color
            bld = item[2] if len(item) > 2 else bold

        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {txt}"
        p.font.size = Pt(size)
        p.font.color.rgb = clr
        p.font.bold = bld
        p.font.name = name
        p.space_after = Pt(size * spacing)
    return tb


def add_rect(slide, left, top, width, height, fill=None, border=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.line.fill.background()
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if border:
        shape.line.fill.solid()
        shape.line.color.rgb = border
        shape.line.width = Pt(1)
    return shape


def slide_header(slide, title, subtitle="", num=1, total=19):
    """Standard academic slide header — blue bar at top + title."""
    # Thin blue bar at the very top
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Pt(5), fill=ACCENT)

    # Title
    add_text(slide, Inches(0.8), Inches(0.3), Inches(10), Inches(0.6),
             title, size=30, color=ACCENT, bold=True)

    if subtitle:
        add_text(slide, Inches(0.8), Inches(0.85), Inches(10), Inches(0.4),
                 subtitle, size=14, color=MED_GRAY)

    # Thin line under title
    add_rect(slide, Inches(0.8), Inches(1.25), Inches(11.733), Pt(1), fill=VERY_LIGHT)

    # Slide number
    add_text(slide, Inches(11.5), Inches(7.0), Inches(1.5), Inches(0.3),
             f"{num}/{total}", size=10, color=LIGHT_GRAY, align=PP_ALIGN.RIGHT)


def create_presentation():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    T = 19  # total slides

    # ═══════════════════════════════════════
    # SLIDE 1 — TITLE PAGE
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    add_rect(s, Inches(0), Inches(0), SLIDE_W, Pt(6), fill=ACCENT)

    add_text(s, Inches(1.5), Inches(1.8), Inches(10), Inches(1.0),
             "Explainable AI for Financial Advisory",
             size=38, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)

    add_text(s, Inches(1.5), Inches(2.8), Inches(10), Inches(0.6),
             "Building Transparent, Trustworthy AI-Powered Investment Advisory Systems\n"
             "Using Multi-Layer Explainability with LLM Agents",
             size=16, color=MED_GRAY, align=PP_ALIGN.CENTER)

    add_rect(s, Inches(5.5), Inches(3.6), Inches(2.5), Pt(2), fill=ACCENT)

    add_text(s, Inches(1.5), Inches(4.0), Inches(10), Inches(0.5),
             "Aalekh Srivastava", size=24, color=BLACK, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, Inches(1.5), Inches(4.6), Inches(10), Inches(0.4),
             "M.Tech in Artificial Intelligence & Machine Learning",
             size=16, color=DARK_GRAY, align=PP_ALIGN.CENTER)
    add_text(s, Inches(1.5), Inches(5.0), Inches(10), Inches(0.4),
             "BITS Pilani — Work Integrated Learning Programme (WILP)",
             size=14, color=MED_GRAY, align=PP_ALIGN.CENTER)
    add_text(s, Inches(1.5), Inches(5.4), Inches(10), Inches(0.4),
             "ID: 2024AA05408", size=14, color=MED_GRAY, align=PP_ALIGN.CENTER)

    add_rect(s, Inches(5.5), Inches(6.0), Inches(2.5), Pt(2), fill=VERY_LIGHT)

    add_text(s, Inches(1.5), Inches(6.2), Inches(10), Inches(0.4),
             "Dissertation Viva  •  May 31, 2026  •  Progress Review — End of Week 3",
             size=13, color=LIGHT_GRAY, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════
    # SLIDE 2 — PROJECT OVERVIEW
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Project Overview", "Abstract & Scope", 2, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(1.0),
             "This dissertation develops an AI-powered financial advisory system that combines "
             "Large Language Model (LLM) agents with a multi-layer Explainable AI (XAI) framework. "
             "The system uses a ReAct-style reasoning agent built on LangGraph to autonomously generate "
             "personalized financial plans — including risk profiling, asset allocation, and retirement planning. "
             "A Reflexion-based self-improvement loop enables iterative refinement of recommendations.",
             size=16, color=DARK_GRAY)

    pillars = [
        ("ReAct Agent", "Autonomous LLM agent with Thought → Action → Observation reasoning loop for financial planning"),
        ("Reflexion Loop", "Self-improving agent that learns from verbal critiques to iteratively refine recommendations"),
        ("Multi-Layer XAI", "Three-layer explainability: SHAP + DiCE Counterfactuals + AgentSHAP tool attribution"),
        ("Real-World Data", "Grounded in FAR-Trans, SCF 2022, and FinQA datasets for realistic financial scenarios"),
    ]
    for i, (title, desc) in enumerate(pillars):
        y = Inches(3.0 + i * 1.05)
        add_text(s, Inches(1.2), y, Inches(3), Inches(0.35),
                 f"{i+1}.  {title}", size=16, color=ACCENT, bold=True)
        add_text(s, Inches(1.2), y + Inches(0.35), Inches(11), Inches(0.5),
                 desc, size=14, color=MED_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 3 — PROBLEM STATEMENT
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Problem Statement & Motivation", "Why Explainable AI in Financial Advisory?", 3, T)

    problems = [
        ("Trust Deficit in AI-Driven Finance",
         "Clients and regulators distrust opaque AI systems making critical financial decisions. "
         "SEC/SEBI require explainability for automated investment advice."),
        ("Black-Box Advisory Systems",
         "Current robo-advisors (Betterment, Wealthfront) provide recommendations without explaining "
         "WHY a specific allocation was chosen or HOW to improve outcomes."),
        ("No Unified XAI Framework for Agents",
         "While SHAP explains model features and DiCE provides counterfactuals, no existing work "
         "combines these with tool-level attribution (AgentSHAP) for financial LLM agents."),
        ("Lack of Self-Improvement",
         "Traditional advisory systems cannot learn from their mistakes within a session. "
         "Reflexion enables verbal self-critique and iterative plan refinement."),
    ]
    for i, (title, desc) in enumerate(problems):
        y = Inches(1.5 + i * 1.4)
        add_text(s, Inches(1.0), y, Inches(11), Inches(0.35),
                 f"{i+1}.  {title}", size=18, color=ACCENT, bold=True)
        add_text(s, Inches(1.4), y + Inches(0.4), Inches(11), Inches(0.8),
                 desc, size=14, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 4 — RESEARCH OBJECTIVES
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Research Objectives", "Four Core Objectives", 4, T)

    objectives = [
        ("Objective 1: Design & Build ReAct-Style LLM Agent",
         "Develop an autonomous financial advisory agent using LangGraph with ReAct-style "
         "Thought → Action → Observation reasoning for risk profiling, asset allocation, "
         "retirement planning, and tax optimization."),
        ("Objective 2: Implement Reflexion-Based Self-Improvement",
         "Integrate a Reflexion loop with episodic memory that enables the agent to "
         "self-critique and iteratively improve financial plans through verbal reinforcement learning."),
        ("Objective 3: Multi-Layer Explainability Framework",
         "Build a three-layer XAI system: SHAP (feature attribution) + DiCE (diverse counterfactual "
         "explanations) + AgentSHAP (tool-level importance via Shapley values)."),
        ("Objective 4: Interactive Dashboard & Benchmarking",
         "Create a Streamlit-based advisor interface with reasoning traces, XAI visualizations, "
         "and evaluate on FinQA benchmark (target: beat FinQANet's 61.24% accuracy)."),
    ]
    for i, (title, desc) in enumerate(objectives):
        y = Inches(1.5 + i * 1.4)
        add_text(s, Inches(1.0), y, Inches(11), Inches(0.35),
                 title, size=17, color=ACCENT, bold=True)
        add_text(s, Inches(1.4), y + Inches(0.4), Inches(11), Inches(0.8),
                 desc, size=14, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 5 — CURRENT RESEARCH LANDSCAPE
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Current Research Landscape", "State of the Art in LLM Agents, XAI, and Financial AI", 5, T)

    col_data = [
        ("LLM Agent Architectures", [
            "ReAct (ICLR 2023) — Thought-Action-Observation",
            "Reflexion (NeurIPS 2023) — Verbal RL",
            "Chain-of-Thought (NeurIPS 2022) — Reasoning",
            "Toolformer (NeurIPS 2023) — Tool use",
            "LangGraph (2024) — Stateful orchestration",
        ]),
        ("Explainable AI Methods", [
            "SHAP (NeurIPS 2017) — Feature attribution",
            "DiCE (FAT* 2020) — Counterfactual explanations",
            "AgentSHAP (2025) — Tool-level attribution",
            "LIME (KDD 2016) — Local interpretability",
            "XAI Faithfulness (2024) — Evaluation",
        ]),
        ("Financial AI Systems", [
            "BloombergGPT (2023) — Domain-specific LLM",
            "FinGPT (2023) — Open-source financial LLMs",
            "FinQA (EMNLP 2021) — Numerical reasoning",
            "FAR-Trans (IJCAI 2024) — Asset data",
            "Goal-Based Planning (SOA 2024) — Hybrid",
        ]),
    ]
    for i, (heading, items) in enumerate(col_data):
        x = Inches(0.8 + i * 4.2)
        add_text(s, x, Inches(1.5), Inches(3.8), Inches(0.35),
                 heading, size=16, color=ACCENT, bold=True)
        add_rect(s, x, Inches(1.85), Inches(3.5), Pt(2), fill=ACCENT)
        add_bullets(s, x, Inches(2.0), Inches(3.8), Inches(4.5),
                    items, size=14, color=DARK_GRAY, spacing=1.4)

    # ═══════════════════════════════════════
    # SLIDE 6 — LITERATURE: ReAct
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Literature Review — ReAct", "Yao et al. (ICLR 2023)  •  Core Architecture Pattern", 6, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(11), Inches(0.3),
             "Methodology", size=20, color=ACCENT, bold=True)

    add_bullets(s, Inches(1.0), Inches(1.9), Inches(11), Inches(2.5), [
        "Introduces a prompt-based paradigm that interleaves verbal reasoning traces (Thought) with task-specific actions (Action) in a single LLM generation loop.",
        "After each action, an Observation is returned from the external environment (e.g., Wikipedia, knowledge base), which feeds back into the next thought.",
        "Creates a dynamic Thought → Action → Observation loop. Prior to ReAct, reasoning (CoT) and acting were studied as separate, isolated capabilities.",
        "Works effectively with few-shot prompting — no fine-tuning or weight updates required.",
    ], size=14, color=DARK_GRAY, spacing=1.3)

    # Two columns: Findings | Limitations
    add_text(s, Inches(0.8), Inches(4.2), Inches(5.5), Inches(0.3),
             "Key Findings", size=18, color=GREEN, bold=True)
    add_bullets(s, Inches(1.0), Inches(4.55), Inches(5.5), Inches(1.5), [
        "Outperforms isolated CoT and action-only baselines on HotpotQA, FEVER, ALFWorld, WebShop",
        "Reduces hallucination by grounding reasoning in real-world observations from external tools",
        "Improves interpretability — explicit reasoning traces make agent decisions human-readable",
    ], size=13, color=DARK_GRAY, spacing=1.2)

    add_text(s, Inches(7.0), Inches(4.2), Inches(5.5), Inches(0.3),
             "Limitations", size=18, color=RED, bold=True)
    add_bullets(s, Inches(7.2), Inches(4.55), Inches(5.5), Inches(1.5), [
        "Relies on prompt engineering quality — may fail with poorly designed few-shot examples",
        "Performance degrades with very long reasoning chains (context window limits)",
        "Requires access to external tools/environments — not a standalone reasoning solution",
    ], size=13, color=DARK_GRAY, spacing=1.2)

    # Project relevance
    add_rect(s, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.0),
             fill=RGBColor(0xF0, 0xF4, 0xFA), border=ACCENT)
    add_text(s, Inches(1.0), Inches(5.95), Inches(11.3), Inches(0.3),
             "→ Project Relevance:", size=14, color=ACCENT, bold=True)
    add_text(s, Inches(1.0), Inches(6.3), Inches(11.3), Inches(0.5),
             "ReAct is the core architectural pattern for our LangGraph agent (Objective 1). Each financial planning decision "
             "has a visible chain of Thought → Action → Observation steps, enabling advisors to trace exactly WHY the agent "
             "recommended a specific portfolio. The explicit reasoning traces also serve as a natural source of explainability.",
             size=13, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 7 — LITERATURE: Reflexion
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Literature Review — Reflexion", "Shinn et al. (NeurIPS 2023)  •  Self-Improvement via Verbal RL", 7, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(11), Inches(0.3),
             "Three-Module Architecture", size=20, color=ACCENT, bold=True)

    modules = [
        ("Actor (Mₐ):", "The core LLM that generates actions using CoT or ReAct prompting strategies. Produces the initial financial plan."),
        ("Evaluator (Mₑ):", "Scores the actor's output quality — e.g., does the portfolio meet the retirement target? Is risk within tolerance?"),
        ("Self-Reflection (Msr):", "Takes reward signal + full trajectory → generates a verbal reflection — a natural language critique of what went wrong and how to improve."),
    ]
    for i, (label, desc) in enumerate(modules):
        y = Inches(1.9 + i * 0.6)
        add_text(s, Inches(1.2), y, Inches(2.2), Inches(0.3),
                 label, size=15, color=ACCENT, bold=True)
        add_text(s, Inches(3.4), y, Inches(9), Inches(0.5),
                 desc, size=14, color=DARK_GRAY)

    add_text(s, Inches(1.0), Inches(3.8), Inches(11.5), Inches(0.3),
             "Flow:  Actor → Evaluator → Self-Reflection → Stored in Sliding-Window Memory → Prepended to Next Trial Prompt",
             size=13, color=ACCENT_LIGHT, bold=True, align=PP_ALIGN.CENTER)

    # Key Results
    add_text(s, Inches(0.8), Inches(4.3), Inches(5.5), Inches(0.3),
             "Key Results", size=18, color=GREEN, bold=True)
    add_bullets(s, Inches(1.0), Inches(4.65), Inches(5.5), Inches(1.5), [
        "91% pass@1 on HumanEval (surpassing GPT-4's 80%)",
        "Substantial gains on AlfWorld and HotPotQA",
        "No weight updates — lightweight vs. RL fine-tuning",
        "Reflections are human-readable → interpretable learning",
    ], size=13, color=DARK_GRAY, spacing=1.1)

    # Project relevance
    add_rect(s, Inches(7.0), Inches(4.3), Inches(5.5), Inches(2.5),
             fill=RGBColor(0xF5, 0xF0, 0xFA), border=RGBColor(0x6B, 0x3F, 0xA0))
    add_text(s, Inches(7.2), Inches(4.4), Inches(5.1), Inches(0.3),
             "→ Project Relevance (Objective 2):", size=14, color=RGBColor(0x6B, 0x3F, 0xA0), bold=True)
    add_text(s, Inches(7.2), Inches(4.75), Inches(5.1), Inches(2.0),
             "Directly powers our iterative plan refinement. After the agent generates a financial plan "
             "that fails evaluation (e.g., portfolio doesn't meet retirement target), the Reflexion module generates:\n\n"
             "\"The previous allocation was too aggressive for a risk-averse client. "
             "I should increase bond allocation by 15% and reduce equity exposure.\"\n\n"
             "This reflection is stored in memory and used in subsequent iterations. "
             "We demonstrate 2–3 reflexion cycles showing measurable improvement in plan quality.",
             size=13, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 8 — LITERATURE: CoT, Toolformer, Survey
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Literature Review — Supporting Foundations",
                 "Chain-of-Thought  •  Toolformer  •  LLM Agents Survey", 8, T)

    # CoT
    add_text(s, Inches(0.8), Inches(1.5), Inches(5.5), Inches(0.3),
             "Chain-of-Thought (Wei et al., NeurIPS 2022)", size=16, color=ACCENT, bold=True)
    add_bullets(s, Inches(1.0), Inches(1.85), Inches(5.3), Inches(1.5), [
        "Elicits multi-step reasoning via few-shot examples with intermediate steps",
        "Standard: Input → Answer.   CoT: Input → Step 1 → Step 2 → ... → Answer",
        "Outperformed fine-tuned models on GSM8K; emergent property of scale (≥100B)",
        "Our Use: Theoretical underpinning for financial calculations (compound interest, taxes)",
    ], size=12, color=DARK_GRAY, spacing=1.1)

    # Toolformer
    add_text(s, Inches(7.0), Inches(1.5), Inches(5.5), Inches(0.3),
             "Toolformer (Schick et al., NeurIPS 2023)", size=16, color=ACCENT, bold=True)
    add_bullets(s, Inches(7.2), Inches(1.85), Inches(5.3), Inches(1.5), [
        "Self-supervised method: LLMs learn WHEN and HOW to use external tools (APIs)",
        "Retains only API calls that reduce perplexity (genuinely help prediction)",
        "6.7B model outperformed GPT-3 (175B) on math/QA by leveraging tools",
        "Our Use: Justifies why LLMs can autonomously orchestrate financial tools",
    ], size=12, color=DARK_GRAY, spacing=1.1)

    # Survey — full width
    add_rect(s, Inches(0.8), Inches(3.8), Inches(11.733), Pt(1), fill=VERY_LIGHT)
    add_text(s, Inches(0.8), Inches(4.0), Inches(11.5), Inches(0.3),
             "LLM Agents Survey (Wang et al., Frontiers of CS 2024)", size=16, color=ACCENT, bold=True)
    add_text(s, Inches(0.8), Inches(4.35), Inches(11.5), Inches(0.5),
             "Comprehensive taxonomy of LLM-based autonomous agents. Defines the four-module architecture "
             "that serves as our agent design blueprint:",
             size=14, color=DARK_GRAY)

    modules_survey = ["Profile Module — Agent role & domain expertise",
                      "Memory Module — Short-term context + long-term episodic storage",
                      "Planning Module — Task decomposition & self-reflection",
                      "Action Module — Tool use & environment interaction"]
    for i, mod in enumerate(modules_survey):
        x = Inches(0.8 + (i % 2) * 6.2)
        y = Inches(5.1 + (i // 2) * 0.55)
        add_text(s, x, y, Inches(6), Inches(0.4),
                 f"  {i+1}.  {mod}", size=14, color=DARK_GRAY)

    add_rect(s, Inches(0.8), Inches(6.2), Inches(11.733), Inches(0.6),
             fill=RGBColor(0xF0, 0xF4, 0xFA), border=ACCENT)
    add_text(s, Inches(1.0), Inches(6.25), Inches(11.3), Inches(0.5),
             "→ We use this taxonomy (Profile → Memory → Planning → Action) as the blueprint for our LangGraph agent. "
             "This survey positions our work within the broader LLM agent landscape.",
             size=13, color=ACCENT)

    # ═══════════════════════════════════════
    # SLIDE 9 — LITERATURE: XAI
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Literature Review — Explainable AI (XAI)",
                 "SHAP  •  Counterfactuals / DiCE  •  AgentSHAP", 9, T)

    xai = [
        ("Layer 1: SHAP — Feature Attribution  (Lundberg & Lee, NeurIPS 2017)",
         [
             "Uses Shapley values from cooperative game theory to fairly attribute predictions to input features",
             "Uniquely satisfies: local accuracy, missingness, and consistency axioms",
             "Provides both global (model-wide) and local (per-prediction) explanations",
             'Example: "Client age (SHAP = +0.32) and retirement horizon (+0.28) → 60% equity allocation"',
         ]),
        ("Layer 2: DiCE — Diverse Counterfactual Explanations  (Mothilal et al., FAT* 2020)",
         [
             "Generates multiple diverse \"what-if\" alternatives using DPP-based diversity optimization",
             "Supports feasibility constraints (age is immutable, salary can't change instantly)",
             "Built on Wachter et al. (2017) — counterfactual explanations for GDPR compliance",
             'Example: "To meet goal: (a) increase equity to 70%, (b) delay retirement 3 years, (c) save $400/mo more"',
         ]),
        ("Layer 3: AgentSHAP — Tool-Level Attribution  (arXiv, Dec 2025)  ★ NOVEL APPLICATION",
         [
             "Extends SHAP to the TOOL level for LLM agents — measures which tools contributed most",
             "Monte Carlo Shapley estimation over tool subsets; black-box, no access to model weights needed",
             "Validated on API-Bank benchmark; high consistency across runs",
             'Example: "Portfolio optimizer → 42%, risk profiler → 31%, tax calculator → 27%"',
         ]),
    ]
    for i, (heading, items) in enumerate(xai):
        y = Inches(1.4 + i * 1.95)
        add_text(s, Inches(0.8), y, Inches(11.5), Inches(0.35),
                 heading, size=15, color=ACCENT, bold=True)
        add_bullets(s, Inches(1.2), y + Inches(0.35), Inches(11), Inches(1.4),
                    items, size=13, color=DARK_GRAY, spacing=1.0)

    # ═══════════════════════════════════════
    # SLIDE 10 — LITERATURE: Financial Datasets
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Literature Review — Financial Datasets & Benchmarks",
                 "Real-World Data Grounding", 10, T)

    datasets = [
        ("FinQA  (Chen et al., EMNLP 2021)  —  Primary Benchmark",
         [
             "8,281 expert-annotated QA pairs from 2,800 financial reports",
             "Each pair includes gold reasoning programs (executable code) and supporting facts",
             "FinQANet baseline: 61.24%  |  Human Expert: 91%  |  Our target: > 61.24%",
             "Tests multi-step arithmetic, percentage, comparison, and numerical reasoning",
         ]),
        ("FAR-Trans  (Sanz-Cruzado et al., IJCAI 2024)  —  Asset Data",
         [
             "Real-world data from a large European financial institution (Jan 2018 – Nov 2022)",
             "Contains pricing time-series (stocks, bonds, funds) and anonymized investor transactions",
             "Agent computes returns, volatility, Sharpe ratios from this data for portfolio construction",
             "Publicly available (DOI: 10.5525/gla.researchdata.1658) and peer-reviewed",
         ]),
        ("SCF 2022  (Federal Reserve)  —  Client Profiles",
         [
             "22,975 records (4,595 families × 5 implicates) — nationally representative U.S. data",
             "Key variables: age, income, net worth, 401(k)/IRA balances, risk attitudes",
             "Used to create 10–15 synthetic client personas from different demographic clusters",
             "Grounds risk profiling in real household data rather than arbitrary test cases",
         ]),
    ]
    for i, (heading, items) in enumerate(datasets):
        y = Inches(1.4 + i * 1.85)
        add_text(s, Inches(0.8), y, Inches(11.5), Inches(0.35),
                 heading, size=15, color=ACCENT, bold=True)
        add_bullets(s, Inches(1.2), y + Inches(0.35), Inches(11), Inches(1.3),
                    items, size=13, color=DARK_GRAY, spacing=1.0)

    # ═══════════════════════════════════════
    # SLIDE 11 — RESEARCH GAP & NOVEL CONTRIBUTION
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Research Gap & Novel Contribution", "What Makes This Work Unique", 11, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(11), Inches(0.3),
             "Existing Gap in Literature", size=20, color=RED, bold=True)
    add_text(s, Inches(1.0), Inches(1.9), Inches(11), Inches(0.8),
             "While ReAct enables agent reasoning and SHAP provides model-level explainability, "
             "NO existing work combines these with tool-level attribution (AgentSHAP) "
             "for financial advisory agents. Current robo-advisors lack transparency, "
             "self-improvement capability, and multi-layer explanations.",
             size=15, color=DARK_GRAY)

    add_text(s, Inches(0.8), Inches(3.0), Inches(11), Inches(0.3),
             "Our Novel Contribution", size=20, color=GREEN, bold=True)

    add_rect(s, Inches(1.5), Inches(3.4), Inches(10.5), Inches(0.6),
             fill=RGBColor(0xF0, 0xF4, 0xFA), border=ACCENT)
    add_text(s, Inches(1.5), Inches(3.4), Inches(10.5), Inches(0.6),
             "ReAct  +  Reflexion  +  SHAP  +  DiCE  +  AgentSHAP  →  Applied to Financial Advisory",
             size=20, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)

    diffs = [
        "First to apply AgentSHAP to financial advisory — no existing work measures tool-level importance in financial LLM agents",
        "Multi-layer XAI (3 complementary layers) — feature attribution + counterfactuals + tool importance = complete transparency",
        "Self-improving agent via Reflexion — agent learns from failures within a session, unprecedented in financial AI",
        "Real-world grounding with 3 public datasets — FAR-Trans + SCF + FinQA: reproducible, peer-reviewed data sources",
    ]
    add_bullets(s, Inches(1.0), Inches(4.3), Inches(11.5), Inches(2.5),
                diffs, size=15, color=DARK_GRAY, spacing=1.3)

    # ═══════════════════════════════════════
    # SLIDE 12 — PROPOSED METHODOLOGY
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Proposed Methodology", "Multi-Layer Explainable Financial Advisory Framework", 12, T)

    layers = [
        ("Layer 1: SHAP — Feature Attribution", [
            "Wrap asset allocation model with SHAP",
            "Compute Shapley values for each input feature",
            "Generate summary plots (global) & force plots (local)",
            "Answers: WHY was this allocation recommended?",
        ]),
        ("Layer 2: DiCE — Counterfactuals", [
            "Generate 3–5 diverse counterfactual scenarios",
            "Use DPP-based diversity optimization",
            "Apply feasibility constraints (age immutable)",
            "Answers: WHAT-IF conditions were different?",
        ]),
        ("Layer 3: AgentSHAP — Tool Attribution", [
            "Monte Carlo Shapley estimation over tool subsets",
            "Run agent with different tool combinations",
            "Measure output quality with each tool removed",
            "Answers: WHICH TOOLS drove this recommendation?",
        ]),
    ]
    for i, (title, items) in enumerate(layers):
        x = Inches(0.8 + i * 4.2)
        add_text(s, x, Inches(1.5), Inches(3.8), Inches(0.35),
                 title, size=15, color=ACCENT, bold=True)
        add_rect(s, x, Inches(1.85), Inches(3.5), Pt(2), fill=ACCENT)
        add_bullets(s, x + Inches(0.2), Inches(2.05), Inches(3.6), Inches(3.0),
                    items, size=14, color=DARK_GRAY, spacing=1.4)

    add_rect(s, Inches(0.8), Inches(5.3), Inches(11.733), Inches(0.6),
             fill=RGBColor(0xF0, 0xF4, 0xFA), border=ACCENT)
    add_text(s, Inches(1.0), Inches(5.35), Inches(11.3), Inches(0.5),
             "Evaluation: SHAP faithfulness via feature perturbation  •  Counterfactual feasibility scoring  •  AgentSHAP consistency across 5 runs",
             size=14, color=ACCENT)

    # ═══════════════════════════════════════
    # SLIDE 13 — SYSTEM ARCHITECTURE
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "System Architecture", "LangGraph-Based Agent with XAI Integration", 13, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(11), Inches(0.3),
             "Agent Pipeline (ReAct Loop)", size=18, color=ACCENT, bold=True)

    nodes = [
        ("Client\nInput", Inches(0.5)),
        ("Risk\nProfiler", Inches(2.6)),
        ("Asset\nAllocator", Inches(4.7)),
        ("Retirement\nPlanner", Inches(6.8)),
        ("Tax\nOptimizer", Inches(8.9)),
        ("Final\nPlan", Inches(11.0)),
    ]
    for name, x in nodes:
        add_rect(s, x, Inches(2.0), Inches(1.6), Inches(0.8),
                 fill=RGBColor(0xF0, 0xF4, 0xFA), border=ACCENT)
        add_text(s, x, Inches(2.05), Inches(1.6), Inches(0.7),
                 name, size=11, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)

    # Arrows
    for i in range(len(nodes) - 1):
        x1 = nodes[i][1] + Inches(1.6)
        x2 = nodes[i + 1][1]
        add_rect(s, x1, Inches(2.35), x2 - x1, Pt(2), fill=ACCENT)

    add_text(s, Inches(0.8), Inches(3.1), Inches(11.5), Inches(0.3),
             "Each node follows:  Thought → Action → Observation → Thought → ...",
             size=14, color=MED_GRAY, align=PP_ALIGN.CENTER)

    add_text(s, Inches(0.8), Inches(3.6), Inches(11), Inches(0.3),
             "Reflexion Loop", size=18, color=RGBColor(0x6B, 0x3F, 0xA0), bold=True)
    add_text(s, Inches(1.0), Inches(3.95), Inches(11), Inches(0.4),
             "Evaluate plan quality → Generate verbal self-critique → Store in episodic memory → Retry with improved context",
             size=14, color=DARK_GRAY)

    add_text(s, Inches(0.8), Inches(4.6), Inches(11), Inches(0.3),
             "XAI Output Layers", size=18, color=ACCENT, bold=True)

    xai_out = [
        "SHAP Explainer → Feature importance plots (global + per-client)",
        "DiCE Counterfactuals → Diverse \"what-if\" recourse scenarios",
        "AgentSHAP → Tool contribution scores for the recommendation",
    ]
    add_bullets(s, Inches(1.0), Inches(4.95), Inches(11), Inches(1.5),
                xai_out, size=14, color=DARK_GRAY, spacing=1.2)

    add_text(s, Inches(0.8), Inches(6.0), Inches(11), Inches(0.3),
             "Frontend", size=18, color=GREEN, bold=True)
    add_text(s, Inches(1.0), Inches(6.35), Inches(11), Inches(0.4),
             "Streamlit Dashboard — Reasoning Traces  |  SHAP Plots  |  Counterfactual Tables  |  Tool Importance Charts",
             size=14, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 14 — TECH STACK
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Technology Stack", "Tools, Frameworks, and Infrastructure", 14, T)

    cats = [
        ("Agent Framework", [
            "LangGraph — Stateful graph-based agent orchestration",
            "LangChain — LLM interaction and prompt management",
            "OpenAI GPT-4 / Claude — Primary LLM backbone",
        ]),
        ("XAI Libraries", [
            "SHAP — Shapley value feature attribution",
            "DiCE-ML — Diverse counterfactual generation",
            "Custom AgentSHAP — Monte Carlo tool importance",
        ]),
        ("Data & Analytics", [
            "Pandas / NumPy / SciPy — Data processing",
            "Scikit-learn — ML models for allocation",
            "Matplotlib / Plotly / Seaborn — Visualization",
        ]),
        ("Application Layer", [
            "Streamlit — Interactive advisor dashboard",
            "FastAPI — REST API backend",
            "AWS (EC2 / Lambda) — Cloud deployment",
        ]),
    ]
    for i, (cat, items) in enumerate(cats):
        col, row = i % 2, i // 2
        x = Inches(0.8 + col * 6.3)
        y = Inches(1.5 + row * 2.8)
        add_text(s, x, y, Inches(5.5), Inches(0.35),
                 cat, size=17, color=ACCENT, bold=True)
        add_rect(s, x, y + Inches(0.35), Inches(3), Pt(2), fill=ACCENT)
        add_bullets(s, x + Inches(0.2), y + Inches(0.5), Inches(5.5), Inches(2.0),
                    items, size=14, color=DARK_GRAY, spacing=1.3)

    # ═══════════════════════════════════════
    # SLIDE 15 — PROJECT STRUCTURE
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Project Structure", "xai-financial-advisor Repository", 15, T)

    tree = """xai-financial-advisor/
├── src/
│   ├── agent/          — LangGraph agent: graph.py, nodes.py, state.py
│   ├── tools/          — risk_profiler, asset_allocator, retirement_calc, tax_estimator
│   ├── xai/            — shap_explainer, dice_explainer, agent_shap, faithfulness
│   └── app/            — streamlit_app.py
├── data/
│   ├── far_trans/      — Pricing time-series & transactions
│   ├── scf/            — Survey data & client personas
│   └── finqa/          — QA benchmark
├── tests/              — Unit & integration tests
├── docs/               — Thesis drafts
└── demo.py             — Quick demo script"""

    add_rect(s, Inches(0.8), Inches(1.5), Inches(7.5), Inches(5.2),
             fill=RGBColor(0xFA, 0xFA, 0xFA), border=VERY_LIGHT)
    add_text(s, Inches(1.0), Inches(1.6), Inches(7.2), Inches(5.0),
             tree, size=13, color=DARK_GRAY, name="Courier New")

    # Module descriptions on right
    descs = [
        ("src/agent/", "ReAct reasoning loop, state management, node definitions"),
        ("src/tools/", "Financial computation tools — profiling, allocation, retirement, tax"),
        ("src/xai/", "Multi-layer explainability — SHAP, DiCE, AgentSHAP, faithfulness"),
        ("src/app/", "Streamlit dashboard with interactive visualizations"),
        ("data/", "FAR-Trans, SCF, FinQA — all publicly available datasets"),
        ("tests/", "Unit and integration tests; target: >80% coverage"),
    ]
    add_text(s, Inches(8.8), Inches(1.5), Inches(4), Inches(0.3),
             "Module Descriptions", size=16, color=ACCENT, bold=True)
    add_rect(s, Inches(8.8), Inches(1.8), Inches(2.5), Pt(2), fill=ACCENT)

    for i, (mod, desc) in enumerate(descs):
        y = Inches(2.0 + i * 0.8)
        add_text(s, Inches(8.8), y, Inches(4), Inches(0.3),
                 mod, size=14, color=ACCENT, bold=True)
        add_text(s, Inches(8.8), y + Inches(0.3), Inches(4), Inches(0.4),
                 desc, size=12, color=MED_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 16 — TIMELINE
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Project Timeline & Milestones", "16-Week Plan: May 2026 — September 2026", 16, T)

    phases = [
        ("Weeks 1–3", "May 11–31", "Foundation", "✓ DONE",
         "Literature review, outline, project scaffold, environment setup"),
        ("Weeks 3–4", "Jun 1–7", "Data + Agent Scaffold", "→ NEXT",
         "Dataset acquisition, preprocessing, 2-node LangGraph scaffold"),
        ("Weeks 4–5", "June", "Core Agent",  "Planned",
         "ReAct reasoning loop, financial tools, FAR-Trans integration"),
        ("Weeks 6–7", "June", "Reflexion", "Planned",
         "Evaluator, self-reflection, episodic memory, goal-based planning"),
        ("Week 8", "Late June", "Integration", "Planned",
         "End-to-end pipeline, mid-semester review, architecture docs"),
        ("Weeks 9–10", "July", "XAI Layers 1–2", "Planned",
         "SHAP integration, DiCE counterfactuals, feasibility constraints"),
        ("Weeks 11–12", "July", "AgentSHAP", "Planned",
         "Tool-level Shapley values, faithfulness testing, consistency analysis"),
        ("Week 13", "August", "Benchmarks", "Planned",
         "FinQA evaluation, ablation studies, results compilation"),
        ("Weeks 14–16", "Aug–Sep", "UI + Thesis", "Planned",
         "Streamlit dashboard, deployment, thesis writing, viva defense"),
    ]

    # Table header
    headers = ["Period", "Date", "Phase", "Status", "Deliverables"]
    hx = [Inches(0.8), Inches(2.3), Inches(3.8), Inches(5.5), Inches(7.0)]
    hw = [Inches(1.4), Inches(1.4), Inches(1.6), Inches(1.4), Inches(5.7)]
    for i, h in enumerate(headers):
        add_text(s, hx[i], Inches(1.4), hw[i], Inches(0.3),
                 h, size=13, color=ACCENT, bold=True)
    add_rect(s, Inches(0.8), Inches(1.7), Inches(11.733), Pt(2), fill=ACCENT)

    for i, (period, date, phase, status, desc) in enumerate(phases):
        y = Inches(1.85 + i * 0.55)

        # Alternate row shading
        if i % 2 == 0:
            add_rect(s, Inches(0.8), y, Inches(11.733), Inches(0.5),
                     fill=RGBColor(0xF8, 0xF8, 0xF8))

        s_color = GREEN if "DONE" in status else (AMBER if "NEXT" in status else MED_GRAY)
        add_text(s, hx[0], y + Inches(0.1), hw[0], Inches(0.3),
                 period, size=12, color=DARK_GRAY, bold=True)
        add_text(s, hx[1], y + Inches(0.1), hw[1], Inches(0.3),
                 date, size=12, color=MED_GRAY)
        add_text(s, hx[2], y + Inches(0.1), hw[2], Inches(0.3),
                 phase, size=12, color=DARK_GRAY, bold=True)
        add_text(s, hx[3], y + Inches(0.1), hw[3], Inches(0.3),
                 status, size=12, color=s_color, bold=True)
        add_text(s, hx[4], y + Inches(0.1), hw[4], Inches(0.3),
                 desc, size=12, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 17 — CURRENT PROGRESS
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Current Progress — May 31, 2026", "End of Week 3: Foundation Phase Complete", 17, T)

    add_text(s, Inches(0.8), Inches(1.5), Inches(5.5), Inches(0.3),
             "Completed", size=20, color=GREEN, bold=True)
    completed = [
        "Comprehensive literature review (15 papers, 4 pillars)",
        "Dissertation outline submitted and approved",
        "Project repository created (xai-financial-advisor)",
        "Python virtual environment with core dependencies",
        "Directory structure scaffolded (src/, data/, tests/)",
        "Basic module stubs created (agent, tools, xai, app)",
        "Technology stack finalized",
    ]
    add_bullets(s, Inches(1.0), Inches(1.9), Inches(5.3), Inches(4.0),
                completed, size=14, color=DARK_GRAY, spacing=1.2)

    add_text(s, Inches(7.0), Inches(1.5), Inches(5.5), Inches(0.3),
             "Next Steps (This Week)", size=20, color=AMBER, bold=True)
    next_steps = [
        "Download & explore FAR-Trans dataset",
        "Download & preprocess SCF 2022 data",
        "Download & sample FinQA benchmark",
        "Build 2-node LangGraph scaffold",
        "Create synthetic client personas from SCF",
        "Get LLM API key (OpenAI / Anthropic)",
        "First working agent run with hardcoded profile",
    ]
    add_bullets(s, Inches(7.2), Inches(1.9), Inches(5.3), Inches(4.0),
                next_steps, size=14, color=DARK_GRAY, spacing=1.2)

    # Progress bar
    add_text(s, Inches(0.8), Inches(5.8), Inches(3), Inches(0.3),
             "Overall Progress:  ~18% (Week 3 of 16)", size=14, color=DARK_GRAY, bold=True)
    add_rect(s, Inches(0.8), Inches(6.2), Inches(11.733), Inches(0.35),
             fill=RGBColor(0xE8, 0xE8, 0xE8))
    add_rect(s, Inches(0.8), Inches(6.2), Inches(2.1), Inches(0.35),
             fill=GREEN)
    add_text(s, Inches(0.8), Inches(6.6), Inches(2.1), Inches(0.3),
             "Foundation ✓", size=10, color=GREEN, align=PP_ALIGN.CENTER)
    add_text(s, Inches(3.0), Inches(6.6), Inches(3.5), Inches(0.3),
             "Core Agent + Reflexion", size=10, color=MED_GRAY, align=PP_ALIGN.CENTER)
    add_text(s, Inches(6.5), Inches(6.6), Inches(3.0), Inches(0.3),
             "XAI Framework", size=10, color=MED_GRAY, align=PP_ALIGN.CENTER)
    add_text(s, Inches(9.5), Inches(6.6), Inches(3.0), Inches(0.3),
             "UI + Thesis", size=10, color=MED_GRAY, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════
    # SLIDE 18 — EXPECTED OUTCOMES
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Expected Outcomes & Deliverables", "", 18, T)

    outcomes = [
        ("Working XAI Financial Advisory Agent",
         "Fully functional LangGraph agent with ReAct reasoning and Reflexion self-improvement."),
        ("Multi-Layer Explainability Dashboard",
         "Streamlit app showing SHAP attributions, DiCE counterfactuals, and AgentSHAP tool scores."),
        ("FinQA Benchmark Results",
         "Agent accuracy vs. FinQANet baseline (61.24%) and human experts (91%). Ablation studies included."),
        ("Publishable Research Contribution",
         "Novel application of AgentSHAP to financial advisory — first in the literature."),
        ("Regulatory-Ready Transparency",
         "SEC/SEBI-compliant explanations addressing the \"right to explanation\" requirement."),
        ("Complete M.Tech Dissertation",
         "Full thesis formatted per BITS Pilani guidelines with all chapters and references."),
    ]
    for i, (title, desc) in enumerate(outcomes):
        y = Inches(1.4 + i * 0.95)
        add_text(s, Inches(1.0), y, Inches(11), Inches(0.3),
                 f"{i+1}.  {title}", size=16, color=ACCENT, bold=True)
        add_text(s, Inches(1.4), y + Inches(0.35), Inches(11), Inches(0.5),
                 desc, size=14, color=DARK_GRAY)

    # ═══════════════════════════════════════
    # SLIDE 19 — REFERENCES & THANK YOU
    # ═══════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg_white(s)
    slide_header(s, "Key References", "", 19, T)

    refs = [
        "[1]  Yao et al. (2023). ReAct: Synergizing Reasoning and Acting in LLMs. ICLR.",
        "[2]  Shinn et al. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. NeurIPS.",
        "[3]  Wei et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in LLMs. NeurIPS.",
        "[4]  Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS.",
        "[5]  Wachter et al. (2017). Counterfactual Explanations without Opening the Black Box. Harvard JOLT.",
        "[6]  Mothilal et al. (2020). Diverse Counterfactual Explanations (DiCE). FAT*.",
        "[7]  AgentSHAP (2025). Explaining Agentic LLM Tool Use via Shapley Values. arXiv.",
        "[8]  Chen et al. (2021). FinQA: Numerical Reasoning over Financial Data. EMNLP.",
        "[9]  Sanz-Cruzado et al. (2024). FAR-Trans: Investment Dataset for FAR. IJCAI.",
        "[10] Federal Reserve (2022). Survey of Consumer Finances (SCF).",
        "[11] Wu et al. (2023). BloombergGPT. arXiv.  /  [12] Yang et al. (2023). FinGPT. arXiv.",
        "[13] Wang et al. (2024). Survey on LLM Based Autonomous Agents. Frontiers of CS.",
        "[14] Schick et al. (2023). Toolformer. NeurIPS.  /  [15] LangChain (2024). LangGraph.",
    ]
    for i, ref in enumerate(refs):
        y = Inches(1.3 + i * 0.35)
        add_text(s, Inches(1.0), y, Inches(11.5), Inches(0.3),
                 ref, size=12, color=MED_GRAY)

    add_rect(s, Inches(0.8), Inches(5.8), Inches(11.733), Pt(1), fill=VERY_LIGHT)

    add_text(s, Inches(0.8), Inches(6.0), Inches(11.733), Inches(0.7),
             "Thank You", size=36, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, Inches(0.8), Inches(6.7), Inches(11.733), Inches(0.4),
             "Aalekh Srivastava  •  2024AA05408  •  BITS Pilani WILP  •  M.Tech AI & ML",
             size=14, color=MED_GRAY, align=PP_ALIGN.CENTER)

    # ── SAVE ──
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "Viva_Presentation_Aalekh_May2026.pptx")
    prs.save(out)
    print(f"✅ Presentation saved: {out}")
    print(f"   Slides: {T}")
    return out


if __name__ == "__main__":
    create_presentation()
