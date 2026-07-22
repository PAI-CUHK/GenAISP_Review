# Generative AI-Powered Simulated Patients Review

This repository contains the reproducibility code used for a scoping review and meta-analysis of generative AI-powered simulated-patient systems in health professions education.

## Repository structure

```text
.
├── search/
│   └── Literature-search scripts and raw search outputs
├── screen/
│   └── Preprint removal, title deduplication, screening app, and label consolidation
├── meta_analysis/
│   └── Effect-size derivation, random-effects meta-analysis, sensitivity analyses, and forest-plot outputs
├── figure/
│   └── Scripts used to generate the manuscript and supplementary figures
├── workflow_paths.py
└── README.md
```

## Workflow

### 1. Literature search

The main search script is:

```bash
python search/searches.py --sources all --pubmed-email your_email@example.com
```

The default search period is **1 January 2016 to 1 June 2026**. The script supports PubMed, OpenAlex, Scopus, Web of Science, Springer Nature, arXiv, medRxiv, and OSF. API keys are required for some sources and can be supplied through environment variables:

```bash
export ELSEVIER_API_KEY="..."
export WOS_API_KEY="..."
export SPRINGER_API_KEY="..."
export PUBMED_EMAIL="your_email@example.com"
```

The search uses three concept groups combined with `AND`:

```text
(patient-simulation terms)
AND
(artificial-intelligence terms)
AND
(health-professions education or clinical-context terms)
```

Representative keywords include:

- **Patient simulation:** simulated patient, virtual patient, standardized/standardised patient, synthetic patient, digital patient, AI patient, patient chatbot, patient avatar, patient simulation, clinical simulation, virtual clinical encounter.
- **Artificial intelligence:** artificial intelligence, machine learning, natural language processing, chatbot, conversational agent, dialogue system, large language model, LLM, generative AI, ChatGPT, GPT, Claude, Gemini, Llama, Mistral, Qwen, DeepSeek, Med-PaLM.
- **Educational or clinical context:** medical education, clinical education, health professions education, nursing education, medical training, clinical training, communication skills, diagnostic reasoning, clinical reasoning, history taking, patient interview, empathy, feedback, assessment, healthcare, medicine, biomedical.

Database-specific query syntax is generated automatically by the search script.

### 2. Screening

Place the consolidated search records in the screening output directory as:

```text
screening_results.jsonl
screening_results.csv
```

Run the screening preparation scripts in this order:

```bash
python screen/remove_preprints.py
python screen/deduplicate_titles.py
```

This creates the primary screening input:

```text
screening_results_no_preprints_title_dedup.jsonl
```

To start the inclusion-screening application, place `app.py`, `index.html`, and the screening JSONL file in the same directory, then run:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The screening criteria are:

1. The study uses AI, generative AI, or language models to simulate or support patient interaction.
2. The study involves a simulated, virtual, standardized, synthetic, chatbot, avatar, or related patient system.
3. The study addresses clinical, healthcare, biomedical, or health professions education.
4. The study reports original empirical research, development, evaluation, or implementation.
5. The report is written in English.

After screening is complete, `combining_results.py` combines reviewer-specific JSONL files into a single consolidated file. Update its base directory and reviewer-group names before running.

### 3. Meta-analysis

The `meta_analysis/` folder contains the scripts and input tables used to:

- derive or convert standardized educational effect sizes;
- apply small-sample correction to obtain Hedges' `g`;
- pool sufficiently comparable outcome domains using restricted maximum-likelihood random-effects models;
- calculate modified Hartung-Knapp confidence intervals;
- report heterogeneity and approximate prediction intervals;
- run comparative-only, objective-outcome, direct-derivation, historical-control, and leave-one-out sensitivity analyses;
- generate the forest plot and associated audit tables.

Positive effect sizes indicate better educational performance associated with exposure to, or improvement following, the generative AI-powered simulated-patient intervention.

### 4. Figures

Run the scripts in `figure/` after the combined extraction JSONL files have been generated. The figure scripts cover publication growth, geographical distribution, learner characteristics, specialties, educational activities, competency mapping, evaluation design, measurement methods, educational effects, and safety or governance themes.

## Main Python dependencies

```bash
pip install pandas numpy requests feedparser biopython rapidfuzz \
    fastapi uvicorn pydantic matplotlib plotly seaborn \
    geopandas shapely countryinfo
```

Springer Nature and Web of Science searches may additionally require their official Python clients and valid API credentials.

## Reproducibility notes

- JSONL files contain one JSON object per line.
- Original search and screening files should be retained unchanged.
- Deduplication, exclusions, meta-analysis derivations, and figure generation should produce audit outputs whenever available.
- Some scripts use local fallback paths for testing. Verify all input and output paths before a full run.
- Search results may differ slightly across reruns because bibliographic databases are updated over time.

## Citation

When using this code, please cite the associated review manuscript and its supplementary information.

