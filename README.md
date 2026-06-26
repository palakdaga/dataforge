# Multi-Agent Data Cleaning System

An intelligent, scalable, and self-healing data cleaning pipeline built with **Python**, **LangGraph**, and **LangChain**. It automatically detects, analyzes, and cleans **any CSV dataset** with minimal human intervention.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     LangGraph Orchestration                     │
│                                                                 │
│  ┌──────────┐  ┌────────┐  ┌─────────┐  ┌───────────────────┐  │
│  │ Ingestion├──┤ Schema ├──┤ Quality ├──┤    Router         │  │
│  │  Agent   │  │  Agent │  │  Agent  │  │ (conditional)     │  │
│  └──────────┘  └────────┘  └─────────┘  └──┬──────────┬─────┘  │
│                                             │          │        │
│                                      ┌──────▼──┐ ┌────▼─────┐  │
│                                      │Standard │ │ Advanced │  │
│                                      │Cleaning │ │ Cleaning │  │
│                                      └────┬────┘ └────┬─────┘  │
│                                           └─────┬─────┘        │
│                                           ┌─────▼─────┐        │
│                                           │ Validation │        │
│                                           └─────┬─────┘        │
│                                                 │               │
│                              ┌──────────────────┼───────────┐   │
│                              │  Self-Healing    │           │   │
│                              │  (retry loop)    ▼           │   │
│                              │         ┌─────────────┐      │   │
│                              │         │ Alternative │      │   │
│                              │         │  Cleaning   │──────┘   │
│                              │         └─────────────┘          │
│                              └──────────────────────────────┐   │
│                                                    ┌────────▼┐  │
│                                                    │Reporting│  │
│                                                    │  Agent  │  │
│                                                    └─────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Features

- **6 specialized agents** — Ingestion, Schema Detection, Data Quality, Cleaning, Validation, Reporting
- **Dataset-agnostic** — works on any CSV file, not tied to a specific schema
- **LangGraph orchestration** — stateful workflow with conditional routing & self-healing
- **LLM-powered decisions** — Groq LLM for intelligent imputation strategy & anomaly analysis
- **Rule-based fallback** — works without API key using statistical heuristics
- **Self-healing** — if validation fails, retries with alternative cleaning strategy
- **Scalable** — handles large files via chunked reading & random sampling

## Quick Start

### 1. Install Dependencies

```bash
cd cleaner
pip install -r requirements.txt
```

### 2. Set Up API Key (Optional)

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Without it, the pipeline uses rule-based fallback mode
```

### 3. Run on Any CSV

```bash
# Your own dataset
python main.py --input path/to/your_data.csv

# With custom sample size
python main.py --input large_data.csv --sample 100000

# NYC Taxi test dataset (downloads automatically)
python main.py
```

### 4. Run Tests

```bash
pytest tests/ -v
```

## Output

| File | Location | Description |
|------|----------|-------------|
| Cleaned CSV | `data/processed/<name>_cleaned.csv` | Dataset with issues fixed |
| Quality Report | `reports/<name>_report.json` | Before/after metrics, actions taken |
| Pipeline Log | `logs/pipeline_YYYY-MM-DD.log` | Detailed execution log |

### Sample Report Output

```json
{
  "file": "data.csv",
  "before": {"rows": 200000, "missing_ratio": 0.18, "duplicates": 342},
  "after": {"rows": 198450, "missing_ratio": 0.0, "duplicates": 0},
  "cleaning_strategy": "advanced",
  "validation_passed": true,
  "actions_taken": [
    "Removed 342 duplicate rows",
    "Imputed 'col_a' with median (12.5)",
    "Clipped 1205 outliers in 'col_x'"
  ]
}
```

## Project Structure

```
cleaner/
├── main.py                    # CLI entry point
├── setup_data.py              # NYC Taxi test dataset download
├── requirements.txt
├── .env.example
│
├── src/
│   ├── config.py              # All thresholds & settings
│   ├── state.py               # LangGraph state schema
│   ├── graph.py               # LangGraph workflow wiring
│   ├── agents/
│   │   ├── base.py            # BaseAgent ABC
│   │   ├── ingestion.py       # CSV loading & validation
│   │   ├── schema_detection.py # Auto type classification
│   │   ├── data_quality.py    # Statistical quality assessment
│   │   ├── cleaning.py        # 3 cleaning strategies
│   │   ├── validation.py      # Quality gates
│   │   └── reporting.py       # Output generation
│   ├── llm/
│   │   ├── engine.py          # LLM engine with fallback
│   │   └── prompts.py         # Modular prompt templates
│   └── utils/
│       ├── chunking.py        # Memory-efficient CSV reader
│       └── logging_config.py  # Structured logging setup
│
├── tests/                     # Unit + integration tests
├── data/raw/                  # Input datasets
├── data/processed/            # Cleaned outputs
├── reports/                   # JSON quality reports
└── logs/                      # Pipeline execution logs
```

## Design Decisions

### Why Dataset-Agnostic?
All agents use **auto-detection** and **statistical methods** — no hardcoded column names. The Schema Detection Agent classifies columns by analyzing dtypes, value distributions, name patterns, and cardinality ratios.

### Why Self-Healing?
Real-world data is unpredictable. If the standard cleaning strategy fails validation, the pipeline automatically retries with an alternative strategy (e.g., mean↔median, clip↔drop outliers) up to 2 times.

### Why LLM + Fallback?
The LLM provides contextual, intelligent decisions (e.g., choosing imputation strategy based on column statistics). But LLM availability shouldn't break the pipeline — the rule-based fallback ensures it always works.

## Tech Stack

- **Python 3.12** — core language
- **LangGraph** — stateful workflow orchestration
- **LangChain + Groq** — LLM integration
- **Pandas / NumPy / SciPy** — data processing
- **pytest** — testing framework
