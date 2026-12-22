# datasheet-to-sim (`d2s`)

[![CI](https://github.com/ArcPredator/datasheet-to-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/ArcPredator/datasheet-to-sim/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Verifiable PDF Datasheet-to-Simulation Engineering Pipeline**

Converts technical component datasheets (PDF) into strictly typed, unit-normalized, **physically audited** executable simulations (`SciPy` state-space ODE + optional `MATLAB (.m)` Control System Toolbox export) and reproducible `Typst` engineering verification reports with SHA-256 provenance.

> Designed around deterministic engineering verification instead of blind LLM trust — inspired by industrial auditability patterns (SHA-256 provenance, case-sensitive SI normalization, and physics cross-checks).

## Report & Verification Preview

<table>
  <tr>
    <td align="center"><b>Real maxon RE 35 [273755] — 10-Point Physics &amp; Thermal Audit</b><br/><img src="docs/images/maxon_re35_p1.png" width="420" alt="maxon RE 35 Physics Audit Page 1"/></td>
    <td align="center"><b>Coupled SciPy Simulation &amp; Speed-Torque Curve</b><br/><img src="docs/images/maxon_re35_p2.png" width="420" alt="maxon RE 35 Simulation Page 2"/></td>
  </tr>
</table>

<details>
<summary>More previews: 2nd-Order RLC EMI Filter (Step Response & Bode Diagram)</summary>
<p align="center">
  <img src="docs/images/rlc_filter_p2.png" width="520" alt="RLC Filter Step and Bode Plot"/>
</p>
</details>

---

## Why This Exists

Extracting parameters from engineering PDFs with an LLM alone is dangerous: a single misread decimal (`3.25 mNm/A` instead of `32.5 mNm/A`) or unit confusion (`rpm/V` vs. `V·s/rad`, `g·cm²` vs. `kg·m²`) silently corrupts downstream control models.

**`datasheet-to-sim` enforces hard deterministic gates before any simulation executes:**

```mermaid
flowchart LR
    A["Datasheet PDF"] --> B["Ingestion & SHA-256\n(pdfplumber / Docling)"]
    B --> C["Hybrid Extraction\n(Deterministic / Gemini / OpenAI / Ollama)"]
    C --> D["Strict Schema & Units\n(Pydantic + Pint -> SI)"]
    D --> E["Deterministic Physics Audit\n(Up to 10 DC / 7 RLC Checks: PASS/WARN/FAIL)"]
    E -- "PASS / WARN" --> F["SciPy ODE Simulation\n(+ Plots, CSV, MATLAB .m)"]
    E -- "FAIL (--strict)" --> G["Hard Reject (Exit 2)\nSimulation Blocked"]
    F --> H["Typst PDF Engineering Report\n(SHA-256 + Audit + Plots)"]
    G --> H
```

---

## Core Capabilities (v0.2 — DC Motor + RLC Filter Plugins & Multi-Variant Catalog PDFs)

- **Auditable PDF Ingestion:** Streaming SHA-256 digest + page-indexed text & tables via lightweight `pdfplumber` (default) or optional **IBM Docling** (`pip install -e ".[docling]"`).
- **Real-World Multi-Variant Catalog Support (`--variant`):** Extracts specific winding columns directly from unmodified industrial multi-column PDFs (e.g. **FAULHABER `2342 ... CR`** with European decimal commas & thin-space thousands separators, and **maxon `RE 35`** 15-column catalog tables) by variant code, order number, or nominal voltage.
- **Hybrid, Provider-Agnostic Extraction:**
  - `deterministic` — zero-API-key offline table/text extractor with verbatim `source_page` & `source_quote` provenance.
  - `gemini` | `openai` | `ollama` — pluggable structured-output LLM extractors (`x-goog-api-key` header for Gemini) with automatic repair retries across Pydantic schema, Pint unit, and physics-audit errors.
- **Strict Case-Sensitive Engineering Unit Engine (`Pint`):** Normalizes real-world datasheet units (`mNm/A`, `rpm/V`, `min⁻¹/V`, `V/krpm`, `g·cm²`, `gcm2`, `mH`, `µH`, `µF`, `nF`, `mΩ`/`Ω`/`kΩ`/`MΩ`, `°C`/`K`/`°F`, `ms`, `rpm/mNm`, `Hz`, `kHz`, `MHz`) while strictly preserving SI prefix case (`MΩ` ≠ `mΩ`, `Nm` ≠ `nm`, `°C` ≠ `C`) and failing hard on dimensional mismatches.
- **Two Built-In Physical Component Plugins (`ComponentRegistry`):**
  1. **`dc_motor` (Permanent-Magnet Brushed DC Motor):**
     - **Up to 10-Point Physics Audit:** Core positivity guard (short-circuits safely on `<= 0`), $k_t = k_e$ energy conservation, stall current $U_N/R$, stall torque, $\tau_m = RJ/(k_t k_e)$, no-load speed, speed/torque gradient, nominal current balance, peak efficiency, and hot-resistance electro-thermal steady-state check $R(T)$ vs. $T_{\max}$.
     - **Simulation:** Dual-timescale stiff-safe `SciPy Radau` coupled state-space ODE (resolves fast electrical inrush peaks even for $\tau_m / \tau_e \gg 100$ plus load disturbance) + speed-torque/efficiency/power curves + optional MATLAB state-space `.m` export.
  2. **`rlc_circuit` (Series RLC Filter / Resonant Power Stage):**
     - **7-Point Physics Audit:** Positivity guard, natural frequency $f_0 = 1/(2\pi\sqrt{LC})$, characteristic impedance $Z_0 = \sqrt{L/C}$, damping ratio $\zeta$, quality factor $Q = 1/(2\zeta)$, series-resonant bandpass bandwidth $\Delta f_{\text{res}} = R/(2\pi L) = f_0/Q$, and analytical step overshoot $M_p$.
     - **Simulation:** Transient step response ($v_C(t), i_L(t)$ with ±2% settling band) + **frequency-domain Bode diagram** with exact low-pass $-3\,\text{dB}$ cutoff $f_{-3\text{dB}}$ + optional MATLAB `tf()` / `bode()` `.m` export.
- **Reproducible Typst Engineering Report:** Compiles a crisp 2-page PDF (`report.pdf`) with traffic-light audit badge, SHA-256 provenance, parameter table, physics checks, dynamic KPIs, and embedded plots.

---

## Quickstart

### 1. Install
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

*(Requires [Typst](https://typst.app/) on `PATH` for PDF report compilation; pass `--no-report` to skip PDF compilation.)*

### 2. Run on Built-In Fixtures & Optional Real Manufacturer Catalog PDFs (Zero API Key)
```bash
# Built-in self-authored fixtures (included directly in repository)
d2s run samples/dc3590_24v_datasheet.pdf --extractor deterministic --export-matlab
d2s run samples/rlc_emi_filter_datasheet.pdf --model rlc_circuit --extractor deterministic --export-matlab

# Optional: download unmodified public manufacturer catalog PDFs locally (not redistributed in Git)
python scripts/fetch_real_samples.py
d2s run samples/real/faulhaber_2342_cr.pdf --variant "024 CR" --extractor deterministic --export-matlab
d2s run samples/real/maxon_re35.pdf --variant 273755 --extractor deterministic --export-matlab --out out/maxon_re35_273755
```
Outputs to `out/<name>/`:
- `report.pdf` + `report.typ` — 2-page Engineering Verification & Simulation Report
- `audit_report.json`, `extracted_spec.json`, `simulation_kpis.json`
- High-DPI simulation plots (transient step response, torque-speed curve or Bode diagram) & CSV time series
- Runnable MATLAB verification script (`simulate_dc_motor.m` / `simulate_rlc_circuit.m`)

### 3. Test Deterministic Fault Rejection (`--strict` CI/CD Safety Gate)
```bash
# 10x decimal error on DC motor torque constant
d2s run samples/faulty_dc_motor_datasheet.pdf --extractor deterministic --strict

# 1000x capacitance prefix trap (47 nF instead of 47 uF) on RLC filter
d2s run samples/faulty_rlc_filter_datasheet.pdf --model rlc_circuit --extractor deterministic --strict
```
Both intentionally corrupted datasheets are immediately rejected with `FAIL`, simulation is safely blocked, a rejection PDF report is generated, and the CLI exits with status code `2`.

### 4. Use an LLM Extractor for Arbitrary Real-World Manufacturer PDFs
Copy `.env.example` to `.env` and configure your preferred provider (never commit `.env`):
```bash
# Google Gemini API
d2s run path/to/motor_datasheet.pdf --extractor gemini --llm-model gemini-2.5-flash

# Local Ollama (100% On-Premise)
d2s run path/to/motor_datasheet.pdf --extractor ollama --llm-model qwen2.5:7b

# OpenAI / OpenAI-compatible
d2s run path/to/motor_datasheet.pdf --extractor openai --llm-model gpt-4.1-mini
```

### 5. Inspect Registered Models & Run Test Suite
```bash
d2s models
pytest -v
ruff check src tests
```

---

## Project Structure

```text
src/datasheet_to_sim/
├── core/         # Pydantic types, Pint unit normalization, ComponentRegistry
├── ingestion/    # SHA-256 hashing, pdfplumber parser, optional IBM Docling adapter
├── extraction/   # Deterministic table extractor + pluggable LLM extractors w/ retry
├── models/       # DC-motor (10-point audit) & RLC-filter (7-point audit) plugins, SciPy ODE/Bode, MATLAB export
├── reporting/    # Typst report renderer & PDF compiler
├── pipeline.py   # End-to-end programmatic orchestration API
└── cli.py        # Typer + Rich CLI (`d2s run | audit | models | version`)
samples/          # Realistic Typst-built verified & intentionally faulty datasheet PDFs
tests/            # Pytest suite (units, ingestion, PASS/WARN/FAIL audits, ODE accuracy, LLM retry, E2E)
```

---

## License

MIT
