# Inspect and Explore phase

The previous A–C correction was verified before implementation: commit `4e4321b`, clean working tree, and all 59 existing tests passing. Work stayed on `jl/finsight-upload`.

References were read in place: SPEC sections 02/03 and notebook sections 2/3. No notebook or course data was copied into the repository. The user's instructions override the score and automatic-outcome suggestions in the spec: no quality score is shown, and no outcome is guessed.

## Delivered

- Inspect lists actual ID-like, constant, >40%-empty, duplicate-row and numeric-text issues in severity order. Each has a finding, one-sentence consequence, recommendation and explicit keep/exclude or keep/remove choice. All choices persist in WorkflowState. Nothing is imputed. Original raw/typed upload tables remain intact; confirmation makes a separate reviewed analysis view. Duplicate identity is checked across original columns before exclusions.
- Explore starts with 3–4 calculated observations. It includes numeric histograms, category bars, numeric/date scatter plots, category/numeric box summaries and category/category row-share heatmaps. Outcome selection starts empty, accepts any retained column, and supports comparing it with another column. Numeric outcomes remain continuous rather than inventing groups.
- Correlations use pairwise populated values with at least three pairs, display at most 15 varying numeric columns ranked by their strongest absolute association, and flag all numeric pairs with |r| > 0.8. The text explains coefficient instability in regression and avoids causal claims.
- Scatter plots cap at 5,000 reproducibly sampled populated pairs and disclose this. Categorical displays disclose their 20-largest-group limit. Summary statistics and findings use the full reviewed data.
- Both pages reuse src/ui.py, native controls, the Upload palette and guarded navigation. Actual edits invalidate downstream completion; navigation restores durable decisions and chart selections. Continuing from Explore opens the existing Define problem placeholder.

## Validation

`pytest -q`: **73 passed**, including pure-function and live AppTest coverage for category-only, number-only, 60-column, 45,000-row, and combined 45,000-row × 60-column tables. The complete run took about 33 seconds locally. Tests also cover gating, preserved source values, duplicate identity after exclusions, chart selection, strong correlations and the scatter cap.

`python scripts/data_pages_check.py`: browser walkthrough from Home → Upload → Inspect → Explore; all Explore panels visited, outcome initially unselected, and progression to Define problem checked. No uncaught app errors. Captures are exactly 1440×900:

- [Inspect](screenshots/data-pages/inspect-1440x900.png)
- [Explore](screenshots/data-pages/explore-1440x900.png)

The prior Upload browser check is retained, with its destination title updated for the implemented Inspect page.

## REQUIREMENTS.md phase-end check

Practitioner language, data exploration, source-backed explanations, durable decisions, README and testing instructions are supported by this phase. No ML training, performance estimates, deployed link or real-data demo is claimed. Models/tuning, final evaluation, business decisions, prediction, reporting, the optional AI assistant and deployment remain future phases. The full submission requirements are therefore still pending; this phase completes the requested Inspect/Explore scope only.

Initial exploration is explicitly labeled descriptive and occurs before the future split. Once a split exists, held-out data must not be used for iterative exploration or model selection. No missing values are filled here.
