# Upload correction phase

Scope: fix A1–A5, simplify Upload, and update Home and the shared theme. No Inspect logic or new workflow page was added. `docs/REQUIREMENTS.md` was read from main and copied unchanged to this branch (blob `1f5dbb5469bcf4e605ad0f0ad5bea552ff69a656`).

## Regression-first evidence

Before changing production code, `pytest tests/test_upload_regressions.py -q` produced **17 failures** covering all five reported bugs. The four settings/navigation cases reproduced loss of confirmation. The remaining failures demonstrated rejected common files, unrecognized empty markers and formats, guessed dates, and the missing typed table. Two additional date edge cases were also observed failing before their fixes: equal month/day ambiguity, and an invalid-date preview losing the original value.

After the fixes, `pytest -q` passed **59 tests** on Python 3.11.

## Acceptance checks

| Request | Result and evidence |
|---|---|
| A1: confirmed state survives navigation | Settings, draft types and date choices live in WorkflowState. Widgets restore from it. Four settings variants, explicit date order and a nonfirst worksheet survive navigation in AppTest. Real browser: upload → change the missing-value setting → confirm → Home → Upload, repeated twice, with progress, values and setting retained. |
| A1: only real changes invalidate; sidebar updates immediately | State setters compare old/new values. Rendering and restoring widgets never invalidate. The sidebar renders from the latest state after the page. No-op and actual-change tests plus a browser check cover this. The same rule is recorded for all later pages in AGENTS.md. |
| A2: repair ordinary files | Blank and duplicate headers get unique names without collisions; empty trailing separators are removed. Notes describe every repair. Tests cover CSV and Excel and preserve populated cells. |
| A3: additional empty markers | NaN, nan, None, ?, - and #N/A are empty by default, with an editable list. |
| A4: numbers and dates | Currency signs, percentages, grouping marks and regional date styles are recognized before Identifier inference. Ambiguous dates block confirmation until the analyst chooses an order. |
| A5: typed data | Confirmation keeps raw_df and separately builds typed_df. Future analysis accesses wf.analysis_df. The native preview displays numbers as numbers, aligned right. Invalid previews retain original values and confirmation stays blocked. |
| B: compact Upload | Loaded state has one file bar with Replace file and a single primary action. No uploader, tabs or checkbox remain in that state. One click confirms and opens the existing Inspect placeholder. Empty state has no disabled primary action. Advanced controls use plain-language labels. |
| C: visual design | Navy sidebar, all menu items and footer visible at 900 px height. Home has one sentence, two actions, three question cards and four workflow cards. No decision-result boxes remain on Home or Upload. |

## Browser and screenshot proof

`python scripts/browser_check.py` checks the exact A1 round trip, immediate sidebar reset after a real edit, replacement with a repaired regional file, malformed-row blocking, recovery with Excel, and the ambiguous-date prompt blocking confirmation. Explicit date-order selection and nonfirst-worksheet persistence are covered by AppTest. The browser proof uses the missing-value text setting for A1 to avoid flaky automation of the native dropdown popup.

`python scripts/visual_check.py` captures the following at exactly **1440×900**, checks for horizontal overflow and app errors, and checks that the file bar, KPIs and initial preview rows are in the viewport. The captures wait for the native table to finish drawing.

- [Home](screenshots/upload-fixes/home-1440x900.png)
- [Upload empty](screenshots/upload-fixes/upload-empty-1440x900.png)
- [Upload with data](screenshots/upload-fixes/upload-data-1440x900.png)
- [A1: confirmed upload after returning from Home](screenshots/upload-fixes/a1-return-1440x900.png)

## REQUIREMENTS.md phase-end check

| Higher-priority requirement | This phase's status |
|---|---|
| Finance toolbox for practitioners without deep ML knowledge | Supported: plain wording, semantic file reading, analyst correction and a simpler first screen. |
| Correct analytical decisions and workflow | Supported within scope: typed input is validated, ambiguous dates are explicit, navigation preserves work, and actual changes invalidate downstream artifacts. No new ML results are claimed. |
| Exploration, meaningful models/tuning, interpretation and decisions | Still pending in the existing guarded page shells; this correction phase intentionally adds none of these modules. |
| Real-data use case and demonstrated ML understanding | Still pending for later phases. Current proof uses generated data and does not present it as course or real customer data. |
| Clear README, example data and brief testing instructions | Updated for the current one-click Upload flow, formats, state behavior and reproducible checks. |
| Deployed link, access from other computers and continued availability through grading | Pending, outside this phase. This phase was run and inspected locally. |

There is no conflict between these requirements and the requested correction scope. The full project is not yet submission-ready. Stop after this commit; Inspect remains the next build only after approval.
