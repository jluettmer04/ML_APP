# FinSight skeleton and Upload review

Scope: the user's task takes precedence over the full specification. The repository audit found only README.md, .gitignore and docs/SPEC.md. There was no prototype, model code or existing test suite to reuse. The updated specification was read completely and retained unchanged. This implementation covers Home, navigation, all page shells, shared state and the completed Upload page.

## Five biggest design problems, corrected

| Initial problem | Applied fix |
|---|---|
| Streamlit's header hid the page's step label | Shared top spacing clears the header and shows the step number on every page |
| Four columns at 800 px caused broken words and truncated KPI values | Home cards and KPI cards wrap into two columns at narrow widths; native table scrolling handles wide files |
| Home's primary action appeared after too much explanatory content | Entry actions sit directly below the pitch, with a shorter introduction |
| Loaded Upload required scrolling through preview and type tables before confirmation | Preview, editable types and data notes use tabs; long privacy details sit in File settings; the shared decision box is shorter |
| Locked links looked available and panels lacked emphasis | Locked sidebar links are disabled; direct routes show a guarded recovery screen; white state cards and a teal insight edge establish clearer hierarchy |

## Screenshots

All captures come from the running Python 3.11 Streamlit app using generated data. Widths are exact CSS pixels at device scale 1. Home, empty, error and locked captures are 1,100 px tall; loaded Upload captures are 2,000 px tall to show the confirmation area. Loaded final captures show the review checkbox checked and the confirmation button enabled. The data table contains the first twenty records and scrolls within its panel.

| State | Before 1440 px | After 1440 px | Before 800 px | After 800 px |
|---|---|---|---|---|
| Home | [Before](screenshots/before/home-1440.png) | [After](screenshots/after/home-1440.png) | [Before](screenshots/before/home-800.png) | [After](screenshots/after/home-800.png) |
| Upload empty | [Before](screenshots/before/upload-empty-1440.png) | [After](screenshots/after/upload-empty-1440.png) | [Before](screenshots/before/upload-empty-800.png) | [After](screenshots/after/upload-empty-800.png) |
| Upload with data | [Before](screenshots/before/upload-data-1440.png) | [After](screenshots/after/upload-data-1440.png) | [Before](screenshots/before/upload-data-800.png) | [After](screenshots/after/upload-data-800.png) |
| Upload broken file | [Before](screenshots/before/upload-broken-1440.png) | [After](screenshots/after/upload-broken-1440.png) | [Before](screenshots/before/upload-broken-800.png) | [After](screenshots/after/upload-broken-800.png) |
| Locked Train & tune | [Before](screenshots/before/locked-1440.png) | [After](screenshots/after/locked-1440.png) | [Before](screenshots/before/locked-800.png) | [After](screenshots/after/locked-800.png) |

The [visual gallery](design-review.html) displays all captures side by side.

## Verification

- `pytest -q`: 36 tests passed on Python 3.11, including regional CSVs, Excel selection, errors, unknown column names, leading zeros, missing-value overrides, type validation, route guards, confirmation, invalidation and persistence after navigation.
- `scripts/browser_check.py`: real file-input and navigation checks with three independent generated schemas, including semicolon/UTF-16/decimal-comma data and a multi-sheet XLSX, plus a malformed-file recovery path.
- `scripts/visual_check.py`: five states at each requested width, with horizontal-overflow and uncaught-app-error checks. Loading uses a native spinner; confirmation uses a toast and persistent success message.

## Deliberate limits

Inspect through Report are placeholders. Their completion buttons stay disabled, so none can falsely unlock its successor. The full conversational assistant, ML work, real course datasets and deployment are future work. The demo opens Upload for explicit confirmation rather than bypassing it. Home's entry actions sit near the top for discoverability. Dark mode is omitted from this scoped release. Upload safety limits and server-side processing are disclosed in the interface and README.

Next build after approval: Inspect. No analysis numbers or model results are claimed in this release.
