# Agent and Define problem phase review

## Previous phase check

Stayed on `jl/finsight-upload`. Inspect and Explore were already committed in `13742ce519e5588765b8065d4da1614f1ddfc308`, with a clean tree and all 73 baseline tests passing before this phase. Their browser walkthrough was repeated after the agent integration and passed. No later analysis pages were built.

## Requirements checks at phase boundaries

- Baseline: checked `docs/REQUIREMENTS.md` against SPEC and the explicit task. The requirements favor practitioner guidance, correct analytical decisions, an embedded assistant, and clear README instructions. The current task replaces the explanatory-only assistant in SPEC section 9.
- Agent core: Python owns calculations and validation; read tools are automatic within a user-triggered request, while analysis changes require explicit acceptance and final page confirmation. There is no preprocessing or modeling in this phase. Dataset metadata is untrusted; rows, identifiers and actual category labels are not supplied to OpenAI.
- Define and UI: the analyst describes the decision, reviews an editable task/target/event/leakage proposal and confirms it. Offline and service-failure paths preserve the same manual workflow. Durable state survives navigation; real upstream changes invalidate downstream artifacts.
- Proof and handoff: all tests and browser walkthroughs pass. README documents optional credentials, runtime limits, privacy, architecture, manual SQL and reproduction. Deployment, training, tuning and a real financial use case remain future work required for final course submission; this phase does not claim they are finished.

## Real API checks

Generated 120-row fixtures have unusual, dynamically inferred names. These are actual validated OpenAI Responses API proposals, not hand-authored recommendations. The saved summaries and complete aggregate evidence are in `agent_live_results.json` and `agent_live_evidence.json`. The anonymous event token is resolved locally to the real label for confirmation.

| Generated case | Agent proposal | Target | Event to catch | Possible leakage |
| --- | --- | --- | --- | --- |
| Yes/no outcome | Classification | `next-cycle ⚑` | `Yes` (less common group) | None proposed |
| Numeric outcome | Regression | `settlement € / future` | Not applicable | None proposed |
| No outcome | Clustering | None | Not applicable | None proposed |

The model explained that the yes/no distribution supports classification, that the numerical target supports regression but measured associations are weak, and that a stated similarity-grouping goal without an outcome supports clustering. Those are analyst-review proposals, not performance claims. Each passed Python's task/target/event/input checks.

Live runs exposed unsupported numerical wording and a clustering proposal using the wrong action. Those drafts were blocked. Verification now gives precise correction feedback within a bounded loop, accepts references to qualitative tool evidence, treats column names case-insensitively when checking numerical prose, and requires a Define task to be a problem proposal. No rejected draft was accepted into the workflow. Service responses can still fail validation; manual controls remain available.

## Verification

`pytest -q`: **100 passed**. Coverage includes mocked Responses tool calling, calculation references, privacy of tool payloads, missing key and service errors, call budgets, cached answers, explicit acceptance, invalidation and navigation, manual offline Define, manual SQL without OpenAI, SQL result locality, unsafe-query rejection, row limits and a forced deadline. Existing unfamiliar-schema and large-data tests remain passing.

`scripts/data_pages_check.py`: Upload → Inspect → all Explore tabs → Define passed against the production entry point.

`scripts/agent_browser_check.py`: all three saved real proposals accepted, reviewed in editable controls and confirmed through to the existing Prepare placeholder. The separate proof harness replays the saved live responses; rendering screenshots does not initiate more paid API calls. Screenshots are 1440×900, including the top proposal and the final controls for each case.

## Screenshots

### Classification

![Classification proposal](screenshots/agent/case-1-1440x900.png)
![Classification confirmation controls](screenshots/agent/case-1-controls-1440x900.png)

### Regression

![Regression proposal](screenshots/agent/case-2-1440x900.png)
![Regression confirmation controls](screenshots/agent/case-2-controls-1440x900.png)

### Clustering

![Clustering proposal](screenshots/agent/case-3-1440x900.png)
![Clustering confirmation controls](screenshots/agent/case-3-controls-1440x900.png)
