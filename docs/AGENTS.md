Before coding, update docs/SPEC.md: replace section 9 with the agent rules below, adjust every other place that describes the assistant, and include the changes from my earlier prompts. Add to AGENTS.md: "The user's latest prompt wins over docs/SPEC.md. Update the spec whenever a prompt changes it." Commit this separately, then start the task.

## 13. Working rules for you
- Work on my current branch. Small commits per phase with clear messages. Never commit to `main`, never commit secrets or private data.
- Before you say something works: run `pytest`, start the app, walk through the affected pages with the demo dataset, and show screenshots or describe exactly what you saw.
- Keep the UI logic in `app_pages/` and all the analytics in `src/` (pure functions that can be tested without Streamlit).
- If the spec is ambiguous or conflicts with existing code, ask; don't guess. If you deviate from the spec, say so and say why.
- After each phase, give me: what you built, the files changed, the test results, known issues, and what's next.
- Explain the ML decisions in plain words. I must be able to defend every choice in a Q&A.
