---
name: phase-check
description: Checks whether a phase or day of the QueryCompass plan is finished. Use when the user asks if a phase is done, what is left, or what to do next.
---

The user names a week and day range, for example "Week 2 days 8-9". If they name nothing, find the earliest row that is not done.

1. Read docs/project_plan.md and find the matching row of the timeline table.
2. Quote its "Done when" text.
3. Check the repository and database for real evidence: files, tests, rows in tables. Run uv run pytest and any read-only SQL needed.
4. Answer with: Done or Not done, the evidence you found, what is missing as a short checklist, and the next prompt the user should give you.

Never mark something done without evidence you have seen in this session.
