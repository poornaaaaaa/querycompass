# QueryCompass dashboard: design brief

Status: approved with the decisions in section 9, then built. Section 10 lists where the build differs from this brief. Entry point: `src/querycompass/ui/app.py` (Streamlit).

Sources: `CLAUDE.md`, `docs/project_plan.md`, `docs/er_diagram.md`, `db/migrations/001` to `009`, and the Streamlit documentation at docs.streamlit.io (pages showed v1.68.0). context7 was not available in the session, so the official docs pages were read instead. The docs do not document `data-testid` names; those come from experience and must be tested.

## 1. Three gaps between the spec and the database

1. **p95 latency does not exist.** `qc.snapshot` stores only `calls` and `total_exec_time_ms`. Proposal: drop the p95 column; show mean latency (total / calls), calls, total time and share of total. Alternative: a migration plus a collector change to store percentiles.
2. **"Held back" and "Regressed" are not stored.** `qc.recommendation.status` is only `proposed`, `verified` or `rejected`. Proposed derivation, checked against the real rows of the first verifier run (it matched `verifier_verdicts.csv` exactly):

   | Chip | Rule | Rows in the first run |
   |---|---|---|
   | Passed | `method = 'learned_verified'` and `status = 'verified'` | 6 |
   | Held back | `learned_verified`, `rejected`, `verified_speedup IS NULL` (never reached the clone) | 17 |
   | Regressed | `learned_verified`, `rejected`, `verified_speedup IS NOT NULL` | 3 |

   Predicted speedup is `score` and confidence is `confidence`, both taken from the same candidate's `learned` row.
3. **The confidence threshold is not stored.** Proposal: import the verifier's default (0.80) and label it "verifier default". If the verifier is run with another threshold the line would be wrong. Clean fix: a small migration that stores the run settings (only if wanted).

## 2. Direction

A drafting-table instrument panel. The memorable element is one shared device, the **rule**: a thin horizontal line whose length means "share of a whole". It appears as the share-of-time bar, the cost bar on every plan node, and the confidence gate scale. The accent colour means one thing everywhere: "this changed or passed". Everything else stays neutral.

## 3. Tokens (all in `ui/theme.py`)

| Token | Value |
|---|---|
| canvas | `#F5F6F7` |
| surface | `#FFFFFF` |
| ink | `#171A1F` |
| ink-2 | `#505762` |
| rule | `#DADEE3` |
| accent (deep teal) | `#0F766E` |
| warning (muted ochre) | `#8F5F00` |

- Contrast ratios (WCAG AA) are computed with a script at build time, not assumed.
- "Held back" uses neutral grey, so the colour budget stays at one accent and one warning.
- Chips differ by shape as well as colour: filled dot (Passed), hollow dot (Held back), diamond (Regressed).

**Type.** Instrument Sans for interface text; Spline Sans Mono only for numbers, SQL and identifiers (never for labels). Scale: 12, 13, 14, 16, 20 px. Weights: sans 400, 500, 600; mono 400, 500.

**Spacing and shape.** 8 px grid: 4, 8, 16, 24, 32, 48. Radius 4 px on chips and inputs, none on tables. 1 px borders, no shadows, no gradients, no emojis, no icon packs, no illustrations. Left-aligned text.

## 4. Shell

- `st.navigation(position="top")`, no sidebar, so 1280 px keeps its width.
- Slim header: product name on the left; workload selector and data-freshness timestamp on the right. The selector lives in `app.py` so all pages share one choice.
- Streamlit chrome hidden with `[client] toolbarMode = "minimal"` first, then a little CSS in `theme.py` (under 150 lines).

## 5. Pages

```
Workload      [4-cell KPI strip, one ruled bar]
              table: fingerprint | SQL | calls | mean ms | share bar     (sorted by total time)
              ── selected query: formatted SQL | latest plan summary ──

Plan diff     CREATE INDEX ...   size MB | est. cost a to b | measured ms a to b
              Before                         After
              Seq Scan  orders  rows cost    Index Scan orders  rows cost   (changed = accent)
                 cost bar scaled to root        cost bar

Predicted vs  rows: predicted | verified | confidence | chip
verified      gate scale 0..1 with the threshold line, each recommendation placed on it
              scatter, log axes, y = x line, worst miss labelled
```

- **Workload.** Data from `qc.query` and `qc.snapshot` (latest snapshot per query). The detail panel sits inline under the table (not a dialog) so rows can be compared; it shows formatted SQL and the latest baseline plan summary from `qc.plan_capture`.
- **Plan diff.** Recommendation picked from `qc.recommendation`; query picked from the experiments of that candidate (default: largest measured gain). Before = baseline plan; After = the built plan if it exists, otherwise the HypoPG plan, and the page says which. Estimated cost from `plan_json`; measured latency from `qc.experiment`; size from `qc.candidate_index.size_bytes`.
- **Predicted vs verified.** Table, gate scale and scatter as above. The worst miss is the point with the largest absolute log ratio between predicted and verified speedup.
- **Empty states.** A calm message naming the step that produces the data, for example "run `scripts/verify.py`". The project plan has no "Part 6.15", so the script name is used.

## 6. What is deliberately not done

- No cream paper, serif display or terracotta; no near-black with acid green.
- No grid of identical rounded cards; the KPI strip is one ruled bar.
- No gradients, emojis, icon packs or illustrations.
- No big-number hero, no tracked all-caps labels, no arrow glyphs on links.
- No entrance animations.
- No `st.dialog` in version 1 (nothing in the spec needs it).
- No deprecated APIs: `width="stretch"` instead of `use_container_width`; no `st.experimental_*`; no `st.cache`.

## 7. Engineering rules (from the request)

- Read only from the `qc` schema through a read-only connection (`default_transaction_read_only=on`). Every query lives in `ui/data.py` behind `st.cache_data`. Pages and components contain no SQL.
- Files: `app.py`, `ui/theme.py`, `ui/data.py`, `ui/components.py`, `ui/pages/*.py`.
- Tests: `ui/data.py` against a temporary test database with a few inserted rows (never the real `qc`); one test that every SQL string references only `qc.*` tables; `AppTest` smoke tests that each page renders without exceptions.
- Verification: Playwright screenshots at 1440x900 of each page against the temporary test data, at least two rounds of fixes, then ruff and pytest.

## 8. Risks to test, not hide

- `st.dataframe` draws on a canvas, so one column cannot get a monospace face. Numbers will be right-aligned with fixed decimals. If they do not align in the screenshots, switch to a hand-built HTML table with a row picker.
- The `data-testid` selectors used to hide Streamlit chrome are not a documented contract. Pin a Streamlit version range and add a Playwright check that the chrome is hidden.
- Fonts: Spline Sans Mono is a first choice; swap it if it renders poorly at 12 to 13 px in the screenshots.

## 9. Decisions still needed

1. Approve this brief, and decide: drop p95 (recommended); statuses derived as in section 1 (confirmed against real data); threshold imported from the verifier default (recommended) or stored by a migration.
2. `uv add streamlit` (installs Streamlit and altair). Playwright and its Chromium are already installed.
3. Fonts: load from Google Fonts at runtime (simple, needs internet; recommended for the build) or download files into `.streamlit/static` (works offline).
4. README screenshot: take it from the real database, read-only, after the verifier run (recommended), because fixture numbers could be mistaken for results. Playwright iteration rounds use fixture data.

## 10. As built: differences from this brief

Decisions taken at approval: p95 dropped; statuses derived as in section 1 (a test checks the derived counts against `docs/results/verifier_verdicts.csv`); threshold imported from the verifier default and labelled "verifier default", with a data check that shows "Threshold unverified" if the stored confidences do not fit a confidence-only gate; no migration; Streamlit pinned to `>=1.68,<1.70`; fonts self-hosted; README screenshot from the real database, to be retaken after the final verifier run.

What changed while building, and why (each found by looking at screenshots or running the app):

1. **`ui/views/`, not `ui/pages/`.** Streamlit auto-discovers a folder named `pages/` next to the entry point. A cold visit to `/workload` then ran the page file alone, with no theme or header.
2. **Navigation lives in my own header.** `st.navigation(position="hidden")` plus `st.page_link`. With `position="top"`, Streamlit's header squeezed the links into a "3 more" menu once I restyled it. The header is one row: name, page links, workload selector, freshness.
3. **No SVG in HTML.** `st.html` strips `<svg>`, and an SVG used as an image cannot use the page fonts. Status marks and the confidence gate are drawn with HTML and CSS.
4. **Fonts are in `src/querycompass/ui/static/fonts/`, not `.streamlit/static`.** Streamlit serves the `static` folder that sits next to the entry point.
5. **Plan bars share one scale** (the larger of the two root costs) so the saving is visible; each bar is still a share of that root.
6. **Predicted-vs-verified chart sits beside a Worst miss panel**, so the plot is roughly square and the y = x line reads as a diagonal. The numbers are in the panel; the chart only labels the point.
7. **`Regressed` is explained on the page.** A regressed index can have a verified speedup above 1 (it helped overall but made one query more than the tolerance slower), which looks contradictory without the explanation.
8. **The default page is served at `/`**, not `/workload`.

Known gaps:

- `qc.snapshot` is empty for both stored workloads, so the Workload page shows its empty state on the real database. The page is tested against fixture rows.
- The first request to a page URL on a cold server is fine, but widths below about 1200 px are not designed for (the Snapshot taken value is set on one line).
- Charts and the confidence gate use the same colours for the same meanings, but `st.dataframe` draws on a canvas, so its status text uses glyphs (filled circle, hollow circle, diamond) instead of the CSS marks.

## 11. Revision, 21 Dec 2026

The first build read as a developer tool rather than a product. Changed, within the same tokens and rules (one accent, no shadows or gradients, CSS under 150 lines):

1. **Header.** A small diamond mark and an "Index advisor" tag next to the name. Page links are underline tabs; the current page is a label with an accent underline, not a link to itself. Generated workload names are shown as "TPC-H, seed 42" and "Synthetic, seed 42" (`logic.workload_label`); any other name is shown as stored.
2. **Page intro.** Every page starts with its title and one sentence saying what it answers.
3. **Figures in the interface face.** KPI values, axis ticks and fact values use Instrument Sans with tabular digits. The mono face is kept for SQL, the CREATE INDEX statement and plan node details.
4. **Workload table.** Template first, fingerprint last.
5. **Panels.** The query SQL, the plan summary and the worst miss sit in matching white panels.
6. **Confidence gate.** The zone below the threshold is shaded and labelled "held back below the threshold", each lane shows its count, and the threshold label reads "Threshold, verifier default 0.80".

Checked with screenshots of all three pages at 1440 px against canned rows in a throwaway harness (no database), because a timed run was using the database at the time. The README screenshot was retaken from `querycompass_sf1` on 23 Dec 2026, after the warm-cache re-run finished; it shows that re-run's verifier decisions (22 Dec 2026). The screenshot script now reports "font not loaded: Spline Sans Mono" for the Predicted vs verified page alone, because that page no longer uses the mono face (figures moved to the interface font); this is expected, not a loading fault.
