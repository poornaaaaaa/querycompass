Self-hosted fonts for the dashboard (no request goes to Google Fonts).

- Instrument Sans 400, 500, 600 (latin subset, woff2). Licence: SIL OFL 1.1, see InstrumentSans-OFL.txt.
- Spline Sans Mono 400, 500 (latin subset, woff2). Licence: SIL OFL 1.1, see SplineSansMono-OFL.txt.

The woff2 files come from the Fontsource packages @fontsource/instrument-sans and
@fontsource/spline-sans-mono (served by jsDelivr); the licence texts come from the google/fonts repository.
Streamlit serves this folder at /app/static/fonts/ because [server] enableStaticServing = true
and the folder is named static, next to the entry point src/querycompass/ui/app.py.
