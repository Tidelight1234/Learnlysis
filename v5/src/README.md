# Learnlysis v5 source layout

| Directory | Responsibility |
| --- | --- |
| ui/ | Main window, dimensions, About dialog |
| media/ | Timeline and video probing |
| coding/ | Individual/group coding, interaction model, summary |
| framework/ | Coding framework design, schema, library and export |
| analysis/ | Statistical analysis, ML/DL, plots, R bridge and workbench |
| ai/ | AI assistant, settings, workers and auto-coding/training |
| security/ | Build watermark and integrity checks |
| tests/ | Regression tests |
| tools/ | Developer-only smoke tests and diagnostic utilities |
| assets/, r_refs/ | Runtime assets and reference R scripts |

The application entry point remains `main.py`. Shared modules (config, theme,
language, icon_provider, user_state, video_player, ai_client and secure_store)
remain at the root for the companion applications. The source layout uses
`module_layout.activate()` to retain flat import identities, avoiding breaking
existing models and the Cython build. The hardened stage flattens production
modules and excludes developer tools and tests from distribution.

From this directory run:

```sh
python main.py
python -m pytest -q
python tools/_smoke_analysis.py
```

For interactive imports, call `from module_layout import activate; activate()`
before importing grouped modules. Tests and application launch already do this.
Do not store user data, model caches, credentials or build outputs in source control.
