# Repository working rules

- Keep one canonical copy of each artifact in its functional directory; link to it from the paper instead of duplicating working files.
- Never edit files in `data/raw/`. Derived datasets belong in `data/processed/` and must be reproducible from a script or notebook.
- Use only features available at inference time for Q2/Q3 candidate pools. Do not use `id` as a model feature.
- Keep the supplied train/validation/holdout split intact. The split is grouped by `(A, B)`; do not reshuffle it for reported results.
- Treat `gap = 0` as metallicity, not missing data. Preserve the provided `V` label and document any recomputation rule.
- Keep numerical charts reproducible in `charts/scripts/`; store rendered working outputs in `charts/outputs/` and copy only approved final figures to `paper/figures/`.
- Keep image-generation prompts and generated illustrative assets in `image_generation/`. Do not use generated images to represent measured data.
- QUBO changes must state variable encoding, one-hot penalties, coefficient scaling, and solver settings.
- Prefer small, focused commits. Do not commit raw data, secrets, local environment files, or temporary solver logs.
