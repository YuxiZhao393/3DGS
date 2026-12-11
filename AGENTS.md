# Development rules

- Keep Part1, Part2 and Part3 code/configuration/results separate. Use `scripts/<part>/run.py` as public entry points.
- Keep reports and excluded upstream documentation, tutorials, training lists and demo assets outside the public Git payload. Keep current metric tables and figure provenance auditable.
- Treat published metrics as imported evidence. Never rewrite results from incomplete runs or turn Pending into zero.
- Report Mip-NeRF 360 scenes individually; do not introduce a nine-scene average.
- Keep upstream source modifications auditable: retain licenses and use `patches/` for backend variants.
- Keep local resource paths in ignored `configs/paths.local.json`. Do not commit weights, full datasets, environments or full Gaussian models.
- Downloads/installations must not use Clash ports 17897 or 17777. Prefer mirrors when downloads are explicitly requested.
- CPU preparation checks run before GPU allocation. GPU jobs directly execute the requested experiment; do not add synthetic GPU startup tests.
- Packaging checks do not establish GPU reconstruction quality. Keep those claims separate.
