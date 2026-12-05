# Publishing and synchronizing

This folder is an independent Git-ready research repository. It excludes local configuration, data, weights, environments, runtime backends and generated experiment directories. Small metric tables and selected paper figures are intentionally committed for auditability.

Before committing, run `python3 scripts/check_release.py` and inspect `git status --short`. The public source contains no personal access token or SSH key. Historical paths in result tables are provenance. The project does not assign a blanket replacement license to third-party code or dataset images; retain original notices and follow the terms in `THIRD_PARTY.md`.

```bash
git status --short
git add .
git commit -m "Organize Part1–3 reconstruction study and reproducible evidence"
# Create an empty GitHub repository, then use its actual URL:
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

The preparation task does not create a GitHub repository, commit or push for you. On the next server clone the repository, create its own ignored `configs/paths.local.json`, and provision external data/models once. Keep normal source changes in Git; transfer full scene/weight assets separately. After development update exact configs, completed metrics and report figures together; never replace Pending rows with unverified outputs.
