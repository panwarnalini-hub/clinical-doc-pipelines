# Docling Extractor 2.0.0 release procedure

## One-time PyPI Trusted Publisher setup

In the PyPI project settings for `docling-extractor`, add a Trusted Publisher with:

- Owner: `panwarnalini-hub`
- Repository: `clinical-doc-pipelines`
- Workflow filename: `docling-extractor-publish.yml`
- Environment: `pypi`

The GitHub workflow already requests `id-token: write` and targets the `pypi` environment. No long-lived PyPI API token should be added to GitHub secrets.

## Release steps after merge

1. Confirm the final PR CI is green, including the Python 3.10–3.13 unit/build matrix and Docling integration tests.
2. Confirm the output-contract tests and generated-document integration tests pass. Keep field-level comparison against representative 1.0.0 clinical documents as a production-rollout gate; do not claim clinical semantic equivalence until that comparison is complete.
3. Merge the 2.0.0 PR.
4. Create and publish a GitHub Release using tag `v2.0.0`.
5. The `docling-extractor-publish.yml` workflow runs tests, builds wheel and sdist, checks distributions with Twine, installs/smoke-tests the wheel, then publishes through PyPI Trusted Publishing.
6. Verify `https://pypi.org/project/docling-extractor/2.0.0/` and install the published wheel in a clean environment.

Do not publish if the Trusted Publisher is not configured or final CI fails. Keep the production clinical-baseline comparison as a required rollout validation.
