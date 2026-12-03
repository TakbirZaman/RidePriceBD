# API hardening and seller-readiness record

Audit date: 2026-12-03

## Implemented on this branch
- Reject non-JSON request bodies and non-object JSON.
- Report missing required fields without raising an unhandled key error.
- Validate location, vehicle and weather values against supported values.
- Validate `hour` as an integer from 0 through 23.
- Validate `demand` as a finite numeric value from 0 through 1, matching the frontend's normalized demand input.
- Added Flask test-client coverage for malformed bodies, non-object JSON, missing fields, empty and unknown inputs, invalid hours/demand, and model-output edge cases.
- Corrected a malformed import in the test module that prevented Python from parsing the test file.
- Added a GitHub Actions workflow to install the project dependencies and run `python -m pytest -q` on pushes to this branch and pull requests targeting `main`.
- Treat non-finite model predictions as unavailable rather than emitting non-standard JSON values.
- Calculate model disagreement when the model predicts exactly zero; zero is a valid numeric prediction.

## Remaining seller-readiness work
- Pin dependency versions and test the committed model artifacts against the selected scikit-learn version.
- Add request rate limiting and operational monitoring before exposing the public API to sustained traffic.
- Document model training data provenance, evaluation and the fact that the deterministic fare formula is a heuristic estimate, not an operator quote.
- Review whether wildcard CORS is appropriate for the public, non-credentialed API; do not treat CORS as an access-control mechanism.
- Add broader fare formula invariants and route edge-case tests.

## Verification boundary
Changed files were fetched back from GitHub for content verification. No GitHub Actions run was visible when checked, so the test suite remains unexecuted. The live Netlify/Render deployment was not changed.
