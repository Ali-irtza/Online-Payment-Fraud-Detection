# Deployment

This application is a **static site**. Training runs separately; the public demo runs the exported numerical trees in the browser. No database, backend server, API token, credit purchase or external model provider is needed.

## Current live deployment

- URL: **https://payment-fraud-explorer.vercel.app/**
- Provider / account plan: **Vercel Hobby** in `ali-irtza's projects`.
- Git-linked project: `payment-fraud-explorer`, production branch `main`.
- Initial production release: `4ce09df22ed4442d8d26b756a1664ce5118e51de` (merged PR #1).
- No paid services, database, API provider, purchased domain or new billing information was added.
- Render static-site creation returned HTTP 402 requiring payment details; a subsequent service listing confirmed that no Render service was created. The deployment therefore uses the existing Vercel Hobby account.

Verified public HTML, model JSON, metrics JSON and sample CSV return HTTP 200. The public page loads its model, shows real single-transaction predictions, and has the configured Content-Security-Policy header. Automated browser checks passed against both local and public builds, including CSV upload/export, malformed input, mobile overflow, no JavaScript errors and absence of inference/upload network requests. Public browser verification used the execution environment's outbound proxy; it did not change the deployed site's TLS or security settings.

## Build and serve locally

```bash
npm ci --ignore-scripts
npm test
npm run build
python -m http.server 8000 --directory dist
```

Node.js 22+ and a browser with ES-module support are required. Python is needed for training, tests and this optional local server, not for hosting the finished site. Do not open `index.html` via `file://`: the browser must fetch its model and metrics over HTTP.

## Host settings

| Setting | Value |
| --- | --- |
| Source | `Ali-irtza/Online-Payment-Fraud-Detection` |
| Branch | `main` |
| Project root | repository root |
| Service kind | Static site |
| Build command | `npm run build` |
| Published directory | `dist` |
| Runtime server / start command | none |
| Environment variables / secrets | none |
| Domain | host's included subdomain |

The Node build uses built-in modules and no third-party packages. Model training is never run by the host. New model releases must regenerate `artifacts/model.joblib`, `artifacts/metrics.json` and `web/model.json` together, pass parity tests and rebuild the static site.

## Keep it within free plans

Render static sites do not use a paid compute instance. Render's included bandwidth and build-minute limits still apply. If the account requires payment information, stop and use another free static host; do not add a card to satisfy this project. Vercel Hobby is an alternative for this personal portfolio site; `vercel.json` specifies its static build/output and browser security headers. Do not choose Pro, Turbo builds, paid add-ons or a purchased domain.

Free service terms and quotas may change. Reaching included limits may interrupt availability. This repository promises no paid inference dependencies, not unlimited third-party hosting.

## Release verification

1. Run Python tests, JavaScript tests and the static build.
2. Confirm the source commit and hosting account before deployment.
3. Wait for the host to report the specific deployment as live/ready.
4. Check the public URL, successful model/metrics loading, both single examples, CSV upload/download, rejection of malformed CSV, and mobile overflow.
5. Verify that prediction and CSV processing make no network requests with transaction contents.

The app fails closed if model/metric loading fails or their source-model hash / threshold metadata disagree. This detects mismatched releases; it is not a defense against a malicious repository or compromised origin.
