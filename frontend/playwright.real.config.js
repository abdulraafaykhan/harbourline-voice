import { defineConfig } from '@playwright/test';

// The one real conversation (e2e/real.spec.js) against the running app on port 8100: real Groq, Gemini and Atlas.
// Start the app yourself first (uvicorn app.main:app) and set OBS_TOKEN to the ADMIN_TOKEN value.
export default defineConfig({
  testDir: './e2e',
  testMatch: 'real.spec.js',
  timeout: 600_000,
  workers: 1,
  reporter: 'list',
  expect: { timeout: 120_000 },
  use: { baseURL: 'http://127.0.0.1:8100', browserName: 'chromium' },
  outputDir: '../data/screenshots/test-results-real',
});
