import { defineConfig } from '@playwright/test';

// Runs against scripts/ui_fixture.py: the real FastAPI app with a scripted model and an in-memory store, no providers.
// Build first (npm run build); the fixture serves frontend/dist on port 8101.
export default defineConfig({
  testDir: './e2e',
  timeout: 120_000,
  workers: 1,
  // The fixture answers dashboard queries from an in-memory store, which is slow on a busy machine.
  expect: { timeout: 15_000 },
  reporter: 'list',
  use: { baseURL: 'http://127.0.0.1:8101', browserName: 'chromium', trace: 'retain-on-failure' },
  outputDir: '../data/screenshots/test-results',
  webServer: {
    command: '.venv\\Scripts\\python.exe scripts\\ui_fixture.py',
    cwd: '..',
    // The server prints a box-drawing log tree; a piped Windows console would fail on it under the default code page.
    env: { PYTHONIOENCODING: 'utf-8' },
    url: 'http://127.0.0.1:8101/',
    reuseExistingServer: true,
    // The first import of crewai on Windows is slow.
    timeout: 600_000,
  },
});
