#!/usr/bin/env node
/**
 * Real-browser smoke test for the shared KEYMAKER simulation wizard.
 *
 * Start KEYMAKER separately, then run:
 *   KEYMAKER_BASE_URL=http://127.0.0.1:8765 node tools/benchmarks/test_keymaker_browser.mjs
 */

import { createRequire } from "node:module";
import { existsSync } from "node:fs";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const baseURL = process.env.KEYMAKER_BASE_URL || "http://127.0.0.1:8765";
const systemChrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({
  headless: true,
  ...(existsSync(systemChrome) ? { executablePath: systemChrome } : {}),
});
const page = await browser.newPage();
try {
  await page.goto(baseURL, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Esplorazione", exact: true }).click();
  await page.getByRole("button", { name: "GA", exact: true }).click();
  await page.getByLabel("Numero totale di molecole").fill("2");
  await page.getByLabel("Nome").fill("acqua");
  await page.getByRole("button", { name: "Aggiungi specie" }).click();
  await page.getByLabel("Nome").nth(1).fill("metanolo");
  await page.getByRole("button", { name: "Prepara e mostra le molecole" }).click();
  await page.getByRole("button", { name: "Conferma e prosegui" }).click();
  await page.getByRole("button", { name: "Isolata, senza NPBC" }).click();
  await page.getByLabel("Popolazione").fill("32");
  await page.getByLabel("Generazioni").fill("20");
  await page.getByLabel("Isole").fill("2");
  await page.getByLabel("Valutazioni massime").fill("640");
  await page.getByRole("button", { name: "Conferma parametri" }).click();
  await page.getByRole("button", { name: "Avvia simulazione" }).click();
  await page.getByText("Coda persistente").waitFor();
  await page.getByRole("button", { name: "Esegui con backend automatico" }).waitFor();
  const queueText = await page.locator(".simulation-queue").innerText();
  if (!queueText.includes("GA") || !queueText.includes("queued")) {
    throw new Error(`unexpected queue content: ${queueText}`);
  }
  process.stdout.write("KEYMAKER browser smoke test passed\n");
} finally {
  await browser.close();
}
