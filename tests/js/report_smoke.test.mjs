/**
 * DOM smoke test for the self-contained HTML report.
 * Expects GUIDELLM_HTML_FIXTURE to point at a multi-run benchmarks.html file.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { JSDOM } from "jsdom";

const fixturePath = process.env.GUIDELLM_HTML_FIXTURE;
assert.ok(fixturePath, "GUIDELLM_HTML_FIXTURE must be set");
assert.ok(fs.existsSync(fixturePath), `fixture missing: ${fixturePath}`);

const html = fs.readFileSync(fixturePath, "utf8");

async function waitFor(predicate, { timeoutMs = 2000, intervalMs = 25 } = {}) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const value = predicate();
    if (value) return value;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(`timed out after ${timeoutMs}ms waiting for condition`);
}

test("multi-run HTML populates KPIs, comparison rows, and Performance SVGs", async () => {
  const dom = new JSDOM(html, {
    runScripts: "dangerously",
    resources: "usable",
    url: "https://example.test/benchmarks.html",
    pretendToBeVisual: true,
  });

  const { document, window } = dom.window;

  const kpiRps = await waitFor(() => {
    const node = document.getElementById("kpi-rps");
    if (!node) return null;
    const text = node.textContent.trim();
    if (!text || text === "—") return null;
    return node;
  });
  assert.ok(kpiRps);

  const staticSummary = document.getElementById("static-summary");
  assert.ok(staticSummary);
  assert.equal(staticSummary.hidden, true);

  assert.ok(window.GUIDELLM_REPORT);
  assert.equal(window.GUIDELLM_REPORT.header.multi_run, true);
  assert.ok((window.GUIDELLM_REPORT.runs || []).length >= 2);

  const compare = document.getElementById("table-compare");
  assert.ok(compare);
  const rows = compare.querySelectorAll("tbody tr");
  assert.equal(rows.length, window.GUIDELLM_REPORT.runs.length);

  const perfTab = document.querySelector('.tab-btn[data-tab="performance"]');
  assert.ok(perfTab);
  perfTab.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));

  const perfSvg = await waitFor(() =>
    document.querySelector("#panel-performance svg")
  );
  assert.ok(perfSvg, "expected an SVG after switching to Performance");
  assert.equal(perfSvg.getAttribute("role"), "img");

  const modalitySections = document.getElementById("modality-sections");
  assert.ok(modalitySections, "expected the modality details container");

  const audioCard = Array.from(
    modalitySections.querySelectorAll(".card"),
  ).find((card) =>
    card.querySelector("h3")?.textContent.includes("Audio metrics"),
  );
  assert.ok(audioCard, "expected the Audio metrics card");

  const frameMetric = Array.from(
    audioCard.querySelectorAll(".modality-metric"),
  ).find(
    (section) => section.querySelector("h4")?.textContent.trim() === "Frames",
  );
  assert.ok(frameMetric, "expected the Frames metric section");
  assert.doesNotMatch(
    frameMetric.textContent,
    /\bSamples\b/,
    "the displayed metric label should be Frames",
  );

  const frameRows = Array.from(frameMetric.querySelectorAll("tbody tr"));
  assert.ok(
    frameRows.some((row) => row.cells[3].textContent.trim() === "2400"),
    "expected the raw output frame value 2400 in the report",
  );

  const audioSummary = Array.from(
    audioCard.querySelectorAll(".modality-metric"),
  ).find(
    (section) =>
      section.querySelector("h4")?.textContent.trim() ===
      "Benchmark-level audio metrics",
  );
  assert.ok(audioSummary, "expected the benchmark-level audio summary");

  const summaryTable = audioSummary.querySelector("table");
  assert.ok(summaryTable, "expected the audio summary table");

  const summaryHeaders = Array.from(
    summaryTable.querySelectorAll("thead th"),
    (cell) => cell.textContent.trim(),
  );
  assert.deepEqual(summaryHeaders, [
    "Run",
    "Generated output audio [s]",
    "Measured duration [s]",
    "Audio throughput [audio s / wall s]",
    "Aggregate RTF",
  ]);

  const summaryRows = summaryTable.querySelectorAll("tbody tr");
  assert.equal(summaryRows.length, 1);

  const summaryCells = Array.from(summaryRows[0].cells, (cell) =>
    cell.textContent.trim(),
  );
  assert.deepEqual(summaryCells.slice(1), [
    "2.00",
    "10.0",
    "0.20",
    "1.17",
  ]);

  const interactivityCard = document.getElementById("card-interactivity");
  assert.ok(interactivityCard, "expected the interactivity card");
  assert.equal(interactivityCard.hidden, false);
  const interactivitySvg = await waitFor(() =>
    document.querySelector("#chart-interactivity svg")
  );
  assert.ok(interactivitySvg, "expected an interactivity SVG");
  assert.equal(interactivitySvg.getAttribute("role"), "img");
});
