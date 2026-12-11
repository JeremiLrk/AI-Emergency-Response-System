"use strict";

const byId = (id) => document.getElementById(id);
const metricHeaders = ["Approach", "Critical", "High", "Total", "Overtime (h)"];

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

function table(headers, rows, highlight = false) {
  const output = document.createElement("table");
  const heading = output.createTHead().insertRow();
  const numeric = headers.map((_, index) =>
    rows.some((row) => row[index] !== "" && row[index] != null) &&
    rows.every((row) => row[index] === "" || row[index] == null || Number.isFinite(Number(row[index]))));
  headers.forEach((value, index) => {
    const cell = element("th", value);
    cell.scope = "col";
    if (numeric[index]) cell.className = "number";
    heading.append(cell);
  });
  const body = output.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    if (highlight && row[0] === "RL") line.className = "selected";
    headers.forEach((_, index) => {
      const cell = line.insertCell();
      cell.textContent = row[index] ?? "";
      if (numeric[index]) cell.className = "number";
    });
  }
  return output;
}

const normal = archive.generalization.filter((row) =>
  row.cohort === "generalization" && Number(row.scale) === 1);
const count = new Intl.NumberFormat("en-US");
byId("normal-days").textContent = count.format(normal[0].days);
byId("normal-incidents").textContent = count.format(normal[0].released);
const normalDelta = archive.generalizationDifferences.find((row) =>
  row[0] === "generalization" && Number(row[1]) === 1);
const confirmationDelta = archive.robustnessDifferences.find((row) => Number(row[1]) === 1);
byId("normal-critical").textContent = Number(normalDelta[2]);
byId("normal-high").textContent = Number(normalDelta[3]);
byId("normal-total").textContent = Number(normalDelta[4]);
byId("confirmation-critical").textContent = Number(confirmationDelta[2]);
byId("confirmation-total").textContent = Number(confirmationDelta[4]);
byId("confirmation-overtime").textContent = confirmationDelta[5].replace(/^-/, "");

const policyOrder = ["Strict CSP", "Fixed scarcity", "Fixed spatial", "RL"];
byId("primary").append(table(metricHeaders,
  policyOrder.map((name) => normal.find((row) => row.values[0] === name).values), true));
const definitions = {
  bias: ["Constant", "Always 1. This lets the model learn a starting value for its score."],
  free_fraction: ["Responders free to take a call", "Count responders who are both free and on duty, then divide by the total number of responders."],
  urgent_pending: ["Urgent calls waiting", "Count waiting High and Critical calls, divide by 5, and cap the result at 1."],
  last_provider_fraction: ["Skills with only one available responder", "Count skills that only one available, on-duty responder has. Divide by the number of different skills available."],
  response_extra: ["Change in response time", "Subtract the original CP-SAT total response time from the proposed total, then divide by 60 seconds."],
  workload_delta: ["Change in time responders are busy", "Subtract the original CP-SAT total time responders would be busy from the proposed total, then divide by 1,800 seconds."],
  scarcity_gain: ["Keeping rare skills available", "Compare the cost of using rare skills with the original CP-SAT assignment. Subtract the proposed cost from the original cost and divide by 5. A higher value means the new team leaves more access to skills that are hard to replace."],
  spatial_gain: ["Keeping skills nearby for Critical calls", "Compare how much local skill coverage each assignment would remove. Subtract the coverage lost with the proposed team from the loss with the original CP-SAT team. A higher value means more needed skills stay within five minutes of areas likely to get Critical calls."],
  scarcity_when_busy: ["Keeping rare skills when few responders are free", "Multiply the rare-skills score (f7) by 1 minus the share of responders free to take a call (f2). This gives it more influence when fewer responders are free."],
  coverage_when_urgent: ["Keeping skills nearby when urgent calls are waiting", "Multiply the nearby-skills score (f8) by the urgent-call score (f3). This gives it more influence when more urgent calls are waiting."]
};
const featureTable = table(["Feature", "What it measures and how it is calculated", "Learned weight"],
  archive.features.map(([name, weight], index) => {
    const [label, explanation] = definitions[name];
    return [`f${index + 1} · ${label}`, explanation, weight];
  }));
for (const [index, [name]] of archive.features.entries()) {
  const label = featureTable.tBodies[0].rows[index].cells[0];
  label.append(document.createElement("br"), element("code", name));
}
byId("weights").append(featureTable);

function showCohorts(target, rows) {
  const groups = new Map();
  for (const row of rows) {
    const label = `${row.cohort === "generalization" || row.cohort === "confirmation" ?
      "Demand" : row.cohort + " · demand"} ${row.scale} · ${row.days} days`;
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(row.values);
  }
  for (const [label, group] of groups) {
    target.append(element("h3", label));
    const box = document.createElement("div");
    box.className = "table-wrap";
    box.append(table(metricHeaders, group, true));
    target.append(box);
  }
}

showCohorts(byId("workloads"), archive.generalization);
showCohorts(byId("confirmation"), archive.robustness);
const differenceHeaders = ["Cohort", "Demand multiplier", "Critical change", "High change", "Total change", "Overtime change (%)"];
byId("generalization-delta").append(table(differenceHeaders, archive.generalizationDifferences));
byId("robustness-delta").append(table(differenceHeaders, archive.robustnessDifferences));

const family = byId("family");
const dataset = byId("dataset");
const pageSize = 25;
let page = 0;
let rows = [];
let revision = 0;

function renderPage() {
  const data = archive.tables[Number(dataset.value)];
  const start = page * pageSize;
  byId("csv").replaceChildren(table(data.columns, rows.slice(start, start + pageSize)));
  byId("range").textContent = rows.length ?
    `Rows ${start + 1}–${Math.min(start + pageSize, rows.length)} of ${rows.length}` : "No rows";
  byId("prev").disabled = page === 0;
  byId("next").disabled = start + pageSize >= rows.length;
}

async function loadTable() {
  const current = ++revision;
  const data = archive.tables[Number(dataset.value)];
  byId("original").href = data.href;
  byId("prev").disabled = true;
  byId("next").disabled = true;
  byId("csv").textContent = "Reading saved table…";
  byId("range").textContent = "";
  try {
    const bytes = Uint8Array.from(atob(data.data), (character) => character.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const decoded = await new Response(stream).json();
    if (current === revision) {
      rows = decoded;
      page = 0;
      renderPage();
    }
  } catch {
    if (current === revision) {
      byId("csv").textContent = "This browser could not open the offline table. Use the original CSV link.";
    }
  }
}

function updateFamily() {
  dataset.replaceChildren();
  archive.tables.forEach((data, index) => {
    if (data.family === family.value) {
      const option = element("option", `${data.label} (${data.length} rows)`);
      option.value = index;
      dataset.append(option);
      if (data.label === "generalization/summary.csv") option.selected = true;
    }
  });
  loadTable();
}

family.addEventListener("change", updateFamily);
dataset.addEventListener("change", loadTable);
byId("prev").addEventListener("click", () => { page -= 1; renderPage(); });
byId("next").addEventListener("click", () => { page += 1; renderPage(); });
function currentSection() {
  const active = location.hash || "#final";
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.hash === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}
window.addEventListener("hashchange", currentSection);
currentSection();
updateFamily();
