
"use strict";

const sections = [...document.querySelectorAll(".slide")];
const tabs = [...document.querySelectorAll("[role=tab]")];
const links = [...document.querySelectorAll(".chapters a")];
const next = document.querySelector("#next");
const previous = document.querySelector("#previous");
const main = document.querySelector("#stage");
const results = window.parliamentResults;
const labels = {
  assemblee: "Assemblée nationale",
  senat: "Sénat",
  uk_commons: "UK Commons",
  us_congress: "US Congress",
};

function sign(value, scale, decimals) {
  const rounded = Math.abs(value * scale).toFixed(decimals);
  if (Number(rounded) === 0) return rounded;
  return (value < 0 ? "−" : "+") + rounded;
}

function format(value, kind) {
  if (!Number.isFinite(value)) return "Unavailable";
  if (kind === "pp") return sign(value, 100, 2) + " pp";
  if (kind === "pct") return (value * 100).toFixed(1) + "%";
  if (kind === "score") return sign(value, 1, 3);
  return value.toFixed(3);
}

function lookup(obj, key) {
  return key.split(".").reduce((value, part) => value?.[part], obj)?.value;
}

function addCell(row, tag, text) {
  const cell = document.createElement(tag);
  if (tag === "th") cell.scope = "row";
  cell.textContent = text;
  row.append(cell);
}

if (results) {
  for (const el of document.querySelectorAll("[data-bind], [data-source]")) {
    const root = el.dataset.bind ? results.contrasts : results.estimates;
    el.textContent = format(lookup(root, el.dataset.bind || el.dataset.source), el.dataset.format);
  }
  for (const el of document.querySelectorAll("[data-bar]")) {
    const gap = lookup(results.contrasts, el.dataset.bar) * 100;
    const zero = 25;
    const end = Math.max(0, Math.min(100, zero + gap * 25));
    el.style.left = Math.min(zero, end) + "%";
    el.style.width = Math.abs(end - zero) + "%";
    el.classList.toggle("negative", gap < 0);
  }
  const scanned = Object.values(results.audit)
    .flatMap((table) => Object.values(table))
    .reduce((total, row) => total + row.n, 0);
  const matched = Object.values(results.n.all).reduce((a, b) => a + b, 0);
  document.querySelector('[data-meta="scanned"]').textContent = (scanned / 1e6).toFixed(2) + "M";
  document.querySelector('[data-meta="matched"]').textContent = matched.toLocaleString("en-US");

  const native = results.contrasts.validation.fr.native_v1_a;
  if (native) {
    document.querySelector("#native-check").textContent =
      "Direct scoring of the French text with NRC v1 gives a mean arousal gap of " + format(native.value, "score") + ".";
  }

  const unmatched = Object.values(results.unmatched_topics).map((v) => Math.round(100 * v));
  document.querySelector("#topic-coverage").textContent =
    "Strict dictionary matching left " + Math.min(...unmatched) + "–" + Math.max(...unmatched) + "% of comparable excerpts unmatched across the four sources.";
  const tbody = document.querySelector("#source-table tbody");
  for (const [source, label] of Object.entries(labels)) {
    const row = document.createElement("tr");
    const metrics = results.estimates.all[source];
    addCell(row, "th", label);
    for (const key of ["valence", "arousal", "tail", "positive", "question"]) {
      addCell(row, "td", format(metrics[key].value, key === "positive" || key === "question" ? "pct" : "raw"));
    }
    tbody.append(row);
  }
}

const hansard = document.querySelector("#hansard-result");
const note = window.parliamentHansard;
const heading = document.createElement("h2");
heading.textContent = note?.headline || "Prime Minister’s Questions and other oral questions";
const detail = document.createElement("p");
detail.textContent = note?.detail ||
  "Hansard’s debate sections identify spoken questions and answers directly. Date and text matching give a route to compare debate formats within the Commons.";
hansard.append(heading, detail);
if (note?.limitation) {
  const limit = document.createElement("p");
  limit.className = "small";
  limit.textContent = note.limitation;
  hansard.append(limit);
}

let active = 0;
function showSlide(focus) {
  const current = location.hash.slice(1);
  const index = sections.findIndex((section) => section.id === current);
  if (index < 0 && current && current !== "stage") return;
  active = Math.max(0, index);
  sections.forEach((section, i) => { section.hidden = i !== active; });
  links.forEach((link, i) => {
    if (i === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  previous.disabled = active === 0;
  next.disabled = active === sections.length - 1;
  document.querySelector("#position").textContent = links[active].textContent;
  document.querySelector(".progress i").style.width = ((active + 1) / sections.length * 100) + "%";
  if (focus) {
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
}

function go(step) {
  const target = sections[active + step];
  if (target) location.hash = target.id;
}
next.addEventListener("click", () => go(1));
previous.addEventListener("click", () => go(-1));
window.addEventListener("hashchange", () => showSlide(true));
window.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("button, a, input, select, textarea, summary, [role=tabpanel]")) return;
  if (event.key === "ArrowLeft") go(-1);
  if (event.key === "ArrowRight") go(1);
});

function showTab(index, focus) {
  tabs.forEach((tab, i) => {
    tab.setAttribute("aria-selected", String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = i !== index;
  });
  if (focus) tabs[index].focus();
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => showTab(i, false));
  tab.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    event.preventDefault();
    showTab((i + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length, true);
  });
});
showSlide(false);
