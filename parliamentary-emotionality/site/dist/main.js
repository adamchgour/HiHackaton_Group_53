"use strict";

const data = window.parliamentResults;
const sources = [
  ["italia", "Italy (Camera)"],
  ["assemblee", "Assemblée nationale"],
  ["senat", "Sénat"],
  ["uk_commons", "UK Commons"],
  ["us_congress", "US Congress"],
];
const count = (number) => number.toLocaleString("en-US");
const sum = (values) => Object.values(values).reduce((total, value) => total + value, 0);
const get = (key) => key.split(".").reduce((item, part) => item?.[part], data);
const signed = (value, digits) => (value < 0 ? "−" : "+") + Math.abs(value).toFixed(digits);

function element(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== undefined) item.textContent = text;
  return item;
}

function plot(container, rows, options) {
  const { scale, min, max, format, axisLabels, bars } = options;
  const list = element("ul", bars ? "chart-list bar-list" : "chart-list");
  const position = (value) => 100 * (value - min) / (max - min);
  for (const row of rows) {
    const line = element("li", "chart-row" + (row.key === "italia" ? " italia" : ""));
    const value = row.estimate.value * scale;
    const label = element("span", "chart-label", row.label);
    const track = element("span", "chart-track");
    track.setAttribute("aria-hidden", "true");
    if (bars) {
      const zero = position(0);
      const end = position(value);
      const fill = element("i", "bar-fill" + (value < 0 ? " negative" : row.accent ? " accent" : ""));
      fill.style.left = Math.min(zero, end) + "%";
      fill.style.width = Math.abs(end - zero) + "%";
      track.append(fill);
      if (min < 0) {
        const marker = element("i", "bar-zero");
        marker.style.left = zero + "%";
        track.append(marker);
      }
    } else {
      const interval = element("i", "chart-interval");
      const low = position(row.estimate.low * scale);
      const high = position(row.estimate.high * scale);
      interval.style.left = low + "%";
      interval.style.width = high - low + "%";
      const dot = element("i", "chart-dot");
      dot.style.left = position(value) + "%";
      track.append(interval, dot);
    }
    const displayed = element("span", "chart-value", format(value));
    if (Number.isFinite(row.estimate.low)) {
      const bounds = "95% interval " + format(row.estimate.low * scale) + " to " + format(row.estimate.high * scale);
      line.title = bounds;
      displayed.setAttribute("aria-label", format(value) + ", " + bounds);
    }
    line.append(label, track, displayed);
    list.append(line);
  }
  const axis = element("div", bars ? "chart-row axis-row bar-list" : "chart-row axis-row");
  axis.setAttribute("aria-hidden", "true");
  const ticks = element("span", "axis-labels");
  for (const tick of axisLabels) ticks.append(element("span", "", tick));
  axis.append(ticks);
  container.append(list, axis);
}

function render() {
  const counts = {
    matched: sum(data.n.all),
    all: Object.values(data.audit).flatMap(Object.values).reduce((total, row) => total + row.n, 0),
    italy: data.audit.italy.italia.n,
    italyMatched: data.n.all.italia,
    applause: data.audit.italy.italia.applause_mentions,
  };
  for (const item of document.querySelectorAll("[data-count]")) item.textContent = count(counts[item.dataset.count]);
  for (const item of document.querySelectorAll("[data-value]")) {
    const value = get(item.dataset.value) * Number(item.dataset.scale || 1);
    item.textContent = value.toFixed(Number(item.dataset.digits));
  }
  for (const metric of ["arousal", "tail"]) {
    const rows = sources.map(([key, label]) => ({key, label, estimate: data.estimates.all[key][metric]}));
    const min = Math.floor(Math.min(...rows.map((row) => row.estimate.low)) * 100) / 100;
    const max = Math.ceil(Math.max(...rows.map((row) => row.estimate.high)) * 100) / 100;
    plot(document.getElementById(metric + "-chart"), rows, {
      scale: 1, min, max, format: (v) => v.toFixed(3), axisLabels: [min.toFixed(2), max.toFixed(2)]
    });
  }

  const contrast = data.contrasts.validation.en;
  const titles = [
    { label: "Titles included", estimate: contrast.score_v2 },
    { label: "Titles removed", estimate: contrast.score_mask }
  ];
  plot(document.getElementById("titles-chart"), titles, {
    scale: 100, min: -1, max: 3, format: (v) => signed(v, 2) + " pp", axisLabels: ["−1 pp", "+3 pp"], bars: true
  });
  const topics = data.italian_topics.phases.all.estimates;
  plot(document.getElementById("topics-chart"), [
    {label: "Immigration & asylum", estimate: topics.immigration.negative, accent: true},
    {label: "Public finance", estimate: topics.finance.negative}
  ], {
    scale: 100, min: 0, max: 5, format: (v) => v.toFixed(2) + "%", axisLabels: ["0%", "5%"], bars: true
  });
}

if (data) render();
