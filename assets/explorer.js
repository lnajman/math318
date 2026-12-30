/* Precomputed development fits. No network request or test evidence is used. */
(() => {
  "use strict";
  const data = window.MATH318_EXPERIMENT;
  const container = document.querySelector("[data-model-explorer]");
  if (!container || !data) return;
  const svgNS = "http://www.w3.org/2000/svg";
  const chart = container.querySelector("svg");
  const axes = chart.querySelector("[data-axis]");
  const points = chart.querySelector("[data-points]");
  const path = chart.querySelector("[data-curve]");
  const slider = container.querySelector("input");
  const yMin = Math.floor(Math.min(...data.y)) - .2;
  const yMax = Math.ceil(Math.max(...data.y)) + .2;
  const sx = x => 66 + (x + 1) * 325;
  const sy = y => 316 - (y - yMin) / (yMax - yMin) * 300;
  const element = (name, attrs, text) => {
    const node = document.createElementNS(svgNS, name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  [-1, -.5, 0, .5, 1].forEach(x => {
    axes.append(element("line", {x1: sx(x), x2: sx(x), y1: 16, y2: 316,
                                 stroke: "#d7e1d7", "stroke-width": 1}));
    axes.append(element("text", {x: sx(x), y: 338, "text-anchor": "middle",
                                 fill: "#53676d", "font-size": 13}, x));
  });
  for (let y = Math.ceil(yMin); y <= yMax; y++) {
    axes.append(element("line", {x1: 66, x2: 716, y1: sy(y), y2: sy(y),
                                 stroke: "#d7e1d7", "stroke-width": 1}));
    axes.append(element("text", {x: 54, y: sy(y) + 4, "text-anchor": "end",
                                 fill: "#53676d", "font-size": 13}, y));
  }
  data.x.forEach((x, index) => points.append(element("circle", {
    cx: sx(x), cy: sy(data.y[index]), r: 3.6, fill: "#718a90", opacity: .7,
  })));
  function update() {
    const model = data.models[Number(slider.value) - 1];
    container.querySelector("#degree-value").value = String(model.degree);
    slider.setAttribute("aria-valuetext", `Degree ${model.degree}; training MSE ${model.training_mse.toFixed(4)}; five-fold CV MSE ${model.cv_mse.toFixed(4)}`);
    container.querySelector("[data-training-value]").textContent = model.training_mse.toFixed(4);
    container.querySelector("[data-cv-value]").textContent = model.cv_mse.toFixed(4);
    path.setAttribute("d", data.grid.map((x, index) =>
      `${index ? "L" : "M"}${sx(x).toFixed(2)},${sy(model.predictions[index]).toFixed(2)}`).join(" "));
    chart.setAttribute("aria-label", `120 synthetic development observations and a degree-${model.degree} fit. Training MSE ${model.training_mse.toFixed(4)}; five-fold CV MSE ${model.cv_mse.toFixed(4)}. No test observations.`);
  }
  slider.addEventListener("input", update);
  update();
})();

