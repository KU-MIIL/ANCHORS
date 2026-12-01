for (const stage of document.querySelectorAll(".comparison-stage")) {
  const slider = stage.querySelector(".comparison-range");

  function updateSplit() {
    stage.style.setProperty("--split", `${slider.value}%`);
    slider.setAttribute("aria-valuetext", `${slider.value}% source image`);
  }

  updateSplit();
  slider.addEventListener("input", updateSplit);
  stage.classList.add("is-interactive");
  slider.hidden = false;
}

document.querySelector(".comparison-help").hidden = false;
