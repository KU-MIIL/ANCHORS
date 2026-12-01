const copyButton = document.querySelector("#copy-citation");
const citation = document.querySelector("#citation");
const copyStatus = document.querySelector("#copy-status");

if (navigator.clipboard) {
  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copyStatus.textContent = "Copied";
    } catch {
      copyStatus.textContent = "Select the citation to copy it.";
    }
  });
}
