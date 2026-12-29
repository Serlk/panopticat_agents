// Only in the ephemeral test WebView. No fetch override or application bridge.
(() => {
  const keys = ["a".repeat(32), "b".repeat(32)];
  // The third tab is a temporary duplicate of the second.
  const projects = ["demo", "second", "second"];
  localStorage.setItem(
    "pc.workspace.v1.web",
    JSON.stringify({
      v: 1,
      active: keys[0],
      tabs: keys.map((key, i) => ({
        key,
        pinned: true,
        project: projects[i],
        page: 17,
      })),
    }),
  );
  const tabs = () =>
    [...document.querySelectorAll('.workspace-tabs [role="tab"]')].slice(1);
  const selected = () =>
    tabs().findIndex((el) => el.getAttribute("aria-selected") === "true");
  const history = () =>
    document.querySelector('.lab-panel[aria-label="История и опыт проекта"]');
  const visible = (el) => el && el.getClientRects().length;
  let failed = false;
  function verify() {
    const index = selected();
    const text = history()?.textContent || "";
    if (
      (index >= 0 &&
        text.includes(projects[index === 0 ? 1 : 0] + "-sample-")) ||
      document.cookie.includes("pc_")
    )
      failed = true;
  }
  new MutationObserver(verify).observe(document, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: ["aria-selected"],
  });
  const button = (name) =>
    [...(history()?.querySelectorAll("button") || [])].find(
      (el) => el.textContent.trim() === name,
    );
  let target = 0;
  let waiting = "ready";
  window.historyFixture = (action) => {
    verify();
    if (failed) return "mixed";
    if (document.hidden) return "";
    if (action === "done") return "ready";
    if (action === "duplicate" || action === "return") {
      const copy = action === "duplicate";
      const control = document.querySelector(
        copy
          ? 'button[aria-label="Открыть в новой вкладке"]'
          : '.workspace-tabs button[aria-label="Закрыть вкладку"]',
      );
      if (!visible(control) || control.disabled) return "missing";
      target = copy ? 2 : 1;
      waiting = "ready";
      control.click();
      return "";
    }
    if (action === "switch") {
      target = 1 - target;
      tabs()[target].click();
      waiting = "ready";
      return "";
    }
    if (target !== selected()) return "";
    if (action) {
      const label = {
        show: "Показать историю",
        older: "Более ранние",
        close: "Свернуть",
      }[action];
      const b = button(label);
      if (!visible(b) || b.disabled) return "missing";
      waiting = action === "close" ? "ready" : "event";
      b.click();
      return "";
    }
    if (
      waiting === "ready" &&
      visible(button("Показать историю")) &&
      !document.querySelector(".lab-replay")
    ) {
      waiting = "";
      return "ready";
    }
    const card = history()?.querySelector(".lab-replay article");
    if (waiting === "event" && visible(card)) {
      const label = card.innerText;
      const prefix = projects[target] + "-sample-";
      if (label.includes(prefix + "079") || label.includes(prefix + "039")) {
        waiting = "";
        return label.includes(prefix + "079") ? "latest" : "older";
      }
    }
    return "";
  };
})();
