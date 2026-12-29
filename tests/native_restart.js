// Fixed UI actions for a disposable desktop-only origin inside tests/native_restart.sh.
(async () => {
  const { phase, seconds, idle } = document.currentScript.dataset;
  if (window.__PANOPTICAT_DESKTOP__ !== "main") return;
  const key = "pc.workspace.v1.main";
  const workspace = JSON.parse(localStorage.getItem(key));
  workspace.active = "c".repeat(32);
  workspace.tabs.push({
    key: workspace.active,
    pinned: true,
    project: "demo",
    page: 16,
  });
  localStorage.setItem(key, JSON.stringify(workspace));
  const delay = (ms) => new Promise((ok) => setTimeout(ok, ms));
  const report = async (step, run = "") => {
    const response = await fetch("/assets/native_restart.js", {
      method: "HEAD",
      headers: { "X-Test-Step": step, "X-Test-Run": run },
    });
    if (!response.ok) throw Error();
  };
  let target = "workspace";
  async function until(name, read) {
    target = name;
    const end = performance.now() + 12000;
    while (performance.now() < end) {
      const match = read();
      if (match) return match;
      await delay(32);
    }
    throw Error();
  }
  async function command(action, expected) {
    let next = action;
    await until(action || "ready", () => {
      const state = window.historyFixture(next);
      next = "";
      if (state && state !== expected) throw Error();
      return state;
    });
  }
  async function click(root, name, label) {
    const control = await until(label, () =>
      [...document.querySelectorAll(root + " button")].find(
        (item) =>
          item.textContent.trim() === name &&
          item.getClientRects().length &&
          !item.disabled,
      ),
    );
    control.click();
  }
  try {
    if (phase === "start") {
      const box = await until("dataset", () =>
        document.querySelector(
          '[aria-label="Версия датасета"][role="combobox"]',
        ),
      );
      // The form can be below the fold. Picker closes off-screen menus.
      box.scrollIntoView({ block: "center", behavior: "instant" });
      box.focus();
      box.click();
      (
        await until("option", () =>
          [...document.querySelectorAll('[role="option"]')].find((el) =>
            el.textContent.includes("fixture v1"),
          ),
        )
      ).click();
      await click(".lab-form", "Запустить обучение", "submit");
      await click('[role="dialog"],dialog', "Подтвердить", "confirm");
      return;
    }
    if (phase !== "recover") throw Error();
    const receipts = '.lab-panel[aria-label="Квитанции запусков"]';
    const id = await until(
      "receipt",
      () => document.querySelector(receipts + " code")?.innerText,
    );
    await report("recovered", id);
    await click(receipts, "Отметить прочитанной", "ack");
    await until("removed", () => !document.querySelector(receipts));
    document.querySelectorAll('.workspace-tabs [role="tab"]')[1].click();
    await command("", "ready");
    for (let i = 0; i < 3; i++) {
      await report("idle");
      await delay(Number(idle) * 1000);
      await report("active");
      const end = performance.now() + Number(seconds) * 1000;
      do {
        await command("switch", "ready");
        await command("show", "latest");
        await command("older", "older");
        await command("close", "ready");
        await command("show", "latest");
        await command("close", "ready");
      } while (performance.now() < end);
    }
    await report("idle");
    await delay(Number(idle) * 1000);
    await report("done");
  } catch {
    await report("error-" + target);
  }
})();
