(() => {
  const CMD = {
    unix: [
      "$",
      "curl -fsSL https://raw.githubusercontent.com/BlueBlazin/learnai/master/install.sh | sh",
    ],
    win: [
      ">",
      "irm https://raw.githubusercontent.com/BlueBlazin/learnai/master/install.ps1 | iex",
    ],
  };

  const boxes = [...document.querySelectorAll("[data-install]")];
  function selectOS(os) {
    for (const box of boxes) {
      box.querySelectorAll('[role="tab"]').forEach((tab) => {
        const active = tab.dataset.os === os;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
      });
      const code = box.querySelector("code");
      if (code && CMD[os]) {
        [code.dataset.prompt, code.textContent] = CMD[os];
      }
    }
  }

  for (const box of boxes) {
    const tabs = [...box.querySelectorAll('[role="tab"]')];
    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => selectOS(tab.dataset.os));
      tab.addEventListener("keydown", (event) => {
        let next = null;
        if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
        else if (event.key === "ArrowLeft")
          next = tabs[(index - 1 + tabs.length) % tabs.length];
        else if (event.key === "Home") next = tabs[0];
        else if (event.key === "End") next = tabs[tabs.length - 1];
        if (next) {
          event.preventDefault();
          selectOS(next.dataset.os);
          next.focus();
        }
      });
    });

    const copy = box.querySelector(".copy");
    if (copy) {
      copy.addEventListener("click", async () => {
        const code = box.querySelector("code");
        if (!code) return;
        try {
          await navigator.clipboard.writeText(code.textContent);
          copy.textContent = "Copied";
          setTimeout(() => {
            copy.textContent = "Copy";
          }, 1500);
        } catch {
          copy.textContent = "Select";
        }
      });
    }
  }
  if (boxes.length) {
    selectOS(/Windows/.test(navigator.userAgent) ? "win" : "unix");
  }
})();
