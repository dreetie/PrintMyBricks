// PrintMyBricks theme: dark by default, light on request (remembered in this browser).
// Loaded in <head> so the theme is set before the page paints.
(() => {
  const KEY = "printmybricks.theme";
  const root = document.documentElement;
  let theme = "dark";
  try { theme = localStorage.getItem(KEY) || "dark"; } catch (e) {}
  root.dataset.theme = theme;

  // Logo: a print nozzle over three printed layers (own design).
  const LOGO = `<svg viewBox="0 0 30 22" aria-hidden="true">
    <path d="M11 0h8v3l-2.5 3h-3L11 3z" fill="currentColor"/>
    <rect class="top-layer" x="8" y="8" width="14" height="3.6" rx="1.8" fill="#ff8a3d"/>
    <rect x="5" y="12.6" width="20" height="3.6" rx="1.8" fill="#ff8a3d" opacity=".8"/>
    <rect x="2" y="17.2" width="26" height="3.6" rx="1.8" fill="#ff8a3d" opacity=".6"/></svg>`;
  const SUN = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/>
    <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>`;
  const MOON = `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>`;

  document.addEventListener("DOMContentLoaded", () => {
    const tabs = document.querySelector("nav.tabs");
    if (!tabs) return;
    const brand = document.createElement("a");
    brand.href = "/"; brand.className = "brand"; brand.innerHTML = LOGO + "<span>PrintMyBricks</span>";
    tabs.prepend(brand);
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "theme-toggle";
    const show = () => {
      const dark = root.dataset.theme !== "light";
      btn.innerHTML = dark ? SUN : MOON;
      btn.title = dark ? "Switch to the light theme" : "Switch to the dark theme";
      btn.setAttribute("aria-label", btn.title);
    };
    btn.addEventListener("click", () => {
      root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
      try { localStorage.setItem(KEY, root.dataset.theme); } catch (e) {}
      show();
    });
    show();
    tabs.append(btn);
  });
})();
