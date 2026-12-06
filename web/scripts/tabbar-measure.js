// Measures the phone's tab bar in the page it runs in. Returns the problems
// found: a label touching its neighbour or leaving its tab, labels on
// different numbers of lines, fewer than five tabs, or sideways scroll.
(() => {
  const items = [...document.querySelectorAll(".app-nav .nav-item")].filter((a) => getComputedStyle(a).display !== "none");
  const tabs = items.map((a) => {
    const label = a.querySelector("span");
    const box = label.getBoundingClientRect();
    return {
      name: a.textContent.trim(),
      tab: a.getBoundingClientRect(),
      box,
      lines: Math.round(box.height / parseFloat(getComputedStyle(label).lineHeight)),
      border: parseFloat(getComputedStyle(a).borderLeftWidth),
    };
  });
  const out = [];
  if (tabs.length !== 5) out.push(`${tabs.length} tabs`);
  tabs.forEach((t, i) => {
    if (t.box.left < t.tab.left + t.border - 0.5 || t.box.right > t.tab.right - t.border + 0.5) out.push(`${t.name} leaves its tab`);
    const n = tabs[i + 1];
    if (n && n.box.left - t.box.right < 4) out.push(`${t.name} touches ${n.name}`);
  });
  if (new Set(tabs.map((t) => t.lines)).size > 1) out.push(`lines differ: ${tabs.map((t) => `${t.name}=${t.lines}`).join(", ")}`);
  if (document.documentElement.scrollWidth > innerWidth) out.push("sideways scroll");
  return `${getComputedStyle(items[0]).fontSize}|${out.join("; ")}`;
})()
