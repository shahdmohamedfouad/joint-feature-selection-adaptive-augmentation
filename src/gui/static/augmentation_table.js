// Augmentation table component (no framework). Member 4's GUI shell can use:
//   <div id="aug"></div>
//   <script src="/augmentation_table.js"></script>
//   mountAugmentationTable(document.getElementById("aug"));
function mountAugmentationTable(root, options = {}) {
  const base = options.base || "/api/augmentation/runs";
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const run = el("select"), episode = el("select"), status = el("p");
  const table = el("table");
  table.style.cssText = "width:100%;border-collapse:collapse;text-align:left";
  const wrap = el("div");
  wrap.style.overflowX = "auto";
  wrap.append(table);
  root.replaceChildren(run, episode, status, wrap);
  let follow = true; // stay on the newest episode until the user picks one

  async function getJSON(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response.json();
  }

  function row(cells, tag) {
    const tr = el("tr");
    cells.forEach((value) => {
      const cell = el(tag, value);
      cell.style.cssText = "padding:6px;border-bottom:1px solid #8884";
      tr.append(cell);
    });
    return tr;
  }

  async function refresh() {
    if (!run.value) return;
    try {
      const query = follow ? "" : "?episode=" + episode.value;
      const data = await getJSON(`${base}/${encodeURIComponent(run.value)}${query}`);
      episode.replaceChildren(...data.episodes.map((n) => {
        const option = el("option", "Episode " + (n + 1));
        option.value = n;
        return option;
      }));
      if (data.episode !== null) episode.value = data.episode;
      table.replaceChildren(
        row(["Step", "Class", "Method", "Requested", "Added", "Reward", "Macro-F1"], "th"),
        ...data.rows.map((r) => row([
          r.step, r.class, r.method, r.requested, r.added,
          Number(r.reward).toFixed(4),
          r.macro_f1 == null ? "—" : Number(r.macro_f1).toFixed(4),
        ], "td")));
      status.textContent = data.rows.length ? "" : "No steps logged yet.";
    } catch (error) {
      status.textContent = "Could not load the log: " + error.message;
    }
  }

  async function loadRuns() {
    status.textContent = "Loading…";
    try {
      const names = await getJSON(base);
      run.replaceChildren(...names.map((n) => el("option", n)));
      status.textContent = names.length ? "" : "No runs found.";
      await refresh();
    } catch (error) {
      status.textContent = "Could not load runs: " + error.message;
    }
  }

  run.onchange = () => { follow = true; refresh(); };
  episode.onchange = () => {
    follow = episode.selectedIndex === episode.options.length - 1;
    refresh();
  };
  loadRuns();
  const timer = setInterval(refresh, options.intervalMs || 3000);
  return { refresh, stop: () => clearInterval(timer) };
}
