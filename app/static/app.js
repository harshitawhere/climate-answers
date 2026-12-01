// Posts the question and renders the answer, with a citation button on every sentence.
const form = document.getElementById("ask");
const box = document.getElementById("q");
const count = document.getElementById("count");
const go = document.getElementById("go");
const out = document.getElementById("answer");

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => (k === "class" ? (node.className = v) : node.setAttribute(k, v)));
  children.forEach((c) => node.append(c));
  return node;
};

box.addEventListener("input", () => (count.textContent = `${box.value.length} / 300`));
document.querySelectorAll(".example").forEach((b) =>
  b.addEventListener("click", () => {
    box.value = b.textContent;
    count.textContent = `${box.value.length} / 300`;
    box.focus();
  })
);

function citationPanel(c) {
  // Only chart data has a reliable data year; the UNEP report shows its publication year; articles show none.
  const year = !c.year ? null : c.kind === "chart" ? `data to ${c.year}` : c.kind === "pdf" ? `published ${c.year}` : null;
  const where = [c.section, c.page ? `page ${c.page}` : null, year].filter(Boolean).join(" · ");
  return el("div", { class: "cite-panel", id: `cite-${c.id}`, hidden: "" },
    el("p", { class: "cite-title" }, `[${c.id}] ${c.title}`, where ? el("span", { class: "muted" }, ` · ${where}`) : ""),
    el("blockquote", {}, c.quote),
    el("p", { class: "muted" }, c.credit, " · ", el("a", { href: c.url, target: "_blank", rel: "noopener" }, "open source ↗")));
}

function render(data) {
  out.replaceChildren();
  if (!data.covered) {
    out.append(el("p", { class: "not-covered" }, data.message));
    return;
  }
  const para = el("p", { class: "answer" });
  data.sentences.forEach((s) => {
    para.append(s.text, " ");
    s.citation_ids.forEach((id) => {
      const btn = el("button", { type: "button", class: "cite", "aria-expanded": "false", "aria-controls": `cite-${id}` }, `[${id}]`);
      btn.addEventListener("click", () => {
        const panel = document.getElementById(`cite-${id}`);
        panel.hidden = !panel.hidden;
        btn.setAttribute("aria-expanded", String(!panel.hidden));
      });
      para.append(btn, " ");
    });
  });
  out.append(para, ...data.citations.map(citationPanel));
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = box.value.trim();
  if (!question) return;
  go.disabled = true;
  out.replaceChildren(el("p", { class: "muted" }, "Searching the documents…"));
  try {
    const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) out.replaceChildren(el("p", { class: "error" }, data.detail || "Something went wrong, please try again"));
    else render(data);
  } catch {
    out.replaceChildren(el("p", { class: "error" }, "Couldn't reach the server, please try again"));
  } finally {
    go.disabled = false;
  }
});
