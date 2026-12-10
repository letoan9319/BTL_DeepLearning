const get = id => document.getElementById(id);
const source = get("source");
const form = document.querySelector("form");
const details = document.querySelector("details");
let revision = 0;
let busy = false;
let result = null;
const headSelect = get("head");

function resetResult() {
  revision++;
  result = null;
  headSelect.hidden = true;
  get("count").textContent = source.value.length + " / 1.000";
  get("output").textContent = "";
  get("matrix").replaceChildren();
  get("layer").textContent = "Dịch câu để xem trọng số attention.";
  get("status").textContent = "";
  get("submit").disabled = busy || !source.value.trim();
}

function cell(tag, label) {
  const element = document.createElement(tag);
  element.textContent = label;
  return element;
}

function showMap() {
  const data = result;
  if (!data) return;
  const table = get("matrix");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  head.append(cell("th", "VI / EN"));
  for (const token of data.source) head.append(cell("th", token));
  const body = table.createTBody();
  data.heads[headSelect.selectedIndex].forEach((weights, i) => {
    const row = body.insertRow();
    row.append(cell("th", data.target[i]));
    weights.forEach((weight, j) => {
      const box = row.insertCell();
      const rgb = [239 - 205 * weight, 245 - 153 * weight, 251 - 82 * weight];
      box.style.backgroundColor = "rgb(" + rgb.map(Math.round).join(",") + ")";
      box.title = data.source[j] + " → " + data.target[i] + " · " + weight.toFixed(4);
      box.setAttribute("aria-label", box.title);
    });
  });
  get("layer").textContent = "Tầng " + data.layer + " · Hàng Việt, cột Anh";
}

async function translate() {
  if (busy || !source.value.trim()) return;
  resetResult();
  const current = revision;
  busy = true;
  get("submit").disabled = true;
  get("submit").textContent = "Đang dịch…";
  try {
    const response = await fetch("/translate", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: source.value})
    });
    const data = await response.json();
    if (current !== revision) return;
    if (!response.ok) throw new Error(data.error);
    get("output").textContent = data.translation || "Mô hình trả về bản dịch rỗng.";
    result = data;
    const previous = headSelect.selectedIndex;
    headSelect.replaceChildren(...data.heads.map((_, i) => new Option("Head " + (i + 1), i)));
    headSelect.selectedIndex = previous >= 0 && previous < data.heads.length ? previous : 0;
    headSelect.hidden = false;
    showMap();
  } catch (error) {
    if (current === revision) get("status").textContent = error.message || "Lỗi kết nối.";
  } finally {
    busy = false;
    get("submit").textContent = "Dịch văn bản";
    get("submit").disabled = !source.value.trim();
  }
}

headSelect.addEventListener("change", showMap);
form.addEventListener("submit", event => { event.preventDefault(); translate(); });
source.addEventListener("input", resetResult);
source.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") form.requestSubmit();
});
get("clear").onclick = () => { source.value = ""; resetResult(); source.focus(); };
details.ontoggle = () => { get("toggle").textContent = details.open ? "Thu gọn" : "Hiển thị"; };
translate();
