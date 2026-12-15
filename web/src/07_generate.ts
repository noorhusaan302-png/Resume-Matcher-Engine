// ---------------------------------------------------------------- generate

let controller: AbortController | null = null;
function setBusy(busy: boolean) {
  $("go").disabled = busy;
  $("stop").disabled = !busy;
  $("out").classList.toggle("live", busy);
  $("bench").classList.toggle("running", busy);
}

async function run() {
  const prompt = $("prompt").value;
  $("err").textContent = "";
  if (!prompt.trim()) { $("err").textContent = "type something first"; return; }

  const out = $("out");
  out.textContent = "";
  const you = document.createElement("span"); you.className = "you"; you.textContent = prompt;
  const gen = document.createElement("span"); gen.className = "gen";
  const cur = document.createElement("span"); cur.className = "cur";
  out.append(you, gen, cur);

  const go = $("go");
  go.classList.remove("fire"); void go.offsetWidth; go.classList.add("fire");

  controller = new AbortController();
  setBusy(true);

  try {
    const res = await fetch("/v1/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model: "gpt2", prompt, stream: true,
        max_tokens: +$("max").value, temperature: +$("temp").value, top_k: +$("topk").value,
      }),
    });
    if (!res.ok) {
      const e = await res.json().catch(() => null);
      throw new Error(e && e.error ? e.error.message : "server said " + res.status);
    }

    // The server sends "data: {json}" events one token at a time. Read them as they land.
    if (!res.body) throw new Error("the server sent nothing back");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const line = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
        const msg = JSON.parse(line.slice(6));
        const piece = msg.choices[0].text;
        if (piece) {                             // each token lands as its own span so it can glow, then settle
          const tok = document.createElement("span");
          tok.className = "tok";
          tok.textContent = piece;
          gen.appendChild(tok);
        }
      }
    }
  } catch (e) {
    if (!(e instanceof Error && e.name === "AbortError")) $("err").textContent = messageOf(e, "something broke");
  } finally {
    setBusy(false);
    controller = null;
  }
}

$("go").addEventListener("click", run);
$("stop").addEventListener("click", () => { if (controller) controller.abort(); });
$("prompt").addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("go").disabled) run();
});
$("copy").addEventListener("click", async () => {
  const text = $("out").textContent;
  try {
    await navigator.clipboard.writeText(text);
    $("copy").textContent = "copied";
  } catch (e) { $("copy").textContent = "select and copy"; }
  setTimeout(() => { $("copy").textContent = "copy"; }, 1200);
});
