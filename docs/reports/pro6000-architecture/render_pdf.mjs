import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const CHROME =
  process.env.CHROME_PATH ??
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PAGE_PATH = resolve(HERE, "report.html");
const DATA_PATH = resolve(HERE, "benchmarks.json");
const OUT_DIR = resolve(HERE, "out");
mkdirSync(OUT_DIR, { recursive: true });

const benchmarksData = JSON.parse(readFileSync(DATA_PATH, "utf8"));
const themes = process.argv.includes("--dark-only")
  ? ["dark"]
  : process.argv.includes("--light-only")
    ? ["light"]
    : ["dark", "light"];

const port = 9550 + Math.floor(Math.random() * 250);
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "perence-pro6000-pdf-"))}`,
    "--allow-file-access-from-files",
    "--hide-scrollbars",
    "--window-size=1240,1754",
  ],
  { stdio: "ignore" },
);

let ws;
try {
  let socketUrl;
  for (let i = 0; i < 100 && !socketUrl; i++) {
    try {
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      socketUrl = pages.find((p) => p.type === "page")?.webSocketDebuggerUrl;
    } catch {}
    if (!socketUrl) await new Promise((r) => setTimeout(r, 100));
  }
  if (!socketUrl) throw new Error("Chrome did not start");

  ws = new WebSocket(socketUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));

  let nextId = 0;
  const waiting = new Map();
  ws.addEventListener("message", (event) => {
    const msg = JSON.parse(event.data);
    const done = waiting.get(msg.id);
    if (!done) return;
    waiting.delete(msg.id);
    if (msg.error) done.reject(new Error(msg.error.message));
    else done.resolve(msg.result);
  });

  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++nextId;
      waiting.set(id, { resolve: res, reject: rej });
      ws.send(JSON.stringify({ id, method, params }));
    });

  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (exceptionDetails) {
      throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    }
    return result.value;
  };

  for (const theme of themes) {
    const url = pathToFileURL(PAGE_PATH).href + (theme === "light" ? "?theme=light" : "");
    await send("Page.navigate", { url });
    for (let i = 0; i < 150; i++) {
      const ready = await evaluate(
        "document.readyState === 'complete' && typeof window.populateScorecard === 'function'",
      ).catch(() => false);
      if (ready) break;
      await new Promise((r) => setTimeout(r, 80));
    }
    await evaluate(`window.populateScorecard(${JSON.stringify(benchmarksData)})`);
    await evaluate("document.fonts.ready");
    await new Promise((r) => setTimeout(r, 120));

    const { data } = await send("Page.printToPDF", {
      printBackground: true,
      preferCSSPageSize: true,
      marginTop: 0,
      marginBottom: 0,
      marginLeft: 0,
      marginRight: 0,
      scale: 1,
    });
    const suffix = theme === "light" ? "Light" : "Dark";
    const pdfPath = join(OUT_DIR, `Perence_PRO6000_Architecture_Report_${suffix}.pdf`);
    writeFileSync(pdfPath, Buffer.from(data, "base64"));
    console.log(`Rendered ${pdfPath}`);
  }
} finally {
  if (ws) ws.close();
  chrome.kill();
}
