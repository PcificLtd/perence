import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME_PATH ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PAGE_PATH = resolve(HERE, "scorecard.html");
const OUT_DIR = resolve(HERE, "out");
mkdirSync(OUT_DIR, { recursive: true });

const port = 9550 + Math.floor(Math.random() * 200);
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "perence-pro6000-card-"))}`,
    "--allow-file-access-from-files",
    "--hide-scrollbars",
    "--window-size=2040,2000",
  ],
  { stdio: "ignore" }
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
    const message = JSON.parse(event.data);
    const done = waiting.get(message.id);
    if (!done) return;
    waiting.delete(message.id);
    if (message.error) done.reject(new Error(message.error.message));
    else done.resolve(message.result);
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
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };

  for (const theme of ["dark", "light"]) {
    await send("Emulation.setDeviceMetricsOverride", {
      width: 2040,
      height: 2000,
      deviceScaleFactor: 2,
      mobile: false,
    });
    const url = pathToFileURL(PAGE_PATH).href + (theme === "light" ? "?theme=light" : "");
    await send("Page.navigate", { url });
    for (let i = 0; i < 100; i++) {
      const ok = await evaluate("typeof window.scorecardReady !== 'undefined' && document.readyState === 'complete'").catch(() => false);
      if (ok) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    const dims = await evaluate("window.scorecardReady");
    await send("Emulation.setDeviceMetricsOverride", {
      width: dims.width,
      height: dims.height,
      deviceScaleFactor: 2,
      mobile: false,
    });
    await new Promise((r) => setTimeout(r, 100));

    // 1. High-DPI PNG (2x)
    const { data: pngData } = await send("Page.captureScreenshot", {
      format: "png",
      clip: { x: 0, y: 0, width: dims.width, height: dims.height, scale: 1 },
    });
    const pngFile = theme === "dark" ? "pro6000_4way_scorecard_dark.png" : "pro6000_4way_scorecard_light.png";
    const pngDest = join(OUT_DIR, pngFile);
    writeFileSync(pngDest, Buffer.from(pngData, "base64"));
    console.log(`Rendered ${pngDest} (${dims.width * 2}x${dims.height * 2})`);

    // 2. Single-page exact-fit vector PDF (96 CSS px = 1 inch)
    const paperWidth = +(dims.width / 96).toFixed(4);
    const paperHeight = +(dims.height / 96).toFixed(4);
    const { data: pdfData } = await send("Page.printToPDF", {
      printBackground: true,
      preferCSSPageSize: false,
      paperWidth,
      paperHeight,
      marginTop: 0,
      marginBottom: 0,
      marginLeft: 0,
      marginRight: 0,
      scale: 1,
      pageRanges: "1",
    });
    const suffix = theme === "dark" ? "Dark" : "Light";
    const pdfDest = join(OUT_DIR, `Perence_PRO6000_4Way_Benchmark_${suffix}.pdf`);
    writeFileSync(pdfDest, Buffer.from(pdfData, "base64"));
    console.log(`Rendered ${pdfDest} (${paperWidth}x${paperHeight} in, 1 page)`);
  }
} finally {
  if (ws) ws.close();
  chrome.kill();
}
