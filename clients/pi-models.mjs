// Writes a Colab/Kaggle provider from pi.models.json into pi's models.json; other providers are kept.
//   node pi-models.mjs <pi.models.json> <server-url> <context> [provider]
// provider defaults to "colab". qpi passes "colab-<shell pid>" with its own launch's URL and exact
// context, so sessions running at the same time don't overwrite each other's settings (pi rereads
// models.json, e.g. for a subagent or /model). Entries of shells that have exited are removed.
// pi.models.json offers Qwen's three thinking levels, low/medium/xhigh; pi's other levels are hidden
// and clamp to the nearest of them (off -> low, high -> xhigh).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [template, url, context, name = "colab"] = process.argv.slice(2);
if (!template || !url || !context) {
  console.error("usage: node pi-models.mjs <pi.models.json> <server-url> <context> [provider]");
  process.exit(2);
}
const dir = process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".pi", "agent");
const file = path.join(dir, "models.json");

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e.code === "EPERM";
  }
}

// Launches started at the same moment take turns, or one would write back the file without the other's entry.
fs.mkdirSync(dir, { recursive: true });
const lock = `${file}.lock`;
for (let i = 0; ; i++) {
  try {
    fs.closeSync(fs.openSync(lock, "wx"));
    break;
  } catch (e) {
    if (e.code !== "EEXIST") throw e;
    try {
      if (Date.now() - fs.statSync(lock).mtimeMs > 10000) fs.unlinkSync(lock);   // left by a killed run
    } catch {}
    if (i > 200) throw new Error(`${lock} is held; remove it if no qpi is starting`);
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
  }
}
process.on("exit", () => { try { fs.unlinkSync(lock); } catch {} });

const config = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
const provider = JSON.parse(fs.readFileSync(template, "utf8")).providers.colab;
provider.baseUrl = `${url.replace(/\/+$/, "")}/v1`;
for (const model of provider.models) model.contextWindow = Number(context);
const providers = {};
for (const [key, value] of Object.entries(config.providers || {})) {
  const m = key.match(/^colab-(\d+)$/);
  if (!m || alive(Number(m[1]))) providers[key] = value;
}
providers[name] = provider;
config.providers = providers;

const tmp = `${file}.${process.pid}.tmp`;
fs.writeFileSync(tmp, JSON.stringify(config, null, 2) + "\n");
fs.renameSync(tmp, file);   // a pi reading it never sees half a file
