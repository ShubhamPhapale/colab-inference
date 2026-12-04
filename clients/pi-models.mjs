// Writes the "colab" provider from pi.models.json into pi's models.json; other providers are kept.
// qpi runs it before every launch with the server it picked:
//   node pi-models.mjs <pi.models.json> <server-url> <context>
// pi.models.json offers Qwen's three thinking levels, low/medium/xhigh; pi's other levels are hidden
// and clamp to the nearest of them (off -> low, high -> xhigh).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [template, url, context] = process.argv.slice(2);
if (!template || !url || !context) {
  console.error("usage: node pi-models.mjs <pi.models.json> <server-url> <context>");
  process.exit(2);
}
const dir = process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".pi", "agent");
const file = path.join(dir, "models.json");

const config = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
const colab = JSON.parse(fs.readFileSync(template, "utf8")).providers.colab;
colab.baseUrl = `${url.replace(/\/+$/, "")}/v1`;
for (const model of colab.models) model.contextWindow = Number(context);
config.providers = { ...config.providers, colab };

fs.mkdirSync(dir, { recursive: true });
fs.writeFileSync(file, JSON.stringify(config, null, 2) + "\n");
