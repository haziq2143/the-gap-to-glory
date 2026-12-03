// Copy the Python pipeline's outputs into the dashboard and convert the one
// CSV the UI needs into JSON. The copies are committed, so `npm run build`
// works on a machine that has never run Python.
//
// Source: ../data/outputs (gitignored, produced by `python -m gap2glory ...`)
// Target: ./data          (committed)

import { access, copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const dashboard = resolve(here, "..");
const source = resolve(dashboard, "..", "data", "outputs");
const target = join(dashboard, "data");

const COPY = [
  "readiness_index.json",
  "response_surface.json",
  "cv_metrics.json",
  "forward_metrics.json",
];

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function parseCsv(text) {
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  const header = headerLine.split(",").map((cell) => cell.trim());
  return lines
    .filter((line) => line.trim().length > 0)
    .map((line) => {
      const cells = line.split(",");
      const row = {};
      header.forEach((key, index) => {
        const raw = (cells[index] ?? "").trim();
        if (raw === "") {
          row[key] = null;
        } else if (raw !== "" && Number.isFinite(Number(raw))) {
          row[key] = Number(raw);
        } else {
          row[key] = raw;
        }
      });
      return row;
    });
}

async function main() {
  await mkdir(target, { recursive: true });

  if (!(await exists(source))) {
    const present = await Promise.all(
      [...COPY, "ablation.json"].map((name) => exists(join(target, name)))
    );
    if (present.every(Boolean)) {
      console.warn(
        `[sync] ${source} not found; keeping the committed copies in dashboard/data.`
      );
      return;
    }
    throw new Error(
      `[sync] ${source} not found and dashboard/data is incomplete. ` +
        "Run the Python pipeline first, or restore dashboard/data from git."
    );
  }

  for (const name of COPY) {
    await copyFile(join(source, name), join(target, name));
    console.log(`[sync] ${name}`);
  }

  const ablation = parseCsv(
    await readFile(join(source, "ablation.csv"), "utf8")
  );
  await writeFile(
    join(target, "ablation.json"),
    JSON.stringify(ablation, null, 2),
    "utf8"
  );
  console.log(`[sync] ablation.csv -> ablation.json (${ablation.length} rows)`);
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
