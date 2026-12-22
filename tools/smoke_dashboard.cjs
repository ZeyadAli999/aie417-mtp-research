/* Browser smoke test for the local review dashboard. */
const { chromium } = require(process.env.AIE417_PLAYWRIGHT || "playwright");
const assert = require("node:assert/strict");
const { mkdir, writeFile } = require("node:fs/promises");
const path = require("node:path");

async function main() {
  const [screenshots, base = "http://127.0.0.1:8174", offline = "http://127.0.0.1:8175", receipt] = process.argv.slice(2);
  const browser = await chromium.launch({ executablePath: process.env.AIE417_BROWSER });
  await mkdir(screenshots, { recursive: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
    const errors = [];
    const externalRequests = [];
    await page.route("**/*", route => {
      const url = new URL(route.request().url());
      if (url.origin === base || url.origin === offline) return route.continue();
      externalRequests.push(url.origin);
      return route.abort();
    });
    page.on("pageerror", error => errors.push(error.message));
    const views = {
      overview: "Does gradient alignment help",
      architecture: "One causal trunk",
      runs: "Experiment explorer",
      learning: "Learning curves",
      controller: "Auxiliary gradient",
      test: "Held-out evaluation",
      calibration: "Calibrated V2",
      cache: "Key–value cache",
      demo: "Project checkpoint",
      evidence: "Evidence and reproduction",
    };
    await page.goto(base);
    await page.getByText("Study index", { exact: true }).waitFor();
    for (const [route, title] of Object.entries(views)) {
      await page.locator("nav a[href='#" + route + "']").click();
      await page.getByRole("heading", { level: 1 }).filter({ hasText: title }).waitFor();
      assert.equal(await page.locator("nav [aria-current]").count(), 1);
      for (const img of await page.locator("main img").all()) {
        await img.evaluate(el => el.decode());
      }
      if (["overview", "runs", "controller", "cache"].includes(route)) {
        await page.screenshot({ path: path.join(screenshots, route + ".png") });
      }
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 1366);
    }
    await page.locator("nav a[href='#runs']").click();
    await page.waitForFunction(() => document.querySelectorAll("#run-table tbody tr").length === 31);
    await page.getByLabel("Cohort").selectOption("P2-011B");
    assert.equal(await page.locator("#run-table tbody tr").count(), 6);
    await page.getByLabel("Seed").selectOption("503");
    assert.equal(await page.locator("#run-table tbody tr").count(), 2);
    const source = await page.locator("#run-table a").first().getAttribute("href");
    assert.equal((await page.request.get(base + source)).status(), 200);
    await page.locator("nav a[href='#test']").click();
    await page.getByRole("heading", { name: "Held-out evaluation", exact: true }).waitFor();
    assert.equal(await page.locator("tbody tr").count(), 15);
    await page.locator("nav a[href='#cache']").click();
    await page.getByText("Inspect individual workloads").click();
    assert.equal(await page.locator("details tbody tr").count(), 41);

    await page.locator("nav a[href='#demo']").click();
    await page.getByRole("heading", { name: "Project checkpoint demonstration" }).waitFor();
    const prompt = "In the laboratory, the researchers recorded";
    await page.getByRole("textbox", { name: "Prompt", exact: true }).fill(prompt);
    await page.getByLabel("New tokens").fill("8");
    const outputs = [];
    for (const model of ["ntp", "mtp", "ga_mtp"]) {
      await page.getByLabel("Verified checkpoint").selectOption(model);
      const responsePromise = page.waitForResponse(r => r.url().endsWith("/api/generate"), { timeout: 90000 });
      await page.getByRole("button", { name: "Run both modes" }).click();
      const response = await responsePromise;
      assert.equal(response.status(), 200);
      const result = await response.json();
      assert.equal(result.variant, model);
      assert.equal(result.prompt, prompt);
      assert.equal(result.exact, true);
      assert.deepEqual(result.cached.token_ids, result.uncached.token_ids);
      assert.equal(result.cached.token_ids.length, 8);
      for (const mode of ["cached", "uncached"]) {
        assert.ok(result[mode].text.trim().length);
        assert.ok(Number.isFinite(result[mode].milliseconds) && result[mode].milliseconds > 0);
        assert.ok(result[mode].tokens_per_second > 0);
      }
      await page.getByText("Exact token match").waitFor();
      await page.locator("#generation-result .continuation").first().waitFor();
      outputs.push(result);
    }
    await page.screenshot({ path: path.join(screenshots, "demo-live.png") });
    if (receipt) {
      await writeFile(receipt, JSON.stringify({browserNetwork: "loopback only", runs: outputs}, null, 2) + "\n");
    }
    const invalid = await page.request.post(base + "/api/generate", { data: {variant:"ntp",prompt:"Test",tokens:0} });
    assert.equal(invalid.status(), 400);
    assert.equal((await page.request.get(base + "/.git")).status(), 404);
    assert.equal((await page.request.get(base + "/paper/final/manuscript.pdf")).status(), 200);

    await page.setViewportSize({ width: 1280, height: 720 });
    for (const [route, filename] of [["overview", "projector-overview.png"], ["learning", "projector-learning.png"], ["cache", "projector-cache.png"]]) {
      await page.locator("nav a[href='#" + route + "']").click();
      await page.getByRole("heading", { level: 1 }).filter({ hasText: views[route] }).waitFor();
      for (const img of await page.locator("main img").all()) await img.evaluate(el => el.decode());
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 1280);
      await page.screenshot({ path: path.join(screenshots, filename) });
    }
    await page.goto(offline + "/#demo");
    await page.getByText("Study index", { exact: true }).waitFor();
    await page.getByText("Offline evidence mode", { exact: true }).waitFor();
    assert.equal(await page.getByRole("button", { name: "Run both modes" }).count(), 0);
    assert.equal((await page.request.post(offline + "/api/generate",{data:{}})).status(), 404);
    await page.getByText("Show archived outputs from all three models").click();
    await page.waitForFunction(() => document.querySelectorAll("#archived-output article").length === 3);
    assert.equal(await page.locator("#archived-output").getByText("Exact token match").count(), 3);
    await page.screenshot({ path: path.join(screenshots, "projector-offline.png") });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: path.join(screenshots, "demo-offline-mobile.png") });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    assert.deepEqual(externalRequests, []);
    assert.deepEqual(errors, []);
    console.log("PASS: ten views, figure loads, 31 runs, combined filters, source links, 15 held-out rows,");
    console.log("PASS: custom prompt, three verified CPU models, exact cached/uncached IDs, positive measured durations and no external network requests.");
    console.log("PASS: 41 benchmark workloads, invalid input, three offline outputs, 1366x768 laptop, 1280x720 projector and mobile layout.");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
