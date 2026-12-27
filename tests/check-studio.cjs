// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
    }
    const unlabelled = await page.locator("input,select,textarea").evaluateAll(fields =>
      fields.filter(field => field.type !== "hidden" && !field.labels?.length &&
        !field.getAttribute("aria-label") && !field.getAttribute("aria-labelledby"))
        .map(field => field.id || field.tagName));
    assert.deepEqual(unlabelled, [], "Missing label");
    const ready = phase => page.waitForFunction(value => {
      const image = document.querySelector("#view");
      return image.complete && image.naturalWidth === 960 && image.naturalHeight === 540 &&
        Number(new URL(image.src).searchParams.get("phase")) === value &&
        document.querySelectorAll('a[aria-disabled="false"][href]').length === 2;
    }, phase);
    const change = value => page.locator("#phase").evaluate((slider, value) => {
      slider.value = value;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      return ["#pngBtn", "#jsonBtn"].every(name => {
        const a = document.querySelector(name);
        return !a.hasAttribute("href") && a.getAttribute("aria-disabled") === "true";
      });
    }, value);
    await ready(0);
    // Force an old response to arrive after the current preview.
    let held;
    await page.route(root.origin + "/api/analyze?*", async route => {
      const phase = Number(new URL(route.request().url()).searchParams.get("phase"));
      if (phase === 0.25) held = route;
      else if (phase === 0.75) await route.fulfill({ status: 503, body: "unavailable" });
      else await route.continue();
    });
    const older = page.waitForRequest(r => r.url().includes("/api/analyze?"));
    assert.ok(await change("0.25"));
    await older;
    assert.ok(await change("0.5"));
    await ready(0.5);
    const oldResponse = page.waitForResponse(r => r.url() === held.request().url());
    await held.fulfill({ status: 503, body: "late failure" });
    await (await oldResponse).finished();
    const [png, json, preview] = await page.evaluate(() => [
      document.querySelector("#pngBtn").href, document.querySelector("#jsonBtn").href,
      document.querySelector("#view").src
    ]);
    for (const url of [png, json, preview]) {
      assert.equal(new URL(url).origin, root.origin);
      const params = new URL(url).searchParams;
      params.delete("download");
      assert.equal(params.toString(), new URL(preview).searchParams.toString());
      assert.equal(Number(params.get("phase")), 0.5);
    }
    const result = await page.request.get(json);
    assert.equal((await result.json()).phase, 0.5);
    const image = await page.request.get(png);
    assert.deepEqual(await image.body(), await (await page.request.get(preview)).body());
    assert.ok(await change("0.75"));
    await page.waitForFunction(() => document.querySelector("#status").textContent.includes("failed"));
    assert.equal(await page.locator("#pngBtn[href], #jsonBtn[href]").count(), 0);
    await page.locator("#resetBtn").click();
    await ready(0);
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
