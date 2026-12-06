import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const headers = readFileSync(join(__dirname, "../../public/_headers"), "utf8");
const csp = headers.match(/Content-Security-Policy: (.+)/)![1];
const directive = (name: string) => (csp.split(";").map((d) => d.trim()).find((d) => d.startsWith(`${name} `)) ?? "").split(/\s+/).slice(1);

describe("the page's security policy", () => {
  it("allows exactly Cloudflare Web Analytics' beacon besides Echo's own origin", () => {
    expect(directive("script-src")).toEqual(["'self'", "'wasm-unsafe-eval'", "https://static.cloudflareinsights.com"]);
    expect(directive("connect-src")).toEqual(["'self'", "https://cloudflareinsights.com"]);
    expect(directive("default-src")).toEqual(["'self'"]);
  });
  it("has no wildcard and no inline script", () => {
    expect(csp).not.toMatch(/\*/);
    expect(directive("script-src")).not.toContain("'unsafe-inline'");
    expect(directive("script-src")).not.toContain("'unsafe-eval'");
  });
});
