import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ProblemTitle, plainTitle } from "./problem-title";

describe("ProblemTitle", () => {
  it("renders inline backtick spans as monospace code elements", () => {
    const html = renderToStaticMarkup(createElement(ProblemTitle, { text: "Masks and `where`" }));
    expect(html).toContain("Masks and <code");
    expect(html).toContain(">where</code>");
    expect(html).not.toContain("`");
  });

  it("leaves plain titles untouched", () => {
    const html = renderToStaticMarkup(createElement(ProblemTitle, { text: "Sorting and Unsorting" }));
    expect(html).toBe("Sorting and Unsorting");
  });

  it("strips backticks in plainTitle for tooltips and labels", () => {
    expect(plainTitle("A Layer Plan from `config.json`")).toBe("A Layer Plan from config.json");
    expect(plainTitle("Masks from `arange`")).toBe("Masks from arange");
  });
});
