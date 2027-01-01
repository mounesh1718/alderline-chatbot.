import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const vite = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "silent" });
try {
  const { default: App, Sources, Answer } = await vite.ssrLoadModule("/src/App.jsx");
  const html = renderToStaticMarkup(React.createElement(Sources, { sources: [{
    id: "S1", source_file: "Alderline_Store_Return_and_Privacy_Policy.pdf",
    section: "Standard return window", page_start: 1, page_end: 1,
  }] }));
  assert.match(html, /\[S1\]/);
  assert.match(html, /Standard return window/);
  assert.match(html, /Alderline_Store_Return_and_Privacy_Policy\.pdf/);
  assert.match(html, /Page 1/);
  const web = renderToStaticMarkup(React.createElement(Sources, { sources: [{
    id: "W1", kind: "web", title: "Python documentation", url: "https://www.python.org/",
  }] }));
  assert.match(web, /\[W1\]/);
  assert.match(web, /href="https:\/\/www\.python\.org\/"/);
  assert.match(web, /Python documentation/);
  assert.equal(renderToStaticMarkup(React.createElement(Sources, { sources: [] })), "");
  const answer = renderToStaticMarkup(React.createElement(Answer, { text: "**Conditions**\n\n* First item [S1]\n* Second item" }));
  assert.match(answer, /<strong>Conditions<\/strong>/);
  assert.match(answer, /<ul>/);
  assert.match(answer, /<li>First item \[S1\]<\/li>/);
  assert.match(answer, /<li>Second item<\/li>/);
  const light = renderToStaticMarkup(React.createElement(App));
  assert.match(light, /app-shell light/);
  assert.match(light, /Switch to dark mode/);
  assert.match(light, /Start voice input/);
  assert.doesNotMatch(light, /Return an item|Damaged items/);
  globalThis.localStorage = { getItem: () => "dark" };
  const dark = renderToStaticMarkup(React.createElement(App));
  delete globalThis.localStorage;
  assert.match(dark, /app-shell dark/);
  assert.match(dark, /Switch to light mode/);
  console.log("Answer formatting, source display and theme tests passed.");
} finally {
  await vite.close();
}
