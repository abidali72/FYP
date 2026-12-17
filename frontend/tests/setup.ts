import "@testing-library/jest-dom/vitest";
import { configure } from "@testing-library/dom";
import { afterEach, beforeEach } from "vitest";

// Pages are lazy-loaded (React.lazy route chunks); on slow disks/CI the chunk
// can take well over the 1s default async-util timeout to mount, which made
// workflow tests flake with "unable to find element" after route splits.
configure({ asyncUtilTimeout: 15_000 });

function installMatchMediaMock() {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    configurable: true,
    value: (query: string) => ({
      matches: query === "(prefers-color-scheme: dark)",
      media: query,
      onchange: null,
      addListener: () => undefined,
      removeListener: () => undefined,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      dispatchEvent: () => false,
    }),
  });
}

if (typeof URL.createObjectURL !== "function") {
  Object.defineProperty(URL, "createObjectURL", {
    writable: true,
    configurable: true,
    value: () => "blob:test-preview",
  });
}

if (typeof URL.revokeObjectURL !== "function") {
  Object.defineProperty(URL, "revokeObjectURL", {
    writable: true,
    configurable: true,
    value: () => undefined,
  });
}

if (
  typeof SVGElement !== "undefined" &&
  typeof (SVGElement.prototype as unknown as { createSVGRect?: unknown })
    .createSVGRect !== "function"
) {
  Object.defineProperty(SVGElement.prototype, "createSVGRect", {
    writable: true,
    configurable: true,
    value: () => ({ x: 0, y: 0, width: 0, height: 0 }),
  });
}

installMatchMediaMock();

// jsdom exposes scrollTo but has no layout or scrolling implementation.
window.scrollTo = () => undefined;

beforeEach(() => {
  installMatchMediaMock();
});

afterEach(() => {
  window.localStorage.clear();
  document.documentElement.classList.remove("dark");
  document.documentElement.style.colorScheme = "";
});
