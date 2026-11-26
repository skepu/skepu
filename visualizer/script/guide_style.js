// guide_style.js — the style that SkeVU gives the pages of the user guide, in its own window (guide_view.js) and in the panel of the VS Code extension
// (src/guideLinks.ts). It imports nothing: the package of the extension has it by name (.vscodeignore).
'use strict';

export const DEFAULT_TEXT_SIZE = 14;   // px
const BODY_REM = 0.9375;   // the guide's text, of its root size

// The guide is light only: a dark rendering inverts it, which keeps the hues, and inverts the pictures back, on their own background
const INVERSION = 'invert(0.9) hue-rotate(180deg)';   // as the frame's in beta.css
const picturesBack = scope => `
${scope}img { filter: invert(1) hue-rotate(180deg); background-color: #fff; }`;

// Justified paragraphs, except in tables and captions. Wrapped code lines indent past the 4em line number; heading signatures wrap too.
const TEXT_AND_CODE = `
p { text-align: justify; hyphens: auto; }
td p, th p, figcaption p { text-align: start; hyphens: manual; }
code { hyphens: manual; }
pre, pre > code.sourceCode { white-space: pre-wrap !important; overflow-wrap: anywhere; }
pre > code.sourceCode > span { padding-left: 2em; text-indent: -2em; }
pre.numberSource > code.sourceCode > span { padding-left: 6em; text-indent: -6em; }
pre > code.sourceCode > span > * { text-indent: 0; }
:is(h1, h2, h3, h4, h5, h6) { overflow-wrap: anywhere; }
:is(h1, h2, h3, h4, h5, h6) code { white-space: pre-wrap !important; }`;

/** The style of a page in a window of `size` px text; `inverted`: the window inverts the page, and the pictures are turned back. */
export const guideStyle = (size, inverted = false) => `
html { font-size: ${+(size / BODY_REM).toFixed(2)}px !important; }
body, p, li { line-height: 1.45 !important; }${TEXT_AND_CODE}
@media (max-width: 991px) {
  main { grid-column: 1 / -1 !important; padding-left: 16px !important; padding-right: 16px !important; }
}${inverted ? picturesBack('') : ''}`;

// the classes that the editor gives the body of a webview
const DARK_THEME = 'html:has(body:is(.vscode-dark, .vscode-high-contrast:not(.vscode-high-contrast-light)))';

/** The style of a page in a panel of the editor, which inverts itself in a dark theme and has none of the editor's side padding. */
export const editorGuideStyle = (size = DEFAULT_TEXT_SIZE) => `${guideStyle(size)}
body { padding-left: 0; padding-right: 0; }
${DARK_THEME} { filter: ${INVERSION}; background: #fff; }${picturesBack(DARK_THEME + ' ')}`;
