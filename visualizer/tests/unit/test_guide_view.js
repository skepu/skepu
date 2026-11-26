// test_guide_view.js — the text size of the user guide's window (script/guide_view.js).
import { describe, it, expect } from 'vitest';

globalThis.window = globalThis;
const { TEXT_SIZES, nextTextSize } = await import('../../script/guide_view.js');
const { guideStyle, editorGuideStyle, DEFAULT_TEXT_SIZE } = await import('../../script/guide_style.js');

describe('the text size of the guide', () => {
  it('steps through the sizes and stops at the ends', () => {
    expect(nextTextSize(14, 1)).toBe(15);
    expect(nextTextSize(14, -1)).toBe(13);
    expect(nextTextSize(TEXT_SIZES[0], -1)).toBe(TEXT_SIZES[0]);
    expect(nextTextSize(TEXT_SIZES.at(-1), 1)).toBe(TEXT_SIZES.at(-1));
  });
  it('goes from a size between the steps to the next one', () => expect([nextTextSize(17, 1), nextTextSize(17, -1)]).toEqual([18, 16]));
  it('turns the pictures back only where the frame is inverted', () => {
    expect(guideStyle(14)).not.toContain('invert(');
    expect(guideStyle(14, true)).toContain('img { filter: invert(1)');
  });
  it('justifies the paragraphs and wraps the code', () => {
    const style = guideStyle(14);
    expect(style).toContain('p { text-align: justify;');
    expect(style).toContain('white-space: pre-wrap !important;');
  });
  it('sets the root size that gives the text that size, and the margins of a narrow page only', () => {
    const style = guideStyle(15);
    expect(style).toContain('html { font-size: 16px !important; }');
    expect(style.indexOf('padding-left: 16px')).toBeGreaterThan(style.indexOf('@media (max-width'));
  });
  it('inverts the page of the editor\'s panel in a dark theme only, with the pictures turned back', () => {
    const style = editorGuideStyle();
    expect(style).toContain(guideStyle(DEFAULT_TEXT_SIZE));
    for (const line of style.split('\n').filter(l => l.includes('filter:'))) expect(line).toMatch(/^html:has\(body:is\(\.vscode-dark, /);
    expect(style.match(/filter:/g)).toHaveLength(2);
  });
});
