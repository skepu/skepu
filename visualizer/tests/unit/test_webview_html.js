// test_webview_html.js — an editor webview page is skevu1.html adapted by src/webviewHtml.ts: the content security policy, the extension folder as the
// URL base, a nonce on every script, the viewer script, and no browser-only parts.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildWebviewHtml, contentSecurityPolicy } from '../../src/webviewHtml.ts';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../..');
const index = readFileSync(join(ROOT, 'skevu1.html'), 'utf8');
const page = { baseUri: 'https://file+.vscode-resource.vscode-cdn.net/ext', cspSource: 'https://*.vscode-cdn.net', nonce: 'N0nce',
               entryScript: 'dist/skevu.js', skevu: { dagreWorker: 'https://x/dagre-worker.js', elkWorker: 'https://x/elk.js' } };
const html = buildWebviewHtml(index, page);
const count = (re, s = html) => (s.match(re) ?? []).length;

describe('the page of the webview', () => {
    it('has the policy and the base before everything with a URL', () => {
        const csp = html.indexOf('Content-Security-Policy'), base = html.indexOf('<base '), first = html.search(/<(script|link)\b/);
        expect(csp).toBeGreaterThan(0);
        expect(csp).toBeLessThan(first);
        expect(base).toBeLessThan(first);
        expect(html).toContain('<base href="https://file+.vscode-resource.vscode-cdn.net/ext/">');
    });

    it('lets scripts run only by the nonce, and has no inline handlers', () => {
        expect(contentSecurityPolicy('S', 'N')).toContain("script-src 'nonce-N';");
        expect(contentSecurityPolicy('S', 'N')).not.toMatch(/script-src[^;]*unsafe/);
        expect(contentSecurityPolicy('S', 'N')).toContain("default-src 'none'");
        expect(contentSecurityPolicy('S', 'N')).not.toMatch(/(img|connect|font|worker)-src[^;]*unsafe/);
        expect(count(/<script\b/g)).toBeGreaterThan(5);
        expect(count(/<script\b(?![^>]*nonce="N0nce")/g)).toBe(0);
        expect(html.match(/\son[a-z]+\s*=\s*["']/gi) ?? []).toEqual([]);
    });

    it('marks the page as the editor\'s, which has no source pane, no loading in the Trace menu and an Info Panel item instead of Source Panel', () => {
        expect(html).toMatch(/<html class="editor"/);
        expect(index).not.toMatch(/<html class="editor"/);
        const only = (variant) => [...index.matchAll(new RegExp(`data-only="${variant}"[^>]*>([^<]*)`, 'g'))];
        expect(index).toMatch(/<button class="menu-title">Trace<\/button>\s*<div class="dropdown">\s*(<!--[^>]*-->\s*)*<div id="examples-submenu-placeholder" data-only="web">/);
        expect(index).toMatch(/data-only="web" data-click="stop">\s*<div class="menu-form-row">\s*<label>Trace File</);
        expect(index).toMatch(/id="menu-check-source"[^>]*data-only="web"/);
        expect(index).toMatch(/id="menu-check-info"[^>]*data-only="editor"/);
        expect(only('web').length).toBeGreaterThanOrEqual(6);
        const css = readFileSync(join(ROOT, 'style/main.css'), 'utf8');
        expect(css).toContain('html.editor #cpp_container');
        expect(css).toContain('html.editor [data-only="web"]');
    });

    it('has none of the parts for a browser, and the script of the viewer last', () => {
        expect(html).not.toContain('data-variant="web"');
        expect(html).not.toContain('worker-loader-web');
        expect(html).not.toContain('main_web.js');
        expect(html).not.toContain('designer.html');
        expect(html).not.toContain('href="."');
        const scripts = [...html.matchAll(/<script\b[^>]*src="([^"]*)"/g)].map(m => m[1]);
        expect(scripts[scripts.length - 1]).toBe('dist/skevu.js');
        expect(scripts).toContain('./static/cytoscape/cytoscape.min.js');
    });

    it('tells the viewer where the extension has its parts, before the viewer runs', () => {
        const config = html.match(/window\.skevu = (\{.*?\});<\/script>/)[1];
        expect(JSON.parse(config)).toEqual({ traceLineRanges: [], dagreWorker: 'https://x/dagre-worker.js', elkWorker: 'https://x/elk.js' });
        expect(html.indexOf('window.skevu =')).toBeLessThan(html.indexOf('src="dist/skevu.js"'));
    });

    it('keeps the markup of the viewer: balanced, with the controls and the panes', () => {
        expect(count(/<div\b/g)).toBe(count(/<\/div>/g));
        expect(count(/data-click=/g)).toBeGreaterThan(50);
        for (const id of ['cy', 'legend', 'gantt-pane', 'info_window', 'cpp_tab_bar', 'menu-check-definitions'])
            expect(html).toContain(`id="${id}"`);
    });
});
