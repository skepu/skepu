// test_page_parity.js — an item that skevu1.html and index.html both have is the same item.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';

const items = name => {
    const page = readFileSync(new URL(`../../${name}`, import.meta.url), 'utf8');
    const found = new Map();
    for (const [, , attributes, content] of page.matchAll(/<(button|div)\b([^>]*\bdata-(?:ctrl|click)="[^>]*)>(.*?)(?=<\/\1>)/gs)) {
        if (/class="node-type"/.test(attributes)) continue;   // the icons of the menu bar repeat items of the Nodes menu
        const attribute = a => attributes.match(new RegExp(`${a}="([^"]*)"`))?.[1];
        const key = attribute('data-ctrl') ? `${attribute('data-ctrl')} ${attribute('data-value') ?? ''}`.trim() : `${attribute('data-click')} ${attribute('id') ?? ''}`.trim();
        const label = content.replace(/<span class="menu-(?:icon|arrow)">.*?<\/span>/g, '').replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).join(' ');
        found.set(key, { label, title: attribute('title'), needs: attribute('data-needs'), lock: attribute('data-lock') });
    }
    return found;
};

// the items that differ on purpose
const OWN = ['stop', 'renderImage menuClose', 'toggleMenubar', 'toggleProgressBar menuClose menu-check-progress'];

describe('the menu items of both pages', () => {
    const page = items('skevu1.html'), beta = items('index.html');
    const shared = [...page.keys()].filter(key => beta.has(key));

    it('are found', () => expect(shared.length).toBeGreaterThan(100));

    it.each(shared.filter(key => !OWN.includes(key)))('%s', key => expect(beta.get(key)).toEqual(page.get(key)));

    it('lists as different only what is', () => {
        for (const key of OWN) expect(beta.get(key), key).not.toEqual(page.get(key));
    });
});
