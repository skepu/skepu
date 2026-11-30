// test_clear_state.js — View › Clear All State and Data and `?reset` (script/clear_state.js).
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { DB_NAME, STORE } from '../../script/session_store.js';

const read = path => readFileSync(new URL('../../' + path, import.meta.url), 'utf8');
const source = read('script/clear_state.js');

const KEPT = { 'quarto-persistent-tabsets-data': '{}' };
const OWN = { 'skepu-visualizer-settings-v1-beta': '{}', 'skevu-notes:ab': '{}', 'skevu-designer-v1': '{}' };

const storage = entries => {
    const map = new Map(Object.entries(entries));
    return { map, get length() { return map.size; }, key: i => [...map.keys()][i], removeItem: k => map.delete(k) };
};

/** An IndexedDB whose database `holds` its store, lacks it ('no-store'), is not there ('none') or is never answered for ('silent'). */
function database(holds, page) {
    const later = fn => queueMicrotask(fn);
    return {
        open(name) {
            const req = {};
            if (holds === 'silent') return req;
            later(() => {
                if (holds === 'none') {
                    req.transaction = { abort: () => later(() => req.onerror({ preventDefault() {} })) };
                    req.onupgradeneeded();
                    return;
                }
                req.result = {
                    objectStoreNames: { contains: () => holds === 'store' },
                    close() {},
                    transaction: store => { const all = { objectStore: () => ({ clear: () => { page.emptied.push(`${name}/${store}`); later(() => all.oncomplete()); } }) }; return all; },
                };
                req.onsuccess();
            });
            return req;
        },
        deleteDatabase(name) { const req = {}; page.deleted.push(name); later(() => req.onsuccess()); return req; },
    };
}

/** Runs the script in a page at `search`; `answer`: to its question. */
function run({ search = '', hash = '', answer = true, blocked = false, holds = 'store' } = {}) {
    const page = { asked: 0, emptied: [], deleted: [], timers: [], address: null, left: null,
                   local: storage({ ...OWN, ...KEPT }), session: storage({ 'skevu-session-id': 'a', 'skevu-upload-kept': '1', other: '1' }) };
    const refused = () => { throw new Error('blocked'); };
    const env = {
        window: {},
        confirm: () => { page.asked++; return answer; },
        location: { pathname: '/index-beta.html', search, hash, replace: url => { page.left = url; } },
        history: { state: null, replaceState: (state, title, url) => { page.address = url; } },
        localStorage: blocked ? null : page.local,
        sessionStorage: blocked ? null : page.session,
        indexedDB: blocked ? { open: refused } : database(holds, page),
        setTimeout: fn => page.timers.push(fn),
    };
    new Function(...Object.keys(env), source)(...Object.values(env));
    return { ...page, page, menu: env.window.menuClearAll };
}

const keys = store => [...store.map.keys()];

describe('a page without ?reset', () => {
    it('is left alone', () => {
        const page = run({ search: '?example=2' });
        expect([page.page.asked, page.page.address, keys(page.local).length, page.emptied]).toEqual([0, null, 4, []]);
    });
});

describe('?reset', () => {
    it('removes the keys of SkeVU and the designer at once, and leaves the keys of others', () => {
        const page = run({ search: '?reset' });
        expect(keys(page.local)).toEqual(Object.keys(KEPT));
        expect(keys(page.session)).toEqual(['other']);
        expect(page.page.address).toBe('/index-beta.html');
    });
    it('empties the store of the kept files, without deleting the database', async () => {
        const page = run({ search: '?reset' });
        await new Promise(resolve => setTimeout(resolve));
        expect([page.emptied, page.deleted]).toEqual([[`${DB_NAME}/${STORE}`], []]);
    });
    it('keeps everything if the question is declined', () => {
        const page = run({ search: '?reset', answer: false });
        expect([page.page.asked, keys(page.local).length, page.emptied, page.page.address]).toEqual([1, 4, [], '/index-beta.html']);
    });
    it('leaves the rest of the address', () => {
        expect(run({ search: '?example=2&reset', hash: '#x' }).page.address).toBe('/index-beta.html?example=2#x');
    });
    it('goes on where a store cannot be used', () => {
        expect(run({ search: '?reset', blocked: true }).page.address).toBe('/index-beta.html');
    });
});

describe('the menu item', () => {
    it('clears and loads the page anew', async () => {
        const page = run({ hash: '#example=horner' });
        await page.menu();
        expect([keys(page.local), page.emptied.length, page.page.left]).toEqual([Object.keys(KEPT), 1, '/index-beta.html']);
    });
    it('deletes a database that lacks its store', async () => {
        const page = run({ holds: 'no-store' });
        await page.menu();
        expect([page.deleted, page.page.left]).toEqual([[DB_NAME], '/index-beta.html']);
    });
    it('makes no database where there is none', async () => {
        const page = run({ holds: 'none' });
        await page.menu();
        expect([page.emptied, page.deleted, page.page.left]).toEqual([[], [], '/index-beta.html']);
    });
    it('loads the page anew although the database is not answered for', async () => {
        const page = run({ holds: 'silent' });
        const done = page.menu();
        expect(page.page.left).toBe(null);
        page.timers.forEach(fire => fire());
        await done;
        expect([keys(page.local), page.page.left]).toEqual([Object.keys(KEPT), '/index-beta.html']);
    });
    it('does nothing if the question is declined', async () => {
        const page = run({ answer: false });
        await page.menu();
        expect([keys(page.local).length, page.emptied, page.page.left]).toEqual([4, [], null]);
    });
});

describe('the pages', () => {
    it.each(['index.html', 'index-beta.html', 'designer.html'])('%s runs the script before its others', name => {
        expect(read(name).match(/<script\b[^>]*\bsrc="([^"]+)"/)[1]).toBe('./script/clear_state.js');
    });
});
