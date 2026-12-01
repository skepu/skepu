// test_skeleton_registry.js — the registry of the skeleton access-pattern visualizers in the user guide (user-guide/_extensions/skevu/skeletons.js):
// every entry resolves to skeletons whose defaults agree with their controls, and whose listing and description can be made.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SOURCE = join(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', 'user-guide', '_extensions', 'skevu', 'skeletons.js');

// the drawing needs a document; only the data of the entries is used here
const sandbox = { VizUtils: { buildMatrix() {}, makeMatrixGroup() {}, stack() {} } };
sandbox.window = sandbox;
vm.runInNewContext(readFileSync(SOURCE, 'utf8'), sandbox);
const { SkePUSkeletons, SkePUEntries, SkePUOperands } = sandbox;

const keysOf = entry => entry.variants ? entry.variants.map(v => v.key) : [entry.key];

describe('the entries of the visualizers', () => {
    it('have unique ids and resolve to skeletons', () => {
        expect(new Set(SkePUEntries.map(e => e.id)).size).toBe(SkePUEntries.length);
        for (const e of SkePUEntries) for (const k of keysOf(e)) expect(SkePUSkeletons[k], `${e.id}: ${k}`).toBeDefined();
    });

    it('cover every skeleton of the registry once', () => {
        const used = SkePUEntries.flatMap(keysOf).sort();
        expect(used).toEqual(Object.keys(SkePUSkeletons).sort());
    });

    it('start their variants with the same size, which the variant selector keeps', () => {
        for (const e of SkePUEntries.filter(x => x.variants)) {
            const sizes = new Set(keysOf(e).map(k => `${SkePUSkeletons[k].defaults.rows}x${SkePUSkeletons[k].defaults.cols}`));
            expect(sizes.size, e.id).toBe(1);
        }
    });
});

describe('the skeletons of the registry', () => {
    for (const [key, sk] of Object.entries(SkePUSkeletons)) {
        it(`${key}: the defaults are within the controls`, () => {
            expect(sk.defaults.rows).toBeGreaterThanOrEqual(1);
            expect(sk.defaults.rows).toBeLessThanOrEqual(12);
            expect(sk.defaults.cols).toBeGreaterThanOrEqual(1);
            expect(sk.defaults.cols).toBeLessThanOrEqual(12);
            for (const c of sk.extraControls || []) {
                const v = sk.defaults[c.id] ?? c.default;
                if (c.type === 'number') { expect(v, c.id).toBeGreaterThanOrEqual(c.min); expect(v, c.id).toBeLessThanOrEqual(c.max); }
                else expect(c.options.map(o => o.value), c.id).toContain(v);
            }
        });

        it(`${key}: has the listing, the description and the legend`, () => {
            const p = { ...sk.defaults };
            expect(typeof sk.codeGen(p)).toBe('string');
            expect(typeof (typeof sk.desc === 'function' ? sk.desc(p) : sk.desc)).toBe('string');
            expect(sk.legend.length).toBeGreaterThan(0);
        });
    }
});

describe('the outputs, proxies and uniforms', () => {
    const withOperands = Object.entries(SkePUSkeletons).filter(([, sk]) => sk.operands || sk.outputs);

    it('have controls whose defaults are within their range', () => {
        for (const c of [SkePUOperands.outputsControl, ...SkePUOperands.controls]) {
            if (c.type === 'number') { expect(c.default).toBeGreaterThanOrEqual(c.min); expect(c.default).toBeLessThanOrEqual(c.max); }
            else expect(c.options.map(o => o.value)).toContain(c.default);
        }
    });

    it('have a proxy of the size that is drawn for each option', () => {
        const options = SkePUOperands.controls.find(c => c.id === 'proxy').options.map(o => o.value).filter(v => v !== 'none');
        expect(Object.keys(SkePUOperands.proxies).sort()).toEqual(options.sort());
    });

    for (const [key, sk] of withOperands) {
        it(`${key}: the call lists the outputs first, then the inputs, the proxy and the uniforms`, () => {
            const code = sk.codeGen({ ...sk.defaults, outputs: sk.outputs ? 2 : 1, proxy: 'mat', uniforms: 2 });
            const call = code.split('\n').find(l => l.startsWith('skel('));
            const names = call.slice(5, -2).split(', ');
            expect(names.slice(-3)).toEqual(['proxy', 'u1', 'u2']);
            if (sk.outputs) expect(names.slice(0, 2)).toEqual(['out1', 'out2']);
            else expect(names[0]).toBe('out');
        });
    }
});


describe('the inputs of MapOverlap', () => {
    const sk = SkePUSkeletons.mapoverlap;
    const of = changes => sk.model({ ...sk.defaults, ...changes });

    it('have the output centered on them', () => {
        expect(of({ rows: 4, cols: 6, rowMargin: 2, colMargin: -1 })).toMatchObject({ size: [8, 4], offset: [2, -1], pad: [0, 2] });
    });

    it('have no edge handling with the overlap around the output, or the size of the output', () => {
        expect(of({ edge: 'none', rowRadius: 2, rowMargin: -1 })).toMatchObject({ size: [8, 8], offset: [2, 1], pad: [0, 0] });
        const mirror = of({ edge: 'none', noneInput: 'mirror' });
        expect(mirror).toMatchObject({ size: [4, 6], offset: [0, 0], pad: [0, 0] });
        expect([mirror.computed(0, 1), mirror.computed(1, 1), mirror.computed(2, 5)]).toEqual([false, true, false]);
    });

    it('have the size of the output in one dimension, unless there is no edge handling', () => {
        expect(of({ rows: 1, colMargin: 2 })).toMatchObject({ size: [1, 6], pad: [0, 1] });
        expect(of({ rows: 1, edge: 'none' })).toMatchObject({ size: [1, 8] });
    });

    it('give the element of a position outside by the edge mode', () => {
        const at = edge => of({ rows: 4, cols: 6, edge }).source(-1, 7);
        expect([at('duplicate'), at('cyclic'), at('pad')]).toEqual([[0, 5], [3, 1], null]);
        expect(of({ rows: 5, rowMargin: -1, rowRadius: 3, edge: 'cyclic' }).source(-4, 0)).toEqual([2, 0]);
    });

    it('keep a matrix of two rows and a column', () => {
        expect(sk.normalize({ ...sk.defaults, rows: 5, cols: 2, rowMargin: -3, colMargin: -3 })).toMatchObject({ rowMargin: -1, colMargin: 0 });
    });

    it('are in the listing', () => {
        const code = sk.codeGen({ ...sk.defaults, edge: 'pad', rowMargin: 1 });
        for (const line of ['skel.setOverlap(1, 1);', 'skel.setEdgeMode(skepu::Edge::Pad);', 'skepu::Matrix<int> in(6, 6);']) expect(code).toContain(line);
        expect(sk.codeGen({ ...sk.defaults, rows: 1 })).toContain('skel.setOverlap(1);');
    });
});
