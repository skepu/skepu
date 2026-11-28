// generator_panel.js — the floating panel that makes random designs (random.js).
import { randomDesign, SIZES, ARITIES, SHAPES } from './random.js';
import { $, S, say, stored, store } from './state.js';
import { arrange, replace } from './actions.js';
import { behindCover } from './graphview.js';
import { State } from '../script/state.js';
import { initFloatingWindow } from '../script/float_window.js';
import { toggleWindow } from '../script/frame.js';

const KEY = 'skevu-designer-generate';

export function initGeneratorPanel() {
    const options = { size: 'medium', arity: 'small', shape: 'balanced', seed: '', ...stored(KEY, {}) };
    options.locked ??= !!options.seed;
    const keep = () => store(KEY, options);
    initFloatingWindow('generator', { size: { w: 240, h: 0 }, fit: true, home: () => ({ corner: 'tl' }) });

    for (const [id, key, stops] of [['#gen-size', 'size', SIZES], ['#gen-arity', 'arity', ARITIES]]) {
        const slider = $(id);
        const show = () => { slider.title = options[key]; slider.setAttribute('aria-valuetext', options[key]); };
        slider.value = Math.max(0, stops.indexOf(options[key]));
        slider.oninput = () => { options[key] = stops[slider.value]; show(); keep(); };
        show();
    }
    const shapes = [...document.querySelectorAll('#generator-box [data-shape]')];
    const markShape = () => shapes.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.shape === options.shape)));
    shapes.forEach((b, i) => { b.onclick = () => { options.shape = SHAPES[i]; markShape(); keep(); }; });
    markShape();

    const seed = $('#gen-seed'), lock = $('#gen-lock');
    const showSeed = () => { seed.value = options.seed; lock.setAttribute('aria-pressed', String(options.locked)); };
    seed.oninput = () => { options.seed = seed.value; options.locked = !!seed.value; lock.setAttribute('aria-pressed', String(options.locked)); keep(); };
    lock.onclick = () => { options.locked = !options.locked; showSeed(); keep(); };
    showSeed();

    const button = $('#generate');
    button.onclick = async () => {
        button.disabled = true;                             // a layout under way would move the nodes of the next design
        const made = randomDesign({ ...options, seed: options.locked ? options.seed : '' });
        options.seed = String(made.seed);
        showSeed();
        keep();
        await behindCover(async () => {
            replace(made.design);
            await arrange({ record: false });               // generated positions are rough; one undo step with the design
        });
        button.disabled = false;
        say(`Generated: ${S.design.skeletons.length} skeletons`);
    };
    seed.onkeydown = e => { if (e.key === 'Enter') button.click(); };

    const die = $('#tool-generator');
    die.onclick = () => toggleWindow('generator');
    const markDie = () => die.setAttribute('aria-pressed', String(!!State.settings.get('generator-open')));
    State.settings.onChange(markDie);
    markDie();
}
