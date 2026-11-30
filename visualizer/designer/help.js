// help.js — the ? menu: the keyboard shortcuts (script/shortcuts.js) and the user guide (script/guide_view.js), which the nodes link to.
import { $, setChecked } from './state.js';
import { dimsOf } from './model.js';
import { State } from '../script/state.js';
import { menuClose } from '../script/menu.js';
import { installShortcuts, showShortcuts, hideShortcuts, toggleShortcuts } from '../script/shortcuts.js';
import { initGuideView } from '../script/guide_view.js';
import { nodeGuideItems, showNodeGuideMenu } from '../script/guide_links.js';
import { toggleTab, toggleWindow } from '../script/frame.js';
import { isAway } from '../script/source_pins.js';

const mouse = (keys, label, zoomLabel) => ({ group: 'Mouse and trackpad', keys, label, zoomLabel });

/** The keys without a menu item, and the mouse. */
const EXTRAS = [
    { group: 'General', keys: '?', label: 'Show shortcuts' },
    { group: 'General', keys: 'H', label: 'Hide or show the menu bar' },
    { group: 'Modes', keys: 'Esc', label: 'Explore; close dialog' },
    { group: 'Modes', keys: 'A', label: 'Add' },
    mouse('Scroll, swipe', 'Pan', 'Zoom'), mouse('Shift+scroll', 'Pan sideways'), mouse('Drag', 'Pan'), mouse('Ctrl or ⌘+scroll, pinch', 'Zoom'), mouse('Shift+drag', 'Select a box'),
    mouse('Shift+click', 'Add to the selection'), mouse('Right-click', 'Edit the node, or add on the canvas'), mouse('Click a code line', 'Select its node'),
];

/** The guide's links of a graph node (guide_links.js); a window skeleton has the reference of its dimensions. */
const guideData = (data, skeleton) => ['MapOverlap', 'MapPool'].includes(skeleton?.pattern) ? { ...data, pattern: `${data.pattern} ${dimsOf(skeleton)}D` } : data;

export const guideItems = (data, skeleton) => nodeGuideItems(guideData(data, skeleton));

/** For a node without a menu of its own. */
export const guideMenu = (event, data) => showNodeGuideMenu(event, data);

export function initHelp() {
    installShortcuts({ extras: EXTRAS, columns: [['View'], ['Edit'], ['General', 'Modes']], wheelZooms: () => State.settings.get('wheel-zoom') });
    $('#help-shortcuts').onclick = () => { menuClose(); showShortcuts(); };
    $('.shortcuts-close').onclick = hideShortcuts;
    document.addEventListener('keydown', e => {
        if (e.key === '?' && !/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && !e.metaKey && !e.ctrlKey) { menuClose(); toggleShortcuts(); }
    });

    initGuideView();
    $('#menu-help-guide').onclick = () => { menuClose(); window.openSkevuGuide(); };
    $('#menu-check-guide').onclick = () => { menuClose(); toggleWindow('guide'); };
    $('#menu-check-guide-tab').onclick = () => { menuClose(); toggleTab('guide'); };
    const marks = () => {
        setChecked($('#menu-check-guide'), State.settings.get('guide-open') && !isAway('guide'));
        setChecked($('#menu-check-guide-tab'), State.settings.get('guide-float') === 'tab');
    };
    State.settings.onChange(marks);
    marks();
}
