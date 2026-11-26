// guide_links.js — the sections of the user guide that the views and the nodes link to, and the menu items that open them. The items are there only where the
// guide can be shown: guide_view.js, or skevu.js in the extension, sets the opener.
'use strict';
import { showContextMenu } from './context_menu.js';
import { SKELETONS, guidePage, skeletonConcept, skeletonReference } from './guide_sections.js';

export { guidePage };
const skevu = anchor => guidePage('skevu', anchor);

/** The links of a skeleton call: its skeleton, and the reference of its form ('MapOverlap 2D', 'MapOverlap RowWise'). */
function skeletonLinks(pattern) {
  const [base, form = ''] = (pattern || '').split(' ');
  if (!SKELETONS.includes(base)) return section('Node Types', skevu('sec-graph'));
  const links = [{ label: 'Guide: ' + base, page: skeletonConcept(base) }];
  // row and column wise is one dimension
  const reference = skeletonReference(base, /Wise$/.test(form) ? 1 : Number(/^(\d)D/.exec(form)?.[1]));
  if (reference) links.push({ label: 'API: ' + reference.title, page: reference.page });
  return links;
}

const section = (title, page) => [{ label: 'Guide: ' + title, page }];

/** The links [{ label, page }] of the data of a node, whichever view shows it; none for what is no node. */
export function nodeLinks(d) {
  switch (d?.type) {
    case 'skeleton_call': return skeletonLinks(d.pattern);
    case 'external': return section('External', guidePage('architecture', 'sec-external'));
    case 'transfer': return section('Memory Coherency', guidePage('architecture', 'sec-coherency'));
    case 'region': case 'tree-region': return section('Regions', skevu('sec-regions'));
    case 'fusion': return section('Fusion Analysis', skevu('sec-fusion'));
    case 'snapshot': return section('Snapshots', skevu('sec-heatmap'));
    // a scalar with a name of its own is an element that the program read; 'scalar' is the result of a call
    case 'scalar':
      return d.label === 'scalar' ? section('Node Types', skevu('sec-graph')) : section('Element Access', guidePage('architecture', 'sec-containeraccess'));
    case 'allocation': case 'deallocation': case 'container_update': case 'communication': case 'compile': case 'sync': case 'forward':
      return section('Node Types', skevu('sec-graph'));
    default: return [];
  }
}

let opener = null;   // shows a section of the guide

export function setGuideOpener(open) { opener = open; }
export const openGuide = page => opener?.(page);
export const guideShown = () => !!opener;

const items = links => opener ? links.map(l => ({ label: l.label, onClick: () => openGuide(l.page) })) : [];

/** The items of a node's links, for a menu that is not one of context_menu.js; none without a guide. */
export const nodeLinkItems = d => items(nodeLinks(d));

/** The items of a node's links for a menu that has others, below a line; none without a guide. */
export function nodeGuideItems(d) {
  const list = items(nodeLinks(d));
  return list.length ? [Object.assign(document.createElement('div'), { className: 'menu-sep' }), ...list] : [];
}

/** For a node without a menu of its own: shows one with the items `own` and its links at the pointer of `event`. Returns whether it did. */
export function showNodeGuideMenu(event, d, own = []) {
  const list = own.length ? own.concat(nodeGuideItems(d)) : items(nodeLinks(d));
  if (!list.length) return false;
  event.preventDefault();
  showContextMenu(event.clientX, event.clientY, list);
  return true;
}
