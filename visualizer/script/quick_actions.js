// quick_actions.js — the state of the quick buttons that do not toggle the setting of one node type (regions, aggregation).
import { State } from './state.js';

/** 'collapsed' or 'expanded' when all regions are, 'partial' otherwise; null without regions. */
export function regionsState() {
  var pids = (State._allRegionPids || []).filter(function(pid) { return pid !== 'region_global'; });
  if (!pids.length) return null;
  var flags = pids.map(function(pid) { return !!State._collapsedNodes[pid]; });
  return flags.every(Boolean) ? 'collapsed' : flags.some(Boolean) ? 'partial' : 'expanded';
}

var REGION_STATES = { collapsed: 'All collapsed', partial: 'Partly expanded', expanded: 'All expanded' };
var AGGREGATE_STATES = { 'none': ['Off', 'false'], 'name': ['By Name', 'mixed'], 'name-location': ['By Name and Location', 'true'] };

/** The quick buttons that do not toggle a setting of one node type: pressed look, what the flyout shows, and whether they show at all. */
export function syncQuickActions() {
  var regions = document.getElementById('quick-regions'), aggregate = document.getElementById('quick-aggregate');
  if (regions) {
    var state = regionsState();
    // pressed: all collapsed
    regions.hidden = !State.settings.get('show_regions') || !state;
    regions.setAttribute('aria-pressed', state === 'collapsed' ? 'true' : state === 'partial' ? 'mixed' : 'false');
    regions.dataset.state = REGION_STATES[state] || '';
  }
  if (aggregate) {
    var mode = AGGREGATE_STATES[State.settings.get('aggregate')] || AGGREGATE_STATES.none;
    aggregate.setAttribute('aria-pressed', mode[1]);
    aggregate.dataset.state = mode[0];
  }
  syncToolGroups();
}

/** A group of quick buttons with no button to show has no divider either. */
export function syncToolGroups() {
  document.querySelectorAll('.tool-group').forEach(function(group) {
    var buttons = Array.from(group.querySelectorAll('.node-type, .quick-action'));
    if (buttons.length) group.hidden = buttons.every(function(b) { return b.hidden || b.classList.contains('menu-absent'); });
  });
}
