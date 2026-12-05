// early.js — a classic script for the <head> of a page: puts the page in dark mode before it is painted, if the dark mode is what is remembered
// (the entry of appearance.js), so that there is no flash of the light page. (A module is run after the page is parsed: too late for this.)
(function() {
  // the panes are put in place without sliding until the first trace has been drawn: ui.js takes the class away
  document.documentElement.classList.add('no-pane-anim');
  // The splash is for a blank session (a new tab). With a trace on its way (a link to an example, files kept for this tab) or in an editor
  // (VS Code webview) there is none: the panel stays blank until the first trace is drawn, then fades (reveal.js). worker-loader.js
  // removes the class if no trace comes.
  try {
    var onStart = typeof history !== 'undefined' && history.state && history.state.view === 'start';   // a reload of the start screen
    if (typeof acquireVsCodeApi === 'function' || /[#&]example=/.test(location.hash) || /[#&]trace=/.test(location.hash) || /[?&]example=/.test(location.search)
        || (!onStart && sessionStorage.getItem('skevu-upload-kept') === '1')) {
      document.documentElement.classList.add('no-splash');
      // the beta page: the graph is under a curtain, and the legend, timeline and source browser wait off-screen, until they are drawn (ui.js)
      if (document.documentElement.dataset && document.documentElement.dataset.profile === 'beta' && !document.documentElement.dataset.page)
        ['curtain-held', 'hold-timeline', 'hold-source', 'hold-quick'].forEach(function(c) { document.documentElement.classList.add(c); });
    } else if (document.documentElement.dataset && document.documentElement.dataset.profile === 'beta' && !document.documentElement.dataset.page) {
      document.documentElement.classList.add('start-screen');
    }
  } catch (e) { /* no storage: the splash */ }
  try {
    var profile = document.documentElement.dataset.profile;   // as appearance.js: PROFILE_SUFFIX
    var s = JSON.parse(localStorage.getItem('skepu-visualizer-settings-v1' + (profile ? '-' + profile : '')));
    if (s && s.layout && s.layout['dark-mode']) document.documentElement.classList.add('dark-mode');
  } catch (e) { /* nothing remembered, or not readable: the light page */ }
})();
