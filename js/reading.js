/* Reading helpers: mode switch, contents sidebar, wide tables, progress bar,
   copy-link, and Giscus comments that follow the reading mode. */
(function () {
  var root = document.documentElement;
  var MODES = ['sepia', 'paper', 'night'];

  function currentMode() {
    var m = root.getAttribute('data-mode');
    return MODES.indexOf(m) >= 0 ? m : 'sepia';
  }

  /* ---- Giscus ---- */
  function giscusTheme(mode) {
    var box = document.querySelector('.giscus');
    if (mode === 'night') return 'dark_dimmed';
    if (mode === 'paper') return 'light';
    return (box && box.getAttribute('data-theme-sepia')) || 'light';
  }

  function loadGiscus() {
    var box = document.querySelector('.giscus');
    if (!box || box.getAttribute('data-loaded')) return;
    box.setAttribute('data-loaded', '1');
    var s = document.createElement('script');
    s.src = 'https://giscus.app/client.js';
    s.async = true;
    s.crossOrigin = 'anonymous';
    var attrs = {
      'data-repo': box.getAttribute('data-repo'),
      'data-repo-id': box.getAttribute('data-repo-id'),
      'data-category': box.getAttribute('data-category'),
      'data-category-id': box.getAttribute('data-category-id'),
      'data-mapping': 'pathname',
      'data-strict': '0',
      'data-reactions-enabled': '1',
      'data-emit-metadata': '0',
      'data-input-position': 'bottom',
      'data-lang': 'en',
      'data-loading': 'lazy',
      'data-theme': giscusTheme(currentMode())
    };
    Object.keys(attrs).forEach(function (k) { s.setAttribute(k, attrs[k]); });
    box.appendChild(s);
  }

  function syncGiscus(mode) {
    var frame = document.querySelector('iframe.giscus-frame');
    if (!frame) return;
    frame.contentWindow.postMessage({ giscus: { setConfig: { theme: giscusTheme(mode) } } }, 'https://giscus.app');
  }

  /* ---- Mode switch ---- */
  function setMode(mode, save) {
    root.setAttribute('data-mode', mode);
    if (save) { try { localStorage.setItem('reading-mode', mode); } catch (e) {} }
    var buttons = document.querySelectorAll('[data-set-mode]');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].setAttribute('aria-pressed', buttons[i].getAttribute('data-set-mode') === mode ? 'true' : 'false');
    }
    syncGiscus(mode);
  }

  /* ---- Wide tables scroll inside a box instead of squeezing ---- */
  function wrapTables(content) {
    var tables = content.querySelectorAll('table');
    for (var i = 0; i < tables.length; i++) {
      var t = tables[i];
      if (t.closest('.table-wrap') || t.closest('figure') || t.closest('.no-wrap')) continue;
      var wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      t.parentNode.insertBefore(wrap, t);
      wrap.appendChild(t);
    }
  }

  /* ---- Contents sidebar from h2/h3 ---- */
  function buildToc(content) {
    var toc = document.querySelector('.toc');
    if (!toc) return;
    var heads = content.querySelectorAll('h2[id], h3[id]');
    if (heads.length < 3) return;
    var list = toc.querySelector('ol');
    var links = [];
    for (var i = 0; i < heads.length; i++) {
      var h = heads[i];
      if (h.closest('.comments')) continue;
      var li = document.createElement('li');
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = h.textContent.replace(/\s+/g, ' ').trim();
      if (h.tagName === 'H3') li.style.paddingLeft = '0.75rem';
      li.appendChild(a);
      list.appendChild(li);
      links.push({ a: a, h: h });
    }
    if (!links.length) return;
    toc.hidden = false;

    if (!('IntersectionObserver' in window)) return;
    var active = null;
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        for (var j = 0; j < links.length; j++) {
          if (links[j].h === e.target) {
            if (active) active.classList.remove('active');
            active = links[j].a;
            active.classList.add('active');
          }
        }
      });
    }, { rootMargin: '0px 0px -70% 0px' });
    links.forEach(function (l) { obs.observe(l.h); });

    /* Hide the list once the post's end (footer, comments) is on screen,
       so it never sits over the footer */
    var end = document.querySelector('.post-footer') || document.querySelector('.site-footer');
    if (end) {
      new IntersectionObserver(function (entries) {
        var e = entries[0];
        toc.classList.toggle('toc-away', e.isIntersecting || e.boundingClientRect.top < 0);
      }).observe(end);
    }
  }

  /* ---- Reading progress ---- */
  function progress(content) {
    var bar = document.querySelector('.read-progress span');
    if (!bar || !content) return;
    var ticking = false;
    function update() {
      ticking = false;
      var r = content.getBoundingClientRect();
      var total = r.height - window.innerHeight;
      var done = total > 0 ? Math.min(1, Math.max(0, -r.top / total)) : 1;
      bar.style.width = (done * 100).toFixed(1) + '%';
    }
    window.addEventListener('scroll', function () {
      if (!ticking) { ticking = true; window.requestAnimationFrame(update); }
    }, { passive: true });
    update();
  }

  /* ---- Copy link ---- */
  function copyLinks() {
    var b = document.querySelector('.copy-link');
    if (!b) return;
    b.addEventListener('click', function () {
      var url = b.getAttribute('data-url');
      var done = function () { b.textContent = 'Link copied'; setTimeout(function () { b.textContent = 'Copy link'; }, 2000); };
      if (navigator.clipboard) navigator.clipboard.writeText(url).then(done, function () {});
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    setMode(currentMode(), false);
    var buttons = document.querySelectorAll('[data-set-mode]');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].addEventListener('click', function () { setMode(this.getAttribute('data-set-mode'), true); });
    }

    var content = document.querySelector('.post-content');
    if (content && document.querySelector('.post')) {
      wrapTables(content);
      buildToc(content);
      progress(content);
    }
    copyLinks();
    loadGiscus();
  });

  /* Follow the system setting while the reader hasn't picked a mode */
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    var onChange = function (e) {
      var saved = null;
      try { saved = localStorage.getItem('reading-mode'); } catch (err) {}
      if (!saved) setMode(e.matches ? 'night' : 'sepia', false);
    };
    if (mq.addEventListener) mq.addEventListener('change', onChange);
  }
})();
