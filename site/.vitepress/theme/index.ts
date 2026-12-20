import type { Theme } from 'vitepress';
import DefaultTheme from 'vitepress/theme';
import Layout from './Layout.vue';
import FigRef from './components/FigRef.vue';
import CalloutBox from './components/CalloutBox.vue';
import ChapterNav from './components/ChapterNav.vue';
import { initPwaInstall } from './pwaInstall';
import 'katex/dist/katex.min.css';
import './style.css';

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('FigRef', FigRef);
    app.component('CalloutBox', CalloutBox);
    app.component('ChapterNav', ChapterNav);

    // Capture beforeinstallprompt early & register /sw.js across environments.
    initPwaInstall();
  },
} satisfies Theme;
