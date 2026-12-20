<template>
  <nav
    class="chapter-nav"
    :class="`chapter-nav--${placement}`"
    aria-label="Điều hướng chương"
  >
    <button
      type="button"
      class="chapter-arrow"
      :class="{ disabled: !canScrollLeft }"
      :disabled="!canScrollLeft"
      aria-label="Cuộn trái"
      @click="scrollBy(-240)"
    >
      ‹
    </button>

    <div ref="scrollerRef" class="chapter-strip" @scroll="updateArrows">
      <a
        v-for="ch in chapters"
        :key="ch.id"
        :ref="(el) => setItemRef(ch.id, el as HTMLElement | null)"
        :href="ch.ready ? withBase(ch.link) : undefined"
        class="chapter-pill"
        :class="{
          active: isActive(ch),
          pending: !ch.ready,
        }"
        :title="ch.ready ? `${ch.label}: ${ch.title}` : `${ch.label}: ${ch.title} (Đang cập nhật)`"
        :aria-current="isActive(ch) ? 'page' : undefined"
        @click="onClickChapter($event, ch)"
      >
        <span class="chapter-pill-code">{{ ch.short }}</span>
        <span class="chapter-pill-title">{{ ch.navTitle || ch.title }}</span>
      </a>
    </div>

    <button
      type="button"
      class="chapter-arrow"
      :class="{ disabled: !canScrollRight }"
      :disabled="!canScrollRight"
      aria-label="Cuộn phải"
      @click="scrollBy(240)"
    >
      ›
    </button>
  </nav>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue';
import { useRoute, withBase } from 'vitepress';
import chaptersData from '../../data/chapters.json';

interface ChapterItem {
  id: string;
  short: string;
  label: string;
  title: string;
  navTitle?: string;
  prefix: string;
  link: string;
  ready: boolean;
}

const props = withDefaults(
  defineProps<{
    placement?: 'desktop' | 'mobile';
  }>(),
  {
    placement: 'desktop',
  }
);

const chapters = chaptersData as ChapterItem[];
const route = useRoute();
const scrollerRef = ref<HTMLElement | null>(null);
const canScrollLeft = ref(false);
const canScrollRight = ref(false);
const itemRefs = new Map<string, HTMLElement>();

function setItemRef(id: string, el: HTMLElement | null) {
  if (el) itemRefs.set(id, el);
  else itemRefs.delete(id);
}

function isActive(ch: ChapterItem) {
  if (ch.prefix === '/') {
    return route.path === '/' || route.path === '/index.html';
  }
  return route.path.startsWith(ch.prefix);
}

function onClickChapter(e: MouseEvent, ch: ChapterItem) {
  if (!ch.ready) {
    e.preventDefault();
  }
}

function updateArrows() {
  const el = scrollerRef.value;
  if (!el) return;
  canScrollLeft.value = el.scrollLeft > 2;
  canScrollRight.value = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
}

function scrollBy(delta: number) {
  scrollerRef.value?.scrollBy({ left: delta, behavior: 'smooth' });
}

function scrollActiveIntoView() {
  const active = chapters.find((ch) => isActive(ch));
  if (!active) return;
  const el = itemRefs.get(active.id);
  const scroller = scrollerRef.value;
  if (el && scroller) {
    // Scroll only the horizontal strip (never hijack vertical window scroll).
    const targetLeft = el.offsetLeft - scroller.clientWidth / 2 + el.clientWidth / 2;
    scroller.scrollTo({
      left: Math.max(0, targetLeft),
      behavior: 'smooth',
    });
  }
}

let resizeObserver: ResizeObserver | null = null;

onMounted(() => {
  updateArrows();
  scrollActiveIntoView();
  if (scrollerRef.value && typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => updateArrows());
    resizeObserver.observe(scrollerRef.value);
  }
});

onBeforeUnmount(() => {
  resizeObserver?.disconnect();
});

watch(
  () => route.path,
  async () => {
    await nextTick();
    updateArrows();
    scrollActiveIntoView();
  }
);
</script>

<style scoped>
.chapter-nav {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.chapter-nav--desktop {
  flex: 1 1 auto;
  max-width: 960px;
  margin: 0 12px;
}

.chapter-nav--mobile {
  display: none;
}

.chapter-strip {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  overflow-y: hidden;
  scrollbar-width: none;
  scroll-behavior: smooth;
  overscroll-behavior-x: contain;
  -webkit-overflow-scrolling: touch;
  min-width: 0;
  flex: 1;
  padding: 2px 0;
}

.chapter-strip::-webkit-scrollbar {
  display: none;
}

.chapter-arrow {
  flex: 0 0 auto;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 16px;
  line-height: 1;
  cursor: pointer;
  transition: opacity 0.15s ease, background 0.15s ease, border-color 0.15s ease;
}

.chapter-arrow:hover:not(.disabled) {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.chapter-arrow.disabled {
  opacity: 0.28;
  cursor: default;
}

.chapter-pill {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12.5px;
  line-height: 1.3;
  white-space: nowrap;
  text-decoration: none;
  color: var(--vp-c-text-2);
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  transition: all 0.15s ease;
}

.chapter-pill:hover:not(.pending) {
  color: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
}

.chapter-pill.active {
  background: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  color: #fff;
  font-weight: 600;
}

.chapter-pill.pending {
  border-style: dashed;
  opacity: 0.5;
  cursor: not-allowed;
}

.chapter-pill-code {
  font-weight: 700;
  font-size: 11.5px;
}

.chapter-pill-title {
  max-width: 145px;
  overflow: hidden;
  text-overflow: ellipsis;
}

@media (max-width: 959px) {
  .chapter-nav--desktop {
    display: none;
  }

  .chapter-nav--mobile {
    display: flex;
    position: fixed;
    top: var(--book-nav-offset);
    left: 0;
    right: 0;
    width: 100%;
    height: var(--book-chapter-nav-height, 44px);
    z-index: 46;
    margin: 0;
    padding: 0 10px;
    border-radius: 0;
    border: none;
    border-bottom: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg);
    transform: translate3d(0, 0, 0);
    -webkit-transform: translate3d(0, 0, 0);
    backface-visibility: hidden;
    -webkit-backface-visibility: hidden;
  }
}
</style>
