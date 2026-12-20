<template>
  <button
    ref="triggerRef"
    type="button"
    class="fig-ref-btn"
    :title="`Xem hình ${figs}`"
    @click="openModal"
  >
    <slot>{{ figs }}</slot>
  </button>

  <Teleport to="body">
    <div
      v-if="isOpen && currentFig"
      class="fig-lightbox-backdrop"
      role="dialog"
      aria-modal="true"
      @click.self="closeModal"
    >
      <div class="fig-lightbox-dialog">
        <header class="fig-lightbox-header">
          <div class="fig-lightbox-meta">
            <span class="fig-lightbox-code">Hình {{ currentFig.code }}</span>
          </div>

          <div class="fig-lightbox-actions">
            <a
              class="fig-jump-link"
              :href="withBase(`${currentFig.pageUrl}#${currentFig.id}`)"
              @click="closeModal"
            >
              Tới hình gốc ↗
            </a>

            <button
              type="button"
              class="fig-close-btn"
              aria-label="Đóng"
              @click="closeModal"
            >
              ×
            </button>
          </div>
        </header>

        <div class="fig-lightbox-stage">
          <button
            v-if="resolvedFigs.length > 1"
            type="button"
            class="fig-nav-btn prev"
            aria-label="Hình trước"
            @click="step(-1)"
          >
            ‹
          </button>

          <img
            :src="withBase(currentFig.src)"
            :alt="currentFig.caption || `Hình ${currentFig.code}`"
            class="fig-lightbox-img"
          />

          <button
            v-if="resolvedFigs.length > 1"
            type="button"
            class="fig-nav-btn next"
            aria-label="Hình tiếp"
            @click="step(1)"
          >
            ›
          </button>
        </div>

        <footer class="fig-lightbox-footer">
          <div v-if="resolvedFigs.length > 1" class="fig-counter">
            {{ activeIndex + 1 }} / {{ resolvedFigs.length }}
          </div>
          <p v-if="currentFig.caption" class="fig-caption">{{ currentFig.caption }}</p>
        </footer>
      </div>
    </div>
  </Teleport>
</template>

<script setup lang="ts">
import { ref, computed, onBeforeUnmount } from 'vue';
import { withBase } from 'vitepress';
import figsData from '../../data/figs.json';

interface FigEntry {
  id: string;
  code: string;
  chapter: string;
  pageUrl: string;
  src: string;
  caption: string;
}

const props = defineProps<{
  figs: string;
}>();

const triggerRef = ref<HTMLElement | null>(null);
const isOpen = ref(false);
const activeIndex = ref(0);

const byCode = (figsData as { byCode: Record<string, FigEntry> }).byCode || {};

const resolvedFigs = computed<FigEntry[]>(() => {
  const codes = props.figs
    .trim()
    .split(/[\s,]+/)
    .filter(Boolean);
  const list: FigEntry[] = [];
  for (const c of codes) {
    const entry = byCode[c.toUpperCase()];
    if (entry) list.push(entry);
  }
  return list;
});

const currentFig = computed(() => resolvedFigs.value[activeIndex.value] || null);

function onKeyDown(e: KeyboardEvent) {
  if (!isOpen.value) return;
  if (e.key === 'Escape') closeModal();
  else if (e.key === 'ArrowLeft' && resolvedFigs.value.length > 1) step(-1);
  else if (e.key === 'ArrowRight' && resolvedFigs.value.length > 1) step(1);
}

function openModal() {
  if (!resolvedFigs.value.length) return;
  activeIndex.value = 0;
  isOpen.value = true;
  window.addEventListener('keydown', onKeyDown);
}

function closeModal() {
  isOpen.value = false;
  window.removeEventListener('keydown', onKeyDown);
}

function step(delta: number) {
  const len = resolvedFigs.value.length;
  if (len <= 1) return;
  activeIndex.value = (activeIndex.value + delta + len) % len;
}

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeyDown);
});
</script>

<style scoped>
.fig-ref-btn {
  display: inline;
  padding: 1px 6px;
  margin: 0 1px;
  border-radius: 5px;
  border: 1px solid var(--vp-c-brand-soft);
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-weight: 600;
  font-size: 0.92em;
  line-height: 1.3;
  cursor: pointer;
  transition: all 0.15s ease;
}

.fig-ref-btn:hover {
  background: var(--vp-c-brand-1);
  color: #fff;
  border-color: var(--vp-c-brand-1);
}

.fig-lightbox-backdrop {
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(15, 23, 42, 0.78);
  backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
}

.fig-lightbox-dialog {
  width: min(1100px, 96vw);
  max-height: 92vh;
  display: flex;
  flex-direction: column;
  border-radius: 14px;
  overflow: hidden;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
}

.fig-lightbox-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
}

.fig-lightbox-meta {
  display: flex;
  align-items: center;
  gap: 8px;
}

.fig-lightbox-code {
  font-weight: 700;
  font-size: 14px;
  color: var(--vp-c-text-1);
}

.fig-lightbox-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.fig-jump-link {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--vp-c-brand-1);
  text-decoration: none;
  padding: 4px 8px;
  border-radius: 6px;
}

.fig-jump-link:hover {
  background: var(--vp-c-brand-soft);
}

.fig-close-btn {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 20px;
  line-height: 1;
  cursor: pointer;
}

.fig-lightbox-stage {
  position: relative;
  flex: 1;
  min-height: 220px;
  overflow: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  background: var(--vp-c-bg-alt);
}

.fig-lightbox-img {
  max-width: 100%;
  max-height: 66vh;
  object-fit: contain;
  border-radius: 8px;
  background: #fff;
}

.fig-nav-btn {
  position: absolute;
  top: 50%;
  transform: translateY(-50%);
  width: 38px;
  height: 38px;
  border-radius: 50%;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 22px;
  cursor: pointer;
}

.fig-nav-btn.prev {
  left: 12px;
}

.fig-nav-btn.next {
  right: 12px;
}

.fig-lightbox-footer {
  padding: 12px 16px;
  border-top: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  font-size: 13.5px;
  line-height: 1.5;
}

.fig-counter {
  font-size: 11.5px;
  font-weight: 700;
  color: var(--vp-c-text-3);
  margin-bottom: 4px;
}

.fig-caption {
  margin: 0;
  color: var(--vp-c-text-1);
}
</style>
