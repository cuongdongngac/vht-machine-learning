<template>
  <aside class="callout-box" :class="`callout-${resolvedType}`">
    <header class="callout-header">
      <span class="callout-badge">
        <span class="callout-badge-en">{{ resolvedBadgeEn }}</span>
        <span v-if="resolvedBadgeVi" class="callout-badge-vi">{{ resolvedBadgeVi }}</span>
      </span>
      <div v-if="title || titleVi" class="callout-titles">
        <span v-if="title" class="callout-title-en">{{ title }}</span>
        <span v-if="titleVi" class="callout-title-vi">{{ titleVi }}</span>
      </div>
    </header>
    <div class="callout-content">
      <slot />
    </div>
  </aside>
</template>

<script setup lang="ts">
import { computed } from 'vue';

type CalloutType =
  | 'architecture'
  | 'practice'
  | 'tip'
  | 'case'
  | 'pitfall'
  | 'takeaway'
  | 'definition'
  | 'theorem'
  | 'example'
  | 'clinical'
  | 'note';

const BADGE_DEFAULTS: Record<CalloutType, string> = {
  architecture: 'Architecture · Kiến trúc',
  practice: 'Best Practice · Thực hành tốt',
  tip: 'Production Tip · Lưu ý vận hành',
  case: 'Case Study · Tình huống thực tế',
  pitfall: 'Pitfall · Cạm bẫy cần tránh',
  takeaway: 'Key Takeaway · Điểm cốt lõi',
  definition: 'Definition · Định nghĩa',
  theorem: 'Theorem · Định lý',
  example: 'Example · Ví dụ',
  clinical: 'In Practice · Ứng dụng',
  note: 'Note · Ghi chú',
};

const props = withDefaults(
  defineProps<{
    type?: CalloutType;
    badge?: string;
    title?: string;
    titleVi?: string;
  }>(),
  {
    type: 'note',
  }
);

const resolvedType = computed(() => props.type || 'note');
const resolvedBadge = computed(() => props.badge || BADGE_DEFAULTS[resolvedType.value]);
// Shared titles always render EN on top, VI below (split "EN · VI" badges).
const resolvedBadgeEn = computed(() => {
  const i = resolvedBadge.value.indexOf('·');
  return i === -1 ? resolvedBadge.value : resolvedBadge.value.slice(0, i).trim();
});
const resolvedBadgeVi = computed(() => {
  const i = resolvedBadge.value.indexOf('·');
  return i === -1 ? '' : resolvedBadge.value.slice(i + 1).trim();
});
</script>

<style scoped>
.callout-box {
  margin: 20px 0;
  border-radius: 12px;
  border: 1px solid var(--vp-c-divider);
  border-left: 4px solid var(--callout-accent, var(--vp-c-brand-1));
  background: var(--callout-bg, var(--vp-c-bg-soft));
  padding: 14px 16px;
}

.callout-architecture {
  --callout-accent: #3b82f6;
  --callout-bg: rgba(59, 130, 246, 0.06);
}

.callout-practice,
.callout-tip {
  --callout-accent: #10b981;
  --callout-bg: rgba(16, 185, 129, 0.06);
}

.callout-case,
.callout-example {
  --callout-accent: #8b5cf6;
  --callout-bg: rgba(139, 92, 246, 0.06);
}

.callout-pitfall {
  --callout-accent: #ef4444;
  --callout-bg: rgba(239, 68, 68, 0.06);
}

.callout-takeaway,
.callout-definition,
.callout-theorem {
  --callout-accent: #f59e0b;
  --callout-bg: rgba(245, 158, 11, 0.07);
}

.callout-clinical,
.callout-note {
  --callout-accent: #0ea5e9;
  --callout-bg: rgba(14, 165, 233, 0.06);
}

.callout-header {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  margin-bottom: 10px;
  text-align: center;
}

.callout-badge {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  padding: 3px 12px 4px;
  border-radius: 999px;
  letter-spacing: 0.03em;
  color: #fff;
  background: var(--callout-accent, var(--vp-c-brand-1));
  line-height: 1.35;
}

.callout-badge-en {
  font-size: 11px;
  font-weight: 700;
}

.callout-badge-vi {
  font-size: 10.5px;
  font-style: italic;
  font-weight: 500;
  opacity: 0.92;
}

.callout-titles {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1px;
  color: var(--vp-c-text-1);
}

.callout-title-en {
  font-weight: 650;
  font-size: 14.5px;
}

.callout-title-vi {
  font-size: 12.5px;
  font-style: italic;
  color: var(--vp-c-text-2);
  font-weight: 500;
}

.callout-content :deep(.parallel-block) {
  background: var(--vp-c-bg);
}

.callout-content :deep(> :first-child) {
  margin-top: 0;
}

.callout-content :deep(> :last-child) {
  margin-bottom: 0;
}
</style>
