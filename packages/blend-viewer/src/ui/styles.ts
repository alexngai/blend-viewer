export const VIEWER_STYLES = `
:host {
  display: block;
  position: relative;
  width: 100%;
  height: 100%;
  min-height: 360px;
  background: var(--bv-bg, #25272b);
  color: var(--bv-fg, #e6e8ec);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 12px;
  overflow: hidden;
  border-radius: var(--bv-radius, 8px);
  user-select: none;
  box-sizing: border-box;
}

*, *::before, *::after {
  box-sizing: border-box;
}

.bv-root {
  position: relative;
  width: 100%;
  height: 100%;
}

.bv-root.bv-no-controls .bv-topbar,
.bv-root.bv-no-controls .bv-outliner,
.bv-root.bv-no-controls .bv-timeline,
.bv-root.bv-no-controls .bv-status {
  display: none !important;
}

.bv-canvas {
  display: block;
  width: 100%;
  height: 100%;
  touch-action: none;
  cursor: grab;
}

.bv-canvas:active {
  cursor: grabbing;
}

.bv-poster {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  background: #1f2125;
  pointer-events: none;
  opacity: 0;
  transition: opacity 0.2s ease;
}

.bv-poster.visible {
  opacity: 1;
}

/* Top HUD Bar */
.bv-topbar {
  position: absolute;
  top: 10px;
  left: 10px;
  right: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  pointer-events: none;
  z-index: 10;
}

.bv-group {
  display: flex;
  align-items: center;
  gap: 6px;
  pointer-events: auto;
}

.bv-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 6px;
  background: rgba(24, 26, 31, 0.84);
  border: 1px solid rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(8px);
  color: #e6e8ec;
  font-size: 12px;
  line-height: 1;
}

.bv-btn {
  appearance: none;
  border: 1px solid rgba(255, 255, 255, 0.1);
  background: rgba(24, 26, 31, 0.84);
  color: #cfd5df;
  padding: 5px 9px;
  border-radius: 6px;
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  backdrop-filter: blur(8px);
  transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
}

.bv-btn:hover {
  background: rgba(45, 49, 58, 0.94);
  color: #ffffff;
}

.bv-btn.active {
  background: #e87d2e;
  border-color: #f3954c;
  color: #16181c;
  font-weight: 600;
}

.bv-segmented {
  display: inline-flex;
  background: rgba(24, 26, 31, 0.84);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 6px;
  padding: 2px;
  backdrop-filter: blur(8px);
}

.bv-segmented .bv-btn {
  border: none;
  background: transparent;
  padding: 4px 8px;
  border-radius: 4px;
  backdrop-filter: none;
}

.bv-segmented .bv-btn.active {
  background: #e87d2e;
  color: #16181c;
}

.bv-select {
  appearance: none;
  background: rgba(24, 26, 31, 0.84);
  border: 1px solid rgba(255, 255, 255, 0.12);
  color: #e6e8ec;
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 11.5px;
  cursor: pointer;
  backdrop-filter: blur(8px);
}

/* Outliner Panel */
.bv-outliner {
  position: absolute;
  top: 48px;
  left: 10px;
  bottom: 50px;
  width: 244px;
  background: rgba(22, 24, 29, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 8px;
  backdrop-filter: blur(10px);
  display: flex;
  flex-direction: column;
  z-index: 9;
  transition: transform 0.18s ease, opacity 0.18s ease;
}

.bv-outliner.collapsed {
  transform: translateX(-260px);
  opacity: 0;
  pointer-events: none;
}

.bv-panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 10px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  font-weight: 600;
  font-size: 11.5px;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  color: #aeb6c4;
}

.bv-tree {
  flex: 1;
  overflow-y: auto;
  padding: 6px 6px 10px;
}

.bv-tree-row {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 6px;
  border-radius: 4px;
  cursor: pointer;
  color: #d7dce5;
}

.bv-tree-row:hover {
  background: rgba(255, 255, 255, 0.07);
}

.bv-tree-row.hidden-item {
  opacity: 0.48;
}

.bv-tree-badge {
  font-size: 9.5px;
  padding: 1px 4px;
  border-radius: 3px;
  background: rgba(255, 255, 255, 0.09);
  color: #9ba4b4;
  text-transform: uppercase;
  flex-shrink: 0;
}

.bv-tree-badge.mesh { color: #f19a52; background: rgba(232, 125, 46, 0.16); }
.bv-tree-badge.curve { color: #56d364; background: rgba(86, 211, 100, 0.15); }
.bv-tree-badge.font { color: #d2a8ff; background: rgba(210, 168, 255, 0.16); }
.bv-tree-badge.camera { color: #79b8ff; background: rgba(121, 184, 255, 0.14); }
.bv-tree-badge.light { color: #f7d774; background: rgba(247, 215, 116, 0.15); }
.bv-tree-badge.unsupported { color: #f48771; background: rgba(244, 135, 113, 0.16); }

.bv-tree-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
}

.bv-eye {
  appearance: none;
  border: none;
  background: transparent;
  color: #9aa3b2;
  cursor: pointer;
  padding: 1px 3px;
  font-size: 12px;
}

.bv-eye:hover {
  color: #fff;
}

/* Diagnostics Badge & Drawer */
.bv-diag-wrap {
  position: absolute;
  left: 10px;
  bottom: 10px;
  z-index: 10;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  max-width: min(440px, calc(100% - 20px));
}

.bv-diag-drawer {
  width: 390px;
  max-width: 100%;
  max-height: 280px;
  overflow-y: auto;
  background: rgba(20, 22, 27, 0.94);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 8px;
  padding: 10px 12px;
  backdrop-filter: blur(12px);
  display: none;
}

.bv-diag-drawer.open {
  display: block;
}

.bv-diag-row {
  display: flex;
  justify-content: space-between;
  padding: 3px 0;
  color: #c7ceda;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

.bv-diag-section {
  margin-top: 8px;
}

.bv-diag-section h4 {
  margin: 0 0 4px;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #9aa3b2;
}

.bv-diag-list {
  margin: 0;
  padding-left: 16px;
  color: #e3c297;
  font-size: 11.5px;
  line-height: 1.45;
}

.bv-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}

.bv-dot.full { background: #3fb950; }
.bv-dot.partial { background: #e3b341; }
.bv-dot.base-only { background: #f85149; }

.bv-upgrade-btn {
  margin-top: 8px;
  width: 100%;
  background: #e87d2e;
  color: #16181c;
  border: none;
  border-radius: 5px;
  padding: 6px 10px;
  font-weight: 600;
  cursor: pointer;
}

.bv-upgrade-btn:disabled {
  opacity: 0.6;
  cursor: wait;
}

/* Status / Drop Overlay */
.bv-drop-overlay {
  position: absolute;
  inset: 0;
  background: rgba(232, 125, 46, 0.16);
  border: 2px dashed #e87d2e;
  display: none;
  align-items: center;
  justify-content: center;
  font-size: 15px;
  font-weight: 600;
  color: #fff;
  z-index: 20;
  pointer-events: none;
}

.bv-drop-overlay.active {
  display: flex;
}

.bv-status {
  position: absolute;
  right: 10px;
  bottom: 10px;
  z-index: 10;
  font-size: 11px;
  color: #9fa8b7;
  background: rgba(24, 26, 31, 0.78);
  padding: 4px 8px;
  border-radius: 5px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  pointer-events: none;
}

.bv-empty-hint {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  color: #8f98a8;
  pointer-events: none;
  text-align: center;
  padding: 20px;
}

.bv-empty-hint strong {
  color: #d7dce5;
  font-size: 14px;
}

.bv-timeline {
  position: absolute;
  left: 50%;
  bottom: 12px;
  transform: translateX(-50%);
  display: none;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(24, 26, 31, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(10px);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
  z-index: 12;
  min-width: 250px;
  max-width: min(460px, calc(100% - 260px));
}

.bv-timeline.visible {
  display: flex;
}

.bv-timeline-play {
  min-width: 28px;
  padding: 3px 8px;
  font-weight: 600;
}

.bv-timeline-slider {
  flex: 1;
  accent-color: #e87d2e;
  cursor: pointer;
  height: 4px;
}

.bv-timeline-label {
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  color: #b7c0cf;
  white-space: nowrap;
}
`;
