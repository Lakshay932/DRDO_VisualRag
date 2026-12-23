---
name: Precision Scientific Minimal
colors:
  surface: '#faf8fe'
  surface-dim: '#dad9df'
  surface-bright: '#faf8fe'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f4f3f8'
  surface-container: '#eeedf3'
  surface-container-high: '#e9e7ed'
  surface-container-highest: '#e3e2e7'
  on-surface: '#1a1b1f'
  on-surface-variant: '#444748'
  inverse-surface: '#2f3034'
  inverse-on-surface: '#f1f0f5'
  outline: '#747878'
  outline-variant: '#c4c7c7'
  surface-tint: '#5f5e5e'
  primary: '#000000'
  on-primary: '#ffffff'
  primary-container: '#1c1b1b'
  on-primary-container: '#858383'
  inverse-primary: '#c8c6c5'
  secondary: '#005cba'
  on-secondary: '#ffffff'
  secondary-container: '#5095fe'
  on-secondary-container: '#002d61'
  tertiary: '#000000'
  on-tertiary: '#ffffff'
  tertiary-container: '#00174b'
  on-tertiary-container: '#497cff'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#e5e2e1'
  primary-fixed-dim: '#c8c6c5'
  on-primary-fixed: '#1c1b1b'
  on-primary-fixed-variant: '#474646'
  secondary-fixed: '#d7e3ff'
  secondary-fixed-dim: '#aac7ff'
  on-secondary-fixed: '#001b3e'
  on-secondary-fixed-variant: '#00458e'
  tertiary-fixed: '#dbe1ff'
  tertiary-fixed-dim: '#b4c5ff'
  on-tertiary-fixed: '#00174b'
  on-tertiary-fixed-variant: '#003ea8'
  background: '#faf8fe'
  on-background: '#1a1b1f'
  surface-variant: '#e3e2e7'
typography:
  display-hero:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '600'
    lineHeight: 56px
    letterSpacing: -0.025em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 26px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Inter
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.015em
  headline-sm:
    fontFamily: Inter
    fontSize: 17px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
    letterSpacing: -0.005em
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
    letterSpacing: 0em
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0em
  label-mono-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-mono-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.04em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-lg: 1.5rem
  margin: 1.5rem
  margin-lg: 2.5rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1rem
  space-xl: 1.5rem
---

## Brand & Style

This design system embodies the calculated precision of defense-grade scientific computing married with the exacting, restrained elegance of modern high-performance interfaces. Designed for mission-critical visual reasoning, target analysis, and complex algorithmic verification, the environment projects sovereign authority, calm clarity, and absolute focus.

The visual style is characterized by disciplined minimalism:
- **Atmosphere**: Pure, optical whites layered with subtle neutral gradients (`#FBFBFD` to `#F5F5F7`), avoiding digital glare while sustaining strict visual hygiene.
- **Precision Structure**: Hairline micro-borders (0.5px to 1px) and structured data panels emulate high-grade laboratory instrumentation and technical schematics.
- **Direct Affordance**: Pitch black primary controls create singular, definitive focal points, supported by restrained signal-blue accents strictly reserved for machine status, active neural nodes, and verifiable data states.
- **Tactility & Focus**: Smooth spatial transitions, precision-milled radiuses, and an inverted exclusion cursor provide razor-sharp feedback without decorative noise.

## Colors

The palette operates under rigorous semantic constraints. Color is never decorative; it is an instrument of precision and telemetry.

### Surface Architecture
- **Canvas Base**: `#FFFFFF` for primary workplanes and inspection viewports.
- **Substrate Shift**: Soft gradient transitions between `#FBFBFD` and `#F5F5F7` establish structural differentiation between viewport stages, secondary toolbars, and contextual metadata docks.
- **Recessed Surface**: `#EAEAEA` utilized for inactive telemetry tracks, slider grooves, and recessed wells.

### Ink & Structure
- **Primary Ink (Pitch Black)**: `#111111` for authoritative headlines, critical state buttons, and dominant active icons.
- **Secondary Ink**: `#424245` for descriptive telemetry, technical metadata, and parameter keys.
- **Muted Ink**: `#86868B` for secondary labels, inactive states, and unit annotations.
- **Micro-Keylines**: `#E5E7EB` (neutral structural dividers) and optical `#1111110D` (micro-contrast boundaries).

### Operational Accents
- **Signal Blue**: `#0066CC` and `#2563EB` denote computational throughput, confidence ratings, active reasoning vectors, and validated state indicators.
- **Safety / Verification Tints**: Soft functional tints (`#10B981` success/lock, `#EF4444` discrepancy/abort) are strictly desaturated and applied with 1px precision keylines.

## Typography

The typography couples the humanist neutrality of `Inter` for interface structure with the unyielding geometric rigor of `JetBrains Mono` for scientific instrumentation, coordinate grids, and model telemetry.

- **Numerics & Readouts**: All coordinate matrices, confidence values, spatial tokens, and timestamps must render in tabular lining figures (`font-variant-numeric: tabular-nums;`) via the mono family.
- **Hierarchy & Tracking**: Negative letter-spacing is applied strictly on sizes 17px and above to produce a dense, engineered headline profile. Mono labels leverage positive tracking (+0.02em to +0.04em) in uppercase for immediate scannability.
- **Clarity under Stress**: Text contrast ratios must strictly exceed WCAG AAA standards for all primary operational telemetry (minimum 7:1 against neutral backgrounds).

## Layout & Spacing

The layout model is governed by an 8pt modular rhythm with a nested 4pt micro-grid for compact inspector toolbars.

### Spatial Framework
- **Primary Canvas**: A flexible 12-column layout flanked by fixed-width contextual toolbars (320px inspector shelf, 64px macro dock).
- **Safe Margins**: Desktop displays enforce an outer margin of `2.5rem` (`margin-lg`), compressing to `1.5rem` (`margin`) at sub-1200px viewports. Mobile fallback utilizes a single-column stacked hierarchy with `1rem` edge gutters.
- **Information Density**: Component internal padding favors spatial economy: compact controls utilize `space-xs` and `space-sm` for dense parameter grids, whereas analytic viewports and high-level card envelopes breathe with `space-lg` and `space-xl`.

## Elevation & Depth

Depth is articulated through structural keylines and translucent white substrate layering rather than prominent drop shadows, preserving an authentic lab-grade screen aesthetic.

### Layering Hierarchy
1. **Level 0 (Base Substrate)**: `#F5F5F7` backdrop with a low-opacity fine technical dot matrix pattern.
2. **Level 1 (Panels & Workspaces)**: `#FFFFFF` and `#FBFBFD` surfaces framed by a crisp 1px solid hairline (`#E5E7EB`). No shadow.
3. **Level 2 (Floating Inspect Docks & Context Menus)**: `#FFFFFF` with 85% opacity, supported by `backdrop-filter: blur(20px)` and an ambient, ultra-diffused micro-shadow (`0 4px 20px -2px rgba(0, 0, 0, 0.04)`), finished with an inner rim keyline (`inset 0 0 0 1px rgba(255, 255, 255, 0.8)`).
4. **Exclusion Cursor Overlay**: Custom circular hardware-accelerated pointer operating with `mix-blend-mode: exclusion; background: #FFFFFF;`, giving instant inversion across data nodes, image feeds, and dark control surfaces.

## Shapes

The geometric architecture pairs calibrated rounded rectangles for containers with continuous pill silhouettes for interactive state mechanisms.

- **Primary Cards & Panels**: Fixed at `12px` to `16px` corner radiuses using squircle geometry (`corner-smoothing: continuous` where supported) to eliminate mechanical corner pinching.
- **Controls & Filters**: High-frequency interactive elements (pills, status tags, toggle pills, segmented rails) utilize fully rounded caps (`9999px`).
- **Precision Inputs & Steppers**: Form fields and coordinate readouts standardize at `8px` radiuses to preserve an engineered, non-frivolous perimeter.

## Components

### Action Buttons
- **Primary CTA**: Deep solid pitch black (`#111111`) fill, crisp white (`#FFFFFF`) text, subtle 1px border (`#000000`). Fully rounded pill shape (`9999px`) or `8px` corner depending on shelf context. Hover state triggers a linear fade to `#222222` with a `scale(0.99)` tap depression.
- **Secondary Action**: `#FFFFFF` background, `#111111` label, micro-border in `#E5E7EB`. Hover shifts to `#F5F5F7` border-color `#D1D5DB`.
- **System Accent Action**: `#0066CC` fill, white text, strictly for initiating automated reasoning, verification passes, or system synthesis.

### Data Chips & Status Badges
- Encapsulated in full pill radiuses (`9999px`).
- Inactive/Passive: `#F5F5F7` ground, `#424245` text, `#E5E7EB` hairline border.
- Active/Processing: Pale signal blue wash (`rgba(0, 102, 204, 0.08)`), `#0066CC` mono text, pulsing 6px concentric indicator dot.

### Inputs & Parameter Fields
- Surface: `#FBFBFD` with a persistent `1px` border of `#E5E7EB`.
- Active / Focus: Border shifts directly to pitch black (`#111111`) or technical blue (`#0066CC`) with zero external glow rings, reinforcing crisp boundary discipline.
- Content: Numeric readouts render in `JetBrains Mono` with trailing unit glyphs anchored right.

### Telemetry Cards & Viewport Frames
- Engineered containment boxes with a white base, hairline 1px `#E5E7EB` outline, and `12px` to `16px` corner radiuses.
- Header bars feature integrated metadata strips separated by hairline horizontal dividers, displaying processing latency, engine confidence, and frame markers in mono uppercase.

### Segmented Reasoning Controls
- Horizontal recessed track in `#F5F5F7` with full pill radiuses.
- Active tab floats with `#FFFFFF` card fill, hairline outline, and an ultra-subtle ambient shadow (`0 2px 6px rgba(0, 0, 0, 0.04)`), animating across index states with spring physics.