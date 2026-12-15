---
name: "Nanvi Manufacturing AI — Precision CAD & Metrology System"
version: "2.0.0"
description: "Architectural industrial design system for Nanvi Manufacturing AI: 2D engineering drawing OCR, automated ballooning, metrology & manufacturing feasibility, 3D CAD reconstruction, GUIC cost quotation, and EG-F-01 quality reporting."
colors:
  brand:
    ocean-teal: "#0C6980"
    sky-azure: "#0284C7"
    precision-emerald: "#16A34A"
    amber-warn: "#D97706"
    crimson-error: "#DC2626"
  light:
    primary: "#005062"
    on-primary: "#FFFFFF"
    primary-container: "#0C6980"
    on-primary-container: "#A0E6FF"
    secondary: "#006398"
    on-secondary: "#FFFFFF"
    secondary-container: "#5BB8FE"
    on-secondary-container: "#00476E"
    tertiary: "#005522"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#DCFCE7"
    on-tertiary-container: "#005522"
    warning: "#904D00"
    warning-container: "#FFDCC3"
    on-warning-container: "#2F1500"
    error: "#BF0715"
    error-container: "#FFDAD6"
    on-error-container: "#93000B"
    background: "#F8F9FF"
    on-background: "#0B1C30"
    surface: "#F8F9FF"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#EFF4FF"
    surface-container: "#E5EEFF"
    surface-container-high: "#DCE9FF"
    surface-container-highest: "#D3E4FE"
    on-surface: "#0B1C30"
    on-surface-variant: "#3F484C"
    outline: "#6F787D"
    outline-variant: "#BFC8CC"
  dark:
    primary: "#88D1EB"
    on-primary: "#003543"
    primary-container: "#0C6980"
    on-primary-container: "#A0E6FF"
    secondary: "#93CCFF"
    on-secondary: "#003351"
    secondary-container: "#3198DC"
    tertiary: "#62DF7D"
    on-tertiary: "#003914"
    tertiary-container: "#00702F"
    on-tertiary-container: "#78F591"
    warning: "#FFB77D"
    warning-container: "#6E3900"
    on-warning-container: "#FFDCC3"
    error: "#FFB4AB"
    error-container: "#93000B"
    on-error-container: "#FFDAD6"
    background: "#031427"
    on-background: "#D3E4FE"
    surface: "#031427"
    surface-container-lowest: "#000F21"
    surface-container-low: "#0B1C30"
    surface-container: "#102034"
    surface-container-high: "#1B2B3F"
    surface-container-highest: "#26364A"
    on-surface: "#D3E4FE"
    on-surface-variant: "#BFC8CC"
    outline: "#899296"
    outline-variant: "#3F484C"
typography:
  display-lg:
    fontFamily: "Montserrat"
    fontSize: "48px"
    fontWeight: "800"
    lineHeight: "54px"
    letterSpacing: "-1.2px"
  display-md:
    fontFamily: "Montserrat"
    fontSize: "38px"
    fontWeight: "700"
    lineHeight: "44px"
    letterSpacing: "-0.8px"
  headline-lg:
    fontFamily: "Montserrat"
    fontSize: "32px"
    fontWeight: "700"
    lineHeight: "38px"
    letterSpacing: "-0.5px"
  headline-md:
    fontFamily: "Montserrat"
    fontSize: "24px"
    fontWeight: "700"
    lineHeight: "30px"
    letterSpacing: "-0.3px"
  headline-sm:
    fontFamily: "Montserrat"
    fontSize: "18px"
    fontWeight: "700"
    lineHeight: "24px"
    letterSpacing: "-0.2px"
  title-lg:
    fontFamily: "Spline Sans"
    fontSize: "18px"
    fontWeight: "600"
    lineHeight: "26px"
    letterSpacing: "-0.1px"
  title-md:
    fontFamily: "Spline Sans"
    fontSize: "15px"
    fontWeight: "600"
    lineHeight: "22px"
    letterSpacing: "0px"
  title-sm:
    fontFamily: "Spline Sans"
    fontSize: "13px"
    fontWeight: "600"
    lineHeight: "18px"
    letterSpacing: "0px"
  body-lg:
    fontFamily: "Spline Sans"
    fontSize: "16px"
    fontWeight: "400"
    lineHeight: "24px"
    letterSpacing: "0px"
  body-md:
    fontFamily: "Spline Sans"
    fontSize: "14px"
    fontWeight: "400"
    lineHeight: "21px"
    letterSpacing: "0px"
  body-sm:
    fontFamily: "Spline Sans"
    fontSize: "12px"
    fontWeight: "400"
    lineHeight: "18px"
    letterSpacing: "0.1px"
  label-lg:
    fontFamily: "Spline Sans"
    fontSize: "14px"
    fontWeight: "600"
    lineHeight: "20px"
    letterSpacing: "0.1px"
  label-md:
    fontFamily: "Spline Sans"
    fontSize: "12px"
    fontWeight: "600"
    lineHeight: "16px"
    letterSpacing: "0.2px"
  label-sm:
    fontFamily: "Spline Sans"
    fontSize: "11px"
    fontWeight: "600"
    lineHeight: "14px"
    letterSpacing: "0.4px"
  mono-md:
    fontFamily: "Geist Mono"
    fontSize: "13px"
    fontWeight: "500"
    lineHeight: "20px"
    letterSpacing: "0px"
  mono-sm:
    fontFamily: "Geist Mono"
    fontSize: "11px"
    fontWeight: "600"
    lineHeight: "16px"
    letterSpacing: "0.5px"
rounded:
  sm: "6px"
  md: "10px"
  lg: "12px"
  xl: "16px"
  2xl: "24px"
  full: "9999px"
spacing:
  gutter-xs: "4px"
  gutter-sm: "8px"
  gutter-md: "16px"
  gutter-lg: "24px"
  gutter-xl: "32px"
  section: "64px"
  sidebar-width: "256px"
components:
  button-primary:
    backgroundColor: "{colors.light.primary}"
    textColor: "{colors.light.on-primary}"
    typography: "{typography.label-lg}"
    rounded: "{rounded.md}"
    padding: "10px 20px"
  button-secondary:
    backgroundColor: "{colors.light.surface-container-lowest}"
    textColor: "{colors.light.on-surface}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
  card-architectural:
    backgroundColor: "{colors.light.surface-container-lowest}"
    textColor: "{colors.light.on-surface}"
    rounded: "{rounded.lg}"
    padding: "{spacing.gutter-md}"
  badge-status:
    rounded: "{rounded.full}"
    typography: "{typography.mono-sm}"
    padding: "2px 10px"
---

# Nanvi Manufacturing AI — Design System (`DESIGN.md`)

## 1. Visual Theme and Atmosphere

Nanvi Manufacturing AI follows an **Architectural CAD & Metrology Intelligence** aesthetic. Every screen—from the public enterprise portal to the 9-stage engineering workspace—feels engineered, calm, high-contrast, and instrument-grade:

- **Cool Blueprint Canvas & Crisp Surface Ladder:** Light mode rests on a subtle cool engineering paper tint (`#F8F9FF`) with crisp pure-white (`#FFFFFF`) elevated work cards and `#EFF4FF` recessed headers/sub-containers. Dark CAD mode shifts to a deep optical-comparator navy (`#031427` / `#0B1C30`) that makes 2D drawing callouts, 3D solid edges, and cyan/emerald telemetry stand out without eye strain.
- **Architectural Outlines Over Heavy Blur:** Structural hierarchy is achieved via crisp `1px` borders (`#BFC8CC` in Light, `#3F484C` in Dark) and subtle `shadow-sm` elevation rather than heavy `backdrop-filter: blur(...)` glassmorphism—preventing CSS stacking-context traps on dropdowns, sticky table columns, and popovers.
- **Dark CAD HUD Viewports:** Live drawing analysis canvases, 3D STEP/STL viewers, and industrial process feeds sit inside dark instrument bezels (`#000F21` / `#102034`) with monospace status strips (`ANALYSIS_VIEWPORT // LIVE_FEED`, `OCR_READY`, `14 / 14 MAPPED`).

---

## 2. Color Palette and Roles

### Brand & Semantic Core
- **Primary (`#005062` Light / `#88D1EB` Dark, Container `#0C6980`):** Deep Ocean Teal. Reserved for primary CTAs, active pipeline step pills, active section tabs, balloon IDs (`#01`), and focused input rings.
- **Secondary (`#006398` Light / `#93CCFF` Dark, Accent `#0284C7`):** Sky Azure. Used for secondary step tags (`STEP 01`, `// AUTOMOTIVE`), breadcrumb links, and informational badges.
- **Tertiary / Feasible (`#005522` / `#16A34A`, Container `#DCFCE7` Light / `#00702F` Dark):** Precision Emerald. Strictly represents verified characteristics, feasible (`Yes`) metrology checks, `OCR_READY` live status dots, and final quotation totals.
- **Warning / Review Queue (`#904D00` / `#D97706`, Container `#FFDCC3` Light / `#6E3900` Dark):** Calibration Amber. Highlights tight tolerances (`H7`, `< 20 µm`), low-confidence OCR rows, and human-in-the-loop review items.
- **Error / Non-Feasible (`#BF0715` / `#DC2626`, Container `#FFDAD6` Light / `#93000B` Dark):** Crimson Alert. Reserved for out-of-spec tolerances, non-feasible (`No`) operations, and destructive confirmations.

### Surface Container Hierarchy
| Role | Light Token | Dark Token | Usage |
| :--- | :--- | :--- | :--- |
| Page Canvas | `#F8F9FF` | `#031427` | Main viewport background |
| Primary Card / Sheet | `#FFFFFF` | `#0B1C30` | Cards, tables, sidebar, topbar, GUIC worksheet |
| Recessed / Table Header | `#EFF4FF` | `#102034` | `<thead>`, tab strips, preset bars, sidebar brand box |
| Interactive Hover / Sub-panel | `#E5EEFF` | `#1B2B3F` | Row hover, secondary buttons, HUD headers |
| Architectural Divider | `#BFC8CC` | `#3F484C` | `1px solid` card, input, and table cell borders |

---

## 3. Typography Rules

Three purposeful font families separate editorial authority, dense UI ergonomics, and numerical engineering precision:

1. **Display & Headlines (`Montserrat`, weights 700–800):** Geometric, authoritative headings for hero titles (`48px / -1.2px`), section titles (`32px`), and workspace page headers (`24px`).
2. **UI Titles, Labels & Body (`Spline Sans`, weights 400–600):** Clean technical sans-serif for card titles (`15px–18px`), form labels (`12px`, `600`), buttons (`14px`, `600`), and multi-line engineer comments (`14px / 21px`).
3. **Engineering Telemetry & Code (`Geist Mono`, weights 500–700):** Mandatory `font-variant-numeric: tabular-nums` on all balloon numbers (`#01`), nominal dimensions (`24.000 mm`), bilateral tolerances (`+0.050 / -0.050`), GD&T frames (`// 0.02 | A`), cycle times, and INR quotation figures (`₹ 2,659.46`).

---

## 4. Iconography Rules

- Use **Material Symbols Outlined** (`20px`–`22px` in cards/navigation, `16px`–`18px` in buttons/chips) or crisp `1.8px`-stroke inline SVGs.
- **Avoid informal emoji icons** in navigation, stepper pills, and action buttons; map workspace hubs to technical glyphs:
  - Drawing & 3D CAD: `view_in_ar` / `architecture`
  - Measurement Feasibility: `straighten`
  - Manufacturing Feasibility: `precision_manufacturing`
  - Cost Quotation (GUIC): `request_quote`
  - Quality & EG-F-01: `fact_check`
  - AI Engineering Assistant: `smart_toy` / `psychology`
  - Theme Switch: `contrast`

---

## 5. Spacing and Layout Principles

- **Base Grid:** `4px` micro-unit, `8px` control rhythm, `16px` (`gutter-md`) workspace card padding, `24px` (`gutter-lg`) container padding, `64px` (`section`) public landing vertical rhythm.
- **Public Marketing Layout:** Sticky `64px` translucent top header (`max-w-7xl` / `1280px`), full-bleed dark `#031427` video hero with 4-column telemetry bar, alternating `#F8F9FF` and `#EFF4FF` content sections, and dark `#031427` enterprise footer.
- **Engineering Workspace Layout:**
  - Left collapsible `256px` architectural sidebar with centered right-edge collapse handle (hidden cleanly once minimized, restorable via topbar menu button).
  - Single-row compact topbar (`breadcrumbs` + `headline` on left; `Jump Ctrl+K`, standards chip `ISO 2768 · ASME Y14.5M · MM`, and wide `420px` active drawing status pill on right).
  - 9-step horizontal pipeline stepper (`grid-template-columns: repeat(9, minmax(0, 1fr))` on desktop, responsive wrap on smaller viewports).

---

## 6. Component Stylings

- **Cards (`.card`):** Solid surface background (`#FFFFFF` Light / `#0B1C30` Dark), `1px solid` outline-variant border, `12px` radius (`rounded-lg`), subtle `0 1px 2px rgba(11, 28, 48, 0.05)` shadow, and **no `backdrop-filter`** on container cards so child dropdowns (`z-index: 200`) never clip behind sibling cards.
- **Buttons (`.btn`):** `10px` radius (`rounded`), `Spline Sans` `600` weight, `120ms cubic-bezier(0.2, 0, 0, 1)` transitions. Primary uses `#005062` (`#88D1EB` in Dark); tertiary/secondary uses `#EFF4FF` surface-container-low with `#BFC8CC` border.
- **9-Step Pipeline Stepper:** Completed steps use soft emerald tint (`rgba(22, 163, 74, 0.12)`) with `#005522` text; current step uses solid `#005062` primary fill with white text; upcoming steps use `#FFFFFF` surface with `#BFC8CC` border.
- **Engineering & Feasibility Tables:** Recessed `#EFF4FF` (`#102034` Dark) header row, `1px` row dividers, `tabular-nums` monospace numeric columns, sticky right `ACTION` column where horizontal scrolling occurs, and multi-line auto-expanding `<textarea>` fields (`min-height: 54px`) for engineer notes so typed text is never cut off.
- **Quotation Builder (Step 7):** Toolbar card elevated (`z-index: 80; overflow: visible`) above extensible section tab strip (`All Fields`, `1. Part Info`, `A`–`E`, dynamic `F+` custom sections, and dashed `+ Add Section` trigger) and split live GUIC preview sheet.
