---
name: Echo
description: A word-finding aid drawn as a laminated communication board, with one heavy word on a tinted card.
colors:
  ground: "#eef1f4"
  grid: "#dfe4ea"
  panel: "#ffffff"
  ink: "#14181d"
  ink-soft: "#47515c"
  line: "#c5cdd6"
  focus-blue: "#1d4ed8"
  key-yellow: "#ffd84d"
  key-orange: "#f9b46b"
  key-green: "#9fd8ac"
  key-yellow-pale: "#fff2bd"
  key-orange-pale: "#fde0c2"
  key-green-pale: "#d9f1de"
  yes-green: "#1d6b3a"
  live-green: "#1f8a4c"
  notice-fill: "#fff4d6"
  notice-line: "#c99400"
typography:
  display:
    fontFamily: "Atkinson Hyperlegible Next Variable, Atkinson Hyperlegible Next, system-ui, sans-serif"
    fontSize: "clamp(3rem, 1.8rem + 3.6vw, 5.25rem)"
    fontWeight: 800
    lineHeight: 1.02
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "Atkinson Hyperlegible Next Variable, Atkinson Hyperlegible Next, system-ui, sans-serif"
    fontSize: "clamp(2.5rem, 1.6rem + 3vw, 4.25rem)"
    fontWeight: 800
    lineHeight: 1.12
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Atkinson Hyperlegible Next Variable, Atkinson Hyperlegible Next, system-ui, sans-serif"
    fontSize: "clamp(1.6rem, 1.3rem + 1vw, 2.2rem)"
    fontWeight: 750
    lineHeight: 1.12
  body:
    fontFamily: "Atkinson Hyperlegible Next Variable, Atkinson Hyperlegible Next, system-ui, sans-serif"
    fontSize: "1.25rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Atkinson Hyperlegible Next Variable, Atkinson Hyperlegible Next, system-ui, sans-serif"
    fontSize: "1.05rem"
    fontWeight: 700
    lineHeight: 1.2
rounded:
  md: "14px"
  lg: "22px"
  pill: "999px"
spacing:
  xs: "8px"
  sm: "14px"
  md: "22px"
  lg: "32px"
  xl: "48px"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.panel}"
    rounded: "{rounded.md}"
    padding: "12px 28px"
    height: "64px"
  button-quiet:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "12px 22px"
    height: "56px"
  button-yes:
    backgroundColor: "{colors.yes-green}"
    textColor: "{colors.panel}"
    rounded: "{rounded.md}"
    height: "64px"
  cell:
    backgroundColor: "{colors.key-yellow}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "12px 14px"
    height: "76px"
  word-card:
    backgroundColor: "{colors.key-orange}"
    textColor: "{colors.ink}"
    typography: "{typography.display}"
    rounded: "{rounded.lg}"
    padding: "18px 24px"
    height: "180px"
  board:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.lg}"
    padding: "20px 22px"
---

# Design System: Echo

## Overview

**Creative North Star: "The Laminated Board"**

Echo looks like a communication board on a table: a cool grey-white ground with a fine 32px grid, white panels with a firm outline, and cells tinted the way Fitzgerald-key boards tint them. The suggestion is a cell lifted off that board and enlarged: one heavy word on a tinted card, tap to hear it. The type is Atkinson Hyperlegible Next throughout, large, with ink-coloured text on every tint.

The density is low and the targets are big. Everything solid has a thick bottom edge, as if the cell were a physical tile. Interface chrome stays plain so the tinted words carry the colour. The system refuses the dark engineering console (near-black with mint accents) and the generic SaaS hero; a dark theme exists, but it keeps the board, tints and heavy type.

**Key Characteristics:**
- Cool neutral ground with a visible grid; colour comes only from the three cell tints and a few state colours.
- One ink-filled primary button per view; everything else is white with an ink outline.
- 56px minimum tap targets, 64px for the main actions.
- Tile-like depth: a flat bottom lip, not a blur.
- Light and dark themes, plus reduced motion.

## Colors

A grey-white laminate carrying three board tints and ink.

### Primary
- **Board Ink** (#14181d): text on every tint, outlines, the primary button fill, the focus-adjacent cell ring and the caret. In dark theme it inverts to near-white (#eef1f4).

### Secondary
- **Name Yellow** (#ffd84d): cells for names and places (capitalised words), the wordmark tile and the "heard" chip.
- **Thing Orange** (#f9b46b): cells for other nouns and things.
- **Doing Green** (#9fd8ac): doing words, the kicker pill and the third explanatory sign.
- **Pale tints** (#fff2bd, #fde0c2, #d9f1de): the smaller alternate cells beside the main card, so the main card stays the strongest colour.

### Tertiary
- **Yes Green** (#1d6b3a): only the "Yes, that's it" button and the confirmed-card outline.
- **Live Green** (#1f8a4c): the listening status dot and its level halo.
- **Focus Blue** (#1d4ed8): the focus ring, and nothing else.

### Neutral
- **Laminate Ground** (#eef1f4) with **Grid Line** (#dfe4ea) at 32px pitch.
- **Panel White** (#ffffff): board, settings, transcript, buttons.
- **Soft Ink** (#47515c): secondary text. **Edge Grey** (#c5cdd6): panel outlines and dashed dividers.
- **Notice Cream** (#fff4d6) with **Notice Amber** (#c99400): the plain-words notice box.

### Named Rules
**The Ink-On-Tint Rule.** Text on a tint is always Board Ink, in both themes. Tints are never used as text colour and never behind white text.

**The Tint Means Word-Kind Rule.** Yellow, orange and green tell the kind of word. They are not used as decoration, status, or brand accent, except the yellow wordmark tile and the green kicker as board signatures.

## Typography

**Font:** Atkinson Hyperlegible Next (variable, self-hosted, system-ui fallback), for display, body and labels alike.

**Character:** Open, unambiguous letterforms, set big and heavy for display and plain for reading. No second family.

### Hierarchy
- **Display** (800, clamp 3rem to 5.25rem, 1.02): the word on the card only.
- **Headline** (800, clamp 2.5rem to 4.25rem, 1.12, -0.02em): the page h1; smaller on the listening page (2.2 to 3.4rem).
- **Title** (750, clamp 1.6rem to 2.2rem): section h2; board and card headings drop to 1.35rem.
- **Body** (400, 1.25rem at desktop, 1.2rem at 390, 1.5): running text; the lede is 1.25 to 1.45rem, capped near 34rem.
- **Label** (700, 1.05rem): buttons, kicker, card hints. Cell titles are 800 at 1.1rem; the spoken line is 650 at 1.35 to 1.75rem.

### Named Rules
**The One Heavy Word Rule.** Only the suggested word is set at display size. Nothing else on screen competes with it.

## Layout

A single wide container (up to 1240px, 48px side margins, 32px at 720px and below). The first viewport is a two-column grid at 5fr to 7fr with a 48px gap: copy and two big buttons on the left, the board on the right. Below 1060px it stacks, so the board follows the buttons. A second band presents three tinted signs on a 3-column grid, going to one column at 720px. The listening screen is a narrower 880px column.

Spacing runs on a loose 8, 14, 22, 32, 48 rhythm. Line lengths are capped in rem (34, 38, 44 rem). Four example cells sit in a 4-column row, 2 columns at 720px and below. Answer buttons sit in a 2-up row; on the listening screen the thumb bar and the Yes button follow the user's chosen hand.

## Elevation & Depth

Depth is a physical lip rather than blur. Cells and the card carry an inset bottom band (inset 0 -4px 0 at 14% ink; 6px at 16% on the card). Buttons have a solid ink under-edge (0 3px 0) that shortens on hover and collapses on press. Panels have a light soft shadow, and the word card a stronger one.

### Shadow Vocabulary
- **Panel** (`0 1px 0 rgb(20 24 29 / 0.06), 0 6px 18px -8px rgb(20 24 29 / 0.18)`): board, settings.
- **Card** (`0 2px 0 rgb(20 24 29 / 0.12), 0 18px 40px -18px rgb(20 24 29 / 0.35)`): the word card.
- **Key edge** (`inset 0 -4px 0 rgb(20 24 29 / 0.14)`): every tinted cell.

### Named Rules
**The Tile Lip Rule.** Raised things show a hard edge at the bottom; they do not glow or blur.

## Shapes

Soft but sturdy: 14px for buttons, cells and fields; 22px for the board, word card, settings and signs; full pills for the kicker, "heard" chip and recent words. Outlines are 2px (ink on buttons and fields, edge grey on panels). Dashed 2px edges mark places where something will arrive (the empty card, the controls divider, the guide). The empty card adds a diagonal hatch on the grid colour.

## Components

### Buttons
- **Shape:** 14px radius, 2px ink border, ink under-edge.
- **Primary:** ink fill, white text, the only filled-ink button on a view. Big size is 64px high, 1.3rem.
- **Quiet:** white fill with ink text, the default `.btn`; 56px high.
- **Yes:** green fill with white text, used for confirmation only.
- **Hover / Active:** lifts 1px, then presses 3px into its edge. Disabled drops to 60% opacity. Full width at 720px and below.
- **Focus:** a 4px focus-blue outline offset 3px, on every interactive element.

### Cells and the word card
- Cells are tinted tiles, left-aligned, 76px high, bold title plus a small cue. The current example gets a ring: panel-white gap then ink line.
- The word card is 180px high, tinted by word kind, with a small label, the display word and a "Tap to hear it" line with a speaker icon. It arrives with a short rise. Yes adds a 4px green outline; no desaturates it; asking dims the word.
- Alternates are two pale-tint cells under the card, labelled "This one".
- The empty card is hatched and dashed, with one plain waiting sentence.

### Board
A white panel with 2px grey border: heading and note, four example cells, the spoken line with a blinking caret, the card slot, and controls under a dashed divider.

### Recent words and notices
Recent words are pill buttons, 48px high, each with a speaker icon and the word. Notices are cream with an amber 2px border, written in plain words.

## Do's and Don'ts

### Do:
- **Do** colour a cell by word kind (yellow name, orange thing, green doing) with Board Ink text.
- **Do** keep targets at 56px or more, and pair every icon with a word.
- **Do** keep one ink-filled primary button per view.
- **Do** keep depth as a hard bottom lip, and let the grid ground show.
- **Do** honour reduced motion by switching off all animation and transition.
- **Do** keep the card and example cells as the brightest colour on screen in dark theme, too.

### Don't:
- **Don't** return to the near-black and mint engineering console, or a hero with gradient text, a stock illustration or a row of identical feature cards.
- **Don't** set text in a tint colour or put white text on a tint.
- **Don't** add a second typeface or a second accent colour beyond the three tints and the state colours.
- **Don't** use blurred glow shadows or glass effects.
- **Don't** put anything on a timer; the last card stays until the next one.
