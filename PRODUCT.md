# Echo

Echo is a word-finding aid built for aphasia. It listens while a person talks, notices when they get stuck on a word (a long pause, an "um", or a description such as "the thing you put bread in"), and shows the word it thinks they are looking for on a large card they can tap to hear.

These notes were written from the owner's brief and the 2026-12-05 audit; they were not gathered in an interview.

## Who uses it

- A person with anomia or mild-to-moderate aphasia, mid-conversation, often after a stroke. They may read slowly, may have weakness on one side, and need the word quickly without losing their sentence. They use a laptop on a table or a phone propped up, at home, in ordinary indoor light.
- A family member or carer who sets it up and sits beside them.
- A speech-language pathologist curious whether it is useful.
- A visitor from the owner's site who wants to see it work in under a minute, usually without wanting to speak to a computer.

## What it must do

- Show the product working before anything is asked of the visitor: a recorded replay of four short clips through the real pipeline, in any browser, with no microphone.
- Let a visitor try it live with their own voice in Chrome or Edge on a computer, after a plain explanation of where the sound goes.
- On the listening screen: one calm large word card, two smaller alternates, tap to hear the word, "Yes, that's it" and "No, try again", the last card stays until the next one, a pause control. Nothing on a timer.
- Say in words, never codes: microphone denied, browser unsupported, connection lost, today's demo budget used up.

## Constraints

- Large type, targets of 56 px or more, one-hand reach, at most three choices at a time, every icon with a word, AA contrast, light and dark, reduced motion.
- No clinical claims and no reflexive disclaimers. Say what it does and how to try it.
- Everything is served from the app's own origin: fonts, models, audio.
- The old engineering console stays reachable at /console.

## Brand

- Name: Echo. Quiet link back: "by Liqian (Eric) Yan · liqianyan.com".
- The HackMIT console's near-black and mint is retired with the console; the public app gets its own identity.
