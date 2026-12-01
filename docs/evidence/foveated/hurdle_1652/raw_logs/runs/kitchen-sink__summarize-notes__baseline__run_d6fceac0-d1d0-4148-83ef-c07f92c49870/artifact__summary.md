# Release planning — 2.4.0 (summary)

**Attendees:** Priya (eng lead), Marco (design), Ana (support), Jordan (product)

## What was discussed

- **CLI check results:** Users like the new Viewer but want to see check results
  without opening it. Priya noted the CLI already stores every check result, so
  printing them as each run finishes is a small change. Marco raised a concern
  that long lists would bury failures, and suggested keeping passing checks short
  and showing a reason only when a check fails.
- **Spinner wrapping bug:** Ana raised three support tickets about stray spinner
  lines in narrow terminals. Priya confirmed it's a wrapping bug, not a rendering
  choice, and the fix is to keep the live line within the terminal width.
- **Release scope:** The group debated whether to ship both changes together.
  Jordan preferred one release so the notes tell a single story; nobody objected.

## Decisions

- Ship the CLI check output and the spinner fix together in 2.4.0.
- Show reasons only for checks that did not pass.

## Action items

- **Priya:** land the CLI check output and the spinner fix by Friday.
- **Marco:** review the terminal colors in light and dark themes.
- **Ana:** reply to the three support tickets once 2.4.0 is out.
