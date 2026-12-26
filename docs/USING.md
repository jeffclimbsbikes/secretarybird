# Using

Secretarybird runs either as the app or as the terminal tool (see [BUILDING.md](BUILDING.md)). Both use the
same settings, and only one can run at a time.

## First run

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/first-run-dark.png">
  <img src="images/first-run.png" width="720" alt="First run: save the recovery key, allow three permissions (Microphone, Accessibility, Input Monitoring), relaunch, download the model (about 2.5 GB, once), then dictate">
</picture>

The setup screens take you through these steps in order.

## Permissions

| Permission | Used for |
|---|---|
| Microphone | Recording while the key is held, plus a moment after release. |
| Input Monitoring | Detecting when the key goes down and up. It only listens. It takes effect after a relaunch. |
| Accessibility | Sending ⌘V to paste. Without it, the text is copied instead. |
| System Audio Recording | Only with `pause_media` on: measuring whether something is playing. The grant takes effect after a relaunch. |

The app only asks for a permission when you click a button on a setup screen or the Permissions page, or, for System Audio Recording, when you turn on Pause media in Settings. The Permissions page shows the System Audio Recording row only while `pause_media` is on.

## App

- Setup screens: recovery key, missing permissions, relaunch, model download and a practice dictation.
- Window pages: Home (words dictated, time saved, top apps), History (search, Copy, Add to Dictionary,
  Delete), Dictionary, Settings and Permissions.
- Menu bar: status, Paste Last Dictation, Copy Last Dictation, Paste Recent (the last five), Show All in
  History, Microphone, Pause Dictation, Open Secretarybird, Settings and Quit.
- To delete a dictation in History, press the Delete key or right-click the row. The app asks first, then
  removes its text and audio. Paste Last Dictation, Copy Last Dictation and Paste Recent won't bring it back.
- The pill shows Recording, Transcribing, Copied or an error card. It never takes keyboard focus.
- While recording and transcribing, a small tag above the pill shows which microphone is in use. The name is
  never logged.
- If the Keychain no longer has the history's encryption key, a window asks for your recovery key. Restore
  opens the history with the key you enter, and Quit closes the app. Start Over asks you to confirm, then moves
  the history into a "set aside" folder without deleting it and starts an empty one (see
  [PRIVACY.md](PRIVACY.md)).
- If a startup step fails, the app opens the page where you can fix it. If the model or microphone hangs, the
  app relaunches itself, at most 3 times in 10 minutes.
- The log is at `~/Library/Logs/Secretarybird/secretarybird.log`, one JSON object per line.

## Updating

With Homebrew, run `brew upgrade --cask secretarybird`. With the DMG, quit Secretarybird, then replace the app
in Applications with the new one. Your history and the model stay.

## Pause media

With `pause_media` set to `"pause"` (Pause in Settings), pressing the dictation key pauses the music or video that
is playing, and it resumes after the text is pasted or copied. It is off by default. A change to the setting
applies to the next dictation.

- It posts the Play/Pause media key, so Accessibility must be on.
- It pauses only what is audible: a paused browser tab, or a short alert, is left alone. It needs the System Audio
  Recording permission, which Secretarybird asks for when you turn Pause media on. If you declined, turn it on in
  System Settings, Privacy & Security, Screen & System Audio Recording, then relaunch. Without it, or before
  macOS 14.2, nothing is paused.
- The microphone opens once the sound has stopped, usually 0.2 to 0.5 s after the key-down. After 1 s the pill shows
  "Waiting for audio to stop…". If you let go of the key or press Esc meanwhile, nothing is recorded.
- If the key reached some other app and the sound goes on, it is pressed again to undo it.
- `pause_media_when` is `"speakers"` by default: only when the sound comes out of the Mac's own speakers, not
  headphones, Bluetooth, HDMI or a USB device. `"always"` allows any output.

## Hot keys

These work in any app.

| Keys | Action |
|---|---|
| ⌃⌥V | Pastes the newest dictation, then restores your clipboard. If it's older than 10 minutes, it isn't pasted and a card points you to the menu. |
| ⌃⌥X | Copies the newest dictation so you can paste it with ⌘V. |

For older dictations, use Copy in History or Paste Recent in the menu bar.

## When text is pasted

- A tap shorter than 0.3 s does nothing. So does another key pressed in the first 0.3 s of the hold, so
  shortcuts that use the dictation key still work.
- To cancel, press Esc while you hold the key, after the first 0.3 s. The recording ends and is transcribed
  and saved in History, but nothing is pasted or copied. The app in front receives the Esc too.
- Any other key pressed later in the hold does what `stray_keys` says ("When another key is pressed while
  dictating" in Settings). By default the recording continues, and the text is pasted when you release the
  dictation key. `"copy"` keeps recording too, but copies the text instead. `"cancel"` makes any key work
  like Esc. A change applies to the next dictation.
- While Secretarybird's Settings page is in front, the dictation key does nothing. Nothing is recorded, copied
  or shown, unless dictation is paused, which shows the Paused card.
- The text is copied instead of pasted if the front app or its front window changed after you pressed the key,
  the front app can't be identified, Secretarybird is in front, Accessibility is off, or the text was ready
  more than 10 s after the recording ended. The recording ends `release_tail_s` after you release the key.
- After a paste, your previous clipboard is restored after `restore_delay_s`. If you copied something else in
  the meantime, that is kept instead. If macOS doesn't let Secretarybird read the clipboard, nothing is
  restored and the dictated text stays on it.

## Nothing was pasted

Each dictation's line in the log has an `outcome` (`pasted`, `copied`, `empty`, `failed`, `cancelled` or `ignored`) and a
`reason`. A tap or a key chord is `ignored`: it shows no card and doesn't appear in History. A hold of 0.3 s or
longer that you release before the microphone delivers any audio is also `ignored` and isn't in History, but
it shows a card saying the microphone started too late, or that the media was still pausing. A hold shorter than 1 s with nothing heard is `empty`
and shows no card.

## Known limits

- The microphone opens when you press the key. Bluetooth microphones can take a second or more to start, so
  speaking right away can cut off your first word.
- Pasting sends Command with the key that types V in your current keyboard layout, and it follows layout
  changes. It uses the V position of a US layout only if the layout can't be read or has no V key.
- The Paste Last (⌃⌥V) and Copy Last (⌃⌥X) hot keys are set by key position. On a layout such as Dvorak they
  are the keys where V and X sit on a US keyboard.
- If the Mac sleeps, the input device changes or the audio stream stops during a recording, the dictation
  fails. Its audio is saved and nothing is pasted.
- English only. The speech model is an English model.
- Every dictation is saved to the history, with its audio when there is any. No setting turns the history off
  yet, and it has no size limit.
- The app and model take about 3 GB of disk. At the default precision it uses about 2.5 GB of memory at rest,
  and more during a long dictation. The Precision setting can bring that down to under 1 GB.
- On many keyboard layouts outside the US, Right Option types characters. Choose another dictation key on the
  Settings page.
