# Architecture

Every dictation runs in a single loop on a single thread. The loop only talks to macOS, the microphone and the
model through `dictation.Outside`, so the tests and `secretarybird check` can run the same loop with the fake
implementations in `standins.py`. The loop runs inside either the terminal tool (`cli.py`) or the app
(`app.py`). A lock file in the data folder makes sure only one of them runs at a time.

## Modules

All modules are in `src/secretarybird/`. Core modules never import from `macos/`, `pill/` or `ui/`, and
`tests/test_imports.py` enforces this. The root modules `cli.py`, `startup.py`, `app.py`, `check.py` and
`standins.py` are exempt from that rule and may import any layer, because they put the layers together.

| Module | Responsibility |
|---|---|
| `loop.py` | Waits for a key-down and runs a dictation. Handles Paste Last and Copy Last. |
| `dictation.py` | The steps of one dictation, the `Outside` interface, and the warm-up and mic-close threads. |
| `microphone.py` | Opens the input device, collects audio blocks and reports a broken stream. |
| `engine.py`, `model_files.py` | Runs Parakeet on MLX, and downloads the pinned model. |
| `saving.py` | Resamples to 16 kHz, encodes FLAC in memory, and holds the data folder lock. |
| `paste.py` | Pastes through the clipboard, or copies. |
| `pause_media.py` | Decides from the measured sound whether to pause what is playing, pauses it at the key-down, and resumes it once the outcome is known. |
| `dictionary.py` | Loads `dictionary.toml` and applies it. |
| `store.py`, `history.py`, `dbkey.py` | The SQLCipher history and its encryption key. |
| `settings.py`, `tomlfile.py`, `state.py` | The settings model (pydantic) and `SettingsFile`, the background file writer, and `state.json`. |
| `logs.py`, `interrupts.py` | Logging and scrubbing; Ctrl-C, signals and the watchdog. |
| `startup.py`, `cli.py`, `app.py` | Startup, the command line and the app. |
| `requests.py`, `keys.py`, `indicator.py`, `sounds.py`, `audio_devices.py`, `check.py`, `stamp.py`, `private.py` | Smaller pieces. The first line of each file describes it. |
| `macos/` | Key tap, hot keys, Keychain, permissions, the run loop, the default output and play/pause key (`media.py`), and the Core Audio tap that measures other apps' sound (`audio_tap.py`). |
| `pill/`, `ui/` | The pill and the app windows. |

`packaging/launcher.swift` is the executable for both the development and release app. It loads libpython into
its own process, so the process has the app's bundle ID and holds its macOS permissions. A development build
loads the repository's pixi environment (`SBRepoPath`). A release build loads its own copy from
`Contents/Resources/python`.

## A dictation, step by step

1. The key tap classifies each key event and queues it. The loop picks up a key-down. The key-down starts nothing
   while dictation is paused, while a first run's recovery key window is showing, or while Secretarybird's
   Settings page is in front.
2. If `pause_media` is on and another process is heard playing sound, the play/pause key is posted and the pill
   shows Starting until the sound stops (at most 3.5 s), then the microphone opens. The wait is shown in the pill
   after 1 s. The microphone opens at once when nothing is playing. The model warm-up starts and the frontmost app
   is recorded.
3. Recording continues until the key is released, the stream breaks, the Mac sleeps or the length limit is
   reached. Another key in the first 0.3 s makes a chord and drops the press. After that, Esc ends the
   recording and cancels the paste. Any other key follows `stray_keys`, read at the key-down: by default the
   recording continues and the text is pasted, `copy` continues and then copies, and `cancel` treats it as Esc.
   The stream is closed on its own thread.
4. The audio is resampled to 16 kHz and encoded as FLAC in memory. The model is given the samples decoded back
   from that FLAC.
5. After the warm-up finishes, the model runs under the watchdog, and then the dictionary is applied.
6. The text is pasted into the app that was frontmost at the key-down. It's copied instead if that app or window
   changed, Accessibility is off, Secretarybird is in front, or the text is ready more than 10 s after the
   release tail ended.
   After a cancel it's neither pasted nor copied, only saved.
   Whatever the outcome, a dictation that paused the media resumes it as soon as the outcome is known.
7. The text, the dictation's details and the FLAC are saved in one transaction, and the `dictation` log line is
   written.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-states-dark.png">
  <img src="docs/images/architecture-states.png" alt="Pill states: Rest, then Starting and Recording while the key is held, then Transcribing. From there it returns to Rest when the text is pasted, shows Copied when it is not pasted, or shows Trouble when the dictation failed, the microphone started too late, a hold ended while the media was still pausing, or a hold of at least 1 s heard nothing. A tap, or another key in the first 0.3 s of the hold, returns to Rest. A cancel later in the hold goes through Transcribing to Rest with a Cancelled card." width="576">
</picture>

The pill's states during one dictation. Copied and Trouble go back to Rest on their own.

## Threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-threads-dark.png">
  <img src="docs/images/architecture-threads.png" alt="Threads: the main thread sends key events to the dictation loop and is told what to show; the audio thread sends microphone audio to the loop; the loop saves to the encrypted history. Short-lived helper threads warm the model, close the microphone and watch for hangs." width="576">
</picture>

The dictation thread runs the model, saves the result and polls the key. The other threads feed it data or run
alongside it.

The pause at the key-down and the resume after the paste each run on a short-lived thread, because a Core Audio
call on a device that is going away can block. The loop waits for the pause for at most 3.5 s.

`dictation.finish` waits for the warm-up, mic-close and resume threads. The writer thread (`tomlfile.Writer`) writes
`settings.toml`, `dictionary.toml` and `state.json`, and runs deletes from History. Before the app exits because
of a hang, the watchdog thread writes every thread's stack to the log. The diagram shows only the three long-lived
hand-offs. It leaves out the writer, warm-up, mic-close and watchdog threads, `setup`, background
jobs (`runloop.background`) and the audio device watcher.

## Storage

| What | Where |
|---|---|
| Settings | `~/.config/secretarybird/settings.toml`. An unknown setting stops startup. |
| Dictionary | `~/.config/secretarybird/dictionary.toml`, reread at every key-down. |
| History | `secretarybird.db` in the data folder, using SQLCipher with WAL, `synchronous=FULL` and `fullfsync`. |
| Encryption key | 32 random bytes in the login Keychain, not synced. Only the app writes it. |
| Data folder | `~/Library/Application Support/Secretarybird/` (folder 0700, files 0600). Holds the history, `state.json`, the lock file, the relaunch record and the model. |

## Design decisions

| Decision | Reason |
|---|---|
| The key tap only listens | It can't block or change any key event. |
| Carbon hot keys are called through ctypes | PyObjC doesn't wrap Carbon's hot key API. |
| The paste's key code is looked up on the main thread and cached (`macos.desktop.PasteKey`) | The keyboard layout may only be read on the main thread, and the paste is posted from the dictation thread. `macos.desktop.paste_key` never raises. It returns the US position of V (key code 0x09) when the layout can't be read or has no V key. |
| The model is warmed up every 5 s, only while the key is held | macOS can page the model out of memory after 10 to 20 s idle. |
| The model is downloaded once, at a pinned revision with pinned SHA-256 hashes | The download is the app's only network access. |
| librosa, numba and llvmlite are never imported | The hardened runtime kills llvmlite's JIT compiler. |

## Failure rules

Each rule is enforced in the code listed next to it and covered by tests.

| Rule | Enforced in |
|---|---|
| Each dictation is saved together with its audio in one transaction. If the database can't be written right now (full disk, lock, I/O error), the dictation is kept in memory, up to 20 of them, and retried. If it can never be written, it's dropped and logged. | `dictation.finish`, `store.Saver`, `store.add_dictation` |
| A deleted dictation is never pasted or copied again, and a retry never writes it back. Its freed space in the database is overwritten with zeros. | `ui.history.delete_dictation`, `history.Recent.forget`, `store.Saver.forget`, `store.delete_dictation` |
| No dictated text or audio is stored in a plain-text file, except the words of a fix the user adds to the Dictionary. The history's folder and files are private (0700 and 0600). | `store.connect`, `store.create`, `private.private_opener` |
| A new key is never created over an existing history. Probing the history never changes it. Only the app writes to the Keychain. | `dbkey.start`, `store.connect(write=False)` |
| A crash during any key step (create, restore, or promoting a pending key left by 0.1.0) leaves a key in the Keychain that opens the history. | `dbkey.start`, `dbkey.promoted`, `dbkey.restore` |
| `dbkey.start` never raises. If it hits a bug, the history stays closed and the error type and stack are logged. | `dbkey.start` |
| The key never appears in any form in a log line, an exception or any file other than the Keychain. `state.json` only stores a 4-byte hash prefix. | `dbkey.Key`, `dbkey.KeychainError`, `dbkey.fingerprint` |
| No log line contains dictated text or the previous clipboard. Errors are logged by type, never by message. In the app's log, a logged stack keeps its error types and frames and loses its messages, including those of an exception group's members and the line a syntax error quotes. The text of a `MicrophoneError` names its cause by type only. The terminal tool prints tracebacks with their messages, with only the dictated text in progress scrubbed. | `logs.scrub`, `logs.type_name`, `logs.without_messages`, `dictation.described`, `microphone.Microphone._open` |
| Microphone names are never logged, only the kind of device. `secretarybird check` reports the microphone as "the default input". | `audio_devices.py`, `check.check_microphone` |
| On every path, the clipboard ends with its previous contents, the dictated text, or whatever the user copied in the meantime. There are two exceptions. If a write fails and the previous contents can't be put back, either because they couldn't be read first or because the restore also fails, the clipboard is left empty and `clipboard.left_empty` is logged. And a restored item that a password manager marked as concealed is cleared 90 s later unless something else was copied. | `paste.Clipboard.paste`, `paste.Stage`, `Interrupts.shield` |
| If the Mac sleeps, the device disappears or the stream errors, the dictation fails and its audio is saved. Nothing is pasted. Text that is ready more than 10 s after the release tail ended is copied instead of pasted. | `dictation.hold`, `microphone.Recording.problem`, `dictation.paste_text`, `LATE_TEXT_S` |
| The microphone is never left open. It's closed before the next dictation and before shutdown. | `dictation.close_behind`, `dictation.ensure_closed` |
| Every wait has a time limit. Ctrl-C stops the app promptly. If the model or microphone hangs, the app logs it and exits. | `interrupts.watchdog`, `dictation.hung` |
| A missed key-up can't keep the microphone open, and recordings have a maximum length. The key poll only ends a recording after it has seen the key held down. | `dictation.hold` |
| One press of a hot key makes one request. Key repeats while it's held are ignored. | `macos.hotkeys.HotKeys._request`, `REPEAT_GAP_S` |
| The key tap only listens and ignores events the app posts itself. A tap, a key chord or silence pastes nothing. A chord is another key in the first 0.3 s of the hold. A later key ends the recording only if it is Esc or `stray_keys` is `cancel`. | `macos.desktop.KeyTap`, `keys.classify`, `dictation.hold`, `dictation.is_chord` |
| A cancel, by Esc or by another key with `stray_keys` set to `cancel`, pastes and copies nothing. The audio is still transcribed and the dictation is saved as `cancelled`. | `dictation.hold`, `dictation.steps` |
| The key tap is rebuilt after a wake or a user switch. If macOS refuses it, it's retried 4 times over about a minute using run loop timers (no polling). If every retry fails, the menu, window and pill show that the key isn't heard until the next wake. | `macos.desktop.KeyTap._rebuild`, `Session.key_heard` |
| The warm-up never delays recording and never runs at the same time as the model call. Its output is discarded. | `dictation.Warming`, `dictation.transcribe` |
| A problem with the dictionary never stops a dictation. | `dictionary.Current.read`, `dictation.apply_dictionary` |
| The pill can't break a dictation. After its first error, it's turned off until the app restarts. | `indicator.Guarded` |
| A logging call never raises. | `logs.never_raises`, `logs.Lines` |
| Only the model download uses the network, and only when the user asks for it. | `model_files.py` |
| A permission is only requested when the user clicks a button. | `ui.permissions.GrantModel.click`, `ui.onboarding.Flow.primary` |
| Only one of the terminal tool and the app can run at a time. | `startup.take_lock` |
| If a startup step fails, the window shows it and the app keeps running. | `Session.prepare`, `Session.fail` |
| On quit, the app waits up to 10 s for a dictation in progress and saves it. Every cleanup step has its own time limit. | `Session.should_terminate`, `macos.runloop.quit_later` |
| After a hang, the app relaunches itself at most 3 times in 10 minutes. | `Session.hang_exit`, `macos.runloop.relaunch` |
| A dictation made while Secretarybird is in front is copied, never pasted into Secretarybird itself. While Secretarybird's Settings page is in front, the dictation key starts nothing. Nothing is recorded, copied or shown, and only `press.ignored_settings` is logged. Pausing and a first run's recovery window are checked first, and they show their own card. | `paste.why_not_paste`, `loop.ignored` |
| Pausing media never stops or delays a dictation for more than 3.5 s. Any Core Audio or key error is logged as `media.failed` and the dictation goes on. After the limit the microphone opens anyway (`media.slow`), and a pause that has not pressed the key by then never does. One that has may still press it again to undo a press that reached another app. After a watchdog hang the app exits without resuming, so the media stays paused. | `pause_media.Pausing.begin`, `pause_media.Pausing._pause` |
| The media key is posted only when sound from another process is heard through the audio tap, because the key toggles and would start playback. Without Accessibility, without System Audio Recording, or before macOS 14.2, it is never posted (`media.decided` gives the reason, and `media.unavailable` says once that the sound cannot be heard). | `pause_media.Pausing._pause`, `pause_media.heard`, `macos.media.Output.hear` |
| Sound that goes on after the key means the key reached another app, so it is pressed again and nothing is resumed (`media.wrong_target`). Only the media that this dictation paused is resumed, once. | `pause_media.Pausing._verify`, `pause_media.Pausing.resume` |
| Turning `pause_media` on in Settings asks for System Audio Recording with the private `TCCAccessRequest`, because a tap never makes macOS prompt. The Permissions page shows its row only while the setting is on. | `macos.grants.request_system_audio`, `ui.permissions.WITH_PAUSE_MEDIA` |
| librosa, numba and llvmlite are never imported. | `tests/test_imports.py` |
