# Settings

Settings live in `~/.config/secretarybird/settings.toml`, or the file given with `--config PATH`. If the file has
an unknown setting or an invalid value, startup stops and names it. The Settings page edits the file in place and
keeps your comments.

| Setting | Default | Values | Meaning |
|---|---|---|---|
| `dictation_key` | `"right_option"` | `"fn"`, `"left_control"`, `"left_shift"`, `"right_shift"`, `"left_command"`, `"right_command"`, `"left_option"`, `"right_option"`, `"right_control"` | The key you hold to dictate. |
| `release_tail_s` | `0.3` | 0 to 10 | Seconds of audio kept after you release the key. |
| `restore_delay_s` | `1` | 0 to 10 | Seconds before your previous clipboard is restored. |
| `mic_start_warning_s` | `0.2` | 0 to 10 | Show a warning if the microphone takes longer than this to start. |
| `max_recording_s` | `300` | 1 to 3600 | Longest recording. A longer hold is stopped and transcribed. |
| `stray_keys` | `"paste"` | `"paste"`, `"copy"`, `"cancel"` | What another key does after the first 0.3 s of a hold: keep recording and paste, keep recording and copy, or cancel and save to History. Esc always cancels. |
| `precision` | `"float32"` | `"float32"`, `"bfloat16"`, `"int8"`, `"int4"` | Model weight precision. Smaller values use less memory. |
| `pill` | `true` | `true` or `false` | Show the pill at the bottom of the screen. |
| `pause_media` | `"off"` | `"off"`, `"pause"` | Pause what is playing while you dictate, and resume it after: off or pause. Needs System Audio Recording. |
| `pause_media_when` | `"speakers"` | `"speakers"`, `"always"` | Pause only when the sound comes from the Mac's speakers, or on any output. |
| `sounds` | `false` | `true` or `false` | Play start and stop sounds (app only). |
| `menu_previews` | `false` | `true` or `false` | Show dictation text in the Paste Recent menu (app only). |
| `microphone` | `""` | text | Core Audio UID of the microphone. Empty means the system default (app only). |
| `typing_wpm` | `40` | 5 to 250 | Your typing speed, used for Home's time-saved figure (app only). |

For completion and validation in an editor that uses Taplo (such as the Even Better TOML extension), add
`#:schema <URL of docs/settings.schema.json>` as the file's first line.

## Precision

The `precision` setting trades memory against accuracy. `int8` and `int4` quantize the same pinned model when it
loads, so there is no extra download. Changing the setting reloads the model on the next launch.

| Settings page | Value | Memory after load | WER |
|---|---|---|---|
| Full · 2.5 GB | `"float32"` | 2.47 GB | 2.81% |
| Less memory · 1.8 GB | `"bfloat16"` | 1.81 GB | 2.80% |
| Small · 1.0 GB | `"int8"` | 1.03 GB | 2.78% |
| Smallest · 0.8 GB, may miss rare words | `"int4"` | 0.80 GB | 2.73% |

These were measured on 400 LibriSpeech clips on one Mac (M1 Max), so they are a guide. `int4` changed the text of
about 8% of the clips, about as many for the better as for the worse. Speed was within about 7% of `float32`, except
`bfloat16`, which was about 25% slower.

On 20 minutes of one person's everyday dictation, full of technical terms, `int8` changed 0.9% of the words that
`float32` wrote, almost all spelling variants such as "wanna" for "want to". `int4` changed 3.0%, including names and
terms, for example "CAD" written as "cab". That is why only `int4` is labelled as able to miss rare words.

## Dictionary

The dictionary lives in `~/.config/secretarybird/dictionary.toml` and fixes words the model gets wrong.

```toml
version = 1

[[term]]
written = "400 IM"
heard = ["former IM", "four hundred I M"]
```

- Each `heard` phrase (up to 6 words) is replaced with `written`.
- Phrases made only of common English words, such as "read me" for `README`, are skipped unless the term sets
  `replace_common = true`. The common-word list is SCOWL, in `src/secretarybird/assets/wordlist/`.
- The file is reread every time you press the dictation key. If it fails to load, the last version that loaded
  stays in use.
