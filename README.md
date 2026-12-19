<p align="center"><img src="packaging/icon/master.svg" width="128" alt="Secretarybird icon"></p>

<h1 align="center">Secretarybird</h1>

<p align="center">Push-to-talk dictation that runs entirely on your Mac. Hold a key, speak, and let go, and your words are pasted where you're typing.</p>

<p align="center"><a href="https://jacobbeaudin.com/blog/secretarybird/"><img src="docs/images/demo.png" width="720" alt="Demo: dictating into Zed with Wi-Fi off. The first try writes Jake Bowden; after adding Beaudin to the dictionary, the next try writes Jake Beaudin."></a><br>
<sub><a href="https://jacobbeaudin.com/blog/secretarybird/">Watch the 38-second demo</a>, recorded with Wi-Fi off. Sound on.</sub></p>

<p align="center">
  <a href="https://github.com/jacobcbeaudin/secretarybird/actions/workflows/ci.yml"><img src="https://github.com/jacobcbeaudin/secretarybird/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/macOS-14%2B%20%C2%B7%20Apple%20silicon-black" alt="macOS 14 or later on Apple silicon">
  <a href="https://github.com/jacobcbeaudin/secretarybird/releases/latest"><img src="https://img.shields.io/github/v/release/jacobcbeaudin/secretarybird" alt="Latest release"></a>
</p>

**Status: alpha.** I built it for my own use and I use it every day. Expect rough edges.

## Install

Requires a Mac with Apple silicon, macOS 14 or later, and about 3 GB of free disk. English only.

```sh
brew install --cask jacobcbeaudin/tap/secretarybird
```

Or download the DMG from [Releases](https://github.com/jacobcbeaudin/secretarybird/releases/latest) and drag Secretarybird to Applications. Releases are signed with a Developer ID and notarized by Apple.

Then open it:

1. Save the recovery key it shows. It is the only way to open your history if the Keychain loses the key.
2. Turn on Microphone, Accessibility and Input Monitoring, then relaunch when asked. [What each one is for](#privacy-and-permissions).
3. Click Download to get the speech model (about 2.5 GB, once).
4. Hold Right Option, say a sentence, and let go.

| Action | Keys |
|---|---|
| Dictate | hold Right Option, speak, release |
| Paste last dictation | Control-Option-V (⌃⌥V) |
| Copy last dictation | Control-Option-X (⌃⌥X) |

On many keyboard layouts outside the US, Right Option types characters. You can choose another dictation key on the Settings page.

## Features

- **Local.** Speech is turned into text on your Mac's GPU. After the model download it works with Wi-Fi off.
- **Private.** No account and no server. Your history is encrypted with a key kept in your Keychain.
- **Careful about where it pastes.** If the front app or window changes after you press the key, the text is copied instead, and you paste it with ⌘V. [When text is pasted](docs/USING.md#when-text-is-pasted).
- **Dictionary and history.** Add the names the model gets wrong to a [dictionary](docs/SETTINGS.md#dictionary). Search your history and copy any earlier dictation.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dictation-flow-dark.png">
  <img src="docs/images/dictation-flow.png" width="560" alt="Hold Right Option and speak; the microphone sends audio to the speech model on your Mac; the text is pasted into your app and saved to the encrypted history">
</picture>

1. You hold Right Option. The microphone opens and Secretarybird notes which app is in front.
2. It records until you release the key.
3. NVIDIA's Parakeet TDT 0.6B v2 transcribes the audio on the GPU through MLX. Your dictionary then fixes the words you listed.
4. The text is pasted into the app that was in front, and your previous clipboard is restored.
5. The text and its audio are saved to your history.

The rules it follows when something goes wrong are in [ARCHITECTURE.md](ARCHITECTURE.md#failure-rules), each with the code that enforces it.

## Privacy and permissions

The only network request is the one-time model download from Hugging Face, and each file is checked against a pinned SHA-256 hash. The log records app names and times, never your words. [PRIVACY.md](docs/PRIVACY.md) lists what is stored and where.

| Permission | Why |
|---|---|
| Microphone | Records while the key is held, plus a moment after release. |
| Input Monitoring | Detects when the dictation key goes down and up. It only listens and can't block or change keystrokes. |
| Accessibility | Sends ⌘V to paste. Without it, the text is copied instead. |

Uninstall with `brew uninstall --zap --cask secretarybird`, which also deletes your settings, dictionary, history and the speech model. It leaves the "Secretarybird encryption key" items in Keychain Access, so delete those there. The steps without Homebrew are in [PRIVACY.md](docs/PRIVACY.md).

## Limits

- Every dictation is saved to the history, with its audio when there is any. There is no setting to turn the history off yet, and it has no size limit.
- At the default precision it uses about 2.5 GB of memory at rest, and more during a long dictation. The Precision
  setting can bring that down to under 1 GB.

Bluetooth microphones, keyboard layouts and the rest are in [known limits](docs/USING.md#known-limits).

## Why I built it

I'm a machine learning engineer. I work across the machine learning lifecycle, from data and training to evaluation and serving, and the models I've built are mostly ranking, prediction and classification. In autonomous driving I worked with lidar, camera, CAN bus and telemetry data, but never with audio, and I wanted to learn some audio signal processing. I had already built [DeckTalk](https://github.com/jacobcbeaudin/decktalk), which turns a script into a narrated video, so this was the listening side. Around then my Wispr Flow subscription ran out.

Several speech models now run well on a laptop, so before building the app I measured them. I compared Parakeet v2 with Fluid Speech Pro, Qwen3-ASR and Granite Speech on 550 short clips from LibriSpeech and AMI, with paired confidence intervals over speakers, and timed each on my Mac. On those clips no model was more accurate than Parakeet by a margin the intervals could separate. Parakeet transcribed a short clip in about 45 ms, and Qwen and Granite took six to ten times longer. For hold-a-key dictation, that settled it. These are public clips of read speech and meetings, not dictation, and the timings are from one Mac.

The rest was working through what a subscription hides: running the model on the Mac's GPU, getting text into whatever app is in front, and keeping every recording private. One fix went upstream to [parakeet-mlx](https://github.com/senstella/parakeet-mlx/pull/65). It saves me the subscription, and I use it every day.

## Build from source

```sh
pixi install --locked
pixi run test
pixi run dictate
```

Requires [pixi](https://pixi.sh). `pixi run dictate` runs the same code from a terminal. Open the app once first and finish its setup, including the model download. The terminal tool cannot create the encryption key or download the model. [BUILDING.md](docs/BUILDING.md) covers the rest.

## Docs

- [Using](docs/USING.md): permissions, the app, hot keys, [known limits](docs/USING.md#known-limits)
- [Settings](docs/SETTINGS.md): every setting and the dictionary
- [Privacy](docs/PRIVACY.md): what is stored, where, and the speech model
- [Building](docs/BUILDING.md): the terminal tool, the local app, releases
- [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md)

## Licence

Apache-2.0. The Parakeet model and the test clip are CC BY 4.0, and the SCOWL word list has its own licence. See [NOTICE](NOTICE).
