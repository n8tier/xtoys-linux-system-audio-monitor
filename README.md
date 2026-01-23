# XToys Sound Level Monitor for Linux

A Linux-native replacement for the Windows-only XToys Sound Level Monitor utility. This allows [XToys.app](https://xtoys.app) to react to system audio in Chrome on Linux systems.

## What It Does

This is a Chrome Native Messaging host that captures audio from your system and sends frequency band data and peak levels to the XToys browser extension. This enables audio-reactive patterns in XToys.

You need to have the Chrome browser extension installed via the link in the XToys app.

## Prerequisites

- Rust toolchain (install via [rustup](https://rustup.rs/))
- ALSA development libraries
- PipeWire or PulseAudio (for audio routing)
- The XToys Chrome extension installed

### Debian/Ubuntu

```bash
sudo apt install libasound2-dev
```

### Fedora

```bash
sudo dnf install alsa-lib-devel
```

### Arch

```bash
sudo pacman -S alsa-lib
```

## Building

```bash
cargo build --release
```

The binary will be at `target/release/xtoys-slm`.

## Installation

### 1. Install the Binary

```bash
cp target/release/xtoys-slm ~/.local/bin/
chmod +x ~/.local/bin/xtoys-slm
```

### 2. Install the Native Messaging Manifest

**The XToys extension is only available for Chrome!**

```bash
mkdir -p ~/.config/google-chrome/NativeMessagingHosts
```

Edit `app.xtoys.soundlevelmonitor.json` and replace `YOUR_USERNAME` with your actual username, then copy it:

```bash
cp app.xtoys.soundlevelmonitor.json ~/.config/google-chrome/NativeMessagingHosts/
```

### 3. Configure Audio Routing

Since Linux doesn't have the same per-application audio capture that Windows WASAPI provides, you'll need to route audio to the monitor using PulseAudio/PipeWire.

**Using pavucontrol:**

1. Install pavucontrol: `sudo apt install pavucontrol` (or equivalent)
2. Start playing audio you want to monitor
3. Open pavucontrol
4. Go to the "Recording" tab
5. Find "xtoys-slm" in the list (It will only show up after you've selected the System Audio pattern in XToys)
6. Change its capture source to "Monitor of [your output device]"

This routes the audio output back into the monitor as an input.

**Using pactl (command line):**

```bash
# List available sources
pactl list short sources

# Set the monitor's source (find the one ending in .monitor)
pactl move-source-output [stream-id] [source-name]
```
## Troubleshooting

### "No input device available"

Make sure you have a working audio input. The monitor uses the default input device. Check with:

```bash
arecord -l
```

### Extension doesn't see the monitor

1. Check that the manifest file has the correct path to the binary
2. Verify the path in the manifest is absolute (starts with `/`)
3. Make sure the binary is executable
4. Check Chrome's native messaging logs: `chrome://extensions` -> Developer mode -> "Inspect views: background page" -> Console

### Debug logging

The monitor writes debug logs to `/tmp/xtoys-slm.log`. Check this file if you're having issues:

```bash
tail -f /tmp/xtoys-slm.log
```
## License

MIT
