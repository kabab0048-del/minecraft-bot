# Minecraft Bot

A Minecraft bot for **Windows** that learns by watching you. You play for a while and it records your screen, keys and mouse. Then it trains a neural network on that recording and plays by itself.

## Screenshots

![Main window](docs/main-window.jpg)

![Bot playing Minecraft](docs/bot-playing.jpg)

## Features

- **Record, train, play** in three buttons, with no manual dataset work.
- **Convolutional network (PyTorch)** that sees the last 4 frames at 128x72, so it can perceive motion.
- Controls 11 keys (W A S D, Space, Shift, Ctrl, E, Q, F, Tab), digits 1-9, the three mouse buttons and smooth mouse movement.
- **Live stream panels** while it plays: heat map, most similar scene from your recordings, what the network sees, motion, edges and a deep layer.
- **Neuron panel** that shows neuron activity during training and play.
- Selectable hidden layer size: 256 / 512 / 1024 / 2048 neurons.
- **Score keys while it plays:** F9 = good behavior, F10 = bad behavior.
- Mouse click threshold slider.
- Previous models are kept in a `models/` folder.
- Built-in `--selftest` to check your installation.

## Requirements

- Windows 10 or 11
- Python 3.10 or newer
- Minecraft (Java Edition) running in windowed mode
- An NVIDIA GPU is recommended for training, but not required

## Installation

```bash
git clone https://github.com/kabab0048-del/minecraft-bot.git
cd minecraft-bot
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> instead of the default one.

Check that everything works (does not need the game):

```bash
python mcbot.py --selftest
```

## Usage

```bash
python mcbot.py
```

1. Start Minecraft and enter a world.
2. In the bot window, pick the Minecraft window and press **Refresh list** if it is missing.
3. **Record my gameplay**: play normally. Do the task you want the bot to learn many times.
4. **Train network**: wait until training finishes.
5. **Let the bot play**: switch to Minecraft and watch.

| Key | Action |
|-----|--------|
| F8  | Emergency stop (always works) |
| F9  | Give the bot a good score while it plays |
| F10 | Give the bot a bad score while it plays |

## Tips

- More and cleaner recordings give a smarter bot. Record the same task many times.
- If the bot rarely clicks or jumps, lower the click threshold slider.
- Bigger neuron counts learn more but train slower.
- Recordings (`data/`) and models (`model.pt`, `models/`) are created next to the script and are ignored by git.

## How it works

Every 100 ms the bot grabs a frame of the game window, stacks the 4 most recent frames, and feeds them to a small CNN. The network predicts which keys and mouse buttons are held and how far the mouse moves. During training it learns to imitate your recordings.

## Disclaimer

This is a hobby project. Use it only in single-player worlds or on servers where bots and automation are allowed. Automating input on public servers can get you banned.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
