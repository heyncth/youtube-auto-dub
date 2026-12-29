# Contributing

Thanks for helping improve youtube-auto-dub.

## Development setup

Requirements: Python 3.10+, FFmpeg in PATH.

```bash
git clone https://github.com/heyncth/youtube-auto-dub.git
cd youtube-auto-dub
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Checks

Run both before opening a PR. CI runs the same on Python 3.10, 3.11, and 3.12.

```bash
ruff check .
pytest tests/ -v
```

## Pull requests

- Keep changes small and focused. One fix or feature per PR.
- Add or update a test for every bug fix and every new behavior.
- Do not include network calls in tests. Mock or use fixtures.
- Do not commit API keys, cookies, downloaded media, or generated output.
- Follow the existing plain style. Keep comments only where the code is not obvious.
- Link the related issue in the PR description.
- Run `ruff check .` and `pytest tests/ -v` before pushing.

## Issues

- Use the issue templates.
- For bugs, include your OS, Python version, FFmpeg version, command, and the full error output.
- Redact personal data, cookies, and tokens from logs.

## Language and voice data

When adding or editing a language in `youtube_auto_dub/language_map.json`, include both male and female voices where available.

## License

By contributing, you agree that your contributions are licensed under the MIT License.
