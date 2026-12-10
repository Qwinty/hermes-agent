# Deepgram speech-to-text

Hermes discovers this bundled `kind: backend` manifest and registers the
provider automatically. Set `DEEPGRAM_API_KEY` in the active profile's
environment or `.env` and select `stt.provider: deepgram`. Existing profiles
can keep their settings.

```yaml
stt:
  enabled: true
  provider: deepgram
  deepgram:
    model: nova-3
    language: ru
    smart_format: true
    paragraphs: true
    utterances: true
    numerals: true
```

Nova-3 and the four formatting flags above are the defaults. If Hermes does
not supply a language hint, the request leaves the language to Deepgram's
default. The optional `dictation`, `diarize`, `detect_language`, and
`punctuate` flags carry over from the previous backend. `base_url` can point
to a compatible endpoint ending in `/v1`.

The provider returns formatted paragraphs when available, followed by
utterances and then the primary channel transcript. It uses the prerecorded
API and accepts model and language overrides from the transcription hook.
