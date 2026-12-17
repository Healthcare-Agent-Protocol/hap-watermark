# hap1-watermark

Audio watermarking that survives phone calls. `hap1-watermark` embeds a 64-bit (or 128-bit) payload in an outgoing 8 kHz call and recovers it from the received audio, even after G.711 (PCMU), jitter buffers that insert or drop packets, clock drift, gain changes and an unknown start offset. It works whether or not anyone is speaking. The embedder and detector are streaming, real-time and CPU-cheap (about 1 ms of CPU per second of audio), and need nothing but numpy.

The DSSS scheme sits behind a small embedder/detector interface (SPI), so other watermarking schemes can be plugged into the same pipeline.

## Install

    pip install hap1-watermark
    pip install 'hap1-watermark[bed]'    # optional: shape the bed like a reference recording

## Quick start

```python
import numpy as np
import hap1_watermark

scheme = hap1_watermark.default_factory.create("dsss", {"speech_margin_db": "20"})
payload = bytes.fromhex("0123456789ABCDEF")            # 64 bits

# sender: watermark the outgoing audio, block by block (8 kHz mono float32; zeros while silent)
embedder = scheme.embedder(payload)
voice = np.zeros(8000 * 6, np.float32)                  # 6 s of a silent caller, for the example
sent = np.concatenate([embedder.process(voice[i:i + 160]) for i in range(0, len(voice), 160)])

# receiver: feed received audio as it arrives; push() returns a Detection once decoded
detector = scheme.detector()
for i in range(0, len(sent), 160):
    if (d := detector.push(sent[i:i + 160])) is not None:
        print(d.payload.hex(), d.verified, d.at_sample / 8000)   # 0123456789abcdef True ~2.9
        break
```

For a pipeline at another sample rate, wrap the embedder or detector with `hap1_watermark.at_rate(obj, rate, scheme)`.

## How DSSS works

The watermark is a quiet, continuous room-tone "bed": pseudo-random ±1 chips at 8000 chips/s, shaped to a room-tone spectrum and added to the outgoing audio. Frames repeat back to back:

    [ sync: 2048 known chips ] [ data: 2 x (payload + 22) coded symbols x 120 chips each ] [ optional gap ]

- **Payload coding:** CRC-16, a rate-½ K=7 convolutional code and an interleaver. A 64-bit frame lasts 2.84 s; a 128-bit frame lasts 4.76 s.
- **Detection:** the detector equalizes the bed shaping and normalizes loudness, then finds the sync by correlation. That gives the exact sample position and the polarity, with no per-provider calibration. It then despreads the symbols while tracking timing (whole-packet jumps from jitter buffers, ±1-sample clock drift), decodes them with soft-decision Viterbi, and checks the CRC. Failed frames are combined across repetitions.
- **Detections** are reported once with `verified=True` (CRC passed), the decode position, and diagnostics such as the sync score and the frames combined.

### Options (`DsssOptions`)

| option | default | meaning |
|---|---|---|
| `payload_bits` | 64 | payload size, a multiple of 8 up to 256 (longer payloads mean longer frames) |
| `level_dbfs` | −57 | bed level while the caller is silent |
| `speech_margin_db` | None | raise the bed under speech to (speech level − N dB). Use about 20 for callers that talk most of the time. |
| `chips_per_symbol` | 120 | spreading per coded bit: more is more robust, with longer frames |
| `sync_chips` | 2048 | length of the sync sequence |
| `gap_s` | 0 | data-free pause after each frame |
| `gap_fill` | `noise` | what fills gaps and the start delay: `noise` (the bed continues) or `silence` |
| `start_delay_s` | 0 | delay before the first frame |
| `bed_path` | None | recording whose spectrum the bed imitates (needs the `bed` extra). None uses a generic room-tone shape. |

The embedder and detector must agree on the **frame layout**: `payload_bits`, `chips_per_symbol`, `sync_chips`, `gap_s`. The level options and `bed_path` are sender-side choices; a mismatched `bed_path` still decodes.

Embedders that implement `EventSource` report what they transmit. DSSS emits a `frame` event per transmitted frame, with its sample range, payload and levels.

## The SPI

```python
from dataclasses import dataclass
from hap1_watermark import BaseScheme, Detector, Embedder, default_factory

@dataclass
class MyOptions:
    strength: float = 1.0

class MyScheme(BaseScheme):
    name = "mine"
    Options = MyOptions
    payload_bits = 32
    sample_rate = 8000

    def embedder(self, payload: bytes) -> Embedder: ...
    def detector(self) -> Detector: ...

default_factory.register("mine", MyScheme)      # or "package.module:MyScheme" for a lazy import
scheme = default_factory.create("mine", {"strength": "2"})
```

`Embedder.process(block) -> block` returns the same number of samples with the watermark applied. `Detector.push(block) -> Detection | None` returns a result once, when it has decided. `hap1_watermark.spi` contains only these interfaces; `BaseScheme` is an optional base class.

## Limitations

- **Not secret.** The spreading codes come from fixed seeds in the open-source code, so anyone with this library can detect, remove or forge the watermark. Treat the payload as an identifier, not proof of origin. Use a keyed MAC inside the payload if authenticity matters.
- **Needs an audio path that carries a quiet signal.** Silence suppression or comfort-noise generation on the call path (some SBCs; G.729B, AMR DTX) can replace the bed and erase the watermark. Detection should tap the raw received audio, before noise suppression.
- **Audibility** at the default −57 dBFS is about that of quiet room tone. Validate it for your use case.

## Development

The repository also contains testbeds (a simulated phone channel, and real calls over Telnyx) and an AudioSeal comparison scheme. They're not part of the package. See [docs/testbeds.md](https://github.com/Healthcare-Agent-Protocol/hap1-watermark/blob/main/docs/testbeds.md).

    uv sync
    uv run pytest

## License

Apache-2.0. See [LICENSE](https://github.com/Healthcare-Agent-Protocol/hap1-watermark/blob/main/LICENSE).
