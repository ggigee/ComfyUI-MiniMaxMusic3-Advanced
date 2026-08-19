# MiniMax Music 3 Advanced for ComfyUI

Adds independent top-k, temperature, and top-p controls for MiniMax Music 3's
semantic c0 codebook and seven acoustic c1-c7 codebooks. It uses ComfyUI's
native MiniMax Music 3 implementation and does not download models or make
network requests.

## Requirements

- A recent ComfyUI version with native MiniMax Music 3 support
- The same MiniMax Music 3 models required by ComfyUI's built-in nodes
- No CUDA requirement: on non-CUDA devices, ComfyUI's own device check already
  disables graph capture, so the node runs the same as a stock computation

## Installation

From the ComfyUI directory:

```bash
cd custom_nodes
git clone https://github.com/threegee409/ComfyUI-MiniMaxMusic3-Advanced.git
```

Restart ComfyUI. The nodes appear under
`model/conditioning/minimax music`.

## Nodes

- **MiniMax Music3 Text Encode (Advanced Sampling)** keeps CUDA graph replay
  available (on CUDA devices) and uses stable tensor state for graph-safe
  acoustic controls. On non-CUDA devices this state is inert overhead but
  produces identical results, so it is the only node this extension needs.

It retains the built-in node's `clip`, `caption`, `lyrics`, `seed`,
`max_duration`, and `cfg_scale` inputs and returns `CONDITIONING` plus the
generated duration in seconds.

| Input | Default | Meaning |
|---|---:|---|
| `top_k` | 50 | Semantic c0 candidate limit; 0 disables the limit |
| `temperature` | 1.0 | Semantic c0 temperature; 1.0 leaves logits unchanged |
| `top_p` | 1.0 | Semantic c0 nucleus threshold; 1.0 disables it |
| `acoustic_top_k` | 50 | Acoustic c1-c7 candidate limit; 0 disables the limit |
| `acoustic_temperature` | 1.0 | Acoustic c1-c7 temperature |
| `acoustic_top_p` | 1.0 | Acoustic c1-c7 nucleus threshold |

Suggested starting points:

- Keep all defaults for stock-compatible sampling.
- Try temperature `0.6`-`0.8` for tighter output or `1.2`-`2.0` for more variation.
- Try top-p `0.9`-`0.95` for modest nucleus filtering.
- Adjust only the acoustic controls to change detail without loosening the
  high-level song structure as much.

## How it works

The connected CLIP is cloned and ComfyUI's model patcher installs sampling
methods on that clone for the duration of encoding. Process-global MiniMax
functions and classes are not replaced. The sampling order is:

```text
top-k mask -> logits / temperature -> softmax -> top-p mask -> multinomial
```

The node stores three small acoustic settings tensors on the MiniMax text
encoder so a captured graph sees stable storage. Their values are restored to
stock defaults after every generation, including failed generations.

## Compatibility notes

This extension integrates with internal MiniMax Music 3 model methods. It fails
with an actionable error if the connected CLIP is not the native MiniMax Music
3 text encoder. A future ComfyUI update that changes the `_sample_c0`,
`_depth_codes`, or `generate` contracts may require a matching update here.

The CUDA graph path uses a dynamic sort-based top-k threshold sized to the
connected model's acoustic vocabulary. With temperature and top-p at `1.0`,
settings are stock-compatible. Equal-logit ties can still be backend-dependent.

## Testing

Run the focused CPU suite from this directory while it is installed under a
ComfyUI checkout:

```bash
python -m unittest discover -s tests -v
```

The tests use only the Python standard library plus ComfyUI's existing runtime
dependencies. They are also compatible with pytest discovery.

Manual CUDA check:

1. Run the node with a fixed seed and chosen settings.
2. Run it again without changing any inputs and confirm the same duration.
3. Run the built-in node afterward to confirm stock defaults remain active.

Exact audio equality is not guaranteed across different CUDA, PyTorch, or
optimized backend versions.

## License

[MIT](LICENSE)
