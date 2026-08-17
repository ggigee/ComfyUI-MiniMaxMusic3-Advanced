"""Advanced MiniMax Music 3 autoregressive sampling controls."""

import types

import torch

from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, io

try:
    from comfy.ldm.minimax_music import ar as _ar
    from comfy.ldm.minimax_music.ar import AUDIO_FRAMES_PER_SECOND, CFG_SCALE, CFG_TOP_K, C0_VOCAB_SIZE, MAX_AUDIO_FRAMES
    from comfy.ldm.minimax_music.prompt import AUDIO_CODE_OFFSET, SPECIAL_TOKEN_IDS
except ImportError as error:
    raise ImportError(
        "MiniMax Music 3 Advanced requires a recent ComfyUI version with native MiniMax Music 3 support."
    ) from error


ACOUSTIC_VOCAB_SIZE = 1024
_GRAPH_STATE_ATTRIBUTE = "_minimax_music3_advanced_graph_sampling"


def _sample_logits(logits, top_k, temperature, top_p, generator):
    values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    if torch.is_tensor(top_k):
        sorted_values = values.sort(dim=-1, descending=True).values
        top_k_index = (top_k - 1).expand(*values.shape[:-1], 1)
        threshold = sorted_values.gather(-1, top_k_index)
    else:
        top_k = min(values.shape[-1], values.shape[-1] if top_k == 0 else top_k)
        threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
    values = values.masked_fill(values < threshold, -float("inf"))
    if torch.is_tensor(temperature) or temperature != 1.0:
        values = values / temperature
    probabilities = torch.nan_to_num(torch.softmax(values, dim=-1), nan=0.0)
    if torch.is_tensor(top_p):
        sorted_probabilities, sorted_indices = probabilities.sort(dim=-1, descending=True)
        cumulative_probabilities = sorted_probabilities.cumsum(dim=-1)
        sorted_remove = (cumulative_probabilities - sorted_probabilities >= top_p) & (top_p < 1.0)
        remove = torch.zeros_like(sorted_remove).scatter_(-1, sorted_indices, sorted_remove)
        probabilities = probabilities.masked_fill(remove, 0.0)
    elif top_p < 1.0:
        sorted_probabilities, sorted_indices = probabilities.sort(dim=-1, descending=True)
        cumulative_probabilities = sorted_probabilities.cumsum(dim=-1)
        sorted_remove = cumulative_probabilities - sorted_probabilities >= top_p
        remove = torch.zeros_like(sorted_remove).scatter_(-1, sorted_indices, sorted_remove)
        probabilities = probabilities.masked_fill(remove, 0.0)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def _make_sample_c0(temperature, top_p):
    def sample_c0(self, hidden, cfg_scale, top_k, generator, vocab_mask):
        if self.model.pruned_lm_head:
            guided = self._guided_c0(self.model.lm_head_pruned(hidden).float(), cfg_scale, top_k)
            code = _sample_logits(guided, top_k, temperature, top_p, generator)
            stop_token = 0
            offset = 1
        else:
            logits = self.model.lm_head(hidden).float()
            stop_token = SPECIAL_TOKEN_IDS["<|audio_end|>"]
            logits = logits.masked_fill(vocab_mask, -float("inf"))
            guided = self._guided_c0(logits, cfg_scale, top_k).masked_fill(vocab_mask, -float("inf"))
            code = _sample_logits(guided, top_k, temperature, top_p, generator)
            offset = AUDIO_CODE_OFFSET
        return torch.where(code == stop_token, 0, code - offset), code, stop_token

    return sample_c0


def _make_depth_codes(acoustic_top_k, acoustic_temperature, acoustic_top_p, use_graph_state):
    def depth_codes(self, hidden, c0, c0_embed, generator, execution_dtype, cfg_scale, top_k):
        decoder = self.model.audio_decoder
        sequence = [decoder.projection(hidden).unsqueeze(1)]
        sequence.append(decoder.projection(c0_embed).unsqueeze(1))
        codes = [c0]
        hidden_parts = []
        if use_graph_state:
            sampling = getattr(self, _GRAPH_STATE_ATTRIBUTE)
        else:
            sampling = (acoustic_top_k, acoustic_temperature, acoustic_top_p)
        for index in range(1, self.num_codebooks):
            out = decoder(torch.cat(sequence, dim=1))[:, -1]
            hidden_parts.append(out[:1].detach())
            logits = decoder.audio_heads[index - 1](out)
            conditioned = logits[:1].float()
            unconditioned = logits[1:2].float()
            code = _sample_logits(
                unconditioned + (conditioned - unconditioned) * cfg_scale,
                sampling[0], sampling[1], sampling[2], generator,
            ).repeat(2)
            codes.append(code)
            if index < self.num_codebooks - 1:
                embedding = self.model.audio_extra_embedding(
                    code + (index - 1) * self.audio_vocab_size,
                    out_dtype=execution_dtype,
                )
                sequence.append(decoder.projection(embedding).unsqueeze(1))
        return torch.stack(codes, dim=1), torch.cat(hidden_parts, dim=-1)

    return depth_codes


def _graph_state(model, device):
    device = torch.device(device)
    state = getattr(model, _GRAPH_STATE_ATTRIBUTE, None)
    if state is None or state[0].device != device:
        state = (
            torch.empty((), dtype=torch.long, device=device),
            torch.empty((), dtype=torch.float32, device=device),
            torch.empty((), dtype=torch.float32, device=device),
        )
        setattr(model, _GRAPH_STATE_ATTRIBUTE, state)
    return state


def _set_graph_state(state, top_k, temperature, top_p):
    state[0].fill_(min(ACOUSTIC_VOCAB_SIZE, ACOUSTIC_VOCAB_SIZE if top_k == 0 else top_k))
    state[1].fill_(temperature)
    state[2].fill_(top_p)


def _make_generate(original_generate, acoustic_sampling, disable_cuda_graphs):
    def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale=CFG_SCALE, top_k=CFG_TOP_K):
        state = None
        previous_disable_cuda_graphs = args.disable_cuda_graphs
        if disable_cuda_graphs:
            args.disable_cuda_graphs = True
        else:
            state = _graph_state(self, device)
            _set_graph_state(state, *acoustic_sampling)
        try:
            return original_generate(input_ids, seed, max_audio_frames, device, cfg_scale, top_k)
        finally:
            if state is not None:
                _set_graph_state(state, top_k, 1.0, 1.0)
            if disable_cuda_graphs:
                args.disable_cuda_graphs = previous_disable_cuda_graphs

    return generate


def _patch_clip(clip, temperature, top_p, acoustic_top_k, acoustic_temperature, acoustic_top_p, disable_cuda_graphs):
    clip = clip.clone()
    model = clip.cond_stage_model
    patcher = clip.patcher
    required = ("generate", "_sample_c0", "_depth_codes")
    if not all(hasattr(model, name) for name in required) or not hasattr(model, "model"):
        raise ValueError("The connected CLIP is not a native MiniMax Music 3 text encoder.")
    conflicts = [name for name in required if name in patcher.object_patches]
    if conflicts:
        raise RuntimeError(f"MiniMax Music 3 model method is already patched: {', '.join(conflicts)}")

    acoustic_sampling = (int(acoustic_top_k), float(acoustic_temperature), float(acoustic_top_p))
    original_generate = patcher.get_model_object("generate")
    patcher.add_object_patch("_sample_c0", types.MethodType(_make_sample_c0(float(temperature), float(top_p)), model))
    patcher.add_object_patch(
        "_depth_codes",
        types.MethodType(_make_depth_codes(*acoustic_sampling, use_graph_state=not disable_cuda_graphs), model),
    )
    patcher.add_object_patch(
        "generate",
        types.MethodType(_make_generate(original_generate, acoustic_sampling, disable_cuda_graphs), model),
    )
    return clip


def _define_schema(node_id, display_name, description):
    return io.Schema(
        node_id=node_id,
        display_name=display_name,
        category="model/conditioning/minimax music",
        description=description,
        inputs=[
            io.Clip.Input("clip"),
            io.String.Input("caption", multiline=True, dynamic_prompts=True),
            io.String.Input("lyrics", multiline=True, dynamic_prompts=True),
            io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
            io.Float.Input("max_duration", default=120.0, min=0.04, max=MAX_AUDIO_FRAMES / AUDIO_FRAMES_PER_SECOND, step=0.04, tooltip="Maximum duration in seconds; the model can end the song earlier."),
            io.Float.Input("cfg_scale", default=CFG_SCALE, min=0.0, max=100.0, step=0.1, round=0.01, tooltip="Classifier-free guidance scale for the AR token sampling."),
            io.Int.Input("top_k", default=CFG_TOP_K, min=0, max=C0_VOCAB_SIZE, tooltip="Limits semantic c0 sampling to the top K tokens. 0 = off."),
            io.Float.Input("temperature", default=1.0, min=0.05, max=10.0, step=0.05, round=0.01, tooltip="Controls semantic c0 randomness. 1.0 = off; lower is sharper, higher is more varied."),
            io.Float.Input("top_p", default=1.0, min=0.01, max=1.0, step=0.01, round=0.01, tooltip="Keeps semantic c0 tokens up to this probability. 1.0 = off."),
            io.Int.Input("acoustic_top_k", default=CFG_TOP_K, min=0, max=ACOUSTIC_VOCAB_SIZE, tooltip="Limits acoustic c1-c7 sampling to the top K tokens. 0 = off."),
            io.Float.Input("acoustic_temperature", default=1.0, min=0.05, max=10.0, step=0.05, round=0.01, tooltip="Controls acoustic c1-c7 randomness. 1.0 = off; lower is sharper, higher is more varied."),
            io.Float.Input("acoustic_top_p", default=1.0, min=0.01, max=1.0, step=0.01, round=0.01, tooltip="Keeps acoustic c1-c7 tokens up to this probability. 1.0 = off."),
        ],
        outputs=[io.Conditioning.Output(), io.Float.Output(display_name="seconds")],
    )


def _execute(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k, temperature, top_p,
             acoustic_top_k, acoustic_temperature, acoustic_top_p, disable_cuda_graphs):
    clip = _patch_clip(
        clip, temperature, top_p, acoustic_top_k, acoustic_temperature, acoustic_top_p, disable_cuda_graphs
    )
    max_audio_frames = min(MAX_AUDIO_FRAMES, max(1, round(max_duration * AUDIO_FRAMES_PER_SECOND)))
    effective_top_k = C0_VOCAB_SIZE + 1 if top_k == 0 else top_k
    tokens = clip.tokenize(
        caption,
        lyrics=lyrics,
        seed=seed,
        max_audio_frames=max_audio_frames,
        cfg_scale=cfg_scale,
        top_k=effective_top_k,
    )
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    for cond in conditioning:
        hidden = cond[0]
        cond[1]["conditioning_scale"] = torch.ones(
            (hidden.shape[0], 1, 1), device=hidden.device, dtype=hidden.dtype
        )
    return io.NodeOutput(conditioning, conditioning[0][0].shape[1] / AUDIO_FRAMES_PER_SECOND)


class MiniMaxMusic3TextEncodeSamplingCompatibility(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _define_schema(
            "MiniMaxMusic3TextEncodeSamplingCompatibility",
            "MiniMax Music3 Text Encode (Sampling, Compatibility)",
            "MiniMax Music3 sampling controls with CUDA graphs disabled.",
        )

    @classmethod
    def execute(cls, clip, caption, lyrics, seed, max_duration, cfg_scale, top_k, temperature, top_p,
                acoustic_top_k=CFG_TOP_K, acoustic_temperature=1.0, acoustic_top_p=1.0):
        return _execute(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k, temperature, top_p,
                        acoustic_top_k, acoustic_temperature, acoustic_top_p, True)


class MiniMaxMusic3TextEncodeSamplingCUDA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _define_schema(
            "MiniMaxMusic3TextEncodeSamplingCUDA",
            "MiniMax Music3 Text Encode (Sampling, CUDA Graphs)",
            "MiniMax Music3 sampling controls that preserve CUDA graph replay.",
        )

    @classmethod
    def execute(cls, clip, caption, lyrics, seed, max_duration, cfg_scale, top_k, temperature, top_p,
                acoustic_top_k=CFG_TOP_K, acoustic_temperature=1.0, acoustic_top_p=1.0):
        return _execute(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k, temperature, top_p,
                        acoustic_top_k, acoustic_temperature, acoustic_top_p, False)


class MiniMaxMusic3AdvancedExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxMusic3TextEncodeSamplingCompatibility, MiniMaxMusic3TextEncodeSamplingCUDA]
