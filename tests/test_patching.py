import asyncio
import unittest

from load_package import load_package


package, advanced = load_package()


class FakeInnerModel:
    def init_kv_cache(self, batch, capacity, device, dtype):
        return (batch, capacity, device, dtype)


class FakeModel:
    def __init__(self, generate, audio_vocab_size=1024):
        self.model = FakeInnerModel()
        self.generate = generate.__get__(self, type(self))
        self.audio_vocab_size = audio_vocab_size

    def _sample_c0(self, *args):
        raise AssertionError("native sample should be patched")

    def _depth_codes(self, *args):
        raise AssertionError("native depth sampling should be patched")


class FakePatcher:
    def __init__(self, model, object_patches=None):
        self.model = model
        self.object_patches = dict(object_patches or {})

    def clone(self):
        return FakePatcher(self.model, self.object_patches)

    def get_model_object(self, name):
        if name in self.object_patches:
            return self.object_patches[name]
        obj = self.model
        for part in name.split("."):
            obj = getattr(obj, part)
        return obj

    def add_object_patch(self, name, value):
        self.object_patches[name] = value


class FakeClip:
    def __init__(self, model, patcher=None):
        self.cond_stage_model = model
        self.patcher = patcher or FakePatcher(model)

    def clone(self):
        return FakeClip(self.cond_stage_model, self.patcher.clone())


class PatchingTests(unittest.TestCase):
    def test_clip_patches_do_not_replace_process_globals(self):
        def generate(self, *args):
            return "generated"

        model = FakeModel(generate)
        clip = FakeClip(model)
        native_sampler = advanced._ar.sample_topk
        native_generate = advanced._ar.MiniMaxMusic3AR.generate

        patched = advanced._patch_clip(clip, 0.8, 0.9, 40, 1.2, 0.95, True)

        self.assertIsNot(patched, clip)
        self.assertEqual(
            set(patched.patcher.object_patches),
            {"_sample_c0", "_depth_codes", "generate", "model.init_kv_cache"},
        )
        self.assertIs(advanced._ar.sample_topk, native_sampler)
        self.assertIs(advanced._ar.MiniMaxMusic3AR.generate, native_generate)

    def test_graph_state_resets_after_failure(self):
        test_case = self

        def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale, top_k):
            state = getattr(self, advanced._GRAPH_STATE_ATTRIBUTE)
            test_case.assertEqual(tuple(round(value.item(), 5) for value in state), (17, 0.7, 0.8))
            raise RuntimeError("generation failed")

        model = FakeModel(generate)
        patched = advanced._patch_clip(FakeClip(model), 1.0, 1.0, 17, 0.7, 0.8, True)
        generate_patch = patched.patcher.object_patches["generate"]

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            generate_patch(None, 1, 20, "cpu", 1.5, 23)

        state = getattr(model, advanced._GRAPH_STATE_ATTRIBUTE)
        self.assertEqual(tuple(value.item() for value in state), (23, 1.0, 1.0))

    def test_graph_state_clamps_to_model_vocab_size(self):
        def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale, top_k):
            state = getattr(self, advanced._GRAPH_STATE_ATTRIBUTE)
            return tuple(value.item() for value in state)

        model = FakeModel(generate, audio_vocab_size=8)
        patched = advanced._patch_clip(FakeClip(model), 1.0, 1.0, 50, 1.0, 1.0, True)
        generate_patch = patched.patcher.object_patches["generate"]

        top_k, temperature, top_p = generate_patch(None, 1, 20, "cpu", 1.5, 23)
        self.assertEqual(top_k, 8)

        state = getattr(model, advanced._GRAPH_STATE_ATTRIBUTE)
        self.assertEqual(state[0].item(), min(8, 23))

    def test_patch_conflict_is_actionable(self):
        def generate(self, *args):
            return None

        model = FakeModel(generate)
        patcher = FakePatcher(model, {"_depth_codes": object()})

        with self.assertRaisesRegex(RuntimeError, "already patched: _depth_codes"):
            advanced._patch_clip(FakeClip(model, patcher), 1.0, 1.0, 50, 1.0, 1.0, True)

    def test_fixed_kv_cache_ignores_requested_duration(self):
        captured = []

        def original_init_kv_cache(batch, capacity, device, dtype):
            captured.append(capacity)

        kv_state = {"decode_limit": 750, "fixed": True}
        wrapped = advanced._make_init_kv_cache(original_init_kv_cache, kv_state)

        prompt_tokens = 200
        wrapped(2, prompt_tokens + kv_state["decode_limit"] + 1, "cpu", "bf16")

        self.assertEqual(captured[0], prompt_tokens + advanced.MAX_AUDIO_FRAMES + 1)

    def test_dynamic_kv_cache_keeps_requested_capacity(self):
        captured = []

        def original_init_kv_cache(batch, capacity, device, dtype):
            captured.append(capacity)

        kv_state = {"decode_limit": 750, "fixed": False}
        wrapped = advanced._make_init_kv_cache(original_init_kv_cache, kv_state)

        requested_capacity = 200 + kv_state["decode_limit"] + 1
        wrapped(2, requested_capacity, "cpu", "bf16")

        self.assertEqual(captured[0], requested_capacity)

    def test_generate_patch_updates_kv_state_decode_limit(self):
        def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale, top_k):
            return "done"

        model = FakeModel(generate)
        patched = advanced._patch_clip(FakeClip(model), 1.0, 1.0, 50, 1.0, 1.0, True)
        generate_patch = patched.patcher.object_patches["generate"]
        kv_init_patch = patched.patcher.object_patches["model.init_kv_cache"]

        generate_patch(None, 1, 750, "cpu", 1.5, 23)
        prompt_tokens = 200
        result = kv_init_patch(2, prompt_tokens + 750 + 1, "cpu", "bf16")

        self.assertEqual(result, (2, prompt_tokens + advanced.MAX_AUDIO_FRAMES + 1, "cpu", "bf16"))

    def test_entrypoint_and_schema_contract(self):
        extension = asyncio.run(package.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        schemas = [node.define_schema() for node in nodes]

        self.assertEqual(
            [schema.node_id for schema in schemas],
            ["MiniMaxMusic3TextEncodeSamplingCUDA"],
        )
        self.assertTrue(all(len(schema.inputs) == 13 for schema in schemas))
        self.assertTrue(all(len(schema.outputs) == 2 for schema in schemas))
        self.assertTrue(all(schema.outputs[0].io_type == "CONDITIONING" for schema in schemas))
        self.assertTrue(all(schema.outputs[1].io_type == "FLOAT" for schema in schemas))


if __name__ == "__main__":
    unittest.main()
