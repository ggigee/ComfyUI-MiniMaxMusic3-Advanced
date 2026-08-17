import asyncio
import unittest
from unittest import mock

from load_package import load_package


package, advanced = load_package()


class FakeModel:
    def __init__(self, generate):
        self.model = object()
        self.generate = generate.__get__(self, type(self))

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
        return self.object_patches.get(name, getattr(self.model, name))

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

        patched = advanced._patch_clip(clip, 0.8, 0.9, 40, 1.2, 0.95, False)

        self.assertIsNot(patched, clip)
        self.assertEqual(set(patched.patcher.object_patches), {"_sample_c0", "_depth_codes", "generate"})
        self.assertIs(advanced._ar.sample_topk, native_sampler)
        self.assertIs(advanced._ar.MiniMaxMusic3AR.generate, native_generate)

    def test_graph_state_resets_after_failure(self):
        test_case = self

        def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale, top_k):
            state = getattr(self, advanced._GRAPH_STATE_ATTRIBUTE)
            test_case.assertEqual(tuple(round(value.item(), 5) for value in state), (17, 0.7, 0.8))
            raise RuntimeError("generation failed")

        model = FakeModel(generate)
        patched = advanced._patch_clip(FakeClip(model), 1.0, 1.0, 17, 0.7, 0.8, False)
        generate_patch = patched.patcher.object_patches["generate"]

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            generate_patch(None, 1, 20, "cpu", 1.5, 23)

        state = getattr(model, advanced._GRAPH_STATE_ATTRIBUTE)
        self.assertEqual(tuple(value.item() for value in state), (23, 1.0, 1.0))

    def test_compatibility_restores_cuda_graph_setting(self):
        seen = []

        def generate(self, input_ids, seed, max_audio_frames, device, cfg_scale, top_k):
            seen.append(advanced.args.disable_cuda_graphs)
            raise RuntimeError("generation failed")

        model = FakeModel(generate)
        patched = advanced._patch_clip(FakeClip(model), 1.0, 1.0, 50, 1.0, 1.0, True)

        with mock.patch.object(advanced.args, "disable_cuda_graphs", False):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                patched.patcher.object_patches["generate"](None, 1, 20, "cpu", 1.5, 50)
            self.assertFalse(advanced.args.disable_cuda_graphs)

        self.assertEqual(seen, [True])

    def test_patch_conflict_is_actionable(self):
        def generate(self, *args):
            return None

        model = FakeModel(generate)
        patcher = FakePatcher(model, {"_depth_codes": object()})

        with self.assertRaisesRegex(RuntimeError, "already patched: _depth_codes"):
            advanced._patch_clip(FakeClip(model, patcher), 1.0, 1.0, 50, 1.0, 1.0, False)

    def test_entrypoint_and_schema_contract(self):
        extension = asyncio.run(package.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        schemas = [node.define_schema() for node in nodes]

        self.assertEqual(
            [schema.node_id for schema in schemas],
            ["MiniMaxMusic3TextEncodeSamplingCompatibility", "MiniMaxMusic3TextEncodeSamplingCUDA"],
        )
        self.assertTrue(all(len(schema.inputs) == 12 for schema in schemas))
        self.assertTrue(all(len(schema.outputs) == 2 for schema in schemas))
        self.assertTrue(all(schema.outputs[0].io_type == "CONDITIONING" for schema in schemas))
        self.assertTrue(all(schema.outputs[1].io_type == "FLOAT" for schema in schemas))


if __name__ == "__main__":
    unittest.main()
