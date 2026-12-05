"""CPU-only regressions: real contract/session functions, no model or CUDA."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

SOURCE = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SOURCE))
from reconstruction.part3.protocol import read_json, write_json
from reconstruction.part3.extensions.agentic import autonomous_contract as contract
from reconstruction.part3.extensions.agentic import autonomous_session as session
from reconstruction.part3.extensions.agentic import camera_identity as identity


def row(cid, x=0., angle=0., reference="real0", target=0, focal=200.):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    pose[0, 3] = x
    return dict(candidate_id=cid, c2w=pose.tolist(), K=[[focal, 0, 80], [0, focal, 60], [0, 0, 1]],
                reference_name=reference, target_index=target, candidate_index=0,
                proposal_source="agent_continuous_parameters")


def proposal(x=0., target=0, anchor="real", anchor_id=0, reference=0):
    return dict(anchor=anchor, anchor_id=anchor_id, target=target, reference=reference,
                offset=[x, 0, 0], yaw_pitch_roll=[0, 0, 0])


def command(action, **arguments):
    return dict(assessment=dict(observations=["Use measured g000 support.", "Compare measured g001 support."],
                                allocation_strategy="Distribute supported cameras.",
                                pose_strategy="Change actual translations.", risk="Avoid redundant geometry."),
                action=action, intent="Use actual camera evidence.", **arguments)


def fixture(folder, budget=3):
    cameras = []
    for i in range(3):
        item = row(f"real{i}", x=float(i))
        image = folder / f"real{i}.png"
        Image.new("RGB", (16, 12), (100 + i, 80, 60)).save(image)
        item.update(name=f"real{i}", image=str(image))
        cameras.append(item)
    training = dict(cameras=cameras, dataset="DL3DV-2", width=160, height=120)
    targets = []
    for i in range(budget):
        target = row(f"target{i}", x=i / 10)
        target.update(name=f"target{i}", reference_c2w=target["c2w"])
        targets.append(target)
    plan = dict(targets=targets, alignment=dict(scale=1., rotation=np.eye(3).tolist(), translation=[0, 0, 0]))
    state = contract.initial_state(training, plan, 1, None, copy.deepcopy(contract.DEFAULTS))
    state.update(turn=1, candidate_rows=[], memory=dict(rounds=[]), past_round_ids=[])
    return training, plan, state


class Measurements:
    def __init__(self):
        self.previews = {}
        self.calls = []

    def measure(self, rows, width=160):
        self.calls.append([r["candidate_id"] for r in rows])
        for r in rows:
            self.previews[(r["candidate_id"], width)] = np.zeros((120, width, 3), dtype=np.uint8)
        return [dict(candidate_id=r["candidate_id"], target=r["target_index"],
                     reference=r["reference_name"], real_reference_support=.8,
                     render_reference_error=.1) for r in rows]


class Runner:
    def __init__(self, commands):
        self.commands = iter(commands)
        self.requests = []

    def infer(self, request):
        self.requests.append(copy.deepcopy(request))
        return dict(actual_model_inference=True, raw=json.dumps(next(self.commands)))


def replay_function():
    """Load CPU replay functions only; do not import its GPU audit runner."""
    path = SOURCE / "reconstruction/part3/extensions/agentic/audit_v4.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("equal", "replay_decision")]
    ns = dict(copy=copy, np=np, Path=Path, read_json=read_json,
              observation=session.observation, history_entry=session.history_entry,
              validate_proposal=identity.validate_proposal, validate_selection=identity.validate_selection,
              rejected_action=identity.rejected_action)
    for name in ("initial_state", "parse", "validate_action", "bind_views", "schema"):
        ns[name] = getattr(contract, name)
    exec(compile(tree, str(path), "exec"), ns)
    return ns["replay_decision"]


class IdentityTests(unittest.TestCase):
    def test_same_camera_different_labels_is_duplicate(self):
        with self.assertRaises(identity.IdentityConflict):
            identity.validate_selection([row("p000", target=0), row("p001", target=35)], 1.)

    def test_r1_r2_r3_duplicate_patterns(self):
        patterns = [([18, 9, 9], 3), ([3] * 12, 12), ([2] + [1] * 34, 35)]
        for multiplicities, unique in patterns:
            with self.subTest(unique=unique):
                rows = []
                for group, count in enumerate(multiplicities):
                    start = len(rows)
                    rows.extend(row(f"p{start+i:03d}", x=float(group), target=i) for i in range(count))
                self.assertEqual(len(rows), 36)
                self.assertEqual(identity.identity_facts(rows, 1.)["unique_camera_reference_pairs"], unique)
                with self.assertRaises(identity.IdentityConflict):
                    identity.validate_selection(rows, 1.)

    def test_numerical_translation_noise_does_not_evade_identity(self):
        with self.assertRaises(identity.IdentityConflict):
            identity.validate_selection([row("a"), row("b", x=1e-6)], 1.)

    def test_numerical_rotation_noise_does_not_evade_identity(self):
        with self.assertRaises(identity.IdentityConflict):
            identity.validate_selection([row("a"), row("b", angle=.0001)], 1.)

    def test_meaningfully_different_translation_is_allowed(self):
        self.assertEqual(identity.validate_selection([row("a"), row("b", x=.1)], 1.)["unique_pose_count"], 2)

    def test_meaningfully_different_rotation_is_allowed(self):
        self.assertEqual(identity.validate_selection([row("a"), row("b", angle=2.)], 1.)["unique_pose_count"], 2)

    def test_same_camera_different_reference_is_allowed_and_counted(self):
        facts = identity.validate_selection([row("a"), row("b", reference="real1")], 1.)
        self.assertEqual(facts["unique_pose_count"], 1)
        self.assertEqual(facts["unique_camera_reference_pairs"], 2)

    def test_different_intrinsics_are_different_observations(self):
        facts = identity.validate_selection([row("a"), row("b", focal=300.)], 1.)
        self.assertEqual(facts["unique_pose_count"], 1)
        self.assertEqual(facts["unique_camera_count"], 2)

    def test_translation_identity_is_scale_invariant(self):
        for scale in (1e-4, 1., 1e4):
            with self.subTest(scale=scale), self.assertRaises(identity.IdentityConflict):
                identity.validate_selection([row("a"), row("b", x=1e-6 * scale)], scale)

    def test_near_duplicate_is_a_warning_not_a_rejection(self):
        facts = identity.validate_selection([row("a"), row("b", x=.01)], 1.)
        self.assertEqual(facts["near_duplicate_pair_count"], 1)
        self.assertEqual(facts["unique_pose_count"], 2)

    def test_reference_swap_does_not_hide_geometric_count(self):
        self.assertEqual(identity.identity_facts([row("a"), row("b", reference="real1")], 1.)["duplicate_pose_groups"], [["a", "b"]])

    def test_bad_numeric_input_is_rejected(self):
        for spacing in (0., float("nan"), float("inf")):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                identity.identity_facts([row("a")], spacing)

    def test_near_pair_report_has_bounded_size(self):
        rows = [row(str(i), x=i * .00002) for i in range(40)]
        facts = identity.identity_facts(rows, 1.)
        self.assertGreater(facts["near_duplicate_pair_count"], 100)
        self.assertEqual(len(facts["near_duplicate_pairs"]), 100)
        self.assertTrue(facts["near_duplicate_pairs_truncated"])


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.training, self.plan, self.state = fixture(self.folder)
        self.candidates, self.raw, self.measurements = [], [], Measurements()
        self.state["candidate_rows"] = self.candidates

    def tearDown(self):
        self.tmp.cleanup()

    def dispatch(self, cmd):
        return session.dispatch(cmd, self.state, self.candidates, self.measurements, self.raw, self.plan, self.folder, 1)

    def test_batch_repeat_rejected_before_measurement_and_mutation(self):
        with self.assertRaises(identity.IdentityConflict):
            self.dispatch(command("propose", views=[proposal(target=0), proposal(target=1)]))
        self.assertEqual(self.measurements.calls, [])
        self.assertEqual(self.candidates, [])
        self.assertEqual(self.state["candidate_ids"], [])
        self.assertEqual(self.state["proposed_count"], 0)

    def test_cross_batch_repeat_rejected_before_measurement(self):
        self.dispatch(command("propose", views=[proposal(.1)]))
        before = copy.deepcopy(self.state)
        with self.assertRaises(identity.IdentityConflict):
            self.dispatch(command("propose", views=[proposal(.2), proposal(.1, target=2)]))
        self.assertEqual(self.state, before)
        self.assertEqual(len(self.measurements.calls), 1)

    def test_equivalent_different_anchors_cannot_evade_identity(self):
        # real0 at x=0 + offset 1 equals real1 at x=1 + offset 0.
        with self.assertRaises(identity.IdentityConflict):
            self.dispatch(command("propose", views=[proposal(1.), proposal(0., target=1, anchor_id=1)]))

    def test_rejected_batch_ids_are_not_consumed(self):
        with self.assertRaises(identity.IdentityConflict):
            self.dispatch(command("propose", views=[proposal(), proposal(target=1)]))
        result = self.dispatch(command("propose", views=[proposal(.1), proposal(.2, target=1)]))
        self.assertEqual(result["new_ids"], ["p000", "p001"])

    def test_no_automatic_camera_movement_or_selection(self):
        specs = [proposal(.1), proposal(.2, target=1)]
        self.dispatch(command("propose", views=specs))
        self.assertEqual([r["c2w"][0][3] for r in self.candidates], [.1, .2])
        self.assertEqual([r["agent_spec"] for r in self.candidates], specs)

    def test_36_labels_with_one_camera_fail_final_contract(self):
        self.state["budget"] = 36
        rows = [row(f"p{i:03d}", target=i) for i in range(36)]
        self.state.update(candidate_rows=rows, candidate_ids=[r["candidate_id"] for r in rows])
        with self.assertRaises(identity.IdentityConflict):
            contract.validate_action(command("select", view_ids=self.state["candidate_ids"]), self.state)

    def test_revisits_from_previous_round_are_not_forbidden(self):
        self.state["previous"] = [row("previous", x=.1)]
        self.dispatch(command("propose", views=[proposal(.1)]))
        self.assertEqual(len(self.candidates), 1)


class SessionTests(unittest.TestCase):
    def run_session(self, actions):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        training, plan, state = fixture(base)
        folder = base / "agentic" / "round_1"
        folder.mkdir(parents=True)
        measurements = Measurements()
        runner = Runner(actions)
        result = session.plan_round(None, training, plan, 1, None, state["options"], {},
                                    dict(rounds=[]), folder, measurements, runner)
        return result, folder, training, plan, measurements, runner

    def test_reject_revise_select_and_replay(self):
        actions = [command("propose", views=[proposal(), proposal(target=1)]),
                   command("propose", views=[proposal(.1), proposal(.2, target=1), proposal(.3, target=2)]),
                   command("select", view_ids=["p002", "p000", "p001"])]
        result, folder, training, plan, measurements, runner = self.run_session(actions)
        self.assertEqual(len(measurements.calls), 2)  # initial probes and valid proposal only
        self.assertEqual(result["selected_ids"], ["p002", "p000", "p001"])
        rejection = read_json(folder / "turn_1_tool.json")
        self.assertEqual(rejection["code"], "DUPLICATE_CAMERA_REFERENCE")
        self.assertFalse(rejection["accepted"])
        replayed = replay_function()(folder, training, plan, 1, None, contract.DEFAULTS, dict(rounds=[]))
        self.assertEqual(replayed, result)
        self.assertTrue(runner.requests[1]["observation"]["last_tool_result"]["candidates_unchanged"])

    def test_late_rejection_grants_bounded_repair_turns_and_replays(self):
        actions = [command("inspect", view_ids=["g000"], width=160)] * 15
        actions += [command("propose", views=[proposal(), proposal(target=1)]),
                    command("propose", views=[proposal(.1), proposal(.2, target=1), proposal(.3, target=2)]),
                    command("select", view_ids=["p000", "p001", "p002"])]
        result, folder, training, plan, _, _ = self.run_session(actions)
        self.assertEqual(len(result["transcript"]), 18)
        self.assertEqual(read_json(folder / "turn_17_request.json")["observation"]["turns_remaining"], 4)
        self.assertEqual(replay_function()(folder, training, plan, 1, None, contract.DEFAULTS, dict(rounds=[])), result)

    def test_repeated_rejections_stop_without_diffusion_or_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            training, plan, state = fixture(base)
            folder = base / "agentic" / "round_1"
            folder.mkdir(parents=True)
            measurements = Measurements()
            runner = Runner([command("propose", views=[proposal(), proposal(target=1)])] * 20)
            with self.assertRaisesRegex(RuntimeError, "no silent baseline fallback"):
                session.plan_round(None, training, plan, 1, None, state["options"], {}, dict(rounds=[]), folder, measurements, runner)
            self.assertEqual(len(runner.requests), 20)
            self.assertEqual(len(measurements.calls), 1)
            self.assertFalse((folder / "decision.json").exists())

    def test_forged_acceptance_of_duplicate_batch_fails_replay(self):
        actions = [command("propose", views=[proposal(.1), proposal(.2, target=1), proposal(.3, target=2)]),
                   command("select", view_ids=["p000", "p001", "p002"])]
        _, folder, training, plan, _, _ = self.run_session(actions)
        request = read_json(folder / "decision.json")
        command0 = command("propose", views=[proposal(.1), proposal(.1, target=1), proposal(.3, target=2)])
        response = dict(actual_model_inference=True, raw=json.dumps(command0))
        write_json(folder / "turn_1_response.json", response)
        request["transcript"][0].update(response=response, command=command0)
        write_json(folder / "decision.json", request)
        with self.assertRaises(ValueError):
            replay_function()(folder, training, plan, 1, None, contract.DEFAULTS, dict(rounds=[]))


class GenerationBoundaryTests(unittest.TestCase):
    def test_forged_duplicate_decision_never_calls_diffusion(self):
        path = SOURCE / "reconstruction/part3/extensions/agentic/generation_v4.py"
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate"]
        duplicate_rows = [row(f"p{i:03d}", target=i) for i in range(3)]
        decision = dict(candidates=duplicate_rows, selected_ids=[r["candidate_id"] for r in duplicate_rows])
        ns = dict(Path=Path, time=__import__("time"), copy=copy, read_json=read_json, write_json=write_json,
                  gc=Mock(), torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=Mock())),
                  Measurements=Mock(), plan_round=Mock(return_value=decision),
                  update_post=lambda scene, manifest, root, memory: memory,
                  selected_views=contract.selected_views, spacing=contract.spacing,
                  validate_selection=identity.validate_selection)
        exec(compile(tree, str(path), "exec"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            training, plan, state = fixture(base)
            original = Mock()
            with self.assertRaises(identity.IdentityConflict):
                ns["generate"](original, None, training, {}, base, base / "round_1", 1, base / "model.pt",
                               view_plan=plan, options=state["options"], resources={})
            original.assert_not_called()


class FullBudgetTests(unittest.TestCase):
    def test_36_distinct_physical_observations_can_be_explicitly_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _, plan, state = fixture(folder, budget=36)
            candidates, raw, measurements = [], [], Measurements()
            state["candidate_rows"] = candidates
            for batch in range(3):
                views = [proposal((batch * 12 + j + 1) / 10, target=batch * 12 + j) for j in range(12)]
                session.dispatch(command("propose", views=views), state, candidates, measurements, raw, plan, folder, batch + 1)
            ids = list(reversed(state["candidate_ids"]))
            result = session.dispatch(command("select", view_ids=ids), state, candidates, measurements, raw, plan, folder, 4)
            self.assertEqual(result["selected_ids"], ids)
            self.assertEqual(identity.identity_facts(candidates, 1.)["unique_pose_count"], 36)
            self.assertEqual(len(measurements.calls), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
