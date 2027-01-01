"""Deterministic checks on the real Quad graph. No match, exam draw or language model."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import games as ev
from build import build


def quad(root):
    modules = ev._load_isolated_stack("test", root)
    policies = [
        root / "policies" / name
        for name in (
            "agile_wct_v11",
            "parkour_v108_squat_run",
            "parkour_v12_pad_cross",
            "parkour_v104_front_roll_a",
        )
    ]
    lanes = ev._measured_lanes(modules["routes"], modules["crossings"], root / "qualification.json", policies)
    robot = ev.svm.Release(ev.svm.ASSETS, str(policies[0]))
    world, _ = ev.svm.build(robot, ev.WCT_ROOT / "arena/wct_quad_v4.xml", ev.ROBOTS, "training")
    parts, pipes = ev.terrain.arena(world.model, ev.ROBOTS)
    floor = ev.navigate.ArenaMap(parts, [], tubes=pipes, bounds=ev.terrain.extent(world.model), radius=0.30)
    return modules["routes"].Routes(floor, lanes), modules["runner"].Runner


class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name) / "local"
        build(folder, "full")
        cls.graph, cls.runner = quad(folder)

    def setUp(self):
        self.game = self.runner(None, self.graph, "evader").contest

    def choose(self, step, me, other, yaw=0.0, velocity=(0.85, 0.0), banned=()):
        t = self.graph.make_tracker()
        me, other = np.array(me), np.array(other)
        t.vel = np.array(velocity)
        t.speed = np.linalg.norm(t.vel)
        t.future = other + np.array([0.3, 0.8, 1.6, 2.6, 4.0])[:, None] * t.vel
        t.risk = np.zeros(3)
        t.weights = np.array([0.30, 0.25, 0.30, 0.15])
        _, plans, _, _ = self.graph.plan_candidates("evader", me, yaw, 1.7, other, t, banned_lanes=set(banned))
        return self.game.choose(step, me, yaw, 1.7, other, t, plans)

    def show(self):
        route, event = self.choose(100, [1.65, 4.53], [2.68, -1.75])
        self.assertEqual(route["id"], "skill:bench-south")
        self.assertEqual(event["action"], "show")
        self.assertAlmostEqual(sum(event["weights"]), 1.0, delta=0.003)
        self.assertGreater(min(event["weights"]), 0.0)
        self.assertAlmostEqual(event["cut"], sum(event["weights"][1:3]), delta=0.002)

    def test_react_to_the_cut(self):
        self.show()
        route, event = self.choose(125, [2.27, 4.54], [3.05, -1.73])
        self.assertEqual(event["action"], "switch")
        self.assertGreater(event["advance"], 0.24)
        self.assertLess(route["goal_xy"][0], 2.27)
        self.assertGreater(event["worst"], 0)

    def test_reading_the_feint(self):
        self.show()
        self.assertIsNone(self.choose(125, [2.27, 4.54], [1.91, -1.50], velocity=(-1.4, 0.4)))
        self.assertIsNone(self.game.retreat)

    def test_stationary_guard_is_not_a_confirmed_cut(self):
        self.show()
        _, detail = self.choose(125, [2.27, 4.54], [2.68, -1.75], velocity=(0, 0))
        self.assertEqual(detail["action"], "avoid")

    def test_same_skill_before_first_sighting(self):
        self.assertFalse(self.game.seen)
        state = (100, [2.04, -4.89], [5.46, -2.54], 2.75, (0, -0.5))
        route, event = self.choose(*state)
        self.assertEqual((route["id"], event["action"]), ("skill:left-north", "branch"))
        self.game.skills = False
        self.assertIsNone(self.choose(*state))

    def test_cannot_force_a_rejected_lane(self):
        choice = self.choose(100, [2.04, -4.89], [5.46, -2.54], 2.75, (0, -0.5), banned=["left-north"])
        self.assertTrue(choice is None or choice[0]["id"] != "skill:left-north")

    def test_direct_chase_keeps_the_fast_route(self):
        self.assertIsNone(self.choose(100, [1.65, 4.53], [-2.05, 0.24], velocity=(-1.0, 0.0)))
        self.assertIsNone(self.runner(None, self.graph, "chaser").contest)

    def test_no_probe_control_still_defends(self):
        self.game.probe = False
        _, event = self.choose(100, [1.65, 4.53], [2.68, -1.75])
        self.assertEqual(event["action"], "avoid")

    def test_moving_across_a_lane_changes_the_prior(self):
        for k in range(30):
            self.game.observe(k * 5, (0, 0), (5.14, 0.65))
        self.assertFalse(self.game.seen)
        for k in range(31):
            self.game.observe(150 + k * 5, (0, 0), (5.14, 0.65 - k * 0.085))
        self.assertEqual(self.game.seen, {"bench-south"})

    def test_technical_replies_never_remove_ground_routes(self):
        for node in self.graph.points[: self.graph.count : 9]:
            floor, skilled = self.game.arrivals(node)
            self.assertTrue(np.all(skilled <= floor))
        floor, skilled = self.game.arrivals(np.array([5.46, -2.54]))
        landing = self.graph.nearest((2.19, -4.895))
        self.assertTrue(np.isinf(floor[landing]))
        self.assertLess(skilled[landing], 6)

    def test_rival_can_turn_back_during_the_run_up(self):
        runner = self.runner(None, self.graph, "chaser")
        cut = runner.shortcut
        other = np.array([-5.4, 1.8])
        palm = self.graph.special["palm-north"]
        self.assertTrue(cut.upper_fork(other, palm))
        self.assertFalse(cut.upper_fork(np.array([-1.0, -2.0]), palm))
        runner.tracker.vel = np.ones(2)
        self.assertGreater(cut.fork_value(other, palm, runner.tracker, -1.0), 0)
        runner.tracker.vel *= -1
        self.assertLess(cut.fork_value(other, palm, runner.tracker, -1.0), 0)

    def test_fork_respects_missing_history_and_low_value(self):
        runner = self.runner(None, self.graph, "chaser")
        palm = self.graph.special["palm-north"]
        for gain in (float("nan"), runner.shortcut.value.gain([]), -palm.p90_s):
            self.assertLess(runner.shortcut.fork_value(np.array([2.0, 4.2]), palm, runner.tracker, gain), 0)

    def test_brace_requires_safe_approach_and_committed_rival(self):
        runner = self.runner(None, self.graph, "chaser")
        runner.active = next(c for _, _, c in self.graph.crossing_items if c.name == "bench-south")
        pose = [5.33, -2.52, 0.74, -1.6, 1.0]
        mark = self.graph.special["brace-west"].lane.start
        runner.tracker.vel = np.array([-0.4, 0.0])
        self.assertTrue(runner._take_corner(700, pose, mark))
        self.assertFalse(runner._take_corner(700, [4.8, *pose[1:]], mark))
        runner.tracker.vel[0] = 0.6
        self.assertFalse(runner._take_corner(700, pose, mark))

    def test_outside_shoulder_would_hit_post(self):
        here = np.array([1.67, 4.66])
        goal = np.array([-0.60, 5.0])
        self.assertTrue(self.game.brake(150, here, 0.03, np.array([1.45, 0.09]), goal))
        self.assertLess(self.game.turn_rate, 0.0)
        self.assertEqual(self.game.braking_until, 172)
        self.assertFalse(self.game.brake(175, here, 0.03, np.array([0.5, 0.1]), goal))
        self.assertFalse(self.game.brake(175, here, 0.03, np.array([1.45, 0.09]), -goal))

    def test_do_not_brake_when_clear_or_near_line(self):
        velocity = np.array([1.5, 0.1])
        for here in (np.array([0.3, 4.6]), np.array([1.67, 5.55])):
            self.assertFalse(self.game.brake(150, here, 0, velocity, np.array([-1.0, 5.0])))

    def test_optional_run_up_can_stop_before_commitment(self):
        runner = self.runner(None, self.graph, "chaser")
        cut = runner.shortcut
        cut.run_up = self.graph.special["palm-north"]
        cut.saving = -2.0
        other = np.array([-4.0, 1.4])
        runner.tracker.observe(0, other)
        self.assertIsNone(cut.command(runner, 25, [0.2, -2.5, 0.73, 1.6, 0.99], 0.5, other))
        self.assertIsNone(cut.run_up)
        self.assertIsNone(runner.active)
        self.assertFalse(runner.tactics[-1]["chosen"])

    def test_two_point_input_requires_no_future_position(self):
        from two_points import SAMPLES, approach

        self.assertEqual(SAMPLES, (0, 25))
        x = approach([[0.0, 1.0], [0.3, 1.1]])
        self.assertEqual(x.shape, (9,))
        np.testing.assert_allclose(x[4:6], [0.6, 0.2], atol=1e-6)
        with self.assertRaises(ValueError):
            approach([[0, 0], [1, 2], [3, 4]])

    def test_cannot_join_arc_mid_turn(self):
        t = self.graph.make_tracker()
        t.observe(50, np.array([3.17, 4.79]))
        goal = self.graph.nearest([4.8, 1.2])
        self.assertIsNone(self.game.bend(np.array([5.54, 5.07]), [goal], np.array([0.6, -0.27]), t))

    def test_turn_back_on_an_observed_central_cut(self):
        game = self.game
        here = np.array([-5.36, 2.73])
        tracker = self.graph.make_tracker()
        for tick in range(0, 101, 5):
            other = np.array([0.1, -2.6 + tick * 0.024])
            game.observe(tick, here, other)
            tracker.observe(tick, other)
        args = (1.57, 1.2, other, tracker)
        self.assertIsNone(game.return_west(100, np.array([-4.0, 2.1]), *args))
        plan, detail = game.return_west(100, here, *args)
        self.assertEqual(detail["action"], "return")
        self.assertLess(plan["goal_xy"][1], here[1])
        self.assertIsNone(game.return_west(125, here, 1.5, 1.1, np.array([-1.6, 0.8]), tracker))

    def test_wide_exit_requires_settling(self):
        runner = self.runner(None, self.graph, "chaser")
        runner.active = next(c for _, _, c in self.graph.crossing_items if c.name == "bench-south")
        mark = self.graph.special["brace-west"].lane.start
        pose = [5.68, -2.74, 0.76, -1.4, 0.99]
        self.assertFalse(runner._take_corner(900, pose, mark))
        self.assertTrue(runner._take_corner(900, pose, mark, settled=True))
        self.assertFalse(runner._take_corner(900, [5.96, *pose[1:]], mark, settled=True))

    def test_predict_the_launch_only_if_the_runner_is_closing(self):
        runner = self.runner(None, self.graph, "chaser")
        runner.active = next(c for _, _, c in self.graph.crossing_items if c.name == "bench-south")
        mark = np.array(self.graph.special["brace-west"].lane.start)
        other = mark + [0.58, 0.0]
        pose = [5.35, -2.61, 0.76, -1.4, 0.99]
        runner.tracker.vel = np.array([0.62, 0.0])
        self.assertFalse(runner._take_corner(900, pose, other))
        runner.tracker.vel *= -1
        self.assertTrue(runner._take_corner(900, pose, other))
        self.assertFalse(runner._take_corner(900, pose, other + [0.30, 0.0]))

    def test_exit_under_beam_requires_standing_and_lack_of_progress(self):
        game = self.game
        lo, hi = self.graph.floor.parts["tcc_beam"]
        here = (lo[:2] + hi[:2]) / 2
        opponent = np.zeros(2)
        game.observe(70, [*here, 0.76], opponent)
        self.assertIsNone(game.free_turn(120, here, 0))
        game.observe(130, [*here, 0.62], opponent)
        self.assertIsNone(game.free_turn(130, here, 0))
        game.observe(135, [*here, 0.76], opponent)
        cmd, height, jump = game.free_turn(135, here, 0)
        self.assertGreater(cmd[1], 0)
        self.assertEqual((height, jump), (0.76, False))
        clear = np.array([here[0], hi[1] + 0.30])
        game.observe(145, [*clear, 0.76], opponent)
        self.assertIsNone(game.free_turn(145, clear, 0))
        self.assertIsNone(game.free_turn(178, here, 0))

    def test_brake_before_the_sideline_near_corner_only_when_drifting_out(self):
        runner = self.runner(None, self.graph, "evader")
        point = np.array(self.graph.bounds) - [0.62, 0.75]
        pose = [*point, 0.75, 1.2, 0.99]
        runner._me_vel = np.array([0.0, 1.3])
        self.assertLess(runner._protect_turn(220, point, pose)[0][0], 0)
        runner._me_vel *= -1
        self.assertIsNone(runner._protect_turn(220, point, pose))

    def test_chaser_leaves_room_for_the_tray(self):
        runner = self.runner(None, self.graph, "chaser")
        lo, hi = self.graph.floor.parts["rt_top"]
        here = np.array([lo[0] - 0.72, hi[1] + 0.52])
        pose = [*here, 0.76, 0, 0.99]
        runner._me_vel = np.array([1.5, -1.0])
        self.assertLess(runner._protect_turn(100, here, pose)[0][0], 0)
        runner._me_vel[1] = 1.0
        self.assertIsNone(runner._protect_turn(100, here, pose))

    def test_west_cut_depends_on_directed_progress(self):
        r = self.runner(None, self.graph, "chaser")
        palm = self.graph.special["palm-north"]
        point = np.array([-4.91, 2.5])
        self.assertFalse(r.shortcut.rim_cut(point, r.tracker, palm))
        r.tracker.observe(0, point - [0, 0.4])
        r.tracker.observe(45, point)
        self.assertTrue(r.shortcut.rim_cut(point, r.tracker, palm))
        r.tracker.vel[1] = -0.5
        self.assertFalse(r.shortcut.rim_cut(point, r.tracker, palm))

    def test_turn_probe_reserves_an_open_exit(self):
        here, other = np.array([-5.4, 3.0]), np.array([0.3, -2.60])
        goal = np.array([-5.4, 4.9])
        self.assertIsNone(self.game.disguise(here, other, goal))
        self.game.lure = True
        point = self.game.disguise(here, other, goal)
        self.assertIsNotNone(point)
        self.assertGreater(self.graph.chord_room(here, point), 0.32)
        self.assertIsNone(self.game.disguise(here, np.array([-1.0, -2.6]), goal))
        self.assertIsNone(self.game.disguise(here, other, -goal))

    def test_prepare_only_on_directed_entry(self):
        tracker = self.graph.make_tracker()
        pose = [1.7, -4.93, 0.75, 0.0, 0.99]
        flow = np.array([0.85, 0.02])
        tracker.vel = np.array([0, -0.7])
        other = np.array([-1.30, -3.35])
        prep = self.game.prepare_exit
        self.assertIsNone(prep(pose, other, flow, tracker))
        self.game.observe(0, pose, np.array([-1.30, -2.15]))
        self.game.observe(5, pose, other)
        move = prep(pose, other, flow, tracker)
        self.assertGreater(move[0][2], 0)
        self.assertEqual(move[1:], (0.76, False))
        self.assertIsNone(prep([1.7, -4.93, 0.56, 0.0, 0.99], other, flow, tracker))
        tracker.vel *= -1
        self.assertIsNone(prep(pose, other, flow, tracker))
        tracker.vel *= -1
        self.game.lanes.pop("right-north")
        self.assertIsNone(prep(pose, other, flow, tracker))

    def test_follow_under_requires_measured_lane_and_motion(self):
        runner = self.runner(None, self.graph, "chaser")
        pose = [5.13, 1.98, 0.74, -1.54, 0.99]
        args = (150, pose, np.array(pose[:2]), np.array([5.15, 0.32]))
        runner._me_vel = np.array([0.01, -1.60])
        runner.tracker.vel = np.array([0.0, 1.0])
        runner._follow_under(*args)
        self.assertIsNone(runner.approach)
        runner.tracker.vel *= -1
        runner._banned_lanes["bench-south"] = 155
        runner._follow_under(*args)
        self.assertIsNone(runner.approach)
        runner._banned_lanes.clear()
        runner._follow_under(*args)
        self.assertEqual(runner.approach.name, "bench-south")
        self.assertIsNone(runner.active)
        self.assertEqual(runner.state, "APPROACH")

    def test_short_landing_extends_the_stride_only_while_needed(self):
        class Body:
            mode = "loco"

        r = self.runner(Body(), self.graph, "evader")
        r.active = self.graph.special["brace-west"]
        r.log.append({})
        end = r.active.lane.end
        pose = [end[0] - 0.025, end[1], 0.675, 3.13, 0.986]
        command = r.shortcut.command(r, 500, pose, 0.4, np.zeros(2))
        self.assertEqual(r.landed, 500)
        self.assertGreater(command[0][0], 0.0)
        pose[2] = 0.75
        r.shortcut.command(r, 512, pose, 0.24, np.zeros(2))
        self.assertIsNone(r.active)
        self.assertTrue(r.log[-1]["recovered"])


class Interception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        out = Path(temp.name) / "candidate"
        build(out)
        cls.graph, cls.runner = quad(out)

    def setUp(self):
        self.chaser = self.runner(None, self.graph, "chaser")
        self.chaser._me_vel = np.array([-0.1, -1.60])
        self.chaser.tracker.vel = np.array([-0.70, 0.0])
        self.gate = self.graph.special["brace-west"]
        self.aim = np.array(self.gate.lane.end)
        self.here = np.array([5.36, 3.12])
        self.pose = [*self.here, 0.76, -1.58, 0.99]

    def test_intervention_does_not_change_the_follow_up(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build(root / "base")
            for variant in ("keep-vault", "keep-ground"):
                build(root / variant, variant)
                for name in ("parkour_3d/runner.py", "brain/contest.py", "qualification.json"):
                    self.assertEqual((root / "base" / name).read_bytes(), (root / variant / name).read_bytes())
                self.assertNotEqual(
                    (root / "base/brain/shortcut.py").read_bytes(),
                    (root / variant / "brain/shortcut.py").read_bytes(),
                )
            for variant in ("gate", "settle"):
                with self.assertRaises(ValueError):
                    build(root / variant, variant)

    def test_opening_requires_both_measured_crossings(self):
        for lane in ("brace-west", "bench-south"):
            self.chaser._banned_lanes[lane] = 1100
            self.chaser._cut_south(900, self.pose, self.here, self.aim)
            self.assertIsNone(self.chaser.approach)
            self.chaser._banned_lanes.clear()
        self.chaser._cut_south(900, self.pose, self.here, self.aim)
        self.assertEqual(self.chaser.approach.name, "bench-south")
        self.assertIsNone(self.chaser.active)
        self.assertEqual(self.chaser.tactics[-1]["action"], "cut_south")

    def test_no_cut_if_too_late_or_rival_is_coming_back(self):
        c = self.chaser
        c._cut_south(1190, self.pose, self.here, self.aim)
        self.assertIsNone(c.approach)
        c.tracker.vel[0] = 1.30
        c._cut_south(900, self.pose, self.here, self.aim)
        self.assertIsNone(c.approach)

    def test_reconsider_the_second_crossing(self):
        c = self.chaser
        c._cut_south(900, self.pose, self.here, self.aim)
        c.active = c.approach
        pose = [5.26, -2.62, 0.75, -1.50, 0.99]
        rival = self.aim + [0, 3.15]
        self.assertTrue(c._take_corner(1130, pose, rival))
        self.assertFalse(c._take_corner(1130, pose, rival + [1.26, 0]))
        self.assertFalse(c._take_corner(1130, pose, rival + [0, 1.35]))
        self.assertFalse(c._take_corner(1240, pose, rival))

    def test_western_turn_only_on_return_with_outward_drift(self):
        r = self.runner(None, self.graph, "evader")
        pose = [-5.08, 4.62, 0.75, -1.45, 0.99]
        point = np.array(pose[:2])
        r._me_vel = np.array([-0.32, -0.27])
        self.assertIsNone(r._protect_turn(220, point, pose))
        r.contest.returning = True
        self.assertGreater(r._protect_turn(220, point, pose)[0][1], 0)
        r._me_vel[0] *= -1
        self.assertIsNone(r._protect_turn(220, point, pose))


if __name__ == "__main__":
    unittest.main()
