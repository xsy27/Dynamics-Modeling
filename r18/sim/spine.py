"""Check a connected two-obstacle route on an unmodified Quad. No intermediate reset."""

import single as a


def build(src, vault):
    global w, c, robot, line, floor

    robot = a.ROBOT
    p = src / "policies"
    loco = p / "agile_wct_v11"
    w, _ = a.svm.build(
        a.svm.Release(a.svm.ASSETS, str(loco)), str(a.WCT / "arena/wct_quad_v4.xml"), (robot,), "training"
    )
    c = a.MultiSkillController(
        loco,
        crouch_dir=p / "parkour_v108_squat_run",
        step_jump_dir=p / "parkour_v12_pad_cross",
        front_roll_dir=p / "parkour_v104_front_roll_a",
        hurdle_dir=vault,
    )
    at = w.pilots[robot].at
    m = w.model

    def think(data, cmd):
        v, h, j = cmd
        return c.step_control(m, data, at, v, cmd_z=h, use_step_jump=j)

    w.pilots[robot].think = think
    floor = m.geom("floor").id
    line = tuple(b + a.terrain.LINE for b in a.terrain.extent(m))
