"""按 R08 原总成及网格部件名细分。运行 python make_groups.py 可重建映射和汇总。"""

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WALL = -9999999


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


# 每个总成从上往下匹配，第一个命中的规则生效。空正则对应本总成剩余件。
# 英文拼写沿用网格中的实际名称，包括 subrame、eninemount、dooor 等异拼。
RULES = {
    "其他与未归属": [("", "其他连接件、安全气帘支架与未归属")],
    "前舱盖、翼子板与行李厢": [
        ("trunk", "行李厢盖及框架"),
        ("hood|fender", "前舱盖与翼子板"),
    ],
    "燃油、动力与排气": [
        ("exhaust|gastank", "排气系统与燃油箱"),
        ("enginemou|eninemount|enginebrkt", "动力总成悬置及支架"),
        ("", "发动机、传动与进气附件"),
    ],
    "前后保险杠": [("", "前后保险杠及支架")],
    "悬架、副车架与制动": [
        ("subframe|subrame", "副车架及连接件"),
        ("brake|emergencybreak|drum", "制动鼓、助力器与驻车机构"),
        # 594_shockleft 与右后下减振器同为 957 个节点，按左右配对归入后悬架。
        ("rear|reasusp|shockleft", "后悬架、后桥及后减振器"),
        ("", "前悬架、减振塔与稳定杆"),
    ],
    "地板、通道与横梁": [
        ("rear|trunk", "后地板、行李厢地板及横梁"),
        ("", "前中地板、中央通道及横梁"),
    ],
    "车窗玻璃及胶层": [("", "车窗玻璃及胶层")],
    "纵梁、前围与车架": [
        ("firewall", "前围板及上部托盘"),
        ("", "车身纵梁、前端框架及拖钩"),
    ],
    "车身侧围、顶盖与后围": [
        ("roof", "顶盖、顶边梁及顶横梁"),
        ("pillar", "车身 A、B、C 柱与加强件"),
        ("rocker|sidepanel", "侧围外板与门槛梁"),
        ("wheelwell|rear|backpanel", "后围、轮罩及其支撑"),
    ],
    "车轮与轮胎": [("", "车轮与轮胎")],
    "冷却、电器与灯具": [
        ("radiator", "散热器、风扇与冷却框架"),
        ("", "灯具、电器与洗涤装置"),
    ],
    "座椅骨架与安装件": [
        ("seatbelt|floor|glide|slide|ski|frontlever", "座椅安装、滑轨调节与安全带支架"),
        ("seatrear", "后排座椅骨架及锁止件"),
        ("seatfront|seatront|headrest", "前排座椅骨架及头枕杆"),
    ],
    "车门与升降机构": [
        ("window|motorarm|rearrailbrkt", "车门玻璃导轨与升降机构"),
        ("rear", "后门板、加强件与铰链门锁"),
        ("front|frtdr", "前门板、加强件与铰链门锁"),
    ],
    "仪表台、中控与转向": [
        ("ipbeam", "仪表板横梁及支架"),
        ("steering", "转向柱、方向盘与转向机构"),
        ("dash|centerconsol", "仪表板、储物盒与中控台"),
    ],
    "车门与立柱等内饰": [
        ("pillar|trimrear", "立柱与后部内饰"),
        ("door|dooor", "车门内饰与缓冲泡沫"),
    ],
    "座垫与靠背泡沫": [("", "座垫与靠背泡沫")],
    "头枕泡沫": [("", "头枕泡沫")],
}


def classify(family, part):
    normalized = re.sub("[^a-z]", "", part["name"].lower())
    for pattern, label in RULES[family]:
        if re.search(pattern, normalized):
            return label
    raise ValueError(f"无法归类 {family} {part['pid']} {part['name']}")


def main():
    info = load("info.json")
    old = load("groups.json")
    parts = {str(p["pid"]): p for p in info["parts"]}
    assert len(parts) == len(info["parts"]) == len(old) == 919
    assert set(parts) == set(old) and old[str(WALL)] == "壁障"
    assert set(RULES) == set(old.values()) - {"壁障"}
    mapping = {}
    grouped = defaultdict(list)
    for key, part in parts.items():
        if part["pid"] == WALL:
            continue
        label = classify(old[key], part)
        mapping[key] = label
        grouped[label].append(part)
    assert len(mapping) == 918 and sum(int(k) > 0 for k in mapping) == 917
    assert set(mapping) == set(old) - {str(WALL)} and "-1" in mapping
    assert len(grouped) == 36 and all(len(v) >= 2 for v in grouped.values())
    assert (
        sum(p["nodes"] for v in grouped.values() for p in v)
        == info["nodes"] - parts[str(WALL)]["nodes"]
    )
    assert {int(k) for k, v in mapping.items() if v == "座垫与靠背泡沫"} == set(
        info["seatpid"]
    )
    assert {int(k) for k, v in mapping.items() if v == "头枕泡沫"} == {2000947, 2000949}
    checks = {
        2000319: "侧围外板与门槛梁",
        2000103: "顶盖、顶边梁及顶横梁",
        2000172: "前围板及上部托盘",
        2000327: "行李厢盖及框架",
        2000190: "前舱盖与翼子板",
        2000239: "前中地板、中央通道及横梁",
        2000256: "后地板、行李厢地板及横梁",
        2000333: "副车架及连接件",
        2000912: "排气系统与燃油箱",
        2000382: "发动机、传动与进气附件",
        2000322: "前门板、加强件与铰链门锁",
        2000324: "后门板、加强件与铰链门锁",
        2000630: "后排座椅骨架及锁止件",
        2000705: "前排座椅骨架及头枕杆",
        2000403: "仪表板横梁及支架",
        2000917: "仪表板、储物盒与中控台",
    }
    for pid, label in checks.items():
        assert mapping[str(pid)] == label, (pid, parts[str(pid)]["name"], label)
    summary = []
    for family, rules in RULES.items():
        for _, label in rules:
            members = grouped[label]
            assert all(old[str(p["pid"])] == family for p in members)
            top = sorted(members, key=lambda p: -p["nodes"])[:3]
            row = dict(
                group=label,
                original=family,
                positive_pids=sum(p["pid"] > 0 for p in members),
                includes_unassigned=any(p["pid"] == -1 for p in members),
                nodes=sum(p["nodes"] for p in members),
                examples=[{"pid": p["pid"], "name": p["name"]} for p in top],
            )
            summary.append(row)
            print(
                label,
                row["positive_pids"],
                row["nodes"],
                ", ".join(p["name"] for p in top),
            )
    for name, data in (
        ("part_groups.json", mapping),
        ("part_groups_summary.json", summary),
    ):
        (ROOT / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(
        "groups",
        len(summary),
        "PID rows",
        len(mapping),
        "nodes",
        sum(r["nodes"] for r in summary),
    )


if __name__ == "__main__":
    main()
