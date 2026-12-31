"""Build reports from verified rounds. Never fill missing rounds with zeros."""

import csv
from statistics import mean, stdev

from settings import ROOT, S, labels, models, read, save, kinds, pairs, path_for


def summary(records, active, selected, k):
    result = []
    for h, a in selected:
        group = [r for r in records if r["arm"] == a and r["harness"] == h]
        assert len(group) == k * len(active)
        item = {"Harness": kinds[h], "实验组": labels[a]}
        for m in active:
            g = [r for r in group if r["model"] == m]
            if sorted(r["run"] for r in g) != list(range(1, k + 1)):
                raise ValueError(f"{h}/{m}/{a} 缺少完整轮次")
            item[("DeepSeek" if m == "ds" else "GPT-6-Luna") + " Reward"] = sum(
                r["points"] for r in g
            ) / (600 * k)
        item["平均 Reward"] = sum(r["points"] for r in group) / (600 * len(group))
        item["答对率"] = sum(r["correct"] for r in group) / (40 * len(group))
        item["Cost"] = sum(r["usd"] for r in group)
        item["Tokens"] = sum(r["tokens"] for r in group)
        result.append(item)
    return result


def fmt(x, k):
    if "Reward" in k or "答对率" in k:
        return f"{x:.2%}"
    if k == "Cost":
        return f"${x:.2f}"
    if "Tokens" in k:
        return f"{x / 1e6:.2f}M"
    return str(x)


def markdown(rows):
    keys = list(rows[0])
    table = ["| " + " | ".join(keys) + " |", "|---|" + "---:|" * (len(keys) - 1)]
    for r in rows:
        table.append("| " + " | ".join(fmt(r[k], k) for k in keys) + " |")
    return "\n".join(table)


def reference():
    data = read(ROOT / "reference/historical.json")
    report = summary(data, list(models), pairs, 5)
    expected = [
        "19.33% 23.50% 21.42% 42.00% $1.33 12.95M",
        "37.37% 43.43% 40.40% 59.75% $2.71 27.51M",
        "25.07% 25.40% 25.23% 52.00% $6.22 60.29M",
        "52.10% 41.90% 47.00% 64.75% $5.08 50.22M",
        "13.57% 20.40% 16.98% 31.50% $2.33 22.56M",
        "35.70% 29.80% 32.75% 42.75% $15.86 154.93M",
        "24.33% 39.43% 31.88% 43.25% $2.52 25.27M",
    ]
    assert [
        " ".join(fmt(x, k) for k, x in list(row.items())[2:]) for row in report
    ] == expected
    assert all(r["agent_tokens"] + r["chat"] + r["emb"] == r["tokens"] for r in data)
    return markdown(report)


def csv_out(path, items):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in items for k in row))
        )
        w.writeheader()
        w.writerows(items)


def excel(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for title, data in sheets:
        sh = wb.create_sheet(title)
        names = list(dict.fromkeys(k for row in data for k in row))
        sh.append(names)
        for r in data:
            sh.append([r.get(c) for c in names])
        sh.freeze_panes = "B2"
        sh.auto_filter.ref = sh.dimensions
        sh.row_dimensions[1].height = 40
        for index, col in enumerate(names, 1):
            head = sh.cell(1, index)
            head.fill = PatternFill("solid", fgColor="153755")
            head.font = Font(color="FFFFFF", bold=True)
            head.alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True
            )
            sh.column_dimensions[get_column_letter(index)].width = min(
                45, max(16, len(col) + 3, 26 if index == 1 else 0)
            )
            percent = "Reward" in col or "答对率" in col or col == "reward"
            if title == "主表" and index > 2:
                best = {
                    h: (max if percent else min)(
                        r[col] for r in data if r["Harness"] == h
                    )
                    for h in kinds.values()
                    if any(r["Harness"] == h for r in data)
                }
            for row in range(2, len(data) + 2):
                cell = sh.cell(row, index)
                if row % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EFF6FC")
                if percent:
                    cell.number_format = "0.00%"
                if "Tokens" in col:
                    cell.number_format = '0.00,,"M"'
                if col in ("usd", "Cost"):
                    cell.number_format = '"$"0.00'
                if (
                    title == "主表"
                    and index > 2
                    and cell.value == best[data[row - 2]["Harness"]]
                ):
                    cell.font = Font(color="07584B", bold=True)
    wb.save(path)


def generate(batch, plan):
    from verify import Verify

    jobs = plan["jobs"]
    dirs = [path_for(batch, *job) for job in jobs]
    missing = [p.name for p in dirs if not (p / "metrics.json").is_file()]
    if missing:
        raise SystemExit(
            f"尚有 {len(missing)} 轮未完成，未生成正式汇总。用 status 查看进度。"
        )
    v = Verify(S if "full" in plan["arms"] else None)
    rr = []
    qq = []
    for (h, m, a, i), p in zip(jobs, dirs):
        try:
            if h == "icl":
                from icl_audit import icl

                r, q = icl(v, p, m, a, i)
                r["unmetered"] = 0
                for entry in q:
                    entry.pop("submitted", None)
            else:
                r, q = v.run(p, m, a, i, h)
        except Exception as e:
            raise RuntimeError(
                f"{p.name} 轨迹校验失败，请核对日志和 state/product"
            ) from e
        rr.append(r)
        qq.extend(q)
    main = summary(rr, plan["models"], plan["pairs"], plan["k"])
    details = []
    for h, a in plan["pairs"]:
        for m in plan["models"]:
            g = [
                r for r in rr if r["harness"] == h and r["arm"] == a and r["model"] == m
            ]
            val = [r["reward"] for r in g]
            details.append(
                {
                    "Harness": kinds[h],
                    "实验组": labels[a],
                    "模型": models[m],
                    "轮数": len(g),
                    "平均 Reward": mean(val),
                    "Reward 样本标准差": stdev(val) if len(g) > 1 else None,
                    "答对率": sum(x["correct"] for x in g) / (40 * len(g)),
                    "Agent Tokens": sum(x["agent_tokens"] for x in g),
                    "MemOS LLM Tokens": sum(x["chat"] for x in g),
                    "向量 Tokens": sum(x["emb"] for x in g),
                    "缺用量回执": sum(x["unmetered"] for x in g),
                    "SQL 超时": sum(x["sql_timeout"] for x in g),
                    "usd": sum(x["usd"] for x in g),
                }
            )
    target = batch / "report"
    target.mkdir(exist_ok=True)
    for name, data in [
        ("summary", main),
        ("details", details),
        ("rounds", rr),
        ("questions", qq),
    ]:
        csv_out(target / (name + ".csv"), data)
    save(target / "summary.json", main)
    excel(
        target / "CLBench.xlsx",
        [("主表", main), ("模型明细", details), ("逐轮", rr), ("逐题", qq)],
    )
    note = f"MemOS 66f2fb78 · k={plan['k']} · 共 {len(qq)} 次作答。Reward 按模型、轮次等权。Tokens 是各轮合计，项目记忆包含抽取和向量调用。"
    n = sum(r["unmetered"] for r in rr)
    if n:
        note += f" 警告，{n} 个成功请求没有用量回执，Tokens 仅为可计量部分。"
    body = "# CL-Bench Database Exploration\n\n" + note + "\n\n" + markdown(main) + "\n"
    (target / "summary.md").write_text(body, encoding="utf-8")
    print(body)
    print(target / "CLBench.xlsx")
