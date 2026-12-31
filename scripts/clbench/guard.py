import re


def dsml(raw):
    tag = "｜DSML｜"
    rest = raw.strip()
    envelope = re.fullmatch(
        r'<｜DSML｜ calls>\s*<｜DSML｜ invoke name="([^"]+)">\s*(.+?)\s*</｜DSML｜ invoke>\s*</｜DSML｜ calls>',
        rest,
        re.S,
    )
    if not envelope:
        return
    name, params = envelope.groups()
    fields = {}
    for item in re.finditer(
        r'<｜DSML｜ parameter name="(action|content)"(?: string="true")?>(.*?)</｜DSML｜ parameter>',
        params,
        re.S,
    ):
        if item[1] in fields or tag in item[2]:
            return
        fields[item[1]] = item[2]
        params = params.replace(item[0], "", 1)
    if params.strip() or not fields.get("content"):
        return
    act = fields.get("action", name).strip().upper()
    if (
        act not in ("QUERY", "ANSWER")
        or name.upper() in ("QUERY", "ANSWER")
        and act != name.upper()
    ):
        return
    return {"action": act, "content": fields["content"]}
