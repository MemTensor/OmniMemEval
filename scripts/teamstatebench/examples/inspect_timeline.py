"""Inspect a timeline and its first judged prompt without running an agent."""

import argparse

from teamstatebench import data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", help="Full timeline key, e.g. team_update/click-11")
    key = parser.parse_args().timeline
    cls = key.partition("/")[0]
    if cls not in data.list_classes():
        parser.error(f"Use <class>/<timeline> with a class from {', '.join(data.list_classes())}")
    dataset = data.load(classes=[cls])
    timeline = dataset["timelines"].get(key)
    if not timeline:
        parser.error(f"Unknown timeline {key!r}. See data/{cls}/timelines.json for timeline IDs.")

    print(f"{key} ({data.workspace(timeline)}, {timeline['difficulty']})")
    print("Order:", " → ".join(f"{action} {slot}" for action, slot in data.steps(timeline)))
    print("\nEntries:")
    for name, entry in timeline["entries"].items():
        for version, text in enumerate(entry["versions"]):
            print(f"  {name} v{version}: {text}")

    first = timeline["tests"][0]
    task = next(t for t in dataset["tasks"] if t["timeline_id"] == key and t["task_id"] == first)
    print(f"\n{first} prompt ({task['task_meta']['name']}):")
    print(task["task_prompt"])


if __name__ == "__main__":
    main()
