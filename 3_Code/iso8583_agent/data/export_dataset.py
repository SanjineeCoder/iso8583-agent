"""Export the synthetic cases the agent is evaluated on, as CSV and JSONL.

    python data/export_dataset.py          # writes data/cases_dev.* and data/cases_test.*

Every message is synthetic: card numbers, PIN blocks and MACs are made up by the generator and belong to no real card or bank.
The same generator, with the same seeds as here, is what `python -m iso8583_agent.evaluate` runs on (it uses its own seeds and sizes)."""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iso8583_agent.simulator import generate_dataset                  # noqa: E402
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD       # noqa: E402

N = 1000
SEEDS = {"dev": 20261, "test": 20262}
COLUMNS = ["case_id", "world", "label", "variant", "mti", "silent", "response_code", "elapsed_ms", "dropped_fields", "corrupted_fields",
           "locatable", "request_raw", "response_raw"]


def rows(name, world):
    for i, case in enumerate(generate_dataset(world, N, SEEDS[name])):
        t = case.traces[0]
        inj = case.injection
        yield {"case_id": f"{name}-{i:04d}", "world": name, "label": case.label.name if case.label else "NOVEL_NO_CLASS_FITS",
               "variant": inj.variant, "mti": inj.mti, "silent": inj.silent, "response_code": inj.response_code or "",
               "elapsed_ms": "" if t.elapsed_ms is None else t.elapsed_ms, "dropped_fields": " ".join(map(str, inj.dropped)),
               "corrupted_fields": " ".join(map(str, inj.corrupted)), "locatable": "" if inj.locatable is None else inj.locatable,
               "request_raw": t.request.raw, "response_raw": t.response.raw if t.response else ""}


def main():
    out = pathlib.Path(__file__).resolve().parent
    for name, world in (("dev", DEV_WORLD), ("test", TEST_WORLD)):
        data = list(rows(name, world))
        with open(out / f"cases_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, COLUMNS); w.writeheader(); w.writerows(data)
        with open(out / f"cases_{name}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
        print(name, len(data), "cases")


if __name__ == "__main__":
    main()
