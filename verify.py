"""Kiểm tra bài nộp và tùy chọn train lại một số dòng của results.csv."""
import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from train import FIELDS, MODELS

HERE = Path(__file__).resolve().parent
BASELINES = {"raw_mlp": "default", "cnn": "w8-flatten"}
REQUIRED_SEEDS = {"0", "1", "2"}
SHIFT_FIELDS = ("val_shift4", "shift2_acc", "shift4_acc")
ACCURACY_FIELDS = ("val_acc", "test_acc", *SHIFT_FIELDS)
TOLERANCE = 0.003
INTEGER = r"-?(?:0|[1-9][0-9]*)"
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
SUFFIX = rf"(?:-aug(?P<augment>{INTEGER}))?(?:-ep(?P<epochs>{INTEGER}))?(?:-lr(?P<lr>{NUMBER}))?"
CNN_CONFIG = re.compile(rf"w(?P<width>[1-9][0-9]*)-(?P<head>flatten|gap)(?P<bn>-bn)?(?:-drop(?P<dropout>{NUMBER}))?(?:-d(?P<depth>[12]))?{SUFFIX}")
OTHER_CONFIG = re.compile(rf"default{SUFFIX}")


def read_csv(path, required_fields, validate=None):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        try:
            fields = reader.fieldnames or []
            missing = [field for field in required_fields if field not in fields]
            if missing:
                raise ValueError("thiếu cột " + ", ".join(missing))
            if len(fields) != len(set(fields)) or "" in fields:
                raise ValueError("tên cột bị trùng hoặc trống")
            rows = []
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"dòng {reader.line_num}: sai số cột")
                if validate:
                    try:
                        validate(row)
                    except ValueError as exc:
                        raise ValueError(f"dòng {reader.line_num}: {exc}") from exc
                rows.append(row)
        except csv.Error as exc:
            raise ValueError(f"dòng {reader.line_num}: CSV sai định dạng ({exc})") from exc
    if not rows:
        raise ValueError("chưa có dữ liệu")
    return rows


def validate_result(row):
    for field in ("model", "family", "config", "device", "torch"):
        if not row[field].strip():
            raise ValueError(f"{field} bị trống")
    if row["model"] not in MODELS or row["permute"] not in {"0", "1"}:
        raise ValueError("model không hợp lệ hoặc permute khác 0/1")
    for field, low, high in (("seed", -(1 << 63), (1 << 64) - 1), ("epochs", 1, None),
                             ("n_train", 1, 55_000), ("params", 1, None)):
        if not re.fullmatch(INTEGER, row[field]):
            raise ValueError(f"{field} phải là số nguyên")
        value = int(row[field])
        if value < low or (high is not None and value > high):
            raise ValueError(f"{field} ngoài phạm vi hợp lệ")
    for field in (*ACCURACY_FIELDS, "train_s", "p50_ms", "p95_ms"):
        if field in SHIFT_FIELDS and row["permute"] == "1":
            if row[field]:
                raise ValueError(f"{field} phải để trống khi permute=1")
            continue
        if not re.fullmatch(NUMBER, row[field]):
            raise ValueError(f"{field} phải là số hữu hạn")
        value = float(row[field])
        if not math.isfinite(value) or value < 0 or (field in ACCURACY_FIELDS and value > 1):
            raise ValueError(f"{field} ngoài phạm vi hợp lệ")
    match = (CNN_CONFIG if row["model"] == "cnn" else OTHER_CONFIG).fullmatch(row["config"])
    if not match or int(match["epochs"] or "2") != int(row["epochs"]):
        raise ValueError("config không hợp lệ hoặc không khớp epochs")


def is_single_change(model, config):
    if model != "cnn":
        return config == "default"
    knobs = CNN_CONFIG.fullmatch(config)
    changes = (knobs["width"] != "8", knobs["head"] != "flatten",
               knobs["bn"], knobs["dropout"], knobs["depth"] not in (None, "2"),
               knobs["augment"], knobs["epochs"], knobs["lr"])
    return sum(bool(value) for value in changes) == 1


def check_experiments(rows, item):
    by_config = defaultdict(set)
    for row in rows:
        if row["permute"] == "0":
            by_config[row["model"], row["config"]].add(row["seed"])
    for step, (model, config) in enumerate(BASELINES.items(), start=1):
        missing = sorted(REQUIRED_SEEDS - by_config[model, config])
        item(f"Bước {step}: {model} gốc ({config}) đủ 3 seed", not missing,
             "thiếu seed " + ", ".join(missing) if missing else "")
    permuted = {(r["model"], r["config"]) for r in rows if r["permute"] == "1" and r["seed"] == "0"}
    missing = [model for model, config in BASELINES.items() if (model, config) not in permuted]
    item("Bước 2: shuffle test cho hai baseline ở seed 0", not missing,
         "thiếu --permute cho " + ", ".join(missing) if missing else "")
    tried = sorted(pair for pair, seeds in by_config.items()
                   if "0" in seeds and pair[0] != "raw_mlp" and BASELINES.get(pair[0]) != pair[1])
    individual = [pair for pair in tried if is_single_change(*pair)]
    item("Bước 3: ít nhất 3 thay đổi riêng lẻ ở seed 0", len(individual) >= 3,
         ", ".join(":".join(pair) for pair in individual) if individual else "chưa có")
    other = sorted({model for model, _ in individual} - BASELINES.keys())
    item("Bước 3: có kiến trúc khác CNN ở seed 0", bool(other),
         ", ".join(other) if other else "thử python train.py --model lstm --seed 0")
    finalists = [":".join(pair) for pair in tried if REQUIRED_SEEDS <= by_config[pair]]
    item("Bước 3: có cấu hình thử đủ 3 seed", bool(finalists),
         ", ".join(finalists) if finalists else "chạy cấu hình chọn với seed 0, 1, 2")
    keys = Counter((r["model"], r["config"], r["seed"], r["permute"]) for r in rows)
    duplicates = sorted(key for key, count in keys.items() if count > 1)
    item("results.csv: không có dòng trùng", not duplicates,
         f"{len(duplicates)} lần chạy bị ghi hơn 1 lần, ví dụ {duplicates[0]}; xoá dòng thừa" if duplicates else "")
    sizes = sorted({int(r["n_train"]) for r in rows})
    item("results.csv: cùng n_train", len(sizes) == 1,
         f"có {len(sizes)} giá trị {sizes}: so sánh không công bằng" if len(sizes) != 1 else "")


def rerun(row, out):
    cmd = [sys.executable, "-X", "utf8", str(HERE / "train.py"), "--out", str(out)]
    for field in ("model", "seed", "epochs", "n_train"):
        cmd += ["--" + field.replace("_", "-"), row[field]]
    if row["permute"] == "1":
        cmd.append("--permute")
    pattern = CNN_CONFIG if row["model"] == "cnn" else OTHER_CONFIG
    options = pattern.fullmatch(row["config"]).groupdict()
    if options.get("bn"):
        cmd.append("--bn")
    for field in ("width", "head", "dropout", "depth", "augment", "lr"):
        if options.get(field) is not None:
            cmd += ["--" + field, options[field]]
    process = subprocess.run(cmd, cwd=HERE, capture_output=True, encoding="utf-8", errors="replace")
    if process.returncode:
        message = (process.stderr.strip().splitlines() or ["không có chi tiết"])[-1]
        raise ValueError(f"train.py lỗi ({message})")
    regenerated, = read_csv(out, FIELDS, validate_result)
    mismatches = [f"{field} CSV {row[field]} vs chạy lại {regenerated[field]}"
                  for field in ACCURACY_FIELDS if row[field]
                  and round(abs(float(row[field]) - float(regenerated[field])), 10) > TOLERANCE]
    return ", ".join(mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=int, default=0, help="số dòng ngẫu nhiên cần train lại")
    args = parser.parse_args()
    if args.rerun < 0:
        parser.error("--rerun phải từ 0 trở lên")

    checks = []

    def item(name, ok, why=""):
        checks.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {why}" if why else ""))

    process = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "tests" / "test_todos.py")],
                             cwd=HERE, capture_output=True, encoding="utf-8", errors="replace")
    failures = [line for line in process.stdout.splitlines() if line.startswith("FAIL")]
    diagnostic = (process.stderr.strip().splitlines() or ["lỗi khi chạy test"])[-1]
    item("TODO-1/2/3 (tests/test_todos.py)", process.returncode == 0,
         " | ".join(failures) or diagnostic if process.returncode else "")

    rows = []
    try:
        rows = read_csv(HERE / "results.csv", FIELDS, validate_result)
    except FileNotFoundError:
        item("results.csv", False, "chưa có file; chạy train.py theo README Bước 1–3")
    except (OSError, ValueError) as exc:
        item("results.csv", False, str(exc))
    else:
        check_experiments(rows, item)

    report_path = HERE / "report.md"
    try:
        report = report_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        item("report.md có số đo", False, "chưa có report.md")
    except (OSError, UnicodeError) as exc:
        item("report.md có số đo", False, f"không đọc được báo cáo ({exc})")
    else:
        has_numbers = len(re.findall(r"\d+\.\d+", report)) >= 8
        item("report.md có số đo", has_numbers, "" if has_numbers else "báo cáo cần số từ CSV")

    if args.rerun and rows:
        with tempfile.TemporaryDirectory() as folder:
            for i, row in enumerate(random.sample(rows, min(args.rerun, len(rows)))):
                name = f"chạy lại {row['model']} {row['config']} seed {row['seed']}"
                if row["permute"] == "1":
                    name += " --permute"
                try:
                    mismatch = rerun(row, Path(folder) / f"rerun-{i}.csv")
                except (OSError, ValueError) as exc:
                    item(name, False, str(exc))
                else:
                    item(name, not mismatch, mismatch or "các accuracy khớp trong ngưỡng 0,003")

    try:
        diffusion = read_csv(HERE / "diffusion.csv", ("network_calls",))
    except FileNotFoundError:
        print("[ -- ] Bước 4 (tùy chọn): chưa làm")
    except (OSError, ValueError) as exc:
        item("diffusion.csv", False, str(exc))
    else:
        calls = {row["network_calls"] for row in diffusion}
        item("Bước 4 diffusion: 200 / 20 / 5 lần gọi", {"200", "20", "5"} <= calls)

    print(f"\n{sum(checks)}/{len(checks)} mục PASS. Nội dung báo cáo do giảng viên chấm.")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
