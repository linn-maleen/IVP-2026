import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

if __package__:
    from .utils import read_time
else:
    from utils import read_time


ROOT = Path(__file__).resolve().parents[1]
TRAIN = False  # True scores the training set; False writes submission.csv.


def minutes(time):
    hour, minute = map(int, time.split(":"))
    return (hour % 12) * 60 + minute


def challenge_points(actual, predicted):
    difference = abs(minutes(actual) - minutes(predicted))
    error = min(difference, 720 - difference)
    if error <= 2:
        return 1.0
    if error <= 10:
        return 0.8
    if error <= 30:
        return 0.5
    return 0.0


def main(train=TRAIN):
    cv2.setNumThreads(2)
    split = "train" if train else "test"
    with (ROOT / f"{split}.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    predictions = []
    for row in rows:
        name = row["ID"]
        time = read_time(ROOT / split / name)
        if time is None:
            time = "12:00"
            print(f"{name}: no face found, using {time}")
        else:
            print(f"{name}: predicted {time}")
        predictions.append((name, time))

    if train:
        total = sum(challenge_points(row["time"], predicted)
                    for row, (_, predicted) in zip(rows, predictions))
        print(f"Training score: {total / len(rows):.3f}")
    else:
        output = ROOT / "submission.csv"
        with TemporaryDirectory(dir=ROOT) as directory:
            staged = Path(directory) / output.name
            with staged.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["ID", "time"])
                writer.writerows(predictions)
            staged.replace(output)
        print(f"Wrote {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
