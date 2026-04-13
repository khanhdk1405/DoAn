from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class LocalTopic:
    def __init__(self, topic_path: Path, offset_path: Path | None = None) -> None:
        self.topic_path = topic_path
        self.offset_path = offset_path
        self.topic_path.parent.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        self.topic_path.write_text("", encoding="utf-8")
        if self.offset_path:
            self.offset_path.write_text("0", encoding="utf-8")

    def publish(self, records: Iterable[dict]) -> int:
        count = 0
        with self.topic_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
                count += 1
        return count

    def read_all(self) -> list[dict]:
        if not self.topic_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.topic_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def consume_new(self, reset_offset: bool = False) -> list[dict]:
        if self.offset_path is None:
            return self.read_all()

        if reset_offset:
            self.offset_path.write_text("0", encoding="utf-8")

        offset = 0
        if self.offset_path.exists():
            offset = int(self.offset_path.read_text(encoding="utf-8").strip() or "0")

        all_records = self.read_all()
        new_records = all_records[offset:]
        self.offset_path.write_text(str(len(all_records)), encoding="utf-8")
        return new_records
